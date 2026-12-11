#include "common.h"

constant short FC_gated_delta_net_ne20     [[function_constant(FC_GATED_DELTA_NET + 0)]];
constant short FC_gated_delta_net_ne30     [[function_constant(FC_GATED_DELTA_NET + 1)]];
constant short FC_gated_delta_net_K        [[function_constant(FC_GATED_DELTA_NET + 2)]];
constant bool  FC_gated_delta_net_rep      [[function_constant(FC_GATED_DELTA_NET + 3)]];
constant bool  FC_gated_delta_net_s_f16    [[function_constant(FC_GATED_DELTA_NET + 4)]];
constant bool  FC_gated_delta_net_out_f16  [[function_constant(FC_GATED_DELTA_NET + 5)]];
constant bool  FC_gated_delta_net_store_in [[function_constant(FC_GATED_DELTA_NET + 6)]];

#if 1
template<short NSG>
static inline void gdn_load_state_f32(device const float * s_ptr, uint tx, thread float (&ls)[NSG]) {
    FOR_UNROLL (short j = 0; j < NSG; j++) {
        ls[j] = s_ptr[tx*NSG + j];
    }
}

template<>
inline void gdn_load_state_f32<4>(device const float * s_ptr, uint tx, thread float (&ls)[4]) {
    const float4 f = ((device const float4 *) s_ptr)[tx];
    ls[0] = f.x; ls[1] = f.y; ls[2] = f.z; ls[3] = f.w;
}

template<short NSG>
static inline void gdn_load_state_f16(device const half * s_ptr, uint tx, thread float (&ls)[NSG]) {
    FOR_UNROLL (short j = 0; j < NSG; j++) {
        ls[j] = (float) s_ptr[tx*NSG + j];
    }
}

template<>
inline void gdn_load_state_f16<4>(device const half * s_ptr, uint tx, thread float (&ls)[4]) {
    const half4 h = ((device const half4 *) s_ptr)[tx];
    ls[0] = (float) h.x; ls[1] = (float) h.y; ls[2] = (float) h.z; ls[3] = (float) h.w;
}

template<short NSG>
static inline void gdn_store_state_f32(device float * dst_f, uint tx, thread const float (&ls)[NSG]) {
    FOR_UNROLL (short j = 0; j < NSG; j++) {
        dst_f[tx*NSG + j] = ls[j];
    }
}

template<>
inline void gdn_store_state_f32<4>(device float * dst_f, uint tx, thread const float (&ls)[4]) {
    ((device float4 *) dst_f)[tx] = float4(ls[0], ls[1], ls[2], ls[3]);
}

template<short NSG>
static inline void gdn_store_state_f16(device half * dst_h, uint tx, thread const float (&ls)[NSG]) {
    FOR_UNROLL (short j = 0; j < NSG; j++) {
        dst_h[tx*NSG + j] = half(ls[j]);
    }
}

template<>
inline void gdn_store_state_f16<4>(device half * dst_h, uint tx, thread const float (&ls)[4]) {
    ((device half4 *) dst_h)[tx] = half4(half(ls[0]), half(ls[1]), half(ls[2]), half(ls[3]));
}

template<short NSG>
kernel void kernel_gated_delta_net_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        device const char * pk,
        device const char * pv,
        device const char * pgb,
        device const char * n_rep,
        device       char * st_k,
        device       char * st_v,
        device       char * st_g,
        device       char * st_b,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v FC_gated_delta_net_ne20
#define G   FC_gated_delta_net_ne30
#define K   FC_gated_delta_net_K

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i23 = tgpig.z; // B (n_seqs)
    const uint i21 = tgpig.y; // H (head)
    const uint i20 = tgpig.x*NSG + ty; // row within S_v

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_v);

    // input state layout [S_v, S_v, H, n_seqs] (s0 only): per-seq stride is H*D.
    // state is stored transposed: M[i20][is] = S[is][i20], so row i20 is contiguous
    const uint state_in_base = (i23*args.ne21 + i21)*S_v*S_v + i20*S_v;

    float ls[NSG];

    if (FC_gated_delta_net_s_f16) {
        gdn_load_state_f16<NSG>((device const half *) (s) + state_in_base, tx, ls);
    } else {
        gdn_load_state_f32<NSG>((device const float *) (s) + state_in_base, tx, ls);
    }

    device float * dst_attn = (device float *) (dst) + (i23*args.ne22*args.ne21 + i21)*S_v + i20;

    device const float * q_ptr = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21);

    device const float * b_ptr = (device const float *) (b) + (i23*args.ne22*args.ne21 + i21);
    device const float * g_ptr = (device const float *) (g) + (i23*args.ne22*args.ne21 + i21)*G;

    // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
    // When n_tokens < K, only slots 0..n_tokens-1 are written; older slots are caller-owned.

    // output state base offset: after attention scores
    const uint attn_size = args.ne22 * args.ne21 * S_v * args.ne23;
    // output state per-slot size: S_v * S_v * H * n_seqs
    const uint state_size_per_snap = S_v * S_v * args.ne21 * args.ne23;
    // per-(seq,head) offset within a slot
    const uint state_out_base = (i23*args.ne21 + i21)*S_v*S_v + i20*S_v;

    // when fused with the cache cpy, write the snapshots straight into the cache buffer using
    // the slot stride; otherwise append them after the attn scores (nb_out == 0)
    const bool fused = args.nb_out > 0;
    const device float * state_out = fused ? (device float *)dst_fuse : (device float *)dst + attn_size;
    const uint slot_stride = fused ? (uint)args.nb_out : state_size_per_snap;

#define STORE_GDN_STATE(slot_off)                                                                       \
    do {                                                                                                \
        if (FC_gated_delta_net_out_f16) {                                                               \
            gdn_store_state_f16<NSG>((device half *) dst_fuse + (slot_off) + state_out_base, tx, ls);   \
        } else {                                                                                        \
            gdn_store_state_f32<NSG>((device float *) state_out + (slot_off) + state_out_base, tx, ls); \
        }                                                                                               \
    } while (0)

    // replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
    if (FC_gated_delta_net_rep) {
        const int n_r = ((device const int32_t *) n_rep)[i23];

        device const char * pk_ptr  = pk  + i23*args.nb63 + i11*args.nb61;
        device const char * pv_ptr  = pv  + i23*args.nb73 + i21*args.nb71;
        device const char * pgb_ptr = pgb + i23*args.nb83 + i21*args.nb81;

        for (int t = 0; t < n_r; t++) {
            device const float * k_t = (device const float *) (pk_ptr  + t*args.nb62);
            device const float * g_t = (device const float *) (pgb_ptr + t*args.nb82);

            const float v_t    = ((device const float *) (pv_ptr + t*args.nb72))[i20];
            const float beta_t = *(device const float *) (pgb_ptr + (args.n_pend + t)*args.nb82);

            // same update as below, without the attention output
            float s_k = 0.0f;

            if (G == 1) {
                const float g_exp = exp(g_t[0]);

                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    ls[j] *= g_exp;

                    s_k += ls[j]*k_t[is];
                }
            } else {
                // KDA
                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    ls[j] *= exp(g_t[is]);

                    s_k += ls[j]*k_t[is];
                }
            }

            s_k = simd_sum(s_k);

            const float d = (v_t - s_k)*beta_t;

            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] += k_t[is]*d;
            }
        }

        if (args.keep && (n_r > 0 || !args.in_place)) {
            STORE_GDN_STATE(0u);
        }
    }

    for (short t = 0; t < args.ne22; t++) {
        const float v_val = v_ptr[i20];
        const float b_val = b_ptr[0];

        if (FC_gated_delta_net_store_in && t < args.n_st) {
            const bool first = (tgpig.x == 0 && ty == 0);
            if (first && i21 < (uint) args.ne11) {
                device float * dk = (device float *) st_k + i23*args.st3[0] + (uint) t*args.st2[0] + i21*S_v;
                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    dk[tx*NSG + j] = k_ptr[tx*NSG + j];
                }
            }
            if (tx == 0) {
                ((device float *) st_v)[i23*args.st3[1] + (uint) t*args.st2[1] + i21*S_v + i20] = v_val;
            }
            if (first && tx == 0) {
                ((device float *) st_g)[i23*args.st3[2] + (uint) t*args.st2[2] + i21] = g_ptr[0];
                ((device float *) st_b)[i23*args.st3[3] + (uint) t*args.st2[3] + i21] = b_val;
            }
        }

        float s_k = 0.0f;

        if (G == 1) {
            const float g_exp = exp(g_ptr[0]);

            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] *= g_exp;

                s_k += ls[j]*k_ptr[is];
            }
        } else {
            // KDA
            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] *= exp(g_ptr[is]);

                s_k += ls[j]*k_ptr[is];
            }
        }

        s_k = simd_sum(s_k);

        const float d = (v_val - s_k)*b_val;

        float y = 0.0f;

        FOR_UNROLL (short j = 0; j < NSG; j++) {
            const short is = tx*NSG + j;
            ls[j] += k_ptr[is]*d;

            y += ls[j]*q_ptr[is];
        }

        y = simd_sum(y);

        if (tx == 0) {
            dst_attn[t*args.ne21*S_v] = y*scale;
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.ne21;
        g_ptr += args.ne21*G;

        if (K > 1) {
            const int target_slot = (int)args.ne22 - 1 - (int)t;
            if (target_slot >= 0 && target_slot < (int)K) {
                STORE_GDN_STATE((uint)target_slot * slot_stride);
            }
        }
    }

    // replay with keep: the state output is the state after the replay
    if (K == 1 && !(FC_gated_delta_net_rep && args.keep)) {
        STORE_GDN_STATE(0u);
    }

#undef STORE_GDN_STATE
#undef S_v
#undef G
#undef K
}

template<short NROW>
kernel void kernel_gated_delta_net_vec4_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        device const char * pk,
        device const char * pv,
        device const char * pgb,
        device const char * n_rep,
        device       char * st_k,
        device       char * st_v,
        device       char * st_g,
        device       char * st_b,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v FC_gated_delta_net_ne20
#define G   FC_gated_delta_net_ne30
#define K   FC_gated_delta_net_K
    constexpr short NSG = 4;

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i23   = tgpig.z; // B (n_seqs)
    const uint i21   = tgpig.y; // H (head)
    const uint i20_0 = (tgpig.x * NSG + ty) * NROW; // first row within S_v

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float) S_v);

    const uint state_in_base = (i23 * args.ne21 + i21) * S_v * S_v + i20_0 * S_v;

    float4 ls[NROW];
    if (FC_gated_delta_net_s_f16) {
        device const half * sp = (device const half *) s + state_in_base;
        FOR_UNROLL (short r = 0; r < NROW; ++r) {
            ls[r] = float4(((device const half4 *) (sp + r * S_v))[tx]);
        }
    } else {
        device const float * sp = (device const float *) s + state_in_base;
        FOR_UNROLL (short r = 0; r < NROW; ++r) {
            ls[r] = ((device const float4 *) (sp + r * S_v))[tx];
        }
    }

    device float * dst_attn = (device float *) (dst) + (i23 * args.ne22 * args.ne21 + i21) * S_v + i20_0;

    device const float * q_ptr = (device const float *) (q + i23 * args.nb03 + i01 * args.nb01);
    device const float * k_ptr = (device const float *) (k + i23 * args.nb13 + i11 * args.nb11);
    device const float * v_ptr = (device const float *) (v + i23 * args.nb23 + i21 * args.nb21);

    device const float * b_ptr = (device const float *) (b) + (i23 * args.ne22 * args.ne21 + i21);
    device const float * g_ptr = (device const float *) (g) + (i23 * args.ne22 * args.ne21 + i21) * G;

    const uint attn_size = args.ne22 * args.ne21 * S_v * args.ne23;
    const uint state_size_per_snap = S_v * S_v * args.ne21 * args.ne23;
    const uint state_out_base = (i23 * args.ne21 + i21) * S_v * S_v + i20_0 * S_v;

    const bool fused = args.nb_out > 0;
    const device float * state_out = fused ? (device float *) dst_fuse : (device float *) dst + attn_size;
    const uint slot_stride = fused ? (uint) args.nb_out : state_size_per_snap;

#define STORE_GDN_STATE_V4(slot_off)                                                                        \
    do {                                                                                                    \
        if (FC_gated_delta_net_out_f16) {                                                                   \
            device half * dp = (device half *) dst_fuse + (slot_off) + state_out_base;                      \
            FOR_UNROLL (short r = 0; r < NROW; ++r) {                                                       \
                ((device half4 *) (dp + r * S_v))[tx] = half4(ls[r]);                                       \
            }                                                                                               \
        } else {                                                                                            \
            device float * dp = (device float *) state_out + (slot_off) + state_out_base;                   \
            FOR_UNROLL (short r = 0; r < NROW; ++r) {                                                       \
                ((device float4 *) (dp + r * S_v))[tx] = ls[r];                                             \
            }                                                                                               \
        }                                                                                                   \
    } while (0)

    if (FC_gated_delta_net_rep) {
        const int n_r = ((device const int32_t *) n_rep)[i23];

        device const char * pk_ptr  = pk  + i23 * args.nb63 + i11 * args.nb61;
        device const char * pv_ptr  = pv  + i23 * args.nb73 + i21 * args.nb71;
        device const char * pgb_ptr = pgb + i23 * args.nb83 + i21 * args.nb81;

        for (int t = 0; t < n_r; t++) {
            device const float * k_t = (device const float *) (pk_ptr  + t * args.nb62);
            device const float * g_t = (device const float *) (pgb_ptr + t * args.nb82);
            device const float * v_p = (device const float *) (pv_ptr  + t * args.nb72);

            const float4 kv     = float4(*(device const packed_float4 *) (k_t + tx * 4));
            const float  beta_t = *(device const float *) (pgb_ptr + (args.n_pend + t) * args.nb82);

            float s_k[NROW];
            if (G == 1) {
                const float g_exp = exp(g_t[0]);
                FOR_UNROLL (short r = 0; r < NROW; ++r) {
                    ls[r] *= g_exp;
                    s_k[r] = dot(ls[r], kv);
                }
            } else {
                const float4 g_exp4 = exp(float4(*(device const packed_float4 *) (g_t + tx * 4)));
                FOR_UNROLL (short r = 0; r < NROW; ++r) {
                    ls[r] *= g_exp4;
                    s_k[r] = dot(ls[r], kv);
                }
            }

            FOR_UNROLL (short r = 0; r < NROW; ++r) {
                const float sk = simd_sum(s_k[r]);
                const float d  = (v_p[i20_0 + r] - sk) * beta_t;
                ls[r] = fma(kv, d, ls[r]);
            }
        }

        if (args.keep && (n_r > 0 || !args.in_place)) {
            STORE_GDN_STATE_V4(0u);
        }
    }

    for (short t = 0; t < args.ne22; t++) {
        float v_val[NROW];
        FOR_UNROLL (short r = 0; r < NROW; ++r) {
            v_val[r] = v_ptr[i20_0 + r];
        }
        const float  b_val = b_ptr[0];
        const float4 kv    = float4(*(device const packed_float4 *) (k_ptr + tx * 4));
        const float4 qv    = float4(*(device const packed_float4 *) (q_ptr + tx * 4));

        if (FC_gated_delta_net_store_in && t < args.n_st) {
            const bool first = (tgpig.x == 0 && ty == 0);
            if (first && i21 < (uint) args.ne11) {
                device float * dk = (device float *) st_k + i23 * args.st3[0] + (uint) t * args.st2[0] + i21 * S_v;
                *(device packed_float4 *) (dk + tx * 4) = packed_float4(kv);
            }
            if (tx == 0) {
                device float * dv = (device float *) st_v + i23 * args.st3[1] + (uint) t * args.st2[1] + i21 * S_v + i20_0;
                FOR_UNROLL (short r = 0; r < NROW; ++r) {
                    dv[r] = v_val[r];
                }
            }
            if (first && tx == 0) {
                ((device float *) st_g)[i23 * args.st3[2] + (uint) t * args.st2[2] + i21] = g_ptr[0];
                ((device float *) st_b)[i23 * args.st3[3] + (uint) t * args.st2[3] + i21] = b_val;
            }
        }

        float s_k[NROW];
        if (G == 1) {
            const float g_exp = exp(g_ptr[0]);
            FOR_UNROLL (short r = 0; r < NROW; ++r) {
                ls[r] *= g_exp;
                s_k[r] = dot(ls[r], kv);
            }
        } else {
            const float4 g_exp4 = exp(float4(*(device const packed_float4 *) (g_ptr + tx * 4)));
            FOR_UNROLL (short r = 0; r < NROW; ++r) {
                ls[r] *= g_exp4;
                s_k[r] = dot(ls[r], kv);
            }
        }

        FOR_UNROLL (short r = 0; r < NROW; ++r) {
            s_k[r] = simd_sum(s_k[r]);
        }

        float y[NROW];
        FOR_UNROLL (short r = 0; r < NROW; ++r) {
            const float d = (v_val[r] - s_k[r]) * b_val;
            ls[r] = fma(kv, d, ls[r]);
            y[r]  = dot(ls[r], qv);
        }

        FOR_UNROLL (short r = 0; r < NROW; ++r) {
            y[r] = simd_sum(y[r]);
        }

        if (tx == 0) {
            FOR_UNROLL (short r = 0; r < NROW; ++r) {
                dst_attn[t * args.ne21 * S_v + r] = y[r] * scale;
            }
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.ne21;
        g_ptr += args.ne21 * G;

        if (K > 1) {
            const int target_slot = (int) args.ne22 - 1 - (int) t;
            if (target_slot >= 0 && target_slot < (int) K) {
                STORE_GDN_STATE_V4((uint) target_slot * slot_stride);
            }
        }
    }

    if (K == 1 && !(FC_gated_delta_net_rep && args.keep)) {
        STORE_GDN_STATE_V4(0u);
    }

#undef STORE_GDN_STATE_V4
#undef S_v
#undef G
#undef K
}

typedef decltype(kernel_gated_delta_net_impl<4>) kernel_gated_delta_net_t;
typedef decltype(kernel_gated_delta_net_vec4_impl<2>) kernel_gated_delta_net_v4_t;

template [[host_name("kernel_gated_delta_net_f32_1")]]    kernel kernel_gated_delta_net_t    kernel_gated_delta_net_impl<1>;
template [[host_name("kernel_gated_delta_net_f32_2")]]    kernel kernel_gated_delta_net_t    kernel_gated_delta_net_impl<2>;
template [[host_name("kernel_gated_delta_net_f32_4")]]    kernel kernel_gated_delta_net_v4_t kernel_gated_delta_net_vec4_impl<1>;
template [[host_name("kernel_gated_delta_net_f32_4_r2")]] kernel kernel_gated_delta_net_v4_t kernel_gated_delta_net_vec4_impl<2>;
template [[host_name("kernel_gated_delta_net_f32_4_r4")]] kernel kernel_gated_delta_net_v4_t kernel_gated_delta_net_vec4_impl<4>;

#else
// a simplified version of the above
// no performance improvement, so keep the above version for now

template<typename T, short NSG>
kernel void kernel_gated_delta_net_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v FC_gated_delta_net_ne20
#define G   FC_gated_delta_net_ne30

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i23 = tgpig.z; // B
    const uint i21 = tgpig.y; // H
    const uint i20 = tgpig.x*NSG + ty;

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_v);

    device const float * s_ptr = (device const float *) (s) + (i23*args.ne21 + i21)*S_v*S_v + i20;

    float lsf[NSG];

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        lsf[j] = s_ptr[is*S_v];
    }

    thread T * ls = (thread T *) (lsf);

    device float * dst_attn = (device float *) (dst) + (i23*args.ne22*args.ne21 + i21)*S_v + i20;

    device const float * q_ptr = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21);

    device const float * b_ptr  = (device const float *) (b) + (i23*args.ne22*args.ne21 + i21);
    device const float * g_ptr  = (device const float *) (g) + (i23*args.ne22*args.ne21 + i21)*G;

    for (short t = 0; t < args.ne22; t++) {
        device const T * qt_ptr = (device const T *) (q_ptr);
        device const T * kt_ptr = (device const T *) (k_ptr);
        device const T * gt_ptr = (device const T *) (g_ptr);

        if (G == 1) {
            *ls *= exp(g_ptr[0]);
        } else {
            // KDA
            *ls *= exp(gt_ptr[tx]);
        }

        const float s_k = simd_sum(dot(*ls, kt_ptr[tx]));

        const float d = (v_ptr[i20] - s_k)*b_ptr[0];

        *ls += kt_ptr[tx]*d;

        const float y = simd_sum(dot(*ls, qt_ptr[tx]));

        if (tx == 0) {
            *dst_attn = y*scale;
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.ne21;
        g_ptr += args.ne21*G;

        dst_attn += args.ne21*S_v;
    }

    // when fused with the cache cpy, write the snapshots straight into the cache buffer using
    // the slot stride; otherwise append them after the attn scores (nb_out == 0)
    const bool fused = args.nb_out > 0;
    const device float * state_out = fused ? (device float *)dst_fuse : (device float *)dst + args.ne23*args.ne22*args.ne21*S_v;
    const uint slot_stride = fused ? (uint)args.nb_out : S_v*S_v;

    device float * dst_state  = (device float *)state_out + (i23*args.ne21 + i21)*slot_stride + i20;
    device T     * dstt_state = (device T     *) (dst_state);

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        dst_state[is*S_v] = lsf[j];
    }

#undef S_v
#undef G
}

typedef decltype(kernel_gated_delta_net_impl<float4, 4>) kernel_gated_delta_net_t;

template [[host_name("kernel_gated_delta_net_f32_1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float,  1>;
template [[host_name("kernel_gated_delta_net_f32_2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float2, 2>;
template [[host_name("kernel_gated_delta_net_f32_4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float4, 4>;
#endif
