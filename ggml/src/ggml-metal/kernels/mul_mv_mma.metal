#include "common.h"
#include "dequantize.h"

constant short FC_mul_mv_mma_nsg  [[function_constant(FC_MUL_MV_MMA + 0)]];
constant short FC_mul_mv_mma_ne12 [[function_constant(FC_MUL_MV_MMA + 1)]];
constant short FC_mul_mv_mma_r2   [[function_constant(FC_MUL_MV_MMA + 2)]];
constant short FC_mul_mv_mma_r3   [[function_constant(FC_MUL_MV_MMA + 3)]];
constant int   FC_mul_mv_mma_ne00 [[function_constant(FC_MUL_MV_MMA + 4)]];
constant bool  FC_mul_mv_mma_add  [[function_constant(FC_MUL_MV_MMA + 5)]];

// a lane of a few-row MMA tile: A fragment row fm, B fragment columns fn and fn + 1
struct mul_mv_mma_tile {
    short    fm;
    short    fn;
    int      i01;
    int      i11;
    int      i1m;
    uint64_t offset0;
    uint64_t offset1;
};

// the A fragment row and the first B fragment column that lane l holds in an 8x8 simdgroup matrix
inline short mul_mv_mma_lane_fm(ushort l) { return ((l/4) & 4) + ((l/2) % 4); }
inline short mul_mv_mma_lane_fn(ushort l) { return ((l/4) & 2)*2 + (l % 2)*2; }

template<short NT, short RT>
inline mul_mv_mma_tile mul_mv_mma_tile_init(constant ggml_metal_kargs_mul_mv_ext & args, uint3 tgpig, ushort tiisg) {
    mul_mv_mma_tile tile;
    tile.fm  = mul_mv_mma_lane_fm(tiisg);
    tile.fn  = mul_mv_mma_lane_fn(tiisg);
    tile.i01 = tgpig.x*(8*NT);
    tile.i11 = tgpig.y*(8*RT);
    tile.i1m = tgpig.z;

    const int i12 = tile.i1m%FC_mul_mv_mma_ne12;
    const int i13 = tile.i1m/FC_mul_mv_mma_ne12;

    tile.offset0 = (i12/FC_mul_mv_mma_r2)*args.nb02 + (i13/FC_mul_mv_mma_r3)*args.nb03;
    tile.offset1 = i12*args.nb12 + i13*args.nb13;

    return tile;
}

// the src0 row of A fragment row fm in 8-row tile t, clamped to the last row
inline device const char * mul_mv_mma_src0_row(
        thread const mul_mv_mma_tile & tile, constant ggml_metal_kargs_mul_mv_ext & args, device const char * src0, short t) {
    const int r = min(tile.i01 + 8*t + tile.fm, args.ne01 - 1);
    return src0 + tile.offset0 + (uint64_t) r*args.nb01;
}

// the src1 row of B fragment column fn + e in 8-row tile rt, clamped to the last row
inline device const float * mul_mv_mma_src1_row(
        thread const mul_mv_mma_tile & tile, constant ggml_metal_kargs_mul_mv_ext & args, device const char * src1, short rt, short e) {
    const int r = min(tile.i11 + 8*rt + tile.fn + e, args.ne11 - 1);
    return (device const float *) (src1 + tile.offset1 + (uint64_t) r*args.nb11);
}

constexpr constant static ushort mma_f16_1024_bits = 0x6400;
constexpr constant static half   mma_f16_1024      = 1024.0h;

// the halves 1024 + q for integers q < 1024: exact normal values, unlike the subnormal q*2^-24 that Metal may flush to zero
inline half2 mul_mv_mma_1024_plus(ushort2 q) {
    return as_type<half2>(q | mma_f16_1024_bits);
}

// adds up the K slices of the NSG simdgroups for an 8*NT x 8*RT output tile and writes it, plus the residual in src2 if FC_mul_mv_mma_add
template<short NT, short RT>
inline void mul_mv_mma_store(
        thread float (&acc)[RT][NT][2],
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src2,
        device char * dst,
        threadgroup char * shmem,
        thread const mul_mv_mma_tile & tile, ushort tiisg, ushort sgitg) {
    const short NSG = FC_mul_mv_mma_nsg;

    device       float * dst_f32 = (device       float *) dst  + (uint64_t) tile.i1m*args.ne0*args.ne1;
    device const float * res_f32 = (device const float *) src2 + (uint64_t) tile.i1m*args.ne0*args.ne1;

    if (NSG == 1) {
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            const int r1_0 = tile.i11 + 8*rt + tile.fn;
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const int r0 = tile.i01 + 8*t + tile.fm;
                if (r0 < args.ne01) {
                    if (r1_0 < args.ne11) {
                        const uint64_t i0 = (uint64_t) r1_0 * args.ne0 + r0;
                        dst_f32[i0] = FC_mul_mv_mma_add ? acc[rt][t][0] + res_f32[i0] : acc[rt][t][0];
                    }
                    if (r1_0 + 1 < args.ne11) {
                        const uint64_t i1 = (uint64_t) (r1_0 + 1) * args.ne0 + r0;
                        dst_f32[i1] = FC_mul_mv_mma_add ? acc[rt][t][1] + res_f32[i1] : acc[rt][t][1];
                    }
                }
            }
        }
        return;
    }

    threadgroup float * red = (threadgroup float *) shmem;

    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            red[((sgitg*RT + rt)*NT + t)*64 + 2*tiisg + 0] = acc[rt][t][0];
            red[((sgitg*RT + rt)*NT + t)*64 + 2*tiisg + 1] = acc[rt][t][1];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short idx = sgitg*32 + tiisg; idx < RT*NT*64; idx += NSG*32) {
        float sum = 0.0f;
        for (short sg = 0; sg < NSG; ++sg) {
            sum += red[sg*(RT*NT*64) + idx];
        }

        const short rt = idx/(NT*64);
        const short t  = (idx/64) % NT;
        const short l  = (idx % 64)/2;
        const short e  = idx % 2;

        const int r0 = tile.i01 + 8*t  + mul_mv_mma_lane_fm(l);
        const int r1 = tile.i11 + 8*rt + mul_mv_mma_lane_fn(l) + e;

        if (r0 < args.ne01 && r1 < args.ne11) {
            const uint64_t i = (uint64_t) r1*args.ne0 + r0;
            dst_f32[i] = FC_mul_mv_mma_add ? sum + res_f32[i] : sum;
        }
    }
}

// the per-type parts of kernel_mul_mv_mma_blk for 32-weight blocks. a src1 block splits into halves b0 and b1,
// and MMA step s uses half b1 when b1_step(s) and the .y value of a pair when y_step(s)
// q4_0: A lane (m, j) holds qs ushorts j and j + 1 (j even); a high nibble stays in place as 16*q, so b1 is divided by 16.
// B lane k = fm holds src1 values 2*k, 2*k + 1 (b0, low nibbles) and 2*k + 16, 2*k + 17 (b1, high nibbles) of a block
struct mul_mv_mma_q4_0 {
    typedef block_q4_0 block;
    typedef ushort2    quants;

    // weights per block, and the float2 offset of b1 in a src1 block
    enum { qk = QK4_0, b1 = QK4_0/4 };

    static short a_off(short fn) { return 1 + fn; }
    static short b_off(short fm) { return 2*fm; }

    static quants load(device const ushort * qs) { return ushort2(qs[0], qs[1]); }
    static quants prep(quants q) { return q; }
    static float2 prep_b1(float2 v) {
        constexpr float hi_scale = 1.0f/16;
        return v*hi_scale;
    }

    static bool b1_step(short s) { return s % 2 != 0; }
    static bool y_step (short s) { return s >= 2; }

    static half2 frag(quants q, short s) {
        constexpr ushort lo_mask = 0x000F;
        constexpr ushort hi_mask = 0x00F0;
        constexpr half   lo_zero = 8.0h;
        constexpr half   hi_zero = 16*lo_zero;

        const ushort2 qq = s < 2 ? q : q >> 8;
        return s % 2 == 0 ? mul_mv_mma_1024_plus(qq & lo_mask) - (mma_f16_1024 + lo_zero) : mul_mv_mma_1024_plus(qq & hi_mask) - (mma_f16_1024 + hi_zero);
    }
};

// q8_0: A lane (m, j) holds qs bytes 4*j .. 4*j + 7 (j even); flipping the sign bit of a quant byte gives the unsigned q + 128.
// B lane k = fm holds src1 values b, b + 1 (b0) and b + 4, b + 5 (b1) of a block, b = 8*(k/2) + 2*(k%2)
struct mul_mv_mma_q8_0 {
    typedef block_q8_0 block;
    typedef ushort4    quants;

    // weights per block, and the float2 offset of b1 in a src1 block
    enum { qk = QK8_0, b1 = 2 };

    static short a_off(short fn) { return 1 + 2*fn; }
    static short b_off(short fm) { return 8*(fm/2) + 2*(fm%2); }

    static quants load(device const ushort * qs) { return ushort4(qs[0], qs[1], qs[2], qs[3]); }
    static quants prep(quants q) {
        constexpr ushort sign_bits = 0x8080;
        return q ^ ushort4(sign_bits);
    }
    static float2 prep_b1(float2 v) { return v; }

    static bool b1_step(short s) { return s >= 2; }
    static bool y_step (short s) { return s % 2 != 0; }

    static half2 frag(quants q, short s) {
        constexpr ushort byte_mask = 0x00FF;
        constexpr half   q_bias    = mma_f16_1024 + 128.0h;

        const ushort2 w  = s < 2 ? q.xy : q.zw;
        const ushort2 qq = s % 2 == 0 ? w : w >> 8;
        return mul_mv_mma_1024_plus(qq & byte_mask) - q_bias;
    }
};

template<typename Q, short NT>
inline void load_mma_blk_a(device const ushort * const x[NT], int off, short fn, thread typename Q::quants * q, thread float * d) {
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        device const ushort * qs = x[t] + off;
        q[t] = Q::load(qs);
        d[t] = as_type<half>(*(qs - Q::a_off(fn)));
    }
}

template<typename Q, short RT>
inline void load_mma_blk_b(device const float2 * const y[RT][2], int ib, thread float2 (*b0)[2], thread float2 (*b1)[2]) {
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            b0[rt][e] = y[rt][e][ib*(Q::qk/2)];
            b1[rt][e] = y[rt][e][ib*(Q::qk/2) + Q::b1];
        }
    }
}

// few-row mat-mat (2..16 src1 rows) on 8x8 simdgroup matrices for 32-weight block types: a threadgroup reads each weight once
// for 8*NT src0 rows x 8*RT src1 rows, and its NSG simdgroups split K
template<short NT, short RT, typename Q>
kernel void kernel_mul_mv_mma_blk(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;

    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, tgpig, tiisg);

    device const ushort * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const ushort *) mul_mv_mma_src0_row(tile, args, src0, t) + Q::a_off(tile.fn);
    }

    device const float2 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float2 *) (mul_mv_mma_src1_row(tile, args, src1, rt, e) + Q::b_off(tile.fm));
        }
    }

    float acc[RT][NT][2] = {};

    const int nb = FC_mul_mv_mma_ne00/Q::qk;

    // a block is d, then the quants
    constexpr short us_blk = sizeof(typename Q::block)/2;

    typename Q::quants q[NT];
    float  d[NT];
    float2 b0[RT][2];
    float2 b1[RT][2];

    const int ib0 = min((int) sgitg, nb - 1);
    load_mma_blk_a<Q, NT>(x, ib0*us_blk, tile.fn, q, d);
    load_mma_blk_b<Q, RT>(y, ib0, b0, b1);

    for (int ib = sgitg; ib < nb; ib += NSG) {
        typename Q::quants qc[NT];
        float  dc[NT];
        float2 b0c[RT][2];
        float2 b1c[RT][2];

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            qc[t] = Q::prep(q[t]);
            dc[t] = d[t];
        }
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short e = 0; e < 2; ++e) {
                b0c[rt][e] = b0[rt][e];
                b1c[rt][e] = Q::prep_b1(b1[rt][e]);
            }
        }

        const int ibn = min(ib + NSG, nb - 1);
        load_mma_blk_a<Q, NT>(x, ibn*us_blk, tile.fn, q, d);
        load_mma_blk_b<Q, RT>(y, ibn, b0, b1);

        simdgroup_float8x8 mp[RT][NT];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                mp[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }
        }

        FOR_UNROLL (short s = 0; s < 4; ++s) {
            simdgroup_float8x8 mb[RT];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                const float2 v0 = Q::b1_step(s) ? b1c[rt][0] : b0c[rt][0];
                const float2 v1 = Q::b1_step(s) ? b1c[rt][1] : b0c[rt][1];
                mb[rt].thread_elements()[0] = Q::y_step(s) ? v0.y : v0.x;
                mb[rt].thread_elements()[1] = Q::y_step(s) ? v1.y : v1.x;
            }

            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const half2 h = Q::frag(qc[t], s);

                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = h.x;
                ma.thread_elements()[1] = h.y;

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    simdgroup_multiply_accumulate(mp[rt][t], ma, mb[rt], mp[rt][t]);
                }
            }
        }

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                acc[rt][t][0] = fma(dc[t], mp[rt][t].thread_elements()[0], acc[rt][t][0]);
                acc[rt][t][1] = fma(dc[t], mp[rt][t].thread_elements()[1], acc[rt][t][1]);
            }
        }
    }

    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);
}


// f8_e4m3: 32 weights per block, no scale. a lane (m, j) holds bytes 4*j .. 4*j + 7
// (j even); each byte is looked up in a 256-entry half table staged in threadgroup memory.
struct mul_mv_mma_f8_e4m3 {
    typedef block_f8_e4m3 block;
    typedef ushort4       quants;

    enum { qk = 32, b1 = 2 };

    static short a_off(short fn) { return 2*fn; }
    static short b_off(short fm) { return 8*(fm/2) + 2*(fm%2); }

    static quants load(device const ushort * qs) { return ushort4(qs[0], qs[1], qs[2], qs[3]); }
    static quants prep(quants q) { return q; }
    static float2 prep_b1(float2 v) { return v; }

    static bool b1_step(short s) { return s >= 2; }
    static bool y_step (short s) { return s % 2 != 0; }

    static half2 frag(quants q, short s, threadgroup const half * lut) {
        const ushort2 w  = s < 2 ? q.xy : q.zw;
        const ushort2 qq = s % 2 == 0 ? w : w >> 8;
        return half2(lut[qq.x & 0xFF], lut[qq.y & 0xFF]);
    }
};

template<short NT, short RT>
kernel void kernel_mul_mv_mma_f8(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    using Q = mul_mv_mma_f8_e4m3;

    const short NSG = FC_mul_mv_mma_nsg;

    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, tgpig, tiisg);

    threadgroup half * lut = (threadgroup half *)(shmem + NSG*NT*RT*64*sizeof(float));
    for (int i = sgitg*32 + tiisg; i < 256; i += NSG*32) {
        lut[i] = (half) f8_e4m3_to_fp32(i);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const ushort * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const ushort *) mul_mv_mma_src0_row(tile, args, src0, t) + Q::a_off(tile.fn);
    }

    device const float2 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float2 *) (mul_mv_mma_src1_row(tile, args, src1, rt, e) + Q::b_off(tile.fm));
        }
    }

    float acc[RT][NT][2] = {};

    const int nb = FC_mul_mv_mma_ne00/Q::qk;
    constexpr short us_blk = sizeof(block_f8_e4m3)/2;

    Q::quants q[NT];
    float2 b0[RT][2];
    float2 b1[RT][2];

    const int ib0 = min((int) sgitg, nb - 1);
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        device const ushort * qs = x[t] + ib0*us_blk;
        q[t] = Q::load(qs);
    }
    load_mma_blk_b<Q, RT>(y, ib0, b0, b1);

    for (int ib = sgitg; ib < nb; ib += NSG) {
        Q::quants qc[NT];
        float2 b0c[RT][2];
        float2 b1c[RT][2];

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            qc[t] = Q::prep(q[t]);
        }
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short e = 0; e < 2; ++e) {
                b0c[rt][e] = b0[rt][e];
                b1c[rt][e] = Q::prep_b1(b1[rt][e]);
            }
        }

        const int ibn = min(ib + NSG, nb - 1);
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            device const ushort * qs = x[t] + ibn*us_blk;
            q[t] = Q::load(qs);
        }
        load_mma_blk_b<Q, RT>(y, ibn, b0, b1);

        simdgroup_float8x8 mp[RT][NT];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                mp[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }
        }

        FOR_UNROLL (short s = 0; s < 4; ++s) {
            simdgroup_float8x8 mb[RT];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                const float2 v0 = Q::b1_step(s) ? b1c[rt][0] : b0c[rt][0];
                const float2 v1 = Q::b1_step(s) ? b1c[rt][1] : b0c[rt][1];
                mb[rt].thread_elements()[0] = Q::y_step(s) ? v0.y : v0.x;
                mb[rt].thread_elements()[1] = Q::y_step(s) ? v1.y : v1.x;
            }

            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const half2 h = Q::frag(qc[t], s, lut);

                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = h.x;
                ma.thread_elements()[1] = h.y;

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    simdgroup_multiply_accumulate(mp[rt][t], ma, mb[rt], mp[rt][t]);
                }
            }
        }

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                acc[rt][t][0] += mp[rt][t].thread_elements()[0];
                acc[rt][t][1] += mp[rt][t].thread_elements()[1];
            }
        }
    }

    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_mma_f8<4, 1>) mul_mv_mma_f8_t;

template [[host_name("kernel_mul_mv_mma_f8_e4m3_f32_nt1_rt1")]] kernel mul_mv_mma_f8_t kernel_mul_mv_mma_f8<1, 1>;
template [[host_name("kernel_mul_mv_mma_f8_e4m3_f32_nt2_rt1")]] kernel mul_mv_mma_f8_t kernel_mul_mv_mma_f8<2, 1>;
template [[host_name("kernel_mul_mv_mma_f8_e4m3_f32_nt4_rt1")]] kernel mul_mv_mma_f8_t kernel_mul_mv_mma_f8<4, 1>;
template [[host_name("kernel_mul_mv_mma_f8_e4m3_f32_nt1_rt2")]] kernel mul_mv_mma_f8_t kernel_mul_mv_mma_f8<1, 2>;
template [[host_name("kernel_mul_mv_mma_f8_e4m3_f32_nt2_rt2")]] kernel mul_mv_mma_f8_t kernel_mul_mv_mma_f8<2, 2>;
template [[host_name("kernel_mul_mv_mma_f8_e4m3_f32_nt4_rt2")]] kernel mul_mv_mma_f8_t kernel_mul_mv_mma_f8<4, 2>;

typedef decltype(kernel_mul_mv_mma_blk<4, 1, mul_mv_mma_q4_0>) mul_mv_mma_t;

template [[host_name("kernel_mul_mv_mma_q4_0_f32_nt1_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<1, 1, mul_mv_mma_q4_0>;
template [[host_name("kernel_mul_mv_mma_q4_0_f32_nt2_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<2, 1, mul_mv_mma_q4_0>;
template [[host_name("kernel_mul_mv_mma_q4_0_f32_nt4_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<4, 1, mul_mv_mma_q4_0>;
template [[host_name("kernel_mul_mv_mma_q4_0_f32_nt1_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<1, 2, mul_mv_mma_q4_0>;
template [[host_name("kernel_mul_mv_mma_q4_0_f32_nt2_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<2, 2, mul_mv_mma_q4_0>;
template [[host_name("kernel_mul_mv_mma_q4_0_f32_nt4_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<4, 2, mul_mv_mma_q4_0>;

template [[host_name("kernel_mul_mv_mma_q8_0_f32_nt1_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<1, 1, mul_mv_mma_q8_0>;
template [[host_name("kernel_mul_mv_mma_q8_0_f32_nt2_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<2, 1, mul_mv_mma_q8_0>;
template [[host_name("kernel_mul_mv_mma_q8_0_f32_nt4_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<4, 1, mul_mv_mma_q8_0>;

// Packed (sc0, m0, sc1, m1) of 64-weight pair p in 0..3 from the 12 packed scale bytes (3 uint words)
inline uchar4 mul_mv_mma_q45_K_sm_pair(device const uint * sp, short p) {
    const uint w0 = sp[0], w1 = sp[1];
    if (p < 2) {
        const short k0 = 16 * p;
        return uchar4(
            (w0 >> (k0    )) & 0x3Fu,
            (w1 >> (k0    )) & 0x3Fu,
            (w0 >> (k0 + 8)) & 0x3Fu,
            (w1 >> (k0 + 8)) & 0x3Fu);
    }
    const uint w2 = sp[2];
    const short k0 = 16 * (p - 2);
    return uchar4(
        ((w2 >> (k0     )) & 0x0Fu) | (((w0 >> (k0 +  6)) & 0x03u) << 4),
        ((w2 >> (k0 +  4)) & 0x0Fu) | (((w1 >> (k0 +  6)) & 0x03u) << 4),
        ((w2 >> (k0 +  8)) & 0x0Fu) | (((w0 >> (k0 + 14)) & 0x03u) << 4),
        ((w2 >> (k0 + 12)) & 0x0Fu) | (((w1 >> (k0 + 14)) & 0x03u) << 4));
}

// Single step-s A fragment for q5_K using Apple7 normal FP16 0x3C00 (1 + q5/64)
inline half2 mul_mv_mma_q5_K_frag_s(uint2 q, uint2 hs, short hh, short s) {
    const ushort2 qw = as_type<ushort2>(s < 2 ? q.x : q.y);
    const ushort2 hw = as_type<ushort2>(s < 2 ? hs.x : hs.y);
    if (hh == 0) {
        return s % 2 == 0
            ? as_type<half2>(((qw << 4) & 0x00F0) | ((hw << 8) & 0x0100) | 0x3C00)
            : as_type<half2>(((qw >> 4) & 0x00F0) | ((hw     ) & 0x0100) | 0x3C00);
    } else {
        return s % 2 == 0
            ? as_type<half2>(((qw     ) & 0x00F0) | ((hw << 7) & 0x0100) | 0x3C00)
            : as_type<half2>(((qw >> 8) & 0x00F0) | ((hw >> 1) & 0x0100) | 0x3C00);
    }
}

// Single step-s A fragment for q4_K using Apple7 normal FP16 0x3C00 (1 + q4/64)
inline half2 mul_mv_mma_q4_K_frag_s(uint2 q, short hh, short s) {
    const ushort2 qw = as_type<ushort2>(s < 2 ? q.x : q.y);
    if (hh == 0) {
        return s % 2 == 0
            ? as_type<half2>(((qw << 4) & 0x00F0) | 0x3C00)
            : as_type<half2>(((qw >> 4) & 0x00F0) | 0x3C00);
    } else {
        return s % 2 == 0
            ? as_type<half2>(((qw     ) & 0x00F0) | 0x3C00)
            : as_type<half2>(((qw >> 8) & 0x00F0) | 0x3C00);
    }
}

template<short NT>
inline void load_mma_q5_K_a(
        device const block_q5_K * const x[NT], int ip, short fn,
        thread uint2 * q, thread uint2 * hs, thread half2 * dm, thread uchar4 * sm) {
    const int   ib = ip >> 2;
    const short p  = ip & 3;
    const short qoff = fn >> 1;
    const short sh = 2 * p;
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        device const block_q5_K * xb = x[t] + ib;
        q[t]  = *((device const uint2 *)(xb->qs + 32*p) + qoff);
        hs[t] = *((device const uint2 *) xb->qh         + qoff) >> sh;
        dm[t] = xb->dm;
        sm[t] = mul_mv_mma_q45_K_sm_pair((device const uint *) xb->scales, p);
    }
}

template<short NT>
inline void load_mma_q4_K_a(
        device const block_q4_K * const x[NT], int ip, short fn,
        thread uint2 * q, thread half2 * dm, thread uchar4 * sm) {
    const int   ib = ip >> 2;
    const short p  = ip & 3;
    const short qoff = fn >> 1;
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        device const block_q4_K * xb = x[t] + ib;
        q[t]  = *((device const uint2 *)(xb->qs + 32*p) + qoff);
        dm[t] = xb->dm;
        sm[t] = mul_mv_mma_q45_K_sm_pair((device const uint *) xb->scales, p);
    }
}

template<short RT>
inline void load_mma_q45_K_b(
        device const float2 * const y[RT][2], int ip,
        thread float2 (*xs)[2][2][2]) {
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            FOR_UNROLL (short h = 0; h < 2; ++h) {
                xs[rt][e][h][0] = y[rt][e][ip*32 + h*16 + 0];
                xs[rt][e][h][1] = y[rt][e][ip*32 + h*16 + 2];
            }
        }
    }
}

// Software-pipelined few-row mat-mat for q5_K over 64-weight pairs (k_step = 64).
// Splits 256-weight super-blocks into 4 steps for 2-4x higher NSG on small-M shapes, 4x smaller L1 working set,
// shared B fragments across NT tiles, and overlapped DRAM loads.
template<short NT, short RT>
kernel void kernel_mul_mv_mma_q5_K_f32(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;


    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, tgpig, tiisg);

    device const block_q5_K * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const block_q5_K *) mul_mv_mma_src0_row(tile, args, src0, t);
    }

    device const float2 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float2 *) (mul_mv_mma_src1_row(tile, args, src1, rt, e) + 8*(tile.fm/2) + 2*(tile.fm%2));
        }
    }

    float acc[RT][NT][2] = {};

    const int np = FC_mul_mv_mma_ne00 / 64;

    for (int ip = sgitg; ip < np; ip += NSG) {
        uint2  qc[NT];
        uint2  hsc[NT];
        half2  dmc[NT];
        uchar4 smc[NT];
        float2 xsc[RT][2][2][2];

        load_mma_q5_K_a<NT>(x, ip, tile.fn, qc, hsc, dmc, smc);
        load_mma_q45_K_b<RT>(y, ip, xsc);

        FOR_UNROLL (short hh = 0; hh < 2; ++hh) {
            float c[RT][2];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                FOR_UNROLL (short e = 0; e < 2; ++e) {
                    const float2 v0 = xsc[rt][e][hh][0];
                    const float2 v1 = xsc[rt][e][hh][1];
                    float u = v0.x + v0.y + v1.x + v1.y;
                    u += simd_shuffle_xor(u, 2);
                    u += simd_shuffle_xor(u, 4);
                    u += simd_shuffle_xor(u, 16);
                    c[rt][e] = u;
                }
            }

            simdgroup_float8x8 mp[RT][NT];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                FOR_UNROLL (short t = 0; t < NT; ++t) {
                    mp[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                }
            }

            FOR_UNROLL (short s = 0; s < 4; ++s) {
                simdgroup_float8x8 mb[RT];
                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    const float2 v0 = xsc[rt][0][hh][s/2];
                    const float2 v1 = xsc[rt][1][hh][s/2];
                    mb[rt].thread_elements()[0] = s % 2 == 0 ? v0.x : v0.y;
                    mb[rt].thread_elements()[1] = s % 2 == 0 ? v1.x : v1.y;
                }

                FOR_UNROLL (short t = 0; t < NT; ++t) {
                    const half2 h = mul_mv_mma_q5_K_frag_s(qc[t], hsc[t], hh, s);
                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = h.x;
                    ma.thread_elements()[1] = h.y;

                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        simdgroup_multiply_accumulate(mp[rt][t], ma, mb[rt], mp[rt][t]);
                    }
                }
            }

            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const float2 dmf = float2(dmc[t]);
                const float  dsc = dmf.x * 64.0f * float(hh == 0 ? smc[t].x : smc[t].z);
                const float  dmn = dmf.y * float(hh == 0 ? smc[t].y : smc[t].w);

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    acc[rt][t][0] = fma(dsc, mp[rt][t].thread_elements()[0] - c[rt][0], fma(-dmn, c[rt][0], acc[rt][t][0]));
                    acc[rt][t][1] = fma(dsc, mp[rt][t].thread_elements()[1] - c[rt][1], fma(-dmn, c[rt][1], acc[rt][t][1]));
                }
            }
        }
    }

    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);
}

template [[host_name("kernel_mul_mv_mma_q5_K_f32_nt1_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q5_K_f32<1, 1>;
template [[host_name("kernel_mul_mv_mma_q5_K_f32_nt2_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q5_K_f32<2, 1>;
template [[host_name("kernel_mul_mv_mma_q5_K_f32_nt4_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q5_K_f32<4, 1>;
template [[host_name("kernel_mul_mv_mma_q5_K_f32_nt1_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q5_K_f32<1, 2>;
template [[host_name("kernel_mul_mv_mma_q5_K_f32_nt2_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q5_K_f32<2, 2>;
template [[host_name("kernel_mul_mv_mma_q5_K_f32_nt4_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q5_K_f32<4, 2>;

// High-occupancy few-row mat-mat for q4_K over 64-weight pairs (k_step = 64).
template<short NT, short RT>
kernel void kernel_mul_mv_mma_q4_K_f32(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;


    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, tgpig, tiisg);

    device const block_q4_K * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const block_q4_K *) mul_mv_mma_src0_row(tile, args, src0, t);
    }

    device const float2 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float2 *) (mul_mv_mma_src1_row(tile, args, src1, rt, e) + 8*(tile.fm/2) + 2*(tile.fm%2));
        }
    }

    float acc[RT][NT][2] = {};

    const int np = FC_mul_mv_mma_ne00 / 64;

    for (int ip = sgitg; ip < np; ip += NSG) {
        uint2  qc[NT];
        half2  dmc[NT];
        uchar4 smc[NT];
        float2 xsc[RT][2][2][2];

        load_mma_q4_K_a<NT>(x, ip, tile.fn, qc, dmc, smc);
        load_mma_q45_K_b<RT>(y, ip, xsc);

        FOR_UNROLL (short hh = 0; hh < 2; ++hh) {
            float c[RT][2];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                FOR_UNROLL (short e = 0; e < 2; ++e) {
                    const float2 v0 = xsc[rt][e][hh][0];
                    const float2 v1 = xsc[rt][e][hh][1];
                    float u = v0.x + v0.y + v1.x + v1.y;
                    u += simd_shuffle_xor(u, 2);
                    u += simd_shuffle_xor(u, 4);
                    u += simd_shuffle_xor(u, 16);
                    c[rt][e] = u;
                }
            }

            simdgroup_float8x8 mp[RT][NT];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                FOR_UNROLL (short t = 0; t < NT; ++t) {
                    mp[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                }
            }

            FOR_UNROLL (short s = 0; s < 4; ++s) {
                simdgroup_float8x8 mb[RT];
                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    const float2 v0 = xsc[rt][0][hh][s/2];
                    const float2 v1 = xsc[rt][1][hh][s/2];
                    mb[rt].thread_elements()[0] = s % 2 == 0 ? v0.x : v0.y;
                    mb[rt].thread_elements()[1] = s % 2 == 0 ? v1.x : v1.y;
                }

                FOR_UNROLL (short t = 0; t < NT; ++t) {
                    const half2 h = mul_mv_mma_q4_K_frag_s(qc[t], hh, s);
                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = h.x;
                    ma.thread_elements()[1] = h.y;

                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        simdgroup_multiply_accumulate(mp[rt][t], ma, mb[rt], mp[rt][t]);
                    }
                }
            }

            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const float2 dmf = float2(dmc[t]);
                const float  dsc = dmf.x * 64.0f * float(hh == 0 ? smc[t].x : smc[t].z);
                const float  dmn = dmf.y * float(hh == 0 ? smc[t].y : smc[t].w);

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    acc[rt][t][0] = fma(dsc, mp[rt][t].thread_elements()[0] - c[rt][0], fma(-dmn, c[rt][0], acc[rt][t][0]));
                    acc[rt][t][1] = fma(dsc, mp[rt][t].thread_elements()[1] - c[rt][1], fma(-dmn, c[rt][1], acc[rt][t][1]));
                }
            }
        }
    }

    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);
}

template [[host_name("kernel_mul_mv_mma_q4_K_f32_nt1_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q4_K_f32<1, 1>;
template [[host_name("kernel_mul_mv_mma_q4_K_f32_nt2_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q4_K_f32<2, 1>;
template [[host_name("kernel_mul_mv_mma_q4_K_f32_nt4_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q4_K_f32<4, 1>;
template [[host_name("kernel_mul_mv_mma_q4_K_f32_nt1_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q4_K_f32<1, 2>;
template [[host_name("kernel_mul_mv_mma_q4_K_f32_nt2_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q4_K_f32<2, 2>;
template [[host_name("kernel_mul_mv_mma_q4_K_f32_nt4_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q4_K_f32<4, 2>;

// Extract half2 ((q6 - 32)/64) * sc for step s in 0..3 using Apple7 nibble6_operand (0x3C00 - 1.5h);
// eliminates 1024+32 subtract (w * sc in FP16 still rounds to ~1.5e-4, matching baseline; callers scale dc by 64.0f).
inline half2 mul_mv_mma_q6_K_frag_s(ushort4 ql, ushort4 qh_s, half sc, short s, short hh) {
    const ushort2 lw = (s < 2) ? ql.xy   : ql.zw;
    const ushort2 hw = (s < 2) ? qh_s.xy : qh_s.zw;
    const ushort2 lb = (s % 2 == 0) ? lw : (lw >> 8);
    const ushort2 hb = (s % 2 == 0) ? hw : (hw >> 8);

    const half2 w = (hh == 0)
        ? (as_type<half2>(((lb << 4) & 0x00F0) | ((hb << 8) & 0x0300) | 0x3C00) - 1.5h)
        : (as_type<half2>(((lb     ) & 0x00F0) | ((hb << 4) & 0x0300) | 0x3C00) - 1.5h);
    return w * sc;
}

// Half-block Q6_K loaders: load qh and d ONCE per 128-weight half-block (ih),
// halving qh/d DRAM reads and mp->acc epilogues while keeping sc per-phase in L1 for high occupancy.
template<short NT>
inline void load_mma_q6_K_a_hb(
        device const block_q6_K * const x[NT], int ih, short uoff,
        thread ushort4 * qh, thread half * d) {
    const int   ib = ih >> 1;
    const short hb = ih & 1;
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        device const block_q6_K * xb = x[t] + ib;
        device const ushort * p_qh = (device const ushort *)(xb->qh + 32*hb) + uoff;
        qh[t] = ushort4(*(device const packed_ushort4 *) p_qh);
        d[t]  = xb->d;
    }
}

template<short NT>
inline void load_mma_q6_K_a_ql_sc(
        device const block_q6_K * const x[NT], int ih, short ph, short uoff, short sb,
        thread ushort4 * ql, thread half2 * sc) {
    const int   ib = ih >> 1;
    const short hb = ih & 1;
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        device const block_q6_K * xb = x[t] + ib;
        device const ushort * p_ql = (device const ushort *)(xb->ql + 64*hb + 32*ph) + uoff;
        device const int8_t * p_sc = xb->scales + 8*hb + sb + 2*ph;
        ql[t] = ushort4(*(device const packed_ushort4 *) p_ql);
        sc[t] = half2((half) p_sc[0], (half) p_sc[4]);
    }
}

template<short RT>
inline void load_mma_q6_K_b(
        device const float2 * const y[RT][2], int ip,
        thread float2 (*b0)[RT][2], thread float2 (*b1)[RT][2]) {
    const int   ih = ip >> 1;
    const short ph = ip & 1;
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            b0[0][rt][e] = y[rt][e][ih*64 + (ph + 0)*16 + 0];
            b1[0][rt][e] = y[rt][e][ih*64 + (ph + 0)*16 + 2];
            b0[1][rt][e] = y[rt][e][ih*64 + (ph + 2)*16 + 0];
            b1[1][rt][e] = y[rt][e][ih*64 + (ph + 2)*16 + 2];
        }
    }
}

// High-occupancy few-row mat-mat for q6_K over 64-weight phases (k_step = 64).
// Single-buffered to preserve high Apple7 occupancy (th_max ~832-1024), halves B preload registers,
// doubles small-M NSG, and shares mb across NT tiles.
template<short NT, short RT>
kernel void kernel_mul_mv_mma_q6_K_f32(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;

    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, tgpig, tiisg);

    device const block_q6_K * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const block_q6_K *) mul_mv_mma_src0_row(tile, args, src0, t);
    }

    device const float2 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float2 *) (mul_mv_mma_src1_row(tile, args, src1, rt, e) + 8*(tile.fm/2) + 2*(tile.fm%2));
        }
    }

    float acc[RT][NT][2] = {};

    const int   nh   = FC_mul_mv_mma_ne00 / 128;
    const short sb   = tile.fn / 4;
    const short uoff = 2 * tile.fn;

    for (int ih = sgitg; ih < nh; ih += NSG) {
        ushort4 qhc[NT];
        half    dc[NT];

        load_mma_q6_K_a_hb<NT>(x, ih, uoff, qhc, dc);

        simdgroup_float8x8 mp[RT][NT];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                mp[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }
        }

        FOR_UNROLL (short ph = 0; ph < 2; ++ph) {
            ushort4 qlc[NT];
            half2   scc[NT];
            float2  b0c[2][RT][2];
            float2  b1c[2][RT][2];

            load_mma_q6_K_a_ql_sc<NT>(x, ih, ph, uoff, sb, qlc, scc);
            load_mma_q6_K_b<RT>(y, 2 * ih + ph, b0c, b1c);

            FOR_UNROLL (short hh = 0; hh < 2; ++hh) {
                FOR_UNROLL (short s = 0; s < 4; ++s) {
                    simdgroup_float8x8 mb[RT];
                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        const float2 v0 = (s >= 2) ? b1c[hh][rt][0] : b0c[hh][rt][0];
                        const float2 v1 = (s >= 2) ? b1c[hh][rt][1] : b0c[hh][rt][1];
                        mb[rt].thread_elements()[0] = (s % 2 != 0) ? v0.y : v0.x;
                        mb[rt].thread_elements()[1] = (s % 2 != 0) ? v1.y : v1.x;
                    }

                    FOR_UNROLL (short t = 0; t < NT; ++t) {
                        const ushort4 qh_s = (ph == 0) ? qhc[t] : (qhc[t] >> 2);
                        const half2 h = mul_mv_mma_q6_K_frag_s(qlc[t], qh_s, hh == 0 ? scc[t].x : scc[t].y, s, hh);
                        simdgroup_half8x8 ma;
                        ma.thread_elements()[0] = h.x;
                        ma.thread_elements()[1] = h.y;

                        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                            simdgroup_multiply_accumulate(mp[rt][t], ma, mb[rt], mp[rt][t]);
                        }
                    }
                }
            }
        }

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            const float df = (float) dc[t] * 64.0f;
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                acc[rt][t][0] = fma(df, mp[rt][t].thread_elements()[0], acc[rt][t][0]);
                acc[rt][t][1] = fma(df, mp[rt][t].thread_elements()[1], acc[rt][t][1]);
            }
        }
    }

    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);
}

template [[host_name("kernel_mul_mv_mma_q6_K_f32_nt1_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q6_K_f32<1, 1>;
template [[host_name("kernel_mul_mv_mma_q6_K_f32_nt2_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q6_K_f32<2, 1>;
template [[host_name("kernel_mul_mv_mma_q6_K_f32_nt4_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q6_K_f32<4, 1>;
template [[host_name("kernel_mul_mv_mma_q6_K_f32_nt1_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q6_K_f32<1, 2>;
template [[host_name("kernel_mul_mv_mma_q6_K_f32_nt2_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q6_K_f32<2, 2>;
template [[host_name("kernel_mul_mv_mma_q6_K_f32_nt4_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q6_K_f32<4, 2>;

// few-row mat-mat for any type with a 16-weight dequantizer: a lane dequantizes 16 consecutive weights of a 64-weight chunk once for all src1 rows.
// MMA step s at MMA-k index j reads chunk weight 16*(j/2) + 8*(j%2) + s.
template<short NT, short RT, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread float4x4 &)>
kernel void kernel_mul_mv_mma_gen(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;

    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, tgpig, tiisg);

    device const block_q * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const block_q *) mul_mv_mma_src0_row(tile, args, src0, t);
    }

    // B lane j = fm reads chunk values 16*(fm/2) + 8*(fm%2) .. +7
    device const float4 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float4 *) mul_mv_mma_src1_row(tile, args, src1, rt, e) + 4*(tile.fm/2) + 2*(tile.fm%2);
        }
    }

    simdgroup_float8x8 mc[RT][NT];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            mc[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    const int nch = args.ne00/64;

    for (int g = sgitg; g < nch; g += NSG) {
        simdgroup_float8x8 mb[RT][8];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            const float4 a0 = y[rt][0][16*g + 0];
            const float4 a1 = y[rt][0][16*g + 1];
            const float4 b0 = y[rt][1][16*g + 0];
            const float4 b1 = y[rt][1][16*g + 1];
            FOR_UNROLL (short s = 0; s < 4; ++s) {
                mb[rt][s    ].thread_elements()[0] = a0[s];
                mb[rt][s    ].thread_elements()[1] = b0[s];
                mb[rt][s + 4].thread_elements()[0] = a1[s];
                mb[rt][s + 4].thread_elements()[1] = b1[s];
            }
        }

        const int ci = 4*g + tile.fn/2;

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            float4x4 w;
            dequantize_func(x[t] + ci/nl, ci%nl, w);

            FOR_UNROLL (short s = 0; s < 8; ++s) {
                simdgroup_float8x8 ma;
                ma.thread_elements()[0] = w[s/4    ][s%4];
                ma.thread_elements()[1] = w[s/4 + 2][s%4];

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    simdgroup_multiply_accumulate(mc[rt][t], ma, mb[rt][s], mc[rt][t]);
                }
            }
        }
    }

    float acc[RT][NT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            acc[rt][t][0] = mc[rt][t].thread_elements()[0];
            acc[rt][t][1] = mc[rt][t].thread_elements()[1];
        }
    }

    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);
}

#define MUL_MV_MMA_GEN(tname, bq, nl, deq) \
template [[host_name("kernel_mul_mv_mma_" tname "_f32_nt1_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<1, 1, bq, nl, deq>; \
template [[host_name("kernel_mul_mv_mma_" tname "_f32_nt2_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<2, 1, bq, nl, deq>; \
template [[host_name("kernel_mul_mv_mma_" tname "_f32_nt4_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<4, 1, bq, nl, deq>; \
template [[host_name("kernel_mul_mv_mma_" tname "_f32_nt1_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<1, 2, bq, nl, deq>; \
template [[host_name("kernel_mul_mv_mma_" tname "_f32_nt2_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<2, 2, bq, nl, deq>; \
template [[host_name("kernel_mul_mv_mma_" tname "_f32_nt4_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<4, 2, bq, nl, deq>;

// q8_0 with 9..16 src1 rows: the per-block scaling above is slower than dequantizing to f32
template [[host_name("kernel_mul_mv_mma_q8_0_f32_nt1_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<1, 2, block_q8_0, 2, dequantize_q8_0>;
template [[host_name("kernel_mul_mv_mma_q8_0_f32_nt2_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<2, 2, block_q8_0, 2, dequantize_q8_0>;
template [[host_name("kernel_mul_mv_mma_q8_0_f32_nt4_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<4, 2, block_q8_0, 2, dequantize_q8_0>;

MUL_MV_MMA_GEN("f32",  float4x4,   1,     dequantize_f32)
MUL_MV_MMA_GEN("f16",  half4x4,    1,     dequantize_f16)
MUL_MV_MMA_GEN("q4_1", block_q4_1, 2,     dequantize_q4_1)
MUL_MV_MMA_GEN("q5_0", block_q5_0, 2,     dequantize_q5_0)
MUL_MV_MMA_GEN("q5_1", block_q5_1, 2,     dequantize_q5_1)

#if defined(GGML_METAL_HAS_BF16)
MUL_MV_MMA_GEN("bf16",    bfloat4x4,     1,     dequantize_bf16)
#endif
MUL_MV_MMA_GEN("q1_0",    block_q1_0,    8,     dequantize_q1_0)
MUL_MV_MMA_GEN("q2_0",    block_q2_0,    4,     dequantize_q2_0)
MUL_MV_MMA_GEN("mxfp4",   block_mxfp4,   2,     dequantize_mxfp4)
MUL_MV_MMA_GEN("nvfp4",   block_nvfp4,   4,     dequantize_nvfp4)
MUL_MV_MMA_GEN("q2_K",    block_q2_K,    QK_NL, dequantize_q2_K)
MUL_MV_MMA_GEN("q3_K",    block_q3_K,    QK_NL, dequantize_q3_K)
MUL_MV_MMA_GEN("iq2_xxs", block_iq2_xxs, QK_NL, dequantize_iq2_xxs)
MUL_MV_MMA_GEN("iq2_xs",  block_iq2_xs,  QK_NL, dequantize_iq2_xs)
MUL_MV_MMA_GEN("iq2_s",   block_iq2_s,   QK_NL, dequantize_iq2_s)
MUL_MV_MMA_GEN("iq3_xxs", block_iq3_xxs, QK_NL, dequantize_iq3_xxs)
MUL_MV_MMA_GEN("iq3_s",   block_iq3_s,   QK_NL, dequantize_iq3_s)
MUL_MV_MMA_GEN("iq1_s",   block_iq1_s,   QK_NL, dequantize_iq1_s)
MUL_MV_MMA_GEN("iq1_m",   block_iq1_m,   QK_NL, dequantize_iq1_m)
MUL_MV_MMA_GEN("iq4_nl",  block_iq4_nl,  2,     dequantize_iq4_nl)
MUL_MV_MMA_GEN("iq4_xs",  block_iq4_xs,  QK_NL, dequantize_iq4_xs)
MUL_MV_MMA_GEN("tq2_0",   block_tq2_0,   QK_NL, dequantize_tq2_0)

#undef MUL_MV_MMA_GEN

// ============================================================================
// Fused Q4_K / Q5_K / Q6_K kernels:
//   1. HC_UP_PRE      : SCALE + SILU + MUL_MAT(w_up) + DSV4_HC_PRE (N=1 and N=2..16)
//   2. MUL_MAT_SWIGLU : MUL_MAT(gate) + MUL_MAT(up) + GLU(SWIGLU)  (N=1 and N=2..16)
// ============================================================================

inline float2 mul_mv_mma_silu2(float2 v, float scale_in) {
    v *= scale_in;
    return v / (1.0f + exp(-v));
}

inline float mul_mv1_dot_q4_K(device const block_q4_K * xb, float4 y0, float4 y1, short p, short il) {
    const uint   q   = ((device const uint *) (xb->qs + 32*p))[il];
    const half2  w0e = as_type<half2>(((q << 4) & 0x00F000F0u) | 0x3C003C00u);
    const half2  w0o = as_type<half2>(((q >> 4) & 0x00F000F0u) | 0x3C003C00u);
    const half2  w1e = as_type<half2>(((q     ) & 0x00F000F0u) | 0x3C003C00u);
    const half2  w1o = as_type<half2>(((q >> 8) & 0x00F000F0u) | 0x3C003C00u);
    const float  d0  = fma(float(w0e.x), y0.x, fma(float(w0e.y), y0.z, fma(float(w0o.x), y0.y, float(w0o.y) * y0.w)));
    const float  d1  = fma(float(w1e.x), y1.x, fma(float(w1e.y), y1.z, fma(float(w1o.x), y1.y, float(w1o.y) * y1.w)));
    const uchar4 sm  = mul_mv_mma_q45_K_sm_pair((device const uint *) xb->scales, p);
    const float2 dmf = float2(xb->dm);
    const float  s0  = (y0.x + y0.y) + (y0.z + y0.w);
    const float  s1  = (y1.x + y1.y) + (y1.z + y1.w);
    return fma(dmf.x * 64.0f, fma(float(sm.x), d0 - s0, float(sm.z) * (d1 - s1)),
              -dmf.y * fma(float(sm.y), s0, float(sm.w) * s1));
}

inline float mul_mv1_dot_q5_K(device const block_q5_K * xb, float4 y0, float4 y1, short p, short il) {
    const uint   q   = ((device const uint *) (xb->qs + 32*p))[il];
    const uint   hs  = ((device const uint *) xb->qh)[il] >> (2*p);
    const half2  w0e = as_type<half2>(((q << 4) & 0x00F000F0u) | ((hs << 8) & 0x01000100u) | 0x3C003C00u);
    const half2  w0o = as_type<half2>(((q >> 4) & 0x00F000F0u) | ((hs     ) & 0x01000100u) | 0x3C003C00u);
    const half2  w1e = as_type<half2>(((q     ) & 0x00F000F0u) | ((hs << 7) & 0x01000100u) | 0x3C003C00u);
    const half2  w1o = as_type<half2>(((q >> 8) & 0x00F000F0u) | ((hs >> 1) & 0x01000100u) | 0x3C003C00u);
    const float  d0  = fma(float(w0e.x), y0.x, fma(float(w0e.y), y0.z, fma(float(w0o.x), y0.y, float(w0o.y) * y0.w)));
    const float  d1  = fma(float(w1e.x), y1.x, fma(float(w1e.y), y1.z, fma(float(w1o.x), y1.y, float(w1o.y) * y1.w)));
    const uchar4 sm  = mul_mv_mma_q45_K_sm_pair((device const uint *) xb->scales, p);
    const float2 dmf = float2(xb->dm);
    const float  s0  = (y0.x + y0.y) + (y0.z + y0.w);
    const float  s1  = (y1.x + y1.y) + (y1.z + y1.w);
    return fma(dmf.x * 64.0f, fma(float(sm.x), d0 - s0, float(sm.z) * (d1 - s1)),
              -dmf.y * fma(float(sm.y), s0, float(sm.w) * s1));
}

inline float mul_mv1_dot_q6_K(device const block_q6_K * xb, float4 y0, float4 y1, short hb, short ph, short il) {
    const uint ql = as_type<uint>(ushort2(*(device const packed_ushort2 *) (xb->ql + 64*hb + 32*ph + 4*il)));
    const uint qh = as_type<uint>(ushort2(*(device const packed_ushort2 *) (xb->qh + 32*hb + 4*il))) >> (2*ph);
    const short sb = il >> 2;
    device const int8_t * p_sc = xb->scales + 8*hb + 2*ph + sb;
    const half2 c15 = half2(1.5h);
    const half2 w0e = as_type<half2>(((ql << 4) & 0x00F000F0u) | ((qh << 8) & 0x03000300u) | 0x3C003C00u) - c15;
    const half2 w0o = as_type<half2>(((ql >> 4) & 0x00F000F0u) | ((qh     ) & 0x03000300u) | 0x3C003C00u) - c15;
    const half2 w1e = as_type<half2>(((ql     ) & 0x00F000F0u) | ((qh << 4) & 0x03000300u) | 0x3C003C00u) - c15;
    const half2 w1o = as_type<half2>(((ql >> 8) & 0x00F000F0u) | ((qh >> 4) & 0x03000300u) | 0x3C003C00u) - c15;
    const float d0  = fma(float(w0e.x), y0.x, fma(float(w0e.y), y0.z, fma(float(w0o.x), y0.y, float(w0o.y) * y0.w)));
    const float d1  = fma(float(w1e.x), y1.x, fma(float(w1e.y), y1.z, fma(float(w1o.x), y1.y, float(w1o.y) * y1.w)));
    return (float(xb->d) * 64.0f) * fma(float(p_sc[0]), d0, float(p_sc[4]) * d1);
}

inline float mul_mv1_dot16_q6_K(
        device const block_q6_K * xb,
        float4 y0, float4 y1, float4 y2, float4 y3,
        short ip, short q_offset_l, short q_offset_h, short sb8) {
    const uint q1 = as_type<uint>(ushort2(*(device const packed_ushort2 *)(xb->ql + q_offset_l     )));
    const uint q2 = as_type<uint>(ushort2(*(device const packed_ushort2 *)(xb->ql + q_offset_l + 32)));
    const uint qh = as_type<uint>(ushort2(*(device const packed_ushort2 *)(xb->qh + q_offset_h     )));

    const half2 c15 = half2(1.5h);
    const half2 w0e = as_type<half2>(((q1 << 4) & 0x00F000F0u) | ((qh << 8) & 0x03000300u) | 0x3C003C00u) - c15;
    const half2 w0o = as_type<half2>(((q1 >> 4) & 0x00F000F0u) | ((qh     ) & 0x03000300u) | 0x3C003C00u) - c15;
    const half2 w1e = as_type<half2>(((q2 << 4) & 0x00F000F0u) | ((qh << 6) & 0x03000300u) | 0x3C003C00u) - c15;
    const half2 w1o = as_type<half2>(((q2 >> 4) & 0x00F000F0u) | ((qh >> 2) & 0x03000300u) | 0x3C003C00u) - c15;
    const half2 w2e = as_type<half2>(((q1     ) & 0x00F000F0u) | ((qh << 4) & 0x03000300u) | 0x3C003C00u) - c15;
    const half2 w2o = as_type<half2>(((q1 >> 8) & 0x00F000F0u) | ((qh >> 4) & 0x03000300u) | 0x3C003C00u) - c15;
    const half2 w3e = as_type<half2>(((q2     ) & 0x00F000F0u) | ((qh << 2) & 0x03000300u) | 0x3C003C00u) - c15;
    const half2 w3o = as_type<half2>(((q2 >> 8) & 0x00F000F0u) | ((qh >> 6) & 0x03000300u) | 0x3C003C00u) - c15;

    const float s0 = fma(float(w0e.x), y0.x, fma(float(w0e.y), y0.z, fma(float(w0o.x), y0.y, float(w0o.y) * y0.w)));
    const float s1 = fma(float(w1e.x), y1.x, fma(float(w1e.y), y1.z, fma(float(w1o.x), y1.y, float(w1o.y) * y1.w)));
    const float s2 = fma(float(w2e.x), y2.x, fma(float(w2e.y), y2.z, fma(float(w2o.x), y2.y, float(w2o.y) * y2.w)));
    const float s3 = fma(float(w3e.x), y3.x, fma(float(w3e.y), y3.z, fma(float(w3o.x), y3.y, float(w3o.y) * y3.w)));

    const ushort4 s4 = ushort4(*(device const packed_ushort4 *)(xb->scales + 8*ip));
    const float sc0 = (float) (int8_t) (s4.x >> sb8);
    const float sc1 = (float) (int8_t) (s4.y >> sb8);
    const float sc2 = (float) (int8_t) (s4.z >> sb8);
    const float sc3 = (float) (int8_t) (s4.w >> sb8);

    return (float(xb->d) * 64.0f) * fma(sc0, s0, fma(sc1, s1, fma(sc2, s2, sc3 * s3)));
}

inline float mul_mv1_8lane_q4_K(
        device const block_q4_K * xb,
        float4 yl0, float4 yl1, float4 yl2, float4 yl3,
        float4 yh0, float4 yh1, float4 yh2, float4 yh3,
        float4 sumy, short iq, short q_offset) {
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    device const uint16_t * a = (device const uint16_t *) xb->scales + iq;
    uint16_t sc16[4];
    sc16[0] = a[0] & kmask1;
    sc16[1] = a[2] & kmask1;
    sc16[2] = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
    sc16[3] = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);
    thread const uint8_t * sc8 = (thread const uint8_t *) sc16;

    device const uint8_t * q1 = xb->qs + q_offset;
    device const uint8_t * q2 = q1 + 64;
    const uchar4 q1a = uchar4(*(device const packed_uchar4 *) (q1 + 0));
    const uchar4 q1b = uchar4(*(device const packed_uchar4 *) (q1 + 4));
    const uchar4 q2a = uchar4(*(device const packed_uchar4 *) (q2 + 0));
    const uchar4 q2b = uchar4(*(device const packed_uchar4 *) (q2 + 4));

    const float acc0 = dot(yl0, float4(q1a & 0x0F)) + dot(yl1, float4(q1b & 0x0F));
    const float acc1 = dot(yl2, float4(q1a >> 4  )) + dot(yl3, float4(q1b >> 4  ));
    const float acc2 = dot(yh0, float4(q2a & 0x0F)) + dot(yh1, float4(q2b & 0x0F));
    const float acc3 = dot(yh2, float4(q2a >> 4  )) + dot(yh3, float4(q2b >> 4  ));

    const float2 dm = float2(xb->dm);
    return dm.x * (sc8[0]*acc0 + sc8[1]*acc1 + sc8[4]*acc2 + sc8[5]*acc3)
         - dm.y * (sumy[0]*sc8[2] + sumy[1]*sc8[3] + sumy[2]*sc8[6] + sumy[3]*sc8[7]);
}

inline float mul_mv1_8lane_q5_K(
        device const block_q5_K * xb,
        float4 yl0, float4 yl1, float4 yl2, float4 yl3,
        float4 yh0, float4 yh1, float4 yh2, float4 yh3,
        float4 sumy, short iq, short q_offset, short l0) {
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    device const uint16_t * a = (device const uint16_t *) xb->scales + iq;
    uint16_t sc16[4];
    sc16[0] = a[0] & kmask1;
    sc16[1] = a[2] & kmask1;
    sc16[2] = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
    sc16[3] = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);
    thread const uint8_t * sc8 = (thread const uint8_t *) sc16;

    device const uint8_t * q1 = xb->qs + q_offset;
    device const uint8_t * q2 = q1 + 64;
    device const uint8_t * qh = xb->qh + l0;

    const uchar4 q1a = uchar4(*(device const packed_uchar4 *) (q1 + 0));
    const uchar4 q1b = uchar4(*(device const packed_uchar4 *) (q1 + 4));
    const uchar4 q2a = uchar4(*(device const packed_uchar4 *) (q2 + 0));
    const uchar4 q2b = uchar4(*(device const packed_uchar4 *) (q2 + 4));
    const uchar4 qha = uchar4(*(device const packed_uchar4 *) (qh + 0));
    const uchar4 qhb = uchar4(*(device const packed_uchar4 *) (qh + 4));

    const short sh0 = 2 * iq;
    const float acc0 = dot(yl0, float4((q1a & 0x0F) | (((qha >> (sh0    )) & 1) << 4)))
                     + dot(yl1, float4((q1b & 0x0F) | (((qhb >> (sh0    )) & 1) << 4)));
    const float acc1 = dot(yl2, float4((q1a >> 4  ) | (((qha >> (sh0 + 1)) & 1) << 4)))
                     + dot(yl3, float4((q1b >> 4  ) | (((qhb >> (sh0 + 1)) & 1) << 4)));
    const float acc2 = dot(yh0, float4((q2a & 0x0F) | (((qha >> (sh0 + 4)) & 1) << 4)))
                     + dot(yh1, float4((q2b & 0x0F) | (((qhb >> (sh0 + 4)) & 1) << 4)));
    const float acc3 = dot(yh2, float4((q2a >> 4  ) | (((qha >> (sh0 + 5)) & 1) << 4)))
                     + dot(yh3, float4((q2b >> 4  ) | (((qhb >> (sh0 + 5)) & 1) << 4)));

    const float2 dm = float2(xb->dm);
    return dm.x * (sc8[0]*acc0 + sc8[1]*acc1 + sc8[4]*acc2 + sc8[5]*acc3)
         - dm.y * (sumy[0]*sc8[2] + sumy[1]*sc8[3] + sumy[2]*sc8[6] + sumy[3]*sc8[7]);
}

inline float4 mul_mv1_silu4(float4 v, float scale_in) {
    v *= scale_in;
    return v / (1.0f + exp(-v));
}

inline void mul_mv1_q5_dot_sub(uint q, uint hs, float4 ya, float4 yb, thread float & d0, thread float & d1) {
    const half2 w0e = as_type<half2>(((q << 4) & 0x00F000F0u) | ((hs << 8) & 0x01000100u) | 0x3C003C00u);
    const half2 w0o = as_type<half2>(((q >> 4) & 0x00F000F0u) | ((hs     ) & 0x01000100u) | 0x3C003C00u);
    const half2 w1e = as_type<half2>(((q     ) & 0x00F000F0u) | ((hs << 7) & 0x01000100u) | 0x3C003C00u);
    const half2 w1o = as_type<half2>(((q >> 8) & 0x00F000F0u) | ((hs >> 1) & 0x01000100u) | 0x3C003C00u);
    d0 += fma(float(w0e.x), ya.x, fma(float(w0e.y), ya.z, fma(float(w0o.x), ya.y, float(w0o.y) * ya.w)));
    d1 += fma(float(w1e.x), yb.x, fma(float(w1e.y), yb.z, fma(float(w1o.x), yb.y, float(w1o.y) * yb.w)));
}

inline void mul_mv1_q4_dot_sub(uint q, float4 ya, float4 yb, thread float & d0, thread float & d1) {
    const half2 w0e = as_type<half2>(((q << 4) & 0x00F000F0u) | 0x3C003C00u);
    const half2 w0o = as_type<half2>(((q >> 4) & 0x00F000F0u) | 0x3C003C00u);
    const half2 w1e = as_type<half2>(((q     ) & 0x00F000F0u) | 0x3C003C00u);
    const half2 w1o = as_type<half2>(((q >> 8) & 0x00F000F0u) | 0x3C003C00u);
    d0 += fma(float(w0e.x), ya.x, fma(float(w0e.y), ya.z, fma(float(w0o.x), ya.y, float(w0o.y) * ya.w)));
    d1 += fma(float(w1e.x), yb.x, fma(float(w1e.y), yb.z, fma(float(w1o.x), yb.y, float(w1o.y) * yb.w)));
}

// ---- HC_UP_PRE (N=1) -------------------------------------------------------

template<int QKIND>
kernel void kernel_mul_mv1_hc_pre(
        constant ggml_metal_kargs_mul_mv_hc_pre & args,
        device const char * src0, // w_up [ne00, 4*n_embd]
        device const char * src1, // lo_in [ne00, 1]
        device const char * xn,   // [n_embd, 4, 1]
        device       char * dst,  // [n_embd, 1]
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;
    const int c_base = ((int) tgpig.x * NSG + sgitg) * 2;

    // Fast cooperative-SiLU + 8-lane-per-stream phase-split path for ne00 == 256 (Q4_K / Q5_K):
    // 16x fewer exp() via shmem ys[256], 16 live y regs (th_max=1024), zero warp divergence, 3-step reduction.
    if (args.ne00 == 256 && (QKIND == 4 || QKIND == 5)) {
        threadgroup float * ys = (threadgroup float *) shmem;
        device const float * src1_f = (device const float *) src1;
        const int nth = NSG * 32;
        const int tid_all = sgitg * 32 + tiisg;
        for (int k = tid_all; k < 256; k += nth) {
            const float v = src1_f[k] * args.scale_in;
            ys[k] = v / (1.0f + exp(-v));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const short ih       = tiisg / 8; // 0..3 = HC stream index
        const short tid      = tiisg % 8; // 0..7
        const short iq       = tid / 4;
        const short ir       = tid % 4;
        const short l0       = 8 * ir;
        const short q_offset = 32 * iq + l0;
        const short y_offset = 64 * iq + l0;
        const short sh0      = 2 * iq;

        constexpr uint16_t kmask1 = 0x3f3f;
        constexpr uint16_t kmask2 = 0x0f0f;
        constexpr uint16_t kmask3 = 0xc0c0;

        float val[2] = { 0.0f, 0.0f };

        // Phase 1: first 128 weights
        {
            const float4 yl0 = *(threadgroup const float4 *)(ys + y_offset +  0);
            const float4 yl1 = *(threadgroup const float4 *)(ys + y_offset +  4);
            const float4 yl2 = *(threadgroup const float4 *)(ys + y_offset + 32);
            const float4 yl3 = *(threadgroup const float4 *)(ys + y_offset + 36);
            const float4 sy01 = yl0 + yl1;
            const float4 sy23 = yl2 + yl3;
            const float sumy0 = (sy01.x + sy01.y) + (sy01.z + sy01.w);
            const float sumy1 = (sy23.x + sy23.y) + (sy23.z + sy23.w);

            FOR_UNROLL (int dr = 0; dr < 2; ++dr) {
                const int c = min(c_base + dr, args.n_embd - 1);
                device const char * row_ptr = src0 + (uint64_t) (c + ih * args.n_embd) * args.nb01;
                if (QKIND == 5) {
                    device const block_q5_K * xb = (device const block_q5_K *) row_ptr;
                    device const uint16_t * sc = (device const uint16_t *) xb->scales + iq;
                    const uint16_t s_lo = sc[0] & kmask1;
                    const uint16_t m_lo = sc[2] & kmask1;
                    const uint2 q1 = *(device const uint2 *)(xb->qs + q_offset);
                    const uint2 qh = *(device const uint2 *)(xb->qh + l0);
                    float acc0 = 0.0f, acc1 = 0.0f;
                    mul_mv1_q5_dot_sub(q1.x, qh.x >> sh0, yl0, yl2, acc0, acc1);
                    mul_mv1_q5_dot_sub(q1.y, qh.y >> sh0, yl1, yl3, acc0, acc1);
                    const float2 dm = float2(xb->dm);
                    val[dr] = fma(dm.x * 64.0f, fma(float(s_lo & 0xFF), acc0 - sumy0, float(s_lo >> 8) * (acc1 - sumy1)),
                                 -dm.y * fma(float(m_lo & 0xFF), sumy0, float(m_lo >> 8) * sumy1));
                } else {
                    device const block_q4_K * xb = (device const block_q4_K *) row_ptr;
                    device const uint16_t * sc = (device const uint16_t *) xb->scales + iq;
                    const uint16_t s_lo = sc[0] & kmask1;
                    const uint16_t m_lo = sc[2] & kmask1;
                    const uint2 q1 = *(device const uint2 *)(xb->qs + q_offset);
                    float acc0 = 0.0f, acc1 = 0.0f;
                    mul_mv1_q4_dot_sub(q1.x, yl0, yl2, acc0, acc1);
                    mul_mv1_q4_dot_sub(q1.y, yl1, yl3, acc0, acc1);
                    const float2 dm = float2(xb->dm);
                    val[dr] = fma(dm.x * 64.0f, fma(float(s_lo & 0xFF), acc0 - sumy0, float(s_lo >> 8) * (acc1 - sumy1)),
                                 -dm.y * fma(float(m_lo & 0xFF), sumy0, float(m_lo >> 8) * sumy1));
                }
            }
        }
        // Phase 2: second 128 weights
        {
            const float4 yh0 = *(threadgroup const float4 *)(ys + 128 + y_offset +  0);
            const float4 yh1 = *(threadgroup const float4 *)(ys + 128 + y_offset +  4);
            const float4 yh2 = *(threadgroup const float4 *)(ys + 128 + y_offset + 32);
            const float4 yh3 = *(threadgroup const float4 *)(ys + 128 + y_offset + 36);
            const float4 sy45 = yh0 + yh1;
            const float4 sy67 = yh2 + yh3;
            const float sumy2 = (sy45.x + sy45.y) + (sy45.z + sy45.w);
            const float sumy3 = (sy67.x + sy67.y) + (sy67.z + sy67.w);

            FOR_UNROLL (int dr = 0; dr < 2; ++dr) {
                const int c = min(c_base + dr, args.n_embd - 1);
                device const char * row_ptr = src0 + (uint64_t) (c + ih * args.n_embd) * args.nb01;
                if (QKIND == 5) {
                    device const block_q5_K * xb = (device const block_q5_K *) row_ptr;
                    device const uint16_t * sc = (device const uint16_t *) xb->scales + iq;
                    const uint16_t s_hi = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
                    const uint16_t m_hi = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
                    const uint2 q2 = *(device const uint2 *)(xb->qs + q_offset + 64);
                    const uint2 qh = *(device const uint2 *)(xb->qh + l0);
                    float acc2 = 0.0f, acc3 = 0.0f;
                    mul_mv1_q5_dot_sub(q2.x, qh.x >> (sh0 + 4), yh0, yh2, acc2, acc3);
                    mul_mv1_q5_dot_sub(q2.y, qh.y >> (sh0 + 4), yh1, yh3, acc2, acc3);
                    const float2 dm = float2(xb->dm);
                    val[dr] += fma(dm.x * 64.0f, fma(float(s_hi & 0xFF), acc2 - sumy2, float(s_hi >> 8) * (acc3 - sumy3)),
                                  -dm.y * fma(float(m_hi & 0xFF), sumy2, float(m_hi >> 8) * sumy3));
                } else {
                    device const block_q4_K * xb = (device const block_q4_K *) row_ptr;
                    device const uint16_t * sc = (device const uint16_t *) xb->scales + iq;
                    const uint16_t s_hi = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
                    const uint16_t m_hi = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
                    const uint2 q2 = *(device const uint2 *)(xb->qs + q_offset + 64);
                    float acc2 = 0.0f, acc3 = 0.0f;
                    mul_mv1_q4_dot_sub(q2.x, yh0, yh2, acc2, acc3);
                    mul_mv1_q4_dot_sub(q2.y, yh1, yh3, acc2, acc3);
                    const float2 dm = float2(xb->dm);
                    val[dr] += fma(dm.x * 64.0f, fma(float(s_hi & 0xFF), acc2 - sumy2, float(s_hi >> 8) * (acc3 - sumy3)),
                                  -dm.y * fma(float(m_hi & 0xFF), sumy2, float(m_hi >> 8) * sumy3));
                }
            }
        }

        FOR_UNROLL (int dr = 0; dr < 2; ++dr) {
            const int c = c_base + dr;
            if (c >= args.n_embd) {
                break;
            }
            float v = val[dr];
            v += simd_shuffle_xor(v, 1);
            v += simd_shuffle_xor(v, 2);
            v += simd_shuffle_xor(v, 4);

            float contrib = 0.0f;
            if (tid == 0) {
                const float sg = 1.0f / (1.0f + exp(-v));
                const float xv = *(device const float *) (xn + c * args.nb_x0 + ih * args.nb_x1);
                contrib = xv * sg;
            }
            contrib += simd_shuffle_xor(contrib, 8);
            contrib += simd_shuffle_xor(contrib, 16);
            if (tiisg == 0) {
                *(device float *) (dst + c * args.nb_d0) = args.scale_out * contrib;
            }
        }
        return;
    }

    if (args.ne00 == 256) {
        threadgroup float * ys = (threadgroup float *) shmem;
        device const float * src1_f = (device const float *) src1;
        const int nth = NSG * 32;
        const int tid = sgitg * 32 + tiisg;
        for (int k = tid; k < 256; k += nth) {
            const float v = src1_f[k] * args.scale_in;
            ys[k] = v / (1.0f + exp(-v));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const short hb = tiisg >> 4;
        const short ph = (tiisg >> 3) & 1;
        const short il = tiisg & 7;
        const float4 y0 = *(threadgroup const float4 *) (ys + 128*hb + 32*ph + 4*il);
        const float4 y1 = *(threadgroup const float4 *) (ys + 128*hb + 64 + 32*ph + 4*il);

        FOR_UNROLL (int dr = 0; dr < 2; ++dr) {
            const int c = c_base + dr;
            if (c >= args.n_embd) {
                break;
            }
            float s[4];
            FOR_UNROLL (int ih = 0; ih < 4; ++ih) {
                device const char * row_ptr = src0 + (uint64_t) (c + ih * args.n_embd) * args.nb01;
                s[ih] = mul_mv1_dot_q6_K((device const block_q6_K *) row_ptr, y0, y1, hb, ph, il);
            }
            float result = 0.0f;
            FOR_UNROLL (int ih = 0; ih < 4; ++ih) {
                const float g = simd_sum(s[ih]);
                if (tiisg == 0) {
                    const float sg = 1.0f / (1.0f + exp(-g));
                    const float xv = *(device const float *) (xn + c * args.nb_x0 + ih * args.nb_x1);
                    result = fma(xv, sg, result);
                }
            }
            if (tiisg == 0) {
                *(device float *) (dst + c * args.nb_d0) = args.scale_out * result;
            }
        }
        return;
    }

    const short p  = tiisg >> 3;
    const short hb = tiisg >> 4;
    const short ph = (tiisg >> 3) & 1;
    const short il = tiisg & 7;
    const int off0 = (QKIND == 6) ? (128*hb + 32*ph + 4*il) : (64*p + 4*il);
    const int off1 = (QKIND == 6) ? (128*hb + 64 + 32*ph + 4*il) : (64*p + 32 + 4*il);

    threadgroup float * ys = (threadgroup float *) shmem;

    device const float * src1_f = (device const float *) src1;
    const int nth = NSG * 32;
    const int tid = sgitg * 32 + tiisg;
    for (int k = tid; k < args.ne00; k += nth) {
        const float v = src1_f[k] * args.scale_in;
        ys[k] = v / (1.0f + exp(-v));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int nb = args.ne00 / 256;
    FOR_UNROLL (int dr = 0; dr < 2; ++dr) {
        const int c = c_base + dr;
        if (c >= args.n_embd) {
            break;
        }
        float result = 0.0f;
        FOR_UNROLL (int ih = 0; ih < 4; ++ih) {
            device const char * row_ptr = src0 + (uint64_t) (c + ih * args.n_embd) * args.nb01;
            float sum = 0.0f;
            for (int ib = 0; ib < nb; ++ib) {
                const float4 y0 = *(threadgroup const float4 *) (ys + 256*ib + off0);
                const float4 y1 = *(threadgroup const float4 *) (ys + 256*ib + off1);
                if (QKIND == 4) {
                    sum += mul_mv1_dot_q4_K((device const block_q4_K *) row_ptr + ib, y0, y1, p, il);
                } else if (QKIND == 5) {
                    sum += mul_mv1_dot_q5_K((device const block_q5_K *) row_ptr + ib, y0, y1, p, il);
                } else {
                    sum += mul_mv1_dot_q6_K((device const block_q6_K *) row_ptr + ib, y0, y1, hb, ph, il);
                }
            }
            const float g = simd_sum(sum);
            if (tiisg == 0) {
                const float sg = 1.0f / (1.0f + exp(-g));
                const float xv = *(device const float *) (xn + c * args.nb_x0 + ih * args.nb_x1);
                result = fma(xv, sg, result);
            }
        }
        if (tiisg == 0) {
            *(device float *) (dst + c * args.nb_d0) = args.scale_out * result;
        }
    }
}

typedef decltype(kernel_mul_mv1_hc_pre<5>) kernel_mul_mv1_hc_pre_t;
template [[host_name("kernel_mul_mv1_hc_pre_q4_K_f32")]] kernel kernel_mul_mv1_hc_pre_t kernel_mul_mv1_hc_pre<4>;
template [[host_name("kernel_mul_mv1_hc_pre_q5_K_f32")]] kernel kernel_mul_mv1_hc_pre_t kernel_mul_mv1_hc_pre<5>;
template [[host_name("kernel_mul_mv1_hc_pre_q6_K_f32")]] kernel kernel_mul_mv1_hc_pre_t kernel_mul_mv1_hc_pre<6>;

// ---- HC_UP_PRE (N=2..16 MMA) -----------------------------------------------

template<short RT>
inline void mul_mv_mma_hc_pre_store(
        thread float (&acc)[RT][4][2],
        constant ggml_metal_kargs_mul_mv_hc_pre & args,
        device const char * xn,
        device       char * dst,
        threadgroup  char * shmem,
        int c0, int i11, short fm, short fn, ushort tiisg, ushort sgitg) {
    const short NSG = FC_mul_mv_mma_nsg;

    if (NSG == 1) {
        const int c = c0 + fm;
        if (c < args.n_embd) {
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                FOR_UNROLL (short e = 0; e < 2; ++e) {
                    const int r1 = i11 + 8*rt + fn + e;
                    if (r1 < args.ne11) {
                        device const char * xb = xn + c*args.nb_x0 + r1*args.nb_x2;
                        float res = 0.0f;
                        FOR_UNROLL (short ih = 0; ih < 4; ++ih) {
                            const float sg = 1.0f / (1.0f + exp(-acc[rt][ih][e]));
                            const float xv = *(device const float *) (xb + ih*args.nb_x1);
                            res = fma(xv, sg, res);
                        }
                        *(device float *) (dst + c*args.nb_d0 + r1*args.nb_d1) = args.scale_out * res;
                    }
                }
            }
        }
        return;
    }

    threadgroup float * red = (threadgroup float *) shmem;
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short ih = 0; ih < 4; ++ih) {
            red[((sgitg*RT + rt)*4 + ih)*64 + 2*tiisg + 0] = acc[rt][ih][0];
            red[((sgitg*RT + rt)*4 + ih)*64 + 2*tiisg + 1] = acc[rt][ih][1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short idx = sgitg*32 + tiisg; idx < RT*64; idx += NSG*32) {
        const short rt  = idx / 64;
        const short pos = idx % 64;
        const short l   = pos / 2;
        const short e   = pos % 2;

        const int c  = c0  + mul_mv_mma_lane_fm(l);
        const int r1 = i11 + 8*rt + mul_mv_mma_lane_fn(l) + e;
        if (c < args.n_embd && r1 < args.ne11) {
            device const char * xb = xn + c*args.nb_x0 + r1*args.nb_x2;
            float res = 0.0f;
            FOR_UNROLL (short ih = 0; ih < 4; ++ih) {
                float g = 0.0f;
                for (short sg = 0; sg < NSG; ++sg) {
                    g += red[((sg*RT + rt)*4 + ih)*64 + pos];
                }
                const float sg_v = 1.0f / (1.0f + exp(-g));
                const float xv   = *(device const float *) (xb + ih*args.nb_x1);
                res = fma(xv, sg_v, res);
            }
            *(device float *) (dst + c*args.nb_d0 + r1*args.nb_d1) = args.scale_out * res;
        }
    }
}

template<short RT>
inline void load_mma_q45_K_b_silu(
        device const float2 * const y[RT][2], int ip, float scale_in,
        thread float2 (*xs)[2][2][2]) {
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            FOR_UNROLL (short h = 0; h < 2; ++h) {
                xs[rt][e][h][0] = mul_mv_mma_silu2(y[rt][e][ip*32 + h*16 + 0], scale_in);
                xs[rt][e][h][1] = mul_mv_mma_silu2(y[rt][e][ip*32 + h*16 + 2], scale_in);
            }
        }
    }
}

template<short RT>
inline void load_mma_q6_K_b_silu(
        device const float2 * const y[RT][2], int ip, float scale_in,
        thread float2 (*b0)[RT][2], thread float2 (*b1)[RT][2]) {
    const int   ih = ip >> 1;
    const short ph = ip & 1;
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            b0[0][rt][e] = mul_mv_mma_silu2(y[rt][e][ih*64 + (ph + 0)*16 + 0], scale_in);
            b1[0][rt][e] = mul_mv_mma_silu2(y[rt][e][ih*64 + (ph + 0)*16 + 2], scale_in);
            b0[1][rt][e] = mul_mv_mma_silu2(y[rt][e][ih*64 + (ph + 2)*16 + 0], scale_in);
            b1[1][rt][e] = mul_mv_mma_silu2(y[rt][e][ih*64 + (ph + 2)*16 + 2], scale_in);
        }
    }
}

template<short RT, int QKIND>
kernel void kernel_mul_mv_mma_hc_pre_q45_K(
        constant ggml_metal_kargs_mul_mv_hc_pre & args,
        device const char * src0,
        device const char * src1,
        device const char * xn,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;

    const short fm  = mul_mv_mma_lane_fm(tiisg);
    const short fn  = mul_mv_mma_lane_fn(tiisg);
    const int   c0  = (int) tgpig.x * 8;
    const int   i11 = (int) tgpig.y * (8*RT);
    const int   cm  = min(c0 + fm, args.n_embd - 1);

    device const block_q4_K * x4[4];
    device const block_q5_K * x5[4];
    FOR_UNROLL (short ih = 0; ih < 4; ++ih) {
        device const char * rp = src0 + (uint64_t) (cm + ih * args.n_embd) * args.nb01;
        x4[ih] = (device const block_q4_K *) rp;
        x5[ih] = (device const block_q5_K *) rp;
    }

    device const float2 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            const int r1 = min(i11 + 8*rt + fn + e, args.ne11 - 1);
            y[rt][e] = (device const float2 *) ((device const float *) (src1 + (uint64_t) r1 * args.nb11) + 8*(fm/2) + 2*(fm%2));
        }
    }

    float acc[RT][4][2] = {};
    const int np = FC_mul_mv_mma_ne00 / 64;

    for (int ip = sgitg; ip < np; ip += NSG) {
        uint2  qc[4];
        uint2  hsc[4];
        half2  dmc[4];
        uchar4 smc[4];
        float2 xsc[RT][2][2][2];

        if (QKIND == 5) {
            load_mma_q5_K_a<4>(x5, ip, fn, qc, hsc, dmc, smc);
        } else {
            load_mma_q4_K_a<4>(x4, ip, fn, qc, dmc, smc);
        }
        load_mma_q45_K_b_silu<RT>(y, ip, args.scale_in, xsc);

        FOR_UNROLL (short hh = 0; hh < 2; ++hh) {
            float c[RT][2];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                FOR_UNROLL (short e = 0; e < 2; ++e) {
                    const float2 v0 = xsc[rt][e][hh][0];
                    const float2 v1 = xsc[rt][e][hh][1];
                    float u = v0.x + v0.y + v1.x + v1.y;
                    u += simd_shuffle_xor(u, 2);
                    u += simd_shuffle_xor(u, 4);
                    u += simd_shuffle_xor(u, 16);
                    c[rt][e] = u;
                }
            }

            simdgroup_float8x8 mp[RT][4];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                FOR_UNROLL (short ih = 0; ih < 4; ++ih) {
                    mp[rt][ih] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                }
            }

            FOR_UNROLL (short s = 0; s < 4; ++s) {
                simdgroup_float8x8 mb[RT];
                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    const float2 v0 = xsc[rt][0][hh][s/2];
                    const float2 v1 = xsc[rt][1][hh][s/2];
                    mb[rt].thread_elements()[0] = s % 2 == 0 ? v0.x : v0.y;
                    mb[rt].thread_elements()[1] = s % 2 == 0 ? v1.x : v1.y;
                }

                FOR_UNROLL (short ih = 0; ih < 4; ++ih) {
                    const half2 h = (QKIND == 5)
                        ? mul_mv_mma_q5_K_frag_s(qc[ih], hsc[ih], hh, s)
                        : mul_mv_mma_q4_K_frag_s(qc[ih], hh, s);
                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = h.x;
                    ma.thread_elements()[1] = h.y;

                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        simdgroup_multiply_accumulate(mp[rt][ih], ma, mb[rt], mp[rt][ih]);
                    }
                }
            }

            FOR_UNROLL (short ih = 0; ih < 4; ++ih) {
                const float2 dmf = float2(dmc[ih]);
                const float  dsc = dmf.x * 64.0f * float(hh == 0 ? smc[ih].x : smc[ih].z);
                const float  dmn = dmf.y * float(hh == 0 ? smc[ih].y : smc[ih].w);

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    acc[rt][ih][0] = fma(dsc, mp[rt][ih].thread_elements()[0] - c[rt][0], fma(-dmn, c[rt][0], acc[rt][ih][0]));
                    acc[rt][ih][1] = fma(dsc, mp[rt][ih].thread_elements()[1] - c[rt][1], fma(-dmn, c[rt][1], acc[rt][ih][1]));
                }
            }
        }
    }

    mul_mv_mma_hc_pre_store<RT>(acc, args, xn, dst, shmem, c0, i11, fm, fn, tiisg, sgitg);
}

template<short RT>
kernel void kernel_mul_mv_mma_hc_pre_q6_K(
        constant ggml_metal_kargs_mul_mv_hc_pre & args,
        device const char * src0,
        device const char * src1,
        device const char * xn,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;

    const short fm  = mul_mv_mma_lane_fm(tiisg);
    const short fn  = mul_mv_mma_lane_fn(tiisg);
    const int   c0  = (int) tgpig.x * 8;
    const int   i11 = (int) tgpig.y * (8*RT);
    const int   cm  = min(c0 + fm, args.n_embd - 1);

    device const block_q6_K * x[4];
    FOR_UNROLL (short ih = 0; ih < 4; ++ih) {
        x[ih] = (device const block_q6_K *) (src0 + (uint64_t) (cm + ih * args.n_embd) * args.nb01);
    }

    device const float2 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            const int r1 = min(i11 + 8*rt + fn + e, args.ne11 - 1);
            y[rt][e] = (device const float2 *) ((device const float *) (src1 + (uint64_t) r1 * args.nb11) + 8*(fm/2) + 2*(fm%2));
        }
    }

    float acc[RT][4][2] = {};
    const int   nh   = FC_mul_mv_mma_ne00 / 128;
    const short sb   = fn / 4;
    const short uoff = 2 * fn;

    for (int ih_k = sgitg; ih_k < nh; ih_k += NSG) {
        ushort4 qhc[4];
        half    dc[4];

        load_mma_q6_K_a_hb<4>(x, ih_k, uoff, qhc, dc);

        simdgroup_float8x8 mp[RT][4];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short ih = 0; ih < 4; ++ih) {
                mp[rt][ih] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }
        }

        FOR_UNROLL (short ph = 0; ph < 2; ++ph) {
            ushort4 qlc[4];
            half2   scc[4];
            float2  b0c[2][RT][2];
            float2  b1c[2][RT][2];

            load_mma_q6_K_a_ql_sc<4>(x, ih_k, ph, uoff, sb, qlc, scc);
            load_mma_q6_K_b_silu<RT>(y, 2 * ih_k + ph, args.scale_in, b0c, b1c);

            FOR_UNROLL (short hh = 0; hh < 2; ++hh) {
                FOR_UNROLL (short s = 0; s < 4; ++s) {
                    simdgroup_float8x8 mb[RT];
                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        const float2 v0 = (s >= 2) ? b1c[hh][rt][0] : b0c[hh][rt][0];
                        const float2 v1 = (s >= 2) ? b1c[hh][rt][1] : b0c[hh][rt][1];
                        mb[rt].thread_elements()[0] = (s % 2 != 0) ? v0.y : v0.x;
                        mb[rt].thread_elements()[1] = (s % 2 != 0) ? v1.y : v1.x;
                    }

                    FOR_UNROLL (short ih = 0; ih < 4; ++ih) {
                        const ushort4 qh_s = (ph == 0) ? qhc[ih] : (qhc[ih] >> 2);
                        const half2 h = mul_mv_mma_q6_K_frag_s(qlc[ih], qh_s, hh == 0 ? scc[ih].x : scc[ih].y, s, hh);
                        simdgroup_half8x8 ma;
                        ma.thread_elements()[0] = h.x;
                        ma.thread_elements()[1] = h.y;

                        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                            simdgroup_multiply_accumulate(mp[rt][ih], ma, mb[rt], mp[rt][ih]);
                        }
                    }
                }
            }
        }

        FOR_UNROLL (short ih = 0; ih < 4; ++ih) {
            const float df = (float) dc[ih] * 64.0f;
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                acc[rt][ih][0] = fma(df, mp[rt][ih].thread_elements()[0], acc[rt][ih][0]);
                acc[rt][ih][1] = fma(df, mp[rt][ih].thread_elements()[1], acc[rt][ih][1]);
            }
        }
    }

    mul_mv_mma_hc_pre_store<RT>(acc, args, xn, dst, shmem, c0, i11, fm, fn, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_mma_hc_pre_q45_K<1, 5>) kernel_mul_mv_mma_hc_pre_t;
template [[host_name("kernel_mul_mv_mma_hc_pre_q4_K_f32_rt1")]] kernel kernel_mul_mv_mma_hc_pre_t kernel_mul_mv_mma_hc_pre_q45_K<1, 4>;
template [[host_name("kernel_mul_mv_mma_hc_pre_q4_K_f32_rt2")]] kernel kernel_mul_mv_mma_hc_pre_t kernel_mul_mv_mma_hc_pre_q45_K<2, 4>;
template [[host_name("kernel_mul_mv_mma_hc_pre_q5_K_f32_rt1")]] kernel kernel_mul_mv_mma_hc_pre_t kernel_mul_mv_mma_hc_pre_q45_K<1, 5>;
template [[host_name("kernel_mul_mv_mma_hc_pre_q5_K_f32_rt2")]] kernel kernel_mul_mv_mma_hc_pre_t kernel_mul_mv_mma_hc_pre_q45_K<2, 5>;
template [[host_name("kernel_mul_mv_mma_hc_pre_q6_K_f32_rt1")]] kernel kernel_mul_mv_mma_hc_pre_t kernel_mul_mv_mma_hc_pre_q6_K<1>;
template [[host_name("kernel_mul_mv_mma_hc_pre_q6_K_f32_rt2")]] kernel kernel_mul_mv_mma_hc_pre_t kernel_mul_mv_mma_hc_pre_q6_K<2>;

// ---- LLAMA_REPACK_HC_Q5K=1: tile4_q5_K SoA plane kernels (HC_UP_PRE + MMA dn/up) ----

[[host_name("kernel_mul_mv1_hc_pre_q5kp4_f32")]]
kernel void kernel_mul_mv1_hc_pre_q5kp4_f32(
        constant ggml_metal_kargs_mul_mv_hc_pre & args,
        device const char * src0, // tile4_q5_K[n_embd], 704 B per channel (4 contiguous HC streams)
        device const char * src1, // lo_in [256, 1]
        device const char * xn,   // [n_embd, 4, 1]
        device       char * dst,  // [n_embd, 1]
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;
    const int c_base = ((int) tgpig.x * NSG + sgitg) * 2;

    threadgroup float * ys = (threadgroup float *) shmem;
    device const float * src1_f = (device const float *) src1;
    const int nth = NSG * 32;
    const int tid_all = sgitg * 32 + tiisg;
    for (int k = tid_all; k < 256; k += nth) {
        const float v = src1_f[k] * args.scale_in;
        ys[k] = v / (1.0f + exp(-v));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short ih       = tiisg / 8;
    const short tid      = tiisg % 8;
    const short iq       = tid / 4;
    const short ir       = tid % 4;
    const short l0       = 8 * ir;
    const short q_offset = 32 * iq + l0;
    const short y_offset = 64 * iq + l0;
    const short sh0      = 2 * iq;

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    float val[2] = { 0.0f, 0.0f };

    // Phase 1: all 32 lanes read 100% contiguous bytes [192..447] (qs_lo) and [64..191] (qh)
    {
        const float4 yl0 = *(threadgroup const float4 *)(ys + y_offset +  0);
        const float4 yl1 = *(threadgroup const float4 *)(ys + y_offset +  4);
        const float4 yl2 = *(threadgroup const float4 *)(ys + y_offset + 32);
        const float4 yl3 = *(threadgroup const float4 *)(ys + y_offset + 36);
        const float4 sy01 = yl0 + yl1;
        const float4 sy23 = yl2 + yl3;
        const float sumy0 = (sy01.x + sy01.y) + (sy01.z + sy01.w);
        const float sumy1 = (sy23.x + sy23.y) + (sy23.z + sy23.w);

        FOR_UNROLL (int dr = 0; dr < 2; ++dr) {
            const int c = min(c_base + dr, args.n_embd - 1);
            device const char     * tp = src0 + (uint64_t) c * 704u;
            device const char     * mp = tp + 16 * ih;
            device const uint16_t * sc = (device const uint16_t *) (mp + 4) + iq;
            const uint16_t s_lo = sc[0] & kmask1;
            const uint16_t m_lo = sc[2] & kmask1;
            const uint2 q1 = *(device const uint2 *)(tp + 192 + 64 * ih + q_offset);
            const uint2 qh = *(device const uint2 *)(tp +  64 + 32 * ih + l0);
            float acc0 = 0.0f, acc1 = 0.0f;
            mul_mv1_q5_dot_sub(q1.x, qh.x >> sh0, yl0, yl2, acc0, acc1);
            mul_mv1_q5_dot_sub(q1.y, qh.y >> sh0, yl1, yl3, acc0, acc1);
            const float2 dm = float2(*(device const half2 *) mp);
            val[dr] = fma(dm.x * 64.0f, fma(float(s_lo & 0xFF), acc0 - sumy0, float(s_lo >> 8) * (acc1 - sumy1)),
                         -dm.y * fma(float(m_lo & 0xFF), sumy0, float(m_lo >> 8) * sumy1));
        }
    }
    // Phase 2: all 32 lanes read 100% contiguous bytes [448..703] (qs_hi)
    {
        const float4 yh0 = *(threadgroup const float4 *)(ys + 128 + y_offset +  0);
        const float4 yh1 = *(threadgroup const float4 *)(ys + 128 + y_offset +  4);
        const float4 yh2 = *(threadgroup const float4 *)(ys + 128 + y_offset + 32);
        const float4 yh3 = *(threadgroup const float4 *)(ys + 128 + y_offset + 36);
        const float4 sy45 = yh0 + yh1;
        const float4 sy67 = yh2 + yh3;
        const float sumy2 = (sy45.x + sy45.y) + (sy45.z + sy45.w);
        const float sumy3 = (sy67.x + sy67.y) + (sy67.z + sy67.w);

        FOR_UNROLL (int dr = 0; dr < 2; ++dr) {
            const int c = min(c_base + dr, args.n_embd - 1);
            device const char     * tp = src0 + (uint64_t) c * 704u;
            device const char     * mp = tp + 16 * ih;
            device const uint16_t * sc = (device const uint16_t *) (mp + 4) + iq;
            const uint16_t s_hi = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            const uint16_t m_hi = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
            const uint2 q2 = *(device const uint2 *)(tp + 448 + 64 * ih + q_offset);
            const uint2 qh = *(device const uint2 *)(tp +  64 + 32 * ih + l0);
            float acc2 = 0.0f, acc3 = 0.0f;
            mul_mv1_q5_dot_sub(q2.x, qh.x >> (sh0 + 4), yh0, yh2, acc2, acc3);
            mul_mv1_q5_dot_sub(q2.y, qh.y >> (sh0 + 4), yh1, yh3, acc2, acc3);
            const float2 dm = float2(*(device const half2 *) mp);
            val[dr] += fma(dm.x * 64.0f, fma(float(s_hi & 0xFF), acc2 - sumy2, float(s_hi >> 8) * (acc3 - sumy3)),
                          -dm.y * fma(float(m_hi & 0xFF), sumy2, float(m_hi >> 8) * sumy3));
        }
    }

    FOR_UNROLL (int dr = 0; dr < 2; ++dr) {
        const int c = c_base + dr;
        if (c >= args.n_embd) break;
        float v = val[dr];
        v += simd_shuffle_xor(v, 1);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 4);

        float contrib = 0.0f;
        if (tid == 0) {
            const float sg = 1.0f / (1.0f + exp(-v));
            const float xv = *(device const float *) (xn + c * args.nb_x0 + ih * args.nb_x1);
            contrib = xv * sg;
        }
        contrib += simd_shuffle_xor(contrib, 8);
        contrib += simd_shuffle_xor(contrib, 16);
        if (tiisg == 0) {
            *(device float *) (dst + c * args.nb_d0) = args.scale_out * contrib;
        }
    }
}

inline void load_mma_q5kp4_row(
        device const char * tp, short r, short p, short qoff,
        thread uint2 & q, thread uint2 & hs, thread half2 & dm, thread uchar4 & sm) {
    const short sh = 2 * p;
    device const char * mp = tp + 16 * r;
    const uint qs_off = (p < 2) ? (192u + 64u * (uint) r + 32u * (uint) p)
                                : (448u + 64u * (uint) r + 32u * (uint) (p - 2));
    q  = *((device const uint2 *) (tp + qs_off)          + qoff);
    hs = *((device const uint2 *) (tp + 64u + 32u * r)   + qoff) >> sh;
    dm = *(device const half2 *) mp;
    sm = mul_mv_mma_q45_K_sm_pair((device const uint *) (mp + 4), p);
}

template<short RT>
kernel void kernel_mul_mv_mma_hc_pre_q5kp4_f32(
        constant ggml_metal_kargs_mul_mv_hc_pre & args,
        device const char * src0,
        device const char * src1,
        device const char * xn,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;
    const short fm  = mul_mv_mma_lane_fm(tiisg);
    const short fn  = mul_mv_mma_lane_fn(tiisg);
    const int   c0  = (int) tgpig.x * 8;
    const int   i11 = (int) tgpig.y * (8*RT);
    const int   cm  = min(c0 + fm, args.n_embd - 1);

    device const char * tp = src0 + (uint64_t) cm * 704u;

    device const float2 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            const int r1 = min(i11 + 8*rt + fn + e, args.ne11 - 1);
            y[rt][e] = (device const float2 *) ((device const float *) (src1 + (uint64_t) r1 * args.nb11) + 8*(fm/2) + 2*(fm%2));
        }
    }

    float acc[RT][4][2] = {};
    const int np = FC_mul_mv_mma_ne00 / 64;
    const short qoff = fn >> 1;

    for (int ip = sgitg; ip < np; ip += NSG) {
        uint2  qc[4], hsc[4];
        half2  dmc[4];
        uchar4 smc[4];
        float2 xsc[RT][2][2][2];

        const short p = ip & 3;
        FOR_UNROLL (short ih = 0; ih < 4; ++ih) {
            load_mma_q5kp4_row(tp, ih, p, qoff, qc[ih], hsc[ih], dmc[ih], smc[ih]);
        }
        load_mma_q45_K_b_silu<RT>(y, ip, args.scale_in, xsc);

        FOR_UNROLL (short hh = 0; hh < 2; ++hh) {
            float c[RT][2];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                FOR_UNROLL (short e = 0; e < 2; ++e) {
                    const float2 v0 = xsc[rt][e][hh][0];
                    const float2 v1 = xsc[rt][e][hh][1];
                    float u = v0.x + v0.y + v1.x + v1.y;
                    u += simd_shuffle_xor(u, 2);
                    u += simd_shuffle_xor(u, 4);
                    u += simd_shuffle_xor(u, 16);
                    c[rt][e] = u;
                }
            }
            simdgroup_float8x8 mp[RT][4];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                FOR_UNROLL (short ih = 0; ih < 4; ++ih) {
                    mp[rt][ih] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                }
            }
            FOR_UNROLL (short s = 0; s < 4; ++s) {
                simdgroup_float8x8 mb[RT];
                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    const float2 v0 = xsc[rt][0][hh][s/2];
                    const float2 v1 = xsc[rt][1][hh][s/2];
                    mb[rt].thread_elements()[0] = s % 2 == 0 ? v0.x : v0.y;
                    mb[rt].thread_elements()[1] = s % 2 == 0 ? v1.x : v1.y;
                }
                FOR_UNROLL (short ih = 0; ih < 4; ++ih) {
                    const half2 h = mul_mv_mma_q5_K_frag_s(qc[ih], hsc[ih], hh, s);
                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = h.x;
                    ma.thread_elements()[1] = h.y;
                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        simdgroup_multiply_accumulate(mp[rt][ih], ma, mb[rt], mp[rt][ih]);
                    }
                }
            }
            FOR_UNROLL (short ih = 0; ih < 4; ++ih) {
                const float2 dmf = float2(dmc[ih]);
                const float  dsc = dmf.x * 64.0f * float(hh == 0 ? smc[ih].x : smc[ih].z);
                const float  dmn = dmf.y * float(hh == 0 ? smc[ih].y : smc[ih].w);
                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    acc[rt][ih][0] = fma(dsc, mp[rt][ih].thread_elements()[0] - c[rt][0], fma(-dmn, c[rt][0], acc[rt][ih][0]));
                    acc[rt][ih][1] = fma(dsc, mp[rt][ih].thread_elements()[1] - c[rt][1], fma(-dmn, c[rt][1], acc[rt][ih][1]));
                }
            }
        }
    }

    mul_mv_mma_hc_pre_store<RT>(acc, args, xn, dst, shmem, c0, i11, fm, fn, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_mma_hc_pre_q5kp4_f32<1>) kernel_mul_mv_mma_hc_pre_q5kp4_t;
template [[host_name("kernel_mul_mv_mma_hc_pre_q5kp4_f32_rt1")]] kernel kernel_mul_mv_mma_hc_pre_q5kp4_t kernel_mul_mv_mma_hc_pre_q5kp4_f32<1>;
template [[host_name("kernel_mul_mv_mma_hc_pre_q5kp4_f32_rt2")]] kernel kernel_mul_mv_mma_hc_pre_q5kp4_t kernel_mul_mv_mma_hc_pre_q5kp4_f32<2>;

// General M>=2 MMA kernel for .q5kp4_dn (covers M=2..16 AND pp32/pp64/pp512)
template<short NT, short RT>
kernel void kernel_mul_mv_mma_q5kp4_dn_f32(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;
    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, tgpig, tiisg);
    const int nb = FC_mul_mv_mma_ne00 / 256;

    device const char * tbase[NT];
    short r_in_t[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        const int row = min(tile.i01 + 8*t + (int) tile.fm, args.ne01 - 1);
        tbase[t]  = src0 + (uint64_t) (row >> 2) * (uint64_t) nb * 704u;
        r_in_t[t] = (short) (row & 3);
    }

    device const float2 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float2 *) (mul_mv_mma_src1_row(tile, args, src1, rt, e) + 8*(tile.fm/2) + 2*(tile.fm%2));
        }
    }

    float acc[RT][NT][2] = {};
    const int np = FC_mul_mv_mma_ne00 / 64;
    const short qoff = tile.fn >> 1;

    for (int ip = sgitg; ip < np; ip += NSG) {
        uint2  qc[NT], hsc[NT];
        half2  dmc[NT];
        uchar4 smc[NT];
        float2 xsc[RT][2][2][2];

        const int   ib = ip >> 2;
        const short p  = ip & 3;
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            load_mma_q5kp4_row(tbase[t] + (uint64_t) ib * 704u, r_in_t[t], p, qoff, qc[t], hsc[t], dmc[t], smc[t]);
        }
        load_mma_q45_K_b<RT>(y, ip, xsc);

        FOR_UNROLL (short hh = 0; hh < 2; ++hh) {
            float c[RT][2];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                FOR_UNROLL (short e = 0; e < 2; ++e) {
                    const float2 v0 = xsc[rt][e][hh][0];
                    const float2 v1 = xsc[rt][e][hh][1];
                    float u = v0.x + v0.y + v1.x + v1.y;
                    u += simd_shuffle_xor(u, 2);
                    u += simd_shuffle_xor(u, 4);
                    u += simd_shuffle_xor(u, 16);
                    c[rt][e] = u;
                }
            }
            simdgroup_float8x8 mp[RT][NT];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                FOR_UNROLL (short t = 0; t < NT; ++t) {
                    mp[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                }
            }
            FOR_UNROLL (short s = 0; s < 4; ++s) {
                simdgroup_float8x8 mb[RT];
                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    const float2 v0 = xsc[rt][0][hh][s/2];
                    const float2 v1 = xsc[rt][1][hh][s/2];
                    mb[rt].thread_elements()[0] = s % 2 == 0 ? v0.x : v0.y;
                    mb[rt].thread_elements()[1] = s % 2 == 0 ? v1.x : v1.y;
                }
                FOR_UNROLL (short t = 0; t < NT; ++t) {
                    const half2 h = mul_mv_mma_q5_K_frag_s(qc[t], hsc[t], hh, s);
                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = h.x;
                    ma.thread_elements()[1] = h.y;
                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        simdgroup_multiply_accumulate(mp[rt][t], ma, mb[rt], mp[rt][t]);
                    }
                }
            }
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const float2 dmf = float2(dmc[t]);
                const float  dsc = dmf.x * 64.0f * float(hh == 0 ? smc[t].x : smc[t].z);
                const float  dmn = dmf.y * float(hh == 0 ? smc[t].y : smc[t].w);
                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    acc[rt][t][0] = fma(dsc, mp[rt][t].thread_elements()[0] - c[rt][0], fma(-dmn, c[rt][0], acc[rt][t][0]));
                    acc[rt][t][1] = fma(dsc, mp[rt][t].thread_elements()[1] - c[rt][1], fma(-dmn, c[rt][1], acc[rt][t][1]));
                }
            }
        }
    }

    mul_mv_mma_store<NT, RT>(acc, args, dst, dst, shmem, tile, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_mma_q5kp4_dn_f32<1, 1>) kernel_mul_mv_mma_q5kp4_dn_t;
template [[host_name("kernel_mul_mv_mma_q5kp4_dn_f32_nt1_rt1")]] kernel kernel_mul_mv_mma_q5kp4_dn_t kernel_mul_mv_mma_q5kp4_dn_f32<1, 1>;
template [[host_name("kernel_mul_mv_mma_q5kp4_dn_f32_nt2_rt1")]] kernel kernel_mul_mv_mma_q5kp4_dn_t kernel_mul_mv_mma_q5kp4_dn_f32<2, 1>;
template [[host_name("kernel_mul_mv_mma_q5kp4_dn_f32_nt1_rt2")]] kernel kernel_mul_mv_mma_q5kp4_dn_t kernel_mul_mv_mma_q5kp4_dn_f32<1, 2>;
template [[host_name("kernel_mul_mv_mma_q5kp4_dn_f32_nt2_rt2")]] kernel kernel_mul_mv_mma_q5kp4_dn_t kernel_mul_mv_mma_q5kp4_dn_f32<2, 2>;

// Unfused M>=2 MMA kernel for .q5kp4_up (covers pp32/pp64/pp512 where HC_UP_PRE is not fused):
// writes directly to dst[r1 * ne0 + ih * n_embd + c]
template<short RT>
kernel void kernel_mul_mv_mma_q5kp4_up_f32(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;
    const short fm  = mul_mv_mma_lane_fm(tiisg);
    const short fn  = mul_mv_mma_lane_fn(tiisg);
    const int   n_embd = args.ne01 / 4;
    const int   c0  = (int) tgpig.x * 8;
    const int   i11 = (int) tgpig.y * (8*RT);
    const int   cm  = min(c0 + fm, n_embd - 1);

    device const char * tp = src0 + (uint64_t) cm * 704u;

    device const float2 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            const int r1 = min(i11 + 8*rt + fn + e, args.ne11 - 1);
            y[rt][e] = (device const float2 *) ((device const float *) (src1 + (uint64_t) r1 * args.nb11) + 8*(fm/2) + 2*(fm%2));
        }
    }

    float acc[RT][4][2] = {};
    const int np = FC_mul_mv_mma_ne00 / 64;
    const short qoff = fn >> 1;

    for (int ip = sgitg; ip < np; ip += NSG) {
        uint2  qc[4], hsc[4];
        half2  dmc[4];
        uchar4 smc[4];
        float2 xsc[RT][2][2][2];

        const short p = ip & 3;
        FOR_UNROLL (short ih = 0; ih < 4; ++ih) {
            load_mma_q5kp4_row(tp, ih, p, qoff, qc[ih], hsc[ih], dmc[ih], smc[ih]);
        }
        load_mma_q45_K_b<RT>(y, ip, xsc);

        FOR_UNROLL (short hh = 0; hh < 2; ++hh) {
            float c[RT][2];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                FOR_UNROLL (short e = 0; e < 2; ++e) {
                    const float2 v0 = xsc[rt][e][hh][0];
                    const float2 v1 = xsc[rt][e][hh][1];
                    float u = v0.x + v0.y + v1.x + v1.y;
                    u += simd_shuffle_xor(u, 2);
                    u += simd_shuffle_xor(u, 4);
                    u += simd_shuffle_xor(u, 16);
                    c[rt][e] = u;
                }
            }
            simdgroup_float8x8 mp[RT][4];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                FOR_UNROLL (short ih = 0; ih < 4; ++ih) {
                    mp[rt][ih] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                }
            }
            FOR_UNROLL (short s = 0; s < 4; ++s) {
                simdgroup_float8x8 mb[RT];
                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    const float2 v0 = xsc[rt][0][hh][s/2];
                    const float2 v1 = xsc[rt][1][hh][s/2];
                    mb[rt].thread_elements()[0] = s % 2 == 0 ? v0.x : v0.y;
                    mb[rt].thread_elements()[1] = s % 2 == 0 ? v1.x : v1.y;
                }
                FOR_UNROLL (short ih = 0; ih < 4; ++ih) {
                    const half2 h = mul_mv_mma_q5_K_frag_s(qc[ih], hsc[ih], hh, s);
                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = h.x;
                    ma.thread_elements()[1] = h.y;
                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        simdgroup_multiply_accumulate(mp[rt][ih], ma, mb[rt], mp[rt][ih]);
                    }
                }
            }
            FOR_UNROLL (short ih = 0; ih < 4; ++ih) {
                const float2 dmf = float2(dmc[ih]);
                const float  dsc = dmf.x * 64.0f * float(hh == 0 ? smc[ih].x : smc[ih].z);
                const float  dmn = dmf.y * float(hh == 0 ? smc[ih].y : smc[ih].w);
                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    acc[rt][ih][0] = fma(dsc, mp[rt][ih].thread_elements()[0] - c[rt][0], fma(-dmn, c[rt][0], acc[rt][ih][0]));
                    acc[rt][ih][1] = fma(dsc, mp[rt][ih].thread_elements()[1] - c[rt][1], fma(-dmn, c[rt][1], acc[rt][ih][1]));
                }
            }
        }
    }

    device float * dst_f32 = (device float *) dst;
    if (NSG == 1) {
        const int c = c0 + fm;
        if (c < n_embd) {
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                FOR_UNROLL (short e = 0; e < 2; ++e) {
                    const int r1 = i11 + 8*rt + fn + e;
                    if (r1 < args.ne11) {
                        FOR_UNROLL (short ih = 0; ih < 4; ++ih) {
                            dst_f32[(uint64_t) r1 * args.ne0 + ih * n_embd + c] = acc[rt][ih][e];
                        }
                    }
                }
            }
        }
        return;
    }

    threadgroup float * red = (threadgroup float *) shmem;
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short ih = 0; ih < 4; ++ih) {
            red[((sgitg*RT + rt)*4 + ih)*64 + 2*tiisg + 0] = acc[rt][ih][0];
            red[((sgitg*RT + rt)*4 + ih)*64 + 2*tiisg + 1] = acc[rt][ih][1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short idx = sgitg*32 + tiisg; idx < RT*64; idx += NSG*32) {
        const short rt  = idx / 64;
        const short pos = idx % 64;
        const short l   = pos / 2;
        const short e   = pos % 2;
        const int c  = c0  + mul_mv_mma_lane_fm(l);
        const int r1 = i11 + 8*rt + mul_mv_mma_lane_fn(l) + e;
        if (c < n_embd && r1 < args.ne11) {
            FOR_UNROLL (short ih = 0; ih < 4; ++ih) {
                float sum = 0.0f;
                for (short sg = 0; sg < NSG; ++sg) {
                    sum += red[((sg*RT + rt)*4 + ih)*64 + pos];
                }
                dst_f32[(uint64_t) r1 * args.ne0 + ih * n_embd + c] = sum;
            }
        }
    }
}

typedef decltype(kernel_mul_mv_mma_q5kp4_up_f32<1>) kernel_mul_mv_mma_q5kp4_up_t;
template [[host_name("kernel_mul_mv_mma_q5kp4_up_f32_rt1")]] kernel kernel_mul_mv_mma_q5kp4_up_t kernel_mul_mv_mma_q5kp4_up_f32<1>;
template [[host_name("kernel_mul_mv_mma_q5kp4_up_f32_rt2")]] kernel kernel_mul_mv_mma_q5kp4_up_t kernel_mul_mv_mma_q5kp4_up_f32<2>;

// ---- MUL_MAT_SWIGLU (N=1) --------------------------------------------------

template<int QKIND>
kernel void kernel_mul_mv1_swiglu(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0_g,
        device const char * src0_u,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;
    const int r_base = ((int) tgpig.x * NSG + sgitg) * 2;
    if (r_base >= args.ne01) {
        return;
    }

    const int r0 = r_base;
    const int r1 = min(r_base + 1, args.ne01 - 1);
    device const char  * rg0 = src0_g + (uint64_t) r0 * args.nb01;
    device const char  * rg1 = src0_g + (uint64_t) r1 * args.nb01;
    device const char  * ru0 = src0_u + (uint64_t) r0 * args.nb01;
    device const char  * ru1 = src0_u + (uint64_t) r1 * args.nb01;
    device const float * y   = (device const float *) src1;
    const int nb = args.ne00 / 256;

    float sum_g0 = 0.0f, sum_g1 = 0.0f;
    float sum_u0 = 0.0f, sum_u1 = 0.0f;

    if (QKIND == 4 || QKIND == 5) {
        const short ix       = tiisg / 8;
        const short tid      = tiisg % 8;
        const short iq       = tid / 4;
        const short ir       = tid % 4;
        const short l0       = 8 * ir;
        const short q_offset = 32 * iq + l0;
        const short y_offset = 64 * iq + l0;

        for (int ib = ix; ib < nb; ib += 4) {
            device const float * y1 = y + ib * 256 + y_offset;
            device const float * y2 = y1 + 128;

            const float4 yl0 = float4(*(device const packed_float4 *) (y1 +  0));
            const float4 yl1 = float4(*(device const packed_float4 *) (y1 +  4));
            const float4 yl2 = float4(*(device const packed_float4 *) (y1 + 32));
            const float4 yl3 = float4(*(device const packed_float4 *) (y1 + 36));
            const float4 yh0 = float4(*(device const packed_float4 *) (y2 +  0));
            const float4 yh1 = float4(*(device const packed_float4 *) (y2 +  4));
            const float4 yh2 = float4(*(device const packed_float4 *) (y2 + 32));
            const float4 yh3 = float4(*(device const packed_float4 *) (y2 + 36));

            const float4 sumy = {
                yl0.x + yl0.y + yl0.z + yl0.w + yl1.x + yl1.y + yl1.z + yl1.w,
                yl2.x + yl2.y + yl2.z + yl2.w + yl3.x + yl3.y + yl3.z + yl3.w,
                yh0.x + yh0.y + yh0.z + yh0.w + yh1.x + yh1.y + yh1.z + yh1.w,
                yh2.x + yh2.y + yh2.z + yh2.w + yh3.x + yh3.y + yh3.z + yh3.w,
            };

            if (QKIND == 4) {
                sum_g0 += mul_mv1_8lane_q4_K((device const block_q4_K *) rg0 + ib, yl0, yl1, yl2, yl3, yh0, yh1, yh2, yh3, sumy, iq, q_offset);
                sum_g1 += mul_mv1_8lane_q4_K((device const block_q4_K *) rg1 + ib, yl0, yl1, yl2, yl3, yh0, yh1, yh2, yh3, sumy, iq, q_offset);
                sum_u0 += mul_mv1_8lane_q4_K((device const block_q4_K *) ru0 + ib, yl0, yl1, yl2, yl3, yh0, yh1, yh2, yh3, sumy, iq, q_offset);
                sum_u1 += mul_mv1_8lane_q4_K((device const block_q4_K *) ru1 + ib, yl0, yl1, yl2, yl3, yh0, yh1, yh2, yh3, sumy, iq, q_offset);
            } else {
                sum_g0 += mul_mv1_8lane_q5_K((device const block_q5_K *) rg0 + ib, yl0, yl1, yl2, yl3, yh0, yh1, yh2, yh3, sumy, iq, q_offset, l0);
                sum_g1 += mul_mv1_8lane_q5_K((device const block_q5_K *) rg1 + ib, yl0, yl1, yl2, yl3, yh0, yh1, yh2, yh3, sumy, iq, q_offset, l0);
                sum_u0 += mul_mv1_8lane_q5_K((device const block_q5_K *) ru0 + ib, yl0, yl1, yl2, yl3, yh0, yh1, yh2, yh3, sumy, iq, q_offset, l0);
                sum_u1 += mul_mv1_8lane_q5_K((device const block_q5_K *) ru1 + ib, yl0, yl1, yl2, yl3, yh0, yh1, yh2, yh3, sumy, iq, q_offset, l0);
            }
        }
    } else {
        const short hb   = tiisg >> 4;
        const short ph   = (tiisg >> 3) & 1;
        const short il   = tiisg & 7;
        const int   off0 = 128*hb + 32*ph + 4*il;
        const int   off1 = 128*hb + 64 + 32*ph + 4*il;
        for (int ib = 0; ib < nb; ++ib) {
            const float4 y0 = *(device const float4 *) (y + 256*ib + off0);
            const float4 y1 = *(device const float4 *) (y + 256*ib + off1);
            sum_g0 += mul_mv1_dot_q6_K((device const block_q6_K *) rg0 + ib, y0, y1, hb, ph, il);
            sum_g1 += mul_mv1_dot_q6_K((device const block_q6_K *) rg1 + ib, y0, y1, hb, ph, il);
            sum_u0 += mul_mv1_dot_q6_K((device const block_q6_K *) ru0 + ib, y0, y1, hb, ph, il);
            sum_u1 += mul_mv1_dot_q6_K((device const block_q6_K *) ru1 + ib, y0, y1, hb, ph, il);
        }
    }

    const float g0 = simd_sum(sum_g0);
    const float u0 = simd_sum(sum_u0);
    const float g1 = simd_sum(sum_g1);
    const float u1 = simd_sum(sum_u1);
    if (tiisg == 0) {
        ((device float *) dst)[r0] = (g0 / (1.0f + exp(-g0))) * u0;
        if (r_base + 1 < args.ne01) {
            ((device float *) dst)[r_base + 1] = (g1 / (1.0f + exp(-g1))) * u1;
        }
    }
}

typedef decltype(kernel_mul_mv1_swiglu<4>) kernel_mul_mv1_swiglu_t;
template [[host_name("kernel_mul_mv1_swiglu_q4_K_f32")]] kernel kernel_mul_mv1_swiglu_t kernel_mul_mv1_swiglu<4>;
template [[host_name("kernel_mul_mv1_swiglu_q5_K_f32")]] kernel kernel_mul_mv1_swiglu_t kernel_mul_mv1_swiglu<5>;
template [[host_name("kernel_mul_mv1_swiglu_q6_K_f32")]] kernel kernel_mul_mv1_swiglu_t kernel_mul_mv1_swiglu<6>;

// High-occupancy split-K MUL_MAT_SWIGLU (N=1) for Q4_K / Q5_K / Q6_K:
// NSG simdgroups collaborate on 2 rows (gate0, gate1, up0, up1) across K, 1-barrier reduction.
template<int QKIND>
kernel void kernel_mul_mv1_swiglu_sk(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0_g,
        device const char * src0_u,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;
    const int r_base = (int) tgpig.x * 2;
    if (r_base >= args.ne01) {
        return;
    }

    const int r0 = r_base;
    const int r1 = min(r_base + 1, args.ne01 - 1);
    device const char  * rg0 = src0_g + (uint64_t) r0 * args.nb01;
    device const char  * rg1 = src0_g + (uint64_t) r1 * args.nb01;
    device const char  * ru0 = src0_u + (uint64_t) r0 * args.nb01;
    device const char  * ru1 = src0_u + (uint64_t) r1 * args.nb01;
    device const float * yy  = (device const float *) src1;
    const int nb = args.ne00 / 256;

    float sum_g0 = 0.0f, sum_g1 = 0.0f;
    float sum_u0 = 0.0f, sum_u1 = 0.0f;

    if (QKIND == 6) {
        const short ix  = tiisg / 16;
        const short tid = tiisg % 16;
        const short ip  = tid / 8;
        const short il  = tid % 8;
        const short l0  = 4 * il;
        const short sb8 = (il >> 2) * 8;
        const short y_offset   = 128 * ip + l0;
        const short q_offset_l =  64 * ip + l0;
        const short q_offset_h =  32 * ip + l0;

        for (int ib = sgitg * 2 + ix; ib < nb; ib += NSG * 2) {
            device const float * y = yy + ib * 256 + y_offset;
            const float4 y0 = float4(*(device const packed_float4 *)(y +  0));
            const float4 y1 = float4(*(device const packed_float4 *)(y + 32));
            const float4 y2 = float4(*(device const packed_float4 *)(y + 64));
            const float4 y3 = float4(*(device const packed_float4 *)(y + 96));

            sum_g0 += mul_mv1_dot16_q6_K((device const block_q6_K *) rg0 + ib, y0, y1, y2, y3, ip, q_offset_l, q_offset_h, sb8);
            sum_g1 += mul_mv1_dot16_q6_K((device const block_q6_K *) rg1 + ib, y0, y1, y2, y3, ip, q_offset_l, q_offset_h, sb8);
            sum_u0 += mul_mv1_dot16_q6_K((device const block_q6_K *) ru0 + ib, y0, y1, y2, y3, ip, q_offset_l, q_offset_h, sb8);
            sum_u1 += mul_mv1_dot16_q6_K((device const block_q6_K *) ru1 + ib, y0, y1, y2, y3, ip, q_offset_l, q_offset_h, sb8);
        }
    } else {
        const short ix       = tiisg / 8;
        const short tid      = tiisg % 8;
        const short iq       = tid / 4;
        const short ir       = tid % 4;
        const short l0       = 8 * ir;
        const short q_offset = 32 * iq + l0;
        const short y_offset = 64 * iq + l0;
        const short sh0      = 2 * iq;

        constexpr uint16_t kmask1 = 0x3f3f;
        constexpr uint16_t kmask2 = 0x0f0f;
        constexpr uint16_t kmask3 = 0xc0c0;

        const int ib0 = sgitg * 4 + ix;
        device const float * y1 = yy + ib0 * 256 + y_offset;
        device const char * ptrs[4] = { rg0, rg1, ru0, ru1 };
        float sums[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (int ib = ib0; ib < nb; ib += NSG * 4) {
            {
                const float4 yl0 = float4(*(device const packed_float4 *)(y1 +  0));
                const float4 yl1 = float4(*(device const packed_float4 *)(y1 +  4));
                const float4 yl2 = float4(*(device const packed_float4 *)(y1 + 32));
                const float4 yl3 = float4(*(device const packed_float4 *)(y1 + 36));
                const float4 sy01 = yl0 + yl1;
                const float4 sy23 = yl2 + yl3;
                const float sumy0 = (sy01.x + sy01.y) + (sy01.z + sy01.w);
                const float sumy1 = (sy23.x + sy23.y) + (sy23.z + sy23.w);
                FOR_UNROLL (int k = 0; k < 4; ++k) {
                    if (QKIND == 5) {
                        device const block_q5_K * xb = (device const block_q5_K *) ptrs[k] + ib;
                        device const uint16_t * sc = (device const uint16_t *) xb->scales + iq;
                        const uint16_t s_lo = sc[0] & kmask1;
                        const uint16_t m_lo = sc[2] & kmask1;
                        const uint2 q1 = *(device const uint2 *)(xb->qs + q_offset);
                        const uint2 qh = *(device const uint2 *)(xb->qh + l0);
                        float acc0 = 0.0f, acc1 = 0.0f;
                        mul_mv1_q5_dot_sub(q1.x, qh.x >> sh0, yl0, yl2, acc0, acc1);
                        mul_mv1_q5_dot_sub(q1.y, qh.y >> sh0, yl1, yl3, acc0, acc1);
                        const float2 dm = float2(xb->dm);
                        sums[k] += fma(dm.x * 64.0f, fma(float(s_lo & 0xFF), acc0 - sumy0, float(s_lo >> 8) * (acc1 - sumy1)),
                                      -dm.y * fma(float(m_lo & 0xFF), sumy0, float(m_lo >> 8) * sumy1));
                    } else {
                        device const block_q4_K * xb = (device const block_q4_K *) ptrs[k] + ib;
                        device const uint16_t * sc = (device const uint16_t *) xb->scales + iq;
                        const uint16_t s_lo = sc[0] & kmask1;
                        const uint16_t m_lo = sc[2] & kmask1;
                        const uint2 q1 = *(device const uint2 *)(xb->qs + q_offset);
                        float acc0 = 0.0f, acc1 = 0.0f;
                        mul_mv1_q4_dot_sub(q1.x, yl0, yl2, acc0, acc1);
                        mul_mv1_q4_dot_sub(q1.y, yl1, yl3, acc0, acc1);
                        const float2 dm = float2(xb->dm);
                        sums[k] += fma(dm.x * 64.0f, fma(float(s_lo & 0xFF), acc0 - sumy0, float(s_lo >> 8) * (acc1 - sumy1)),
                                      -dm.y * fma(float(m_lo & 0xFF), sumy0, float(m_lo >> 8) * sumy1));
                    }
                }
            }
            {
                const float4 yh0 = float4(*(device const packed_float4 *)(y1 + 128));
                const float4 yh1 = float4(*(device const packed_float4 *)(y1 + 132));
                const float4 yh2 = float4(*(device const packed_float4 *)(y1 + 160));
                const float4 yh3 = float4(*(device const packed_float4 *)(y1 + 164));
                const float4 sy45 = yh0 + yh1;
                const float4 sy67 = yh2 + yh3;
                const float sumy2 = (sy45.x + sy45.y) + (sy45.z + sy45.w);
                const float sumy3 = (sy67.x + sy67.y) + (sy67.z + sy67.w);
                FOR_UNROLL (int k = 0; k < 4; ++k) {
                    if (QKIND == 5) {
                        device const block_q5_K * xb = (device const block_q5_K *) ptrs[k] + ib;
                        device const uint16_t * sc = (device const uint16_t *) xb->scales + iq;
                        const uint16_t s_hi = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
                        const uint16_t m_hi = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
                        const uint2 q2 = *(device const uint2 *)(xb->qs + q_offset + 64);
                        const uint2 qh = *(device const uint2 *)(xb->qh + l0);
                        float acc2 = 0.0f, acc3 = 0.0f;
                        mul_mv1_q5_dot_sub(q2.x, qh.x >> (sh0 + 4), yh0, yh2, acc2, acc3);
                        mul_mv1_q5_dot_sub(q2.y, qh.y >> (sh0 + 4), yh1, yh3, acc2, acc3);
                        const float2 dm = float2(xb->dm);
                        sums[k] += fma(dm.x * 64.0f, fma(float(s_hi & 0xFF), acc2 - sumy2, float(s_hi >> 8) * (acc3 - sumy3)),
                                      -dm.y * fma(float(m_hi & 0xFF), sumy2, float(m_hi >> 8) * sumy3));
                    } else {
                        device const block_q4_K * xb = (device const block_q4_K *) ptrs[k] + ib;
                        device const uint16_t * sc = (device const uint16_t *) xb->scales + iq;
                        const uint16_t s_hi = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
                        const uint16_t m_hi = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
                        const uint2 q2 = *(device const uint2 *)(xb->qs + q_offset + 64);
                        float acc2 = 0.0f, acc3 = 0.0f;
                        mul_mv1_q4_dot_sub(q2.x, yh0, yh2, acc2, acc3);
                        mul_mv1_q4_dot_sub(q2.y, yh1, yh3, acc2, acc3);
                        const float2 dm = float2(xb->dm);
                        sums[k] += fma(dm.x * 64.0f, fma(float(s_hi & 0xFF), acc2 - sumy2, float(s_hi >> 8) * (acc3 - sumy3)),
                                      -dm.y * fma(float(m_hi & 0xFF), sumy2, float(m_hi >> 8) * sumy3));
                    }
                }
            }
            y1 += NSG * 4 * 256;
        }
        sum_g0 = sums[0]; sum_g1 = sums[1]; sum_u0 = sums[2]; sum_u1 = sums[3];
    }

    const float g0 = simd_sum(sum_g0);
    const float g1 = simd_sum(sum_g1);
    const float u0 = simd_sum(sum_u0);
    const float u1 = simd_sum(sum_u1);

    threadgroup float * sh = (threadgroup float *) shmem;
    if (tiisg == 0) {
        sh[0 * NSG + sgitg] = g0;
        sh[1 * NSG + sgitg] = u0;
        sh[2 * NSG + sgitg] = g1;
        sh[3 * NSG + sgitg] = u1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        const float vg0 = simd_sum(tiisg < (ushort) NSG ? sh[0 * NSG + tiisg] : 0.0f);
        const float vu0 = simd_sum(tiisg < (ushort) NSG ? sh[1 * NSG + tiisg] : 0.0f);
        const float vg1 = simd_sum(tiisg < (ushort) NSG ? sh[2 * NSG + tiisg] : 0.0f);
        const float vu1 = simd_sum(tiisg < (ushort) NSG ? sh[3 * NSG + tiisg] : 0.0f);
        if (tiisg == 0) {
            ((device float *) dst)[r0] = (vg0 / (1.0f + exp(-vg0))) * vu0;
            if (r_base + 1 < args.ne01) {
                ((device float *) dst)[r_base + 1] = (vg1 / (1.0f + exp(-vg1))) * vu1;
            }
        }
    }
}

typedef decltype(kernel_mul_mv1_swiglu_sk<6>) kernel_mul_mv1_swiglu_sk_t;
template [[host_name("kernel_mul_mv1_swiglu_sk_q4_K_f32")]] kernel kernel_mul_mv1_swiglu_sk_t kernel_mul_mv1_swiglu_sk<4>;
template [[host_name("kernel_mul_mv1_swiglu_sk_q5_K_f32")]] kernel kernel_mul_mv1_swiglu_sk_t kernel_mul_mv1_swiglu_sk<5>;
template [[host_name("kernel_mul_mv1_swiglu_sk_q6_K_f32")]] kernel kernel_mul_mv1_swiglu_sk_t kernel_mul_mv1_swiglu_sk<6>;

// ---- MUL_MAT_SWIGLU (N=2..16 MMA) ------------------------------------------

template<short NT, short RT>
inline void mul_mv_mma_swiglu_store(
        thread float (&acc_g)[RT][NT][2],
        thread float (&acc_u)[RT][NT][2],
        constant ggml_metal_kargs_mul_mv_ext & args,
        device       char * dst,
        threadgroup  char * shmem,
        thread const mul_mv_mma_tile & tile, ushort tiisg, ushort sgitg) {
    const short NSG = FC_mul_mv_mma_nsg;
    device float * dst_f32 = (device float *) dst;

    if (NSG == 1) {
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            const int r1_0 = tile.i11 + 8*rt + tile.fn;
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const int r0 = tile.i01 + 8*t + tile.fm;
                if (r0 < args.ne01) {
                    if (r1_0 < args.ne11) {
                        const float g = acc_g[rt][t][0];
                        dst_f32[(uint64_t) r1_0 * args.ne0 + r0] = (g / (1.0f + exp(-g))) * acc_u[rt][t][0];
                    }
                    if (r1_0 + 1 < args.ne11) {
                        const float g = acc_g[rt][t][1];
                        dst_f32[(uint64_t) (r1_0 + 1) * args.ne0 + r0] = (g / (1.0f + exp(-g))) * acc_u[rt][t][1];
                    }
                }
            }
        }
        return;
    }

    const int stride = RT * NT * 64;
    threadgroup float * red_g = (threadgroup float *) shmem;
    threadgroup float * red_u = red_g + (int) NSG * stride;

    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            const int off = ((sgitg*RT + rt)*NT + t)*64 + 2*tiisg;
            red_g[off + 0] = acc_g[rt][t][0];
            red_g[off + 1] = acc_g[rt][t][1];
            red_u[off + 0] = acc_u[rt][t][0];
            red_u[off + 1] = acc_u[rt][t][1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short idx = sgitg*32 + tiisg; idx < stride; idx += NSG*32) {
        float g = 0.0f;
        float u = 0.0f;
        for (short sg = 0; sg < NSG; ++sg) {
            g += red_g[sg*stride + idx];
            u += red_u[sg*stride + idx];
        }

        const short rt = idx / (NT*64);
        const short t  = (idx / 64) % NT;
        const short l  = (idx % 64) / 2;
        const short e  = idx % 2;

        const int r0 = tile.i01 + 8*t  + mul_mv_mma_lane_fm(l);
        const int r1 = tile.i11 + 8*rt + mul_mv_mma_lane_fn(l) + e;
        if (r0 < args.ne01 && r1 < args.ne11) {
            dst_f32[(uint64_t) r1 * args.ne0 + r0] = (g / (1.0f + exp(-g))) * u;
        }
    }
}

template<short NT, short RT, int QKIND>
kernel void kernel_mul_mv_mma_swiglu_q45_K(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0_g,
        device const char * src0_u,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;

    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, tgpig, tiisg);

    device const block_q4_K * xg4[NT];
    device const block_q4_K * xu4[NT];
    device const block_q5_K * xg5[NT];
    device const block_q5_K * xu5[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        device const char * pg = mul_mv_mma_src0_row(tile, args, src0_g, t);
        device const char * pu = mul_mv_mma_src0_row(tile, args, src0_u, t);
        xg4[t] = (device const block_q4_K *) pg;
        xu4[t] = (device const block_q4_K *) pu;
        xg5[t] = (device const block_q5_K *) pg;
        xu5[t] = (device const block_q5_K *) pu;
    }

    device const float2 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float2 *) (mul_mv_mma_src1_row(tile, args, src1, rt, e) + 8*(tile.fm/2) + 2*(tile.fm%2));
        }
    }

    float acc_g[RT][NT][2] = {};
    float acc_u[RT][NT][2] = {};

    const int np = FC_mul_mv_mma_ne00 / 64;

    for (int ip = sgitg; ip < np; ip += NSG) {
        float2 xsc[RT][2][2][2];
        load_mma_q45_K_b<RT>(y, ip, xsc);

        uint2  qg[NT], qu[NT];
        uint2  hsg[NT], hsu[NT];
        half2  dmg[NT], dmu[NT];
        uchar4 smg[NT], smu[NT];

        if (QKIND == 5) {
            load_mma_q5_K_a<NT>(xg5, ip, tile.fn, qg, hsg, dmg, smg);
            load_mma_q5_K_a<NT>(xu5, ip, tile.fn, qu, hsu, dmu, smu);
        } else {
            load_mma_q4_K_a<NT>(xg4, ip, tile.fn, qg, dmg, smg);
            load_mma_q4_K_a<NT>(xu4, ip, tile.fn, qu, dmu, smu);
        }

        FOR_UNROLL (short hh = 0; hh < 2; ++hh) {
            float c[RT][2];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                FOR_UNROLL (short e = 0; e < 2; ++e) {
                    const float2 v0 = xsc[rt][e][hh][0];
                    const float2 v1 = xsc[rt][e][hh][1];
                    float u = v0.x + v0.y + v1.x + v1.y;
                    u += simd_shuffle_xor(u, 2);
                    u += simd_shuffle_xor(u, 4);
                    u += simd_shuffle_xor(u, 16);
                    c[rt][e] = u;
                }
            }

            simdgroup_float8x8 mpg[RT][NT];
            simdgroup_float8x8 mpu[RT][NT];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                FOR_UNROLL (short t = 0; t < NT; ++t) {
                    mpg[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                    mpu[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                }
            }

            FOR_UNROLL (short s = 0; s < 4; ++s) {
                simdgroup_float8x8 mb[RT];
                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    const float2 v0 = xsc[rt][0][hh][s/2];
                    const float2 v1 = xsc[rt][1][hh][s/2];
                    mb[rt].thread_elements()[0] = s % 2 == 0 ? v0.x : v0.y;
                    mb[rt].thread_elements()[1] = s % 2 == 0 ? v1.x : v1.y;
                }

                FOR_UNROLL (short t = 0; t < NT; ++t) {
                    const half2 hg = (QKIND == 5)
                        ? mul_mv_mma_q5_K_frag_s(qg[t], hsg[t], hh, s)
                        : mul_mv_mma_q4_K_frag_s(qg[t], hh, s);
                    const half2 hu = (QKIND == 5)
                        ? mul_mv_mma_q5_K_frag_s(qu[t], hsu[t], hh, s)
                        : mul_mv_mma_q4_K_frag_s(qu[t], hh, s);
                    simdgroup_half8x8 mag, mau;
                    mag.thread_elements()[0] = hg.x;
                    mag.thread_elements()[1] = hg.y;
                    mau.thread_elements()[0] = hu.x;
                    mau.thread_elements()[1] = hu.y;

                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        simdgroup_multiply_accumulate(mpg[rt][t], mag, mb[rt], mpg[rt][t]);
                        simdgroup_multiply_accumulate(mpu[rt][t], mau, mb[rt], mpu[rt][t]);
                    }
                }
            }

            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const float2 dmfg = float2(dmg[t]);
                const float  dscg = dmfg.x * 64.0f * float(hh == 0 ? smg[t].x : smg[t].z);
                const float  dmng = dmfg.y * float(hh == 0 ? smg[t].y : smg[t].w);

                const float2 dmfu = float2(dmu[t]);
                const float  dscu = dmfu.x * 64.0f * float(hh == 0 ? smu[t].x : smu[t].z);
                const float  dmnu = dmfu.y * float(hh == 0 ? smu[t].y : smu[t].w);

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    acc_g[rt][t][0] = fma(dscg, mpg[rt][t].thread_elements()[0] - c[rt][0], fma(-dmng, c[rt][0], acc_g[rt][t][0]));
                    acc_g[rt][t][1] = fma(dscg, mpg[rt][t].thread_elements()[1] - c[rt][1], fma(-dmng, c[rt][1], acc_g[rt][t][1]));
                    acc_u[rt][t][0] = fma(dscu, mpu[rt][t].thread_elements()[0] - c[rt][0], fma(-dmnu, c[rt][0], acc_u[rt][t][0]));
                    acc_u[rt][t][1] = fma(dscu, mpu[rt][t].thread_elements()[1] - c[rt][1], fma(-dmnu, c[rt][1], acc_u[rt][t][1]));
                }
            }
        }
    }

    mul_mv_mma_swiglu_store<NT, RT>(acc_g, acc_u, args, dst, shmem, tile, tiisg, sgitg);
}

template<short NT, short RT>
kernel void kernel_mul_mv_mma_swiglu_q6_K(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0_g,
        device const char * src0_u,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;

    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, tgpig, tiisg);

    device const block_q6_K * xg[NT];
    device const block_q6_K * xu[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        xg[t] = (device const block_q6_K *) mul_mv_mma_src0_row(tile, args, src0_g, t);
        xu[t] = (device const block_q6_K *) mul_mv_mma_src0_row(tile, args, src0_u, t);
    }

    device const float2 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float2 *) (mul_mv_mma_src1_row(tile, args, src1, rt, e) + 8*(tile.fm/2) + 2*(tile.fm%2));
        }
    }

    float acc_g[RT][NT][2] = {};
    float acc_u[RT][NT][2] = {};

    const int   nh   = FC_mul_mv_mma_ne00 / 128;
    const short sb   = tile.fn / 4;
    const short uoff = 2 * tile.fn;

    for (int ih = sgitg; ih < nh; ih += NSG) {
        ushort4 qhg[NT], qhu[NT];
        half    dg[NT],  du[NT];

        load_mma_q6_K_a_hb<NT>(xg, ih, uoff, qhg, dg);
        load_mma_q6_K_a_hb<NT>(xu, ih, uoff, qhu, du);

        simdgroup_float8x8 mpg[RT][NT];
        simdgroup_float8x8 mpu[RT][NT];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                mpg[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                mpu[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }
        }

        FOR_UNROLL (short ph = 0; ph < 2; ++ph) {
            ushort4 qlg[NT], qlu[NT];
            half2   scg[NT], scu[NT];
            float2  b0c[2][RT][2];
            float2  b1c[2][RT][2];

            load_mma_q6_K_a_ql_sc<NT>(xg, ih, ph, uoff, sb, qlg, scg);
            load_mma_q6_K_a_ql_sc<NT>(xu, ih, ph, uoff, sb, qlu, scu);
            load_mma_q6_K_b<RT>(y, 2 * ih + ph, b0c, b1c);

            FOR_UNROLL (short hh = 0; hh < 2; ++hh) {
                FOR_UNROLL (short s = 0; s < 4; ++s) {
                    simdgroup_float8x8 mb[RT];
                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        const float2 v0 = (s >= 2) ? b1c[hh][rt][0] : b0c[hh][rt][0];
                        const float2 v1 = (s >= 2) ? b1c[hh][rt][1] : b0c[hh][rt][1];
                        mb[rt].thread_elements()[0] = (s % 2 != 0) ? v0.y : v0.x;
                        mb[rt].thread_elements()[1] = (s % 2 != 0) ? v1.y : v1.x;
                    }

                    FOR_UNROLL (short t = 0; t < NT; ++t) {
                        const ushort4 qhg_s = (ph == 0) ? qhg[t] : (qhg[t] >> 2);
                        const ushort4 qhu_s = (ph == 0) ? qhu[t] : (qhu[t] >> 2);
                        const half2 hg = mul_mv_mma_q6_K_frag_s(qlg[t], qhg_s, hh == 0 ? scg[t].x : scg[t].y, s, hh);
                        const half2 hu = mul_mv_mma_q6_K_frag_s(qlu[t], qhu_s, hh == 0 ? scu[t].x : scu[t].y, s, hh);
                        simdgroup_half8x8 mag, mau;
                        mag.thread_elements()[0] = hg.x;
                        mag.thread_elements()[1] = hg.y;
                        mau.thread_elements()[0] = hu.x;
                        mau.thread_elements()[1] = hu.y;

                        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                            simdgroup_multiply_accumulate(mpg[rt][t], mag, mb[rt], mpg[rt][t]);
                            simdgroup_multiply_accumulate(mpu[rt][t], mau, mb[rt], mpu[rt][t]);
                        }
                    }
                }
            }
        }

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            const float dfg = (float) dg[t] * 64.0f;
            const float dfu = (float) du[t] * 64.0f;
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                acc_g[rt][t][0] = fma(dfg, mpg[rt][t].thread_elements()[0], acc_g[rt][t][0]);
                acc_g[rt][t][1] = fma(dfg, mpg[rt][t].thread_elements()[1], acc_g[rt][t][1]);
                acc_u[rt][t][0] = fma(dfu, mpu[rt][t].thread_elements()[0], acc_u[rt][t][0]);
                acc_u[rt][t][1] = fma(dfu, mpu[rt][t].thread_elements()[1], acc_u[rt][t][1]);
            }
        }
    }

    mul_mv_mma_swiglu_store<NT, RT>(acc_g, acc_u, args, dst, shmem, tile, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_mma_swiglu_q45_K<1, 1, 4>) kernel_mul_mv_mma_swiglu_t;
template [[host_name("kernel_mul_mv_mma_swiglu_q4_K_f32_nt1_rt1")]] kernel kernel_mul_mv_mma_swiglu_t kernel_mul_mv_mma_swiglu_q45_K<1, 1, 4>;
template [[host_name("kernel_mul_mv_mma_swiglu_q4_K_f32_nt2_rt1")]] kernel kernel_mul_mv_mma_swiglu_t kernel_mul_mv_mma_swiglu_q45_K<2, 1, 4>;
template [[host_name("kernel_mul_mv_mma_swiglu_q4_K_f32_nt1_rt2")]] kernel kernel_mul_mv_mma_swiglu_t kernel_mul_mv_mma_swiglu_q45_K<1, 2, 4>;
template [[host_name("kernel_mul_mv_mma_swiglu_q4_K_f32_nt2_rt2")]] kernel kernel_mul_mv_mma_swiglu_t kernel_mul_mv_mma_swiglu_q45_K<2, 2, 4>;

template [[host_name("kernel_mul_mv_mma_swiglu_q5_K_f32_nt1_rt1")]] kernel kernel_mul_mv_mma_swiglu_t kernel_mul_mv_mma_swiglu_q45_K<1, 1, 5>;
template [[host_name("kernel_mul_mv_mma_swiglu_q5_K_f32_nt2_rt1")]] kernel kernel_mul_mv_mma_swiglu_t kernel_mul_mv_mma_swiglu_q45_K<2, 1, 5>;
template [[host_name("kernel_mul_mv_mma_swiglu_q5_K_f32_nt1_rt2")]] kernel kernel_mul_mv_mma_swiglu_t kernel_mul_mv_mma_swiglu_q45_K<1, 2, 5>;
template [[host_name("kernel_mul_mv_mma_swiglu_q5_K_f32_nt2_rt2")]] kernel kernel_mul_mv_mma_swiglu_t kernel_mul_mv_mma_swiglu_q45_K<2, 2, 5>;

template [[host_name("kernel_mul_mv_mma_swiglu_q6_K_f32_nt1_rt1")]] kernel kernel_mul_mv_mma_swiglu_t kernel_mul_mv_mma_swiglu_q6_K<1, 1>;
template [[host_name("kernel_mul_mv_mma_swiglu_q6_K_f32_nt2_rt1")]] kernel kernel_mul_mv_mma_swiglu_t kernel_mul_mv_mma_swiglu_q6_K<2, 1>;
template [[host_name("kernel_mul_mv_mma_swiglu_q6_K_f32_nt1_rt2")]] kernel kernel_mul_mv_mma_swiglu_t kernel_mul_mv_mma_swiglu_q6_K<1, 2>;
template [[host_name("kernel_mul_mv_mma_swiglu_q6_K_f32_nt2_rt2")]] kernel kernel_mul_mv_mma_swiglu_t kernel_mul_mv_mma_swiglu_q6_K<2, 2>;

// ---- MUL_MAT_GATED_ADD (down_shexp + 1-row shared_gate + sigmoid + mul + add) ----

inline float mul_mv_compute_gate_scalar(
        device const char * w_gate,
        device const float * xg,
        int32_t ne_g0,
        int32_t wg_type,
        ushort tiisg) {
    float sum = 0.0f;
    if (wg_type == 0) {
        device const float4 * w4 = (device const float4 *) w_gate;
        device const float4 * x4 = (device const float4 *) xg;
        const int n4 = ne_g0 / 4;
        for (int i = tiisg; i < n4; i += 32) {
            sum += dot(w4[i], x4[i]);
        }
    } else if (wg_type == 1) {
        device const half4  * w4 = (device const half4  *) w_gate;
        device const float4 * x4 = (device const float4 *) xg;
        const int n4 = ne_g0 / 4;
        for (int i = tiisg; i < n4; i += 32) {
            sum += dot(float4(w4[i]), x4[i]);
        }
    } else {
        const int nb = ne_g0 / 256;
        const short p  = tiisg >> 3;
        const short hb = tiisg >> 4;
        const short ph = (tiisg >> 3) & 1;
        const short il = tiisg & 7;
        const int off0 = (wg_type == 6) ? (128*hb + 32*ph + 4*il) : (64*p + 4*il);
        const int off1 = (wg_type == 6) ? (128*hb + 64 + 32*ph + 4*il) : (64*p + 32 + 4*il);
        for (int ib = 0; ib < nb; ++ib) {
            const float4 y0 = *(device const float4 *) (xg + 256*ib + off0);
            const float4 y1 = *(device const float4 *) (xg + 256*ib + off1);
            if (wg_type == 4) {
                sum += mul_mv1_dot_q4_K((device const block_q4_K *) w_gate + ib, y0, y1, p, il);
            } else if (wg_type == 5) {
                sum += mul_mv1_dot_q5_K((device const block_q5_K *) w_gate + ib, y0, y1, p, il);
            } else {
                sum += mul_mv1_dot_q6_K((device const block_q6_K *) w_gate + ib, y0, y1, hb, ph, il);
            }
        }
    }
    const float g = simd_sum(sum);
    return 1.0f / (1.0f + exp(-g));
}

template<short NT, short RT>
inline void mul_mv_mma_gated_store(
        thread float (&acc)[RT][NT][2],
        constant ggml_metal_kargs_mul_mv_gated & args,
        device       char * dst,
        threadgroup  float * red,
        threadgroup  const float * sg_buf,
        int i01, int i11, short fm, short fn, ushort tiisg, ushort sgitg) {
    const short NSG = FC_mul_mv_mma_nsg;

    if (NSG == 1) {
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            const int r1_0 = i11 + 8*rt + fn;
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const int r0 = i01 + 8*t + fm;
                if (r0 < args.ne01) {
                    if (r1_0 < args.ne11) {
                        *((device float *) (dst + (uint64_t) r1_0 * args.nbd1) + r0) = sg_buf[r1_0 - i11] * acc[rt][t][0];
                    }
                    if (r1_0 + 1 < args.ne11) {
                        *((device float *) (dst + (uint64_t) (r1_0 + 1) * args.nbd1) + r0) = sg_buf[r1_0 + 1 - i11] * acc[rt][t][1];
                    }
                }
            }
        }
        return;
    }

    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            red[((sgitg*RT + rt)*NT + t)*64 + 2*tiisg + 0] = acc[rt][t][0];
            red[((sgitg*RT + rt)*NT + t)*64 + 2*tiisg + 1] = acc[rt][t][1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short idx = sgitg*32 + tiisg; idx < RT*NT*64; idx += NSG*32) {
        float sum = 0.0f;
        for (short sg = 0; sg < NSG; ++sg) {
            sum += red[sg*(RT*NT*64) + idx];
        }

        const short rt = idx / (NT*64);
        const short t  = (idx / 64) % NT;
        const short l  = (idx % 64) / 2;
        const short e  = idx % 2;

        const int r0 = i01 + 8*t  + mul_mv_mma_lane_fm(l);
        const int r1 = i11 + 8*rt + mul_mv_mma_lane_fn(l) + e;
        if (r0 < args.ne01 && r1 < args.ne11) {
            *((device float *) (dst + (uint64_t) r1 * args.nbd1) + r0) = sg_buf[r1 - i11] * sum;
        }
    }
}

template<short NT, short RT, int QKIND>
kernel void kernel_mul_mv_mma_gated_q45_K(
        constant ggml_metal_kargs_mul_mv_gated & args,
        device const char * src0,
        device const char * src1,
        device const char * w_gate,
        device const char * x_gate,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;

    const short fm  = mul_mv_mma_lane_fm(tiisg);
    const short fn  = mul_mv_mma_lane_fn(tiisg);
    const int   i01 = (int) tgpig.x * (8*NT);
    const int   i11 = (int) tgpig.y * (8*RT);

    threadgroup float * red    = (threadgroup float *) shmem;
    threadgroup float * sg_buf = red + (int) NSG * RT * NT * 64;

    const int n_tok = min((int) (8*RT), args.ne11 - i11);
    for (int rt_tok = sgitg; rt_tok < n_tok; rt_tok += NSG) {
        const float sg = mul_mv_compute_gate_scalar(
            w_gate, (device const float *) (x_gate + (uint64_t) (i11 + rt_tok) * args.nbg11),
            args.ne_g0, args.wg_type, tiisg);
        if (tiisg == 0) {
            sg_buf[rt_tok] = sg;
        }
    }

    device const block_q4_K * x4[NT];
    device const block_q5_K * x5[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        const int r = min(i01 + 8*t + fm, args.ne01 - 1);
        device const char * rp = src0 + (uint64_t) r * args.nb01;
        x4[t] = (device const block_q4_K *) rp;
        x5[t] = (device const block_q5_K *) rp;
    }

    device const float2 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            const int r1 = min(i11 + 8*rt + fn + e, args.ne11 - 1);
            y[rt][e] = (device const float2 *) ((device const float *) (src1 + (uint64_t) r1 * args.nb11) + 8*(fm/2) + 2*(fm%2));
        }
    }

    float acc[RT][NT][2] = {};
    const int np = FC_mul_mv_mma_ne00 / 64;

    for (int ip = sgitg; ip < np; ip += NSG) {
        uint2  qc[NT];
        uint2  hsc[NT];
        half2  dmc[NT];
        uchar4 smc[NT];
        float2 xsc[RT][2][2][2];

        if (QKIND == 5) {
            load_mma_q5_K_a<NT>(x5, ip, fn, qc, hsc, dmc, smc);
        } else {
            load_mma_q4_K_a<NT>(x4, ip, fn, qc, dmc, smc);
        }
        load_mma_q45_K_b<RT>(y, ip, xsc);

        FOR_UNROLL (short hh = 0; hh < 2; ++hh) {
            float c[RT][2];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                FOR_UNROLL (short e = 0; e < 2; ++e) {
                    const float2 v0 = xsc[rt][e][hh][0];
                    const float2 v1 = xsc[rt][e][hh][1];
                    float u = v0.x + v0.y + v1.x + v1.y;
                    u += simd_shuffle_xor(u, 2);
                    u += simd_shuffle_xor(u, 4);
                    u += simd_shuffle_xor(u, 16);
                    c[rt][e] = u;
                }
            }

            simdgroup_float8x8 mp[RT][NT];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                FOR_UNROLL (short t = 0; t < NT; ++t) {
                    mp[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                }
            }

            FOR_UNROLL (short s = 0; s < 4; ++s) {
                simdgroup_float8x8 mb[RT];
                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    const float2 v0 = xsc[rt][0][hh][s/2];
                    const float2 v1 = xsc[rt][1][hh][s/2];
                    mb[rt].thread_elements()[0] = s % 2 == 0 ? v0.x : v0.y;
                    mb[rt].thread_elements()[1] = s % 2 == 0 ? v1.x : v1.y;
                }

                FOR_UNROLL (short t = 0; t < NT; ++t) {
                    const half2 h = (QKIND == 5)
                        ? mul_mv_mma_q5_K_frag_s(qc[t], hsc[t], hh, s)
                        : mul_mv_mma_q4_K_frag_s(qc[t], hh, s);
                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = h.x;
                    ma.thread_elements()[1] = h.y;

                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        simdgroup_multiply_accumulate(mp[rt][t], ma, mb[rt], mp[rt][t]);
                    }
                }
            }

            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const float2 dmf = float2(dmc[t]);
                const float  dsc = dmf.x * 64.0f * float(hh == 0 ? smc[t].x : smc[t].z);
                const float  dmn = dmf.y * float(hh == 0 ? smc[t].y : smc[t].w);

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    acc[rt][t][0] = fma(dsc, mp[rt][t].thread_elements()[0] - c[rt][0], fma(-dmn, c[rt][0], acc[rt][t][0]));
                    acc[rt][t][1] = fma(dsc, mp[rt][t].thread_elements()[1] - c[rt][1], fma(-dmn, c[rt][1], acc[rt][t][1]));
                }
            }
        }
    }

    if (NSG == 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    mul_mv_mma_gated_store<NT, RT>(acc, args, dst, red, sg_buf, i01, i11, fm, fn, tiisg, sgitg);
}

template<short NT, short RT>
kernel void kernel_mul_mv_mma_gated_q6_K(
        constant ggml_metal_kargs_mul_mv_gated & args,
        device const char * src0,
        device const char * src1,
        device const char * w_gate,
        device const char * x_gate,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;

    const short fm  = mul_mv_mma_lane_fm(tiisg);
    const short fn  = mul_mv_mma_lane_fn(tiisg);
    const int   i01 = (int) tgpig.x * (8*NT);
    const int   i11 = (int) tgpig.y * (8*RT);

    threadgroup float * red    = (threadgroup float *) shmem;
    threadgroup float * sg_buf = red + (int) NSG * RT * NT * 64;

    const int n_tok = min((int) (8*RT), args.ne11 - i11);
    for (int rt_tok = sgitg; rt_tok < n_tok; rt_tok += NSG) {
        const float sg = mul_mv_compute_gate_scalar(
            w_gate, (device const float *) (x_gate + (uint64_t) (i11 + rt_tok) * args.nbg11),
            args.ne_g0, args.wg_type, tiisg);
        if (tiisg == 0) {
            sg_buf[rt_tok] = sg;
        }
    }

    device const block_q6_K * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        const int r = min(i01 + 8*t + fm, args.ne01 - 1);
        x[t] = (device const block_q6_K *) (src0 + (uint64_t) r * args.nb01);
    }

    device const float2 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            const int r1 = min(i11 + 8*rt + fn + e, args.ne11 - 1);
            y[rt][e] = (device const float2 *) ((device const float *) (src1 + (uint64_t) r1 * args.nb11) + 8*(fm/2) + 2*(fm%2));
        }
    }

    float acc[RT][NT][2] = {};
    const int   nh   = FC_mul_mv_mma_ne00 / 128;
    const short sb   = fn / 4;
    const short uoff = 2 * fn;

    for (int ih = sgitg; ih < nh; ih += NSG) {
        ushort4 qhc[NT];
        half    dc[NT];

        load_mma_q6_K_a_hb<NT>(x, ih, uoff, qhc, dc);

        simdgroup_float8x8 mp[RT][NT];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                mp[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }
        }

        FOR_UNROLL (short ph = 0; ph < 2; ++ph) {
            ushort4 qlc[NT];
            half2   scc[NT];
            float2  b0c[2][RT][2];
            float2  b1c[2][RT][2];

            load_mma_q6_K_a_ql_sc<NT>(x, ih, ph, uoff, sb, qlc, scc);
            load_mma_q6_K_b<RT>(y, 2 * ih + ph, b0c, b1c);

            FOR_UNROLL (short hh = 0; hh < 2; ++hh) {
                FOR_UNROLL (short s = 0; s < 4; ++s) {
                    simdgroup_float8x8 mb[RT];
                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        const float2 v0 = (s >= 2) ? b1c[hh][rt][0] : b0c[hh][rt][0];
                        const float2 v1 = (s >= 2) ? b1c[hh][rt][1] : b0c[hh][rt][1];
                        mb[rt].thread_elements()[0] = (s % 2 != 0) ? v0.y : v0.x;
                        mb[rt].thread_elements()[1] = (s % 2 != 0) ? v1.y : v1.x;
                    }

                    FOR_UNROLL (short t = 0; t < NT; ++t) {
                        const ushort4 qh_s = (ph == 0) ? qhc[t] : (qhc[t] >> 2);
                        const half2 h = mul_mv_mma_q6_K_frag_s(qlc[t], qh_s, hh == 0 ? scc[t].x : scc[t].y, s, hh);
                        simdgroup_half8x8 ma;
                        ma.thread_elements()[0] = h.x;
                        ma.thread_elements()[1] = h.y;

                        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                            simdgroup_multiply_accumulate(mp[rt][t], ma, mb[rt], mp[rt][t]);
                        }
                    }
                }
            }
        }

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            const float df = (float) dc[t] * 64.0f;
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                acc[rt][t][0] = fma(df, mp[rt][t].thread_elements()[0], acc[rt][t][0]);
                acc[rt][t][1] = fma(df, mp[rt][t].thread_elements()[1], acc[rt][t][1]);
            }
        }
    }

    if (NSG == 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    mul_mv_mma_gated_store<NT, RT>(acc, args, dst, red, sg_buf, i01, i11, fm, fn, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_mma_gated_q45_K<2, 1, 4>) kernel_mul_mv_mma_gated_t;
template [[host_name("kernel_mul_mv_mma_gated_q4_K_f32_nt2_rt1")]] kernel kernel_mul_mv_mma_gated_t kernel_mul_mv_mma_gated_q45_K<2, 1, 4>;
template [[host_name("kernel_mul_mv_mma_gated_q4_K_f32_nt4_rt1")]] kernel kernel_mul_mv_mma_gated_t kernel_mul_mv_mma_gated_q45_K<4, 1, 4>;
template [[host_name("kernel_mul_mv_mma_gated_q4_K_f32_nt2_rt2")]] kernel kernel_mul_mv_mma_gated_t kernel_mul_mv_mma_gated_q45_K<2, 2, 4>;
template [[host_name("kernel_mul_mv_mma_gated_q4_K_f32_nt4_rt2")]] kernel kernel_mul_mv_mma_gated_t kernel_mul_mv_mma_gated_q45_K<4, 2, 4>;

template [[host_name("kernel_mul_mv_mma_gated_q5_K_f32_nt2_rt1")]] kernel kernel_mul_mv_mma_gated_t kernel_mul_mv_mma_gated_q45_K<2, 1, 5>;
template [[host_name("kernel_mul_mv_mma_gated_q5_K_f32_nt4_rt1")]] kernel kernel_mul_mv_mma_gated_t kernel_mul_mv_mma_gated_q45_K<4, 1, 5>;
template [[host_name("kernel_mul_mv_mma_gated_q5_K_f32_nt2_rt2")]] kernel kernel_mul_mv_mma_gated_t kernel_mul_mv_mma_gated_q45_K<2, 2, 5>;
template [[host_name("kernel_mul_mv_mma_gated_q5_K_f32_nt4_rt2")]] kernel kernel_mul_mv_mma_gated_t kernel_mul_mv_mma_gated_q45_K<4, 2, 5>;

template [[host_name("kernel_mul_mv_mma_gated_q6_K_f32_nt2_rt1")]] kernel kernel_mul_mv_mma_gated_t kernel_mul_mv_mma_gated_q6_K<2, 1>;
template [[host_name("kernel_mul_mv_mma_gated_q6_K_f32_nt4_rt1")]] kernel kernel_mul_mv_mma_gated_t kernel_mul_mv_mma_gated_q6_K<4, 1>;
template [[host_name("kernel_mul_mv_mma_gated_q6_K_f32_nt2_rt2")]] kernel kernel_mul_mv_mma_gated_t kernel_mul_mv_mma_gated_q6_K<2, 2>;
template [[host_name("kernel_mul_mv_mma_gated_q6_K_f32_nt4_rt2")]] kernel kernel_mul_mv_mma_gated_t kernel_mul_mv_mma_gated_q6_K<4, 2>;
