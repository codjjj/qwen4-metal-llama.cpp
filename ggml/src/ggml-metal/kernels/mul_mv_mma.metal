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

// q5_K scale and min of sub-block j from the 12 packed bytes, held as 3 words
inline float2 mul_mv_mma_q5_K_scale_min(thread const uint * w, short j) {
    if (j < 4) {
        return float2((w[0] >> 8*j) & 63, (w[1] >> 8*j) & 63);
    }
    const short k = 8*(j - 4);
    return float2(((w[2] >> k) & 0xF) | (((w[0] >> (k + 6)) & 3) << 4), ((w[2] >> (k + 4)) & 0xF) | (((w[1] >> (k + 6)) & 3) << 4));
}

// the A fragments of one qs/qh word: lo holds the 5-bit quants q of the low-nibble sub-block of a pair, hi holds 16*q of the high-nibble sub-block.
// step e0 takes bytes 0 and 2 of the word, step e1 takes bytes 1 and 3; hs holds the qh bits of the pair.
inline void mul_mv_mma_q5_K_frags(uint q, uint hs, thread half2 * lo, thread half2 * hi) {
    const ushort2 qw = as_type<ushort2>(q);
    const ushort2 hw = as_type<ushort2>(hs);

    lo[0] = mul_mv_mma_1024_plus((qw        & 0x000F) | ((hw << 4) & 0x0010)) - mma_f16_1024;
    lo[1] = mul_mv_mma_1024_plus(((qw >> 8) & 0x000F) | ((hw >> 4) & 0x0010)) - mma_f16_1024;
    hi[0] = mul_mv_mma_1024_plus((qw        & 0x00F0) | ((hw << 7) & 0x0100)) - mma_f16_1024;
    hi[1] = mul_mv_mma_1024_plus(((qw >> 8) & 0x00F0) | ((hw >> 1) & 0x0100)) - mma_f16_1024;
}

// few-row mat-mat for q5_K over full 256-weight super-blocks (k_step = 256):
// zero double-buffering register spill (high Apple7 occupancy), reads qh/scales/dm once per super-block.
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

    constexpr float hi_scale = 1.0f/16;

    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, tgpig, tiisg);

    device const block_q5_K * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const block_q5_K *) mul_mv_mma_src0_row(tile, args, src0, t);
    }

    // B lane k = fm holds src1 values b, b + 1, b + 4, b + 5 of each sub-block, b = 8*(k/2) + 2*(k%2)
    device const float2 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float2 *) (mul_mv_mma_src1_row(tile, args, src1, rt, e) + 8*(tile.fm/2) + 2*(tile.fm%2));
        }
    }

    float acc[RT][NT][2] = {};

    const int nb = FC_mul_mv_mma_ne00 / QK_K;

    for (int ib = sgitg; ib < nb; ib += NSG) {
        for (short p = 0; p < 4; ++p) {
            const int ip = 4*ib + p;

            float2 xs[RT][2][2][2];
            float  c[RT][2][2];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                FOR_UNROLL (short e = 0; e < 2; ++e) {
                    FOR_UNROLL (short h = 0; h < 2; ++h) {
                        const float2 v0 = y[rt][e][ip*32 + h*16 + 0];
                        const float2 v1 = y[rt][e][ip*32 + h*16 + 2];
                        xs[rt][e][h][0] = v0;
                        xs[rt][e][h][1] = v1;
                        float u = v0.x + v0.y + v1.x + v1.y;
                        u += simd_shuffle_xor(u, 2);
                        u += simd_shuffle_xor(u, 4);
                        u += simd_shuffle_xor(u, 16);
                        c[rt][e][h] = u;
                    }
                }
            }

            FOR_UNROLL (short t = 0; t < NT; ++t) {
                device const block_q5_K * xb = x[t] + ib;
                device const uint * sp = (device const uint *) xb->scales;
                const uint sc[3] = { sp[0], sp[1], sp[2] };
                const float2 dm  = float2(xb->dm);
                const float2 sm0 = mul_mv_mma_q5_K_scale_min(sc, 2*p + 0);
                const float2 sm1 = mul_mv_mma_q5_K_scale_min(sc, 2*p + 1);

                const uint2 q = *((device const uint2 *) (xb->qs + 32*p) + tile.fn/2);
                const uint2 h = *((device const uint2 *) xb->qh + tile.fn/2);

                half2 a[2][2][2];
                mul_mv_mma_q5_K_frags(q.x, h.x >> 2*p, a[0][0], a[1][0]);
                mul_mv_mma_q5_K_frags(q.y, h.y >> 2*p, a[0][1], a[1][1]);

                FOR_UNROLL (short hh = 0; hh < 2; ++hh) {
                    simdgroup_float8x8 mp[RT];
                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        mp[rt] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                    }

                    FOR_UNROLL (short s = 0; s < 4; ++s) {
                        simdgroup_half8x8 ma;
                        ma.thread_elements()[0] = a[hh][s/2][s%2].x;
                        ma.thread_elements()[1] = a[hh][s/2][s%2].y;

                        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                            simdgroup_float8x8 mb;
                            mb.thread_elements()[0] = s % 2 == 0 ? xs[rt][0][hh][s/2].x : xs[rt][0][hh][s/2].y;
                            mb.thread_elements()[1] = s % 2 == 0 ? xs[rt][1][hh][s/2].x : xs[rt][1][hh][s/2].y;

                            simdgroup_multiply_accumulate(mp[rt], ma, mb, mp[rt]);
                        }
                    }

                    const float2 smh = hh == 0 ? sm0 : sm1;
                    const float  dsc = dm.x*smh.x*(hh == 0 ? 1.0f : hi_scale);
                    const float  dmn = dm.y*smh.y;

                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        acc[rt][t][0] = fma(dsc, mp[rt].thread_elements()[0], fma(-dmn, c[rt][0][hh], acc[rt][t][0]));
                        acc[rt][t][1] = fma(dsc, mp[rt].thread_elements()[1], fma(-dmn, c[rt][1][hh], acc[rt][t][1]));
                    }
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

// A fragments for q4_K: lo holds 4-bit low nibbles, hi holds 16*q of high nibbles (identical to q5_K without qh).
inline void mul_mv_mma_q4_K_frags(uint q, thread half2 * lo, thread half2 * hi) {
    const ushort2 qw = as_type<ushort2>(q);

    lo[0] = mul_mv_mma_1024_plus(qw        & 0x000F) - mma_f16_1024;
    lo[1] = mul_mv_mma_1024_plus((qw >> 8) & 0x000F) - mma_f16_1024;
    hi[0] = mul_mv_mma_1024_plus(qw        & 0x00F0) - mma_f16_1024;
    hi[1] = mul_mv_mma_1024_plus((qw >> 8) & 0x00F0) - mma_f16_1024;
}

// few-row mat-mat for q4_K over full 256-weight super-blocks (k_step = 256) using simdgroup_half8x8.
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

    constexpr float hi_scale = 1.0f/16;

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

    const int nb = FC_mul_mv_mma_ne00 / QK_K;

    for (int ib = sgitg; ib < nb; ib += NSG) {
        for (short p = 0; p < 4; ++p) {
            const int ip = 4*ib + p;

            float2 xs[RT][2][2][2];
            float  c[RT][2][2];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                FOR_UNROLL (short e = 0; e < 2; ++e) {
                    FOR_UNROLL (short h = 0; h < 2; ++h) {
                        const float2 v0 = y[rt][e][ip*32 + h*16 + 0];
                        const float2 v1 = y[rt][e][ip*32 + h*16 + 2];
                        xs[rt][e][h][0] = v0;
                        xs[rt][e][h][1] = v1;
                        float u = v0.x + v0.y + v1.x + v1.y;
                        u += simd_shuffle_xor(u, 2);
                        u += simd_shuffle_xor(u, 4);
                        u += simd_shuffle_xor(u, 16);
                        c[rt][e][h] = u;
                    }
                }
            }

            FOR_UNROLL (short t = 0; t < NT; ++t) {
                device const block_q4_K * xb = x[t] + ib;
                device const uint * sp = (device const uint *) xb->scales;
                const uint sc[3] = { sp[0], sp[1], sp[2] };
                const float2 dm  = float2(xb->dm);
                const float2 sm0 = mul_mv_mma_q5_K_scale_min(sc, 2*p + 0);
                const float2 sm1 = mul_mv_mma_q5_K_scale_min(sc, 2*p + 1);

                const uint2 q = *((device const uint2 *) (xb->qs + 32*p) + tile.fn/2);

                half2 a[2][2][2];
                mul_mv_mma_q4_K_frags(q.x, a[0][0], a[1][0]);
                mul_mv_mma_q4_K_frags(q.y, a[0][1], a[1][1]);

                FOR_UNROLL (short hh = 0; hh < 2; ++hh) {
                    simdgroup_float8x8 mp[RT];
                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        mp[rt] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                    }

                    FOR_UNROLL (short s = 0; s < 4; ++s) {
                        simdgroup_half8x8 ma;
                        ma.thread_elements()[0] = a[hh][s/2][s%2].x;
                        ma.thread_elements()[1] = a[hh][s/2][s%2].y;

                        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                            simdgroup_float8x8 mb;
                            mb.thread_elements()[0] = s % 2 == 0 ? xs[rt][0][hh][s/2].x : xs[rt][0][hh][s/2].y;
                            mb.thread_elements()[1] = s % 2 == 0 ? xs[rt][1][hh][s/2].x : xs[rt][1][hh][s/2].y;

                            simdgroup_multiply_accumulate(mp[rt], ma, mb, mp[rt]);
                        }
                    }

                    const float2 smh = hh == 0 ? sm0 : sm1;
                    const float  dsc = dm.x*smh.x*(hh == 0 ? 1.0f : hi_scale);
                    const float  dmn = dm.y*smh.y;

                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        acc[rt][t][0] = fma(dsc, mp[rt].thread_elements()[0], fma(-dmn, c[rt][0][hh], acc[rt][t][0]));
                        acc[rt][t][1] = fma(dsc, mp[rt].thread_elements()[1], fma(-dmn, c[rt][1][hh], acc[rt][t][1]));
                    }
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

// Extract half2 (q6 - 32) * sc for step s in 0..3 from ushort4 ql and ushort4 qh.
// grp: 0 (ql lo, qh bits 0..1), 1 (ql lo, qh bits 2..3), 2 (ql hi, qh bits 4..5), 3 (ql hi, qh bits 6..7)
inline half2 mul_mv_mma_q6_K_frag(ushort4 ql, ushort4 qh, half sc, short s, short grp) {
    const ushort2 lw = (s < 2) ? ql.xy : ql.zw;
    const ushort2 hw = (s < 2) ? qh.xy : qh.zw;
    const ushort2 lb = (s % 2 == 0) ? lw : (lw >> 8);
    const ushort2 hb = (s % 2 == 0) ? hw : (hw >> 8);

    ushort2 q6;
    if (grp == 0) {
        q6 = (lb & 0x000F) | ((hb & 0x0003) << 4);
    } else if (grp == 1) {
        q6 = (lb & 0x000F) | ((hb & 0x000C) << 2);
    } else if (grp == 2) {
        q6 = ((lb >> 4) & 0x000F) | (hb & 0x0030);
    } else {
        q6 = ((lb >> 4) & 0x000F) | ((hb & 0x00C0) >> 2);
    }
    return (mul_mv_mma_1024_plus(q6) - (mma_f16_1024 + 32.0h)) * sc;
}

// few-row mat-mat for q6_K using simdgroup_half8x8 x simdgroup_float8x8 over 128-weight half-blocks (k_step = 128).
// Each lane holds 8 contiguous bytes (ushort4) of ql/qh in one 16-weight sub-block (sb = fn/4),
// accumulating all 4 groups into a single fp32 simdgroup matrix before one fma with super-block d.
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
    const short sb   = tile.fn / 4; // 0 for fn=0,2 (weights 0..15); 1 for fn=4,6 (weights 16..31)
    const short uoff = 2 * tile.fn; // ushort offset: 0, 4, 8, 12

    for (int ih = sgitg; ih < nh; ih += NSG) {
        const int   ib = ih / 2;
        const short ip = ih % 2;

        // Preload B for all 4 groups once across all NT rows
        float2 b0[4][RT][2];
        float2 b1[4][RT][2];
        FOR_UNROLL (short g = 0; g < 4; ++g) {
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                FOR_UNROLL (short e = 0; e < 2; ++e) {
                    b0[g][rt][e] = y[rt][e][ih*64 + g*16 + 0];
                    b1[g][rt][e] = y[rt][e][ih*64 + g*16 + 2];
                }
            }
        }

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            device const block_q6_K * xb = x[t] + ib;
            device const ushort * p_qh = (device const ushort *)(xb->qh + 32*ip) + uoff;
            const ushort4 qh = ushort4(p_qh[0], p_qh[1], p_qh[2], p_qh[3]);

            device const int8_t * p_sc = xb->scales + 8*ip + sb;
            const half sc0 = (half) p_sc[0];
            const half sc1 = (half) p_sc[2];
            const half sc2 = (half) p_sc[4];
            const half sc3 = (half) p_sc[6];
            const float d  = (float) xb->d;

            simdgroup_float8x8 mp[RT];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                mp[rt] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }

            // Phase 1: ql0 -> groups g=0 (lo) and g=2 (hi)
            {
                device const ushort * p_ql0 = (device const ushort *)(xb->ql + 64*ip) + uoff;
                const ushort4 ql0 = ushort4(p_ql0[0], p_ql0[1], p_ql0[2], p_ql0[3]);

                FOR_UNROLL (short s = 0; s < 4; ++s) {
                    const half2 h0 = mul_mv_mma_q6_K_frag(ql0, qh, sc0, s, 0);
                    simdgroup_half8x8 ma0;
                    ma0.thread_elements()[0] = h0.x;
                    ma0.thread_elements()[1] = h0.y;
                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        const float2 v0 = (s >= 2) ? b1[0][rt][0] : b0[0][rt][0];
                        const float2 v1 = (s >= 2) ? b1[0][rt][1] : b0[0][rt][1];
                        simdgroup_float8x8 mb;
                        mb.thread_elements()[0] = (s % 2 != 0) ? v0.y : v0.x;
                        mb.thread_elements()[1] = (s % 2 != 0) ? v1.y : v1.x;
                        simdgroup_multiply_accumulate(mp[rt], ma0, mb, mp[rt]);
                    }

                    const half2 h2 = mul_mv_mma_q6_K_frag(ql0, qh, sc2, s, 2);
                    simdgroup_half8x8 ma2;
                    ma2.thread_elements()[0] = h2.x;
                    ma2.thread_elements()[1] = h2.y;
                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        const float2 v0 = (s >= 2) ? b1[2][rt][0] : b0[2][rt][0];
                        const float2 v1 = (s >= 2) ? b1[2][rt][1] : b0[2][rt][1];
                        simdgroup_float8x8 mb;
                        mb.thread_elements()[0] = (s % 2 != 0) ? v0.y : v0.x;
                        mb.thread_elements()[1] = (s % 2 != 0) ? v1.y : v1.x;
                        simdgroup_multiply_accumulate(mp[rt], ma2, mb, mp[rt]);
                    }
                }
            }

            // Phase 2: ql1 -> groups g=1 (lo) and g=3 (hi)
            {
                device const ushort * p_ql1 = (device const ushort *)(xb->ql + 64*ip + 32) + uoff;
                const ushort4 ql1 = ushort4(p_ql1[0], p_ql1[1], p_ql1[2], p_ql1[3]);

                FOR_UNROLL (short s = 0; s < 4; ++s) {
                    const half2 h1 = mul_mv_mma_q6_K_frag(ql1, qh, sc1, s, 1);
                    simdgroup_half8x8 ma1;
                    ma1.thread_elements()[0] = h1.x;
                    ma1.thread_elements()[1] = h1.y;
                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        const float2 v0 = (s >= 2) ? b1[1][rt][0] : b0[1][rt][0];
                        const float2 v1 = (s >= 2) ? b1[1][rt][1] : b0[1][rt][1];
                        simdgroup_float8x8 mb;
                        mb.thread_elements()[0] = (s % 2 != 0) ? v0.y : v0.x;
                        mb.thread_elements()[1] = (s % 2 != 0) ? v1.y : v1.x;
                        simdgroup_multiply_accumulate(mp[rt], ma1, mb, mp[rt]);
                    }

                    const half2 h3 = mul_mv_mma_q6_K_frag(ql1, qh, sc3, s, 3);
                    simdgroup_half8x8 ma3;
                    ma3.thread_elements()[0] = h3.x;
                    ma3.thread_elements()[1] = h3.y;
                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        const float2 v0 = (s >= 2) ? b1[3][rt][0] : b0[3][rt][0];
                        const float2 v1 = (s >= 2) ? b1[3][rt][1] : b0[3][rt][1];
                        simdgroup_float8x8 mb;
                        mb.thread_elements()[0] = (s % 2 != 0) ? v0.y : v0.x;
                        mb.thread_elements()[1] = (s % 2 != 0) ? v1.y : v1.x;
                        simdgroup_multiply_accumulate(mp[rt], ma3, mb, mp[rt]);
                    }
                }
            }

            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                acc[rt][t][0] = fma(d, mp[rt].thread_elements()[0], acc[rt][t][0]);
                acc[rt][t][1] = fma(d, mp[rt].thread_elements()[1], acc[rt][t][1]);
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
