#include "common.h"
#include "dequantize.h"

constant bool    FC_mul_mm_bc_inp       [[function_constant(FC_MUL_MM + 0)]];
constant bool    FC_mul_mm_bc_out       [[function_constant(FC_MUL_MM + 1)]];
constant short   FC_mul_mm_ne12         [[function_constant(FC_MUL_MM + 2)]];
constant short   FC_mul_mm_ne13         [[function_constant(FC_MUL_MM + 3)]];
constant short   FC_mul_mm_r2           [[function_constant(FC_MUL_MM + 4)]];
constant short   FC_mul_mm_r3           [[function_constant(FC_MUL_MM + 5)]];
constant int32_t FC_mul_mm_id_map0_ne02   [[function_constant(FC_MUL_MM + 7)]];
constant bool    FC_mul_mm_id_map0_hybrid [[function_constant(FC_MUL_MM + 8)]];

template<
    typename S0, typename block_q, short nl,
    void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<S0>::type &),
    typename T0, typename T1>
struct mul_mm_dequant {
    static inline void apply(device const block_q * x, short il, thread typename value_type_4x4<S0>::type & reg, threadgroup const half * lut) {
        dequantize_func(x, il, reg);
    }
};

template<short nl, void (*dequantize_func)(device const block_f8_e4m3 *, short, thread half4x4 &), typename T0, typename T1>
struct mul_mm_dequant<half, block_f8_e4m3, nl, dequantize_func, T0, T1> {
    static inline void apply(device const block_f8_e4m3 * x, short il, thread half4x4 & reg, threadgroup const half * lut) {
        device const uint8_t * q = x->qs + 16*il;
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                reg[i][j] = lut[q[4*i + j]];
            }
        }
    }
};

// each block_q contains 16*nl weights

template<
    typename S0, typename S1,
    typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<S0>::type &),
    typename T0, typename T1>
kernel void kernel_mul_mm(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    using S0_4x4 = typename value_type_4x4<S0>::type;
    using S0_8x8 = typename value_type_8x8<S0>::type;
    using S1_2x4 = typename value_type_2x4<S1>::type;
    using S1_8x8 = typename value_type_8x8<S1>::type;
    using T0_4x4 = typename value_type_4x4<T0>::type;
    using T1_2x4 = typename value_type_2x4<T1>::type;

    constexpr int NR0 = 64;
    constexpr int NR1 = 32;

    constexpr int NK  = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;

    threadgroup S0 * sa = (threadgroup S0 *)(shmem);
    threadgroup S1 * sb = (threadgroup S1 *)(shmem + NR0*NK*sizeof(S0));

    constexpr bool use_lut = is_same<S0, half>::value && is_same<block_q, block_f8_e4m3>::value;

    const size_t smem_lut = FC_mul_mm_bc_out ? 8192 : (NR0*NK*sizeof(S0) + NR1*NK*sizeof(S1));
    threadgroup half * lut = (threadgroup half *)(shmem + smem_lut);

    if (use_lut) {
        for (int i = tiitg; i < 256; i += 128) {
            lut[i] = (half) f8_e4m3_to_fp32(i);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int im = tgpig.z;
    const int r0 = tgpig.y*NR0;
    const int r1 = tgpig.x*NR1;

    // if this block is of 64x32 shape or smaller
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = (args.ne1 - r1 < NR1) ? (args.ne1 - r1) : NR1;

    // a thread shouldn't load data outside of the matrix
    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1; // 0 .. 63
    const short lr1 = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1; // 0 .. 31

    const short il0 = (tiitg % NL0);

    short il = il0;

    const int i12 = im % FC_mul_mm_ne12;
    const int i13 = im / FC_mul_mm_ne12;

    const uint64_t offset0 = (i12/FC_mul_mm_r2)*args.nb02 + (i13/FC_mul_mm_r3)*args.nb03;
    const short    offset1 = il0/nl;

    device const block_q * x = (device const block_q *)(src0 + args.nb01*(r0 + lr0) + offset0) + offset1;

    const short iy = 8*(tiitg % NL1);

    device const T1 * y = (device const T1 *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*(r1 + lr1)
        + args.nb10*iy);

    S0_8x8 ma[4];
    S1_8x8 mb[2];

    simdgroup_float8x8 mc[8];

    for (short i = 0; i < 8; i++){
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        // load data and store to threadgroup memory
        if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // no need for dequantization
            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

              //const short lx = i%8;
              //const short ly = (tiitg/NL0)%8;
                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                *(sa + 64*ib + 8*ly + lx) = loop_k + 16*il + i < args.ne00 ? (S0) *((device T0 *) x + i) : 0;
            }
        } else {
            S0_4x4 temp_a;
            mul_mm_dequant<S0, block_q, nl, dequantize_func, T0, T1>::apply(x, il, temp_a, lut);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

              //const short lx = i%8;
              //const short ly = (tiitg/NL0)%8;
                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                // NOTE: this is massively slower.. WTF?
                //sa[64*ib + 8*ly + lx] = temp_a[i/4][i%4];

                *(sa + 64*ib + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }

        if (FC_mul_mm_bc_inp) {
            for (short i = 0; i < 8; ++i) {
                const short sx = (tiitg%NL1);
                const short sy = (tiitg/NL1)/8;

                const short lx = i;
                const short ly = (tiitg/NL1)%8;
              //const short lx = (tiitg/NL1)%8;
              //const short ly = i;

                const short ib = 4*sx + sy;

                *(sb + 64*ib + 8*ly + lx) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) y + i) : 0;
            }
        } else {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;

          //const short dx = sx;
          //const short dy = sy;

            const short ly = (tiitg/NL1)%8;

            const short ib = 4*sx + sy;

            *(threadgroup S1_2x4 *)(sb + 64*ib + 8*ly) = (S1_2x4)(*((device T1_2x4 *) y));
        }

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;

        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // load matrices from threadgroup memory and conduct outer products
        threadgroup const S0 * lsma = (sa + 4*64*(sgitg%2));
        threadgroup const S1 * lsmb = (sb + 2*64*(sgitg/2));

        FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 8; i++){
                simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            }

            lsma += 8*64;
            lsmb += 4*64;
        }
    }

    if (!FC_mul_mm_bc_out || (r0 + NR0 <= args.ne0 && r1 + NR1 <= args.ne1)) {
        // if no bounds checks on the output are needed, we can directly write to device memory
        device float * C = (device float *) dst +
            (r0 + 32*(sgitg &  1)) + \
            (uint64_t) (r1 + 16*(sgitg >> 1))*args.ne0 + (uint64_t) im*args.ne1*args.ne0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], C + 8*(i%4) + (uint64_t) 8*args.ne0*(i/4), args.ne0, 0, false);
        }
    } else {
        // block is smaller than 64x32, we should avoid writing data outside of the matrix
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float * temp_str = ((threadgroup float *) shmem) + 32*(sgitg&1) + (16*(sgitg >> 1))*NR0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], temp_str + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgitg == 0) {
            for (int j = tiitg; j < nr1; j += NR1) {
                device float  * D  = (device float  *) dst + r0 + (uint64_t) (r1 + j)*args.ne0 + (uint64_t) im*args.ne1*args.ne0;
                device float4 * D4 = (device float4 *) D;

                threadgroup float  * C  = temp_str + (j*NR0);
                threadgroup float4 * C4 = (threadgroup float4 *) C;

                int i = 0;
                for (; i < nr0/4; i++) {
                    *(D4 + i) = *(C4 + i);
                }

                i *= 4;
                for (; i < nr0; i++) {
                    *(D + i) = *(C + i);
                }
            }
        }
    }
}


// Dynamic hybrid tile width for IQ grouped Register-MMA (must match FM_MAX in ggml-metal-device.cpp):
//   ne21 <= 11 -> NTILE= 8 (FM_MAX=1: NT=2, th_max=704, zero cliff at M=8->9!)
//   ne21 <= 36 -> NTILE=16 (FM_MAX=2: NT=2 for nr1<=8 / NT=1,RO=2 for nr1>8, th_max=576, zero cliffs at M=16->17 & M=32->33!)
//   ne21 >  36 -> NTILE=32 (FM_MAX=4: NT=2, single-pass up to 32 tokens/expert for M=64..256)
inline uint32_t iq_grp_hybrid_ntile(int ne21) {
    if (ne21 <= 11) return  8u;
    if (ne21 <= 36) return 16u;
    return 32u;
}

template<short ne20> // n_expert_used
kernel void kernel_mul_mm_id_map0(
        constant ggml_metal_kargs_mul_mm_id_map0 & args,
        device  const char * src2,
        device        char * htpe,
        device        char * hids,
        threadgroup   char * shmem [[threadgroup(0)]],
        ushort tpitg[[thread_position_in_threadgroup]],
        ushort   ntg[[threads_per_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort  sgsz[[threads_per_simdgroup]]) {
    const short ide = tpitg; // expert id

    // per expert: entry count (pass 1), replaced by the base offset of the slice (pass 2)
    threadgroup uint32_t * cnt = (threadgroup uint32_t *) (shmem);
    threadgroup uint32_t * bas = cnt + FC_mul_mm_id_map0_ne02;

    // staging of the ids of ntg tokens
    threadgroup uint16_t * sids = (threadgroup uint16_t *) (bas + FC_mul_mm_id_map0_ne02);

    // pass 1: count the entries of this expert - every occurrence of this expert within the
    // ids is an entry (duplicate ids produce multiple entries for the same token)
    uint32_t n_all = 0;

    for (int i21 = 0; i21 < args.ne21; i21 += ntg) { // n_tokens
        if (i21 + tpitg < args.ne21) {
            device const int32_t * src2_i32 = (device const int32_t *) (src2 + (i21 + tpitg)*args.nb21);

            // 0xFFFF marks a skipped slot, it never matches an expert since ne02 fits in a threadgroup
            FOR_UNROLL (short i20 = 0; i20 < ne20; i20++) {
                const int32_t id = src2_i32[i20];
                sids[tpitg*ne20 + i20] = id == -1 ? 0xFFFF : (uint16_t) id;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (short t = 0; t < ntg; t++) {
            if (i21 + t >= args.ne21) {
                break;
            }

            threadgroup const uint16_t * sids_t = sids + t*ne20;

            FOR_UNROLL (short i20 = 0; i20 < ne20; i20++) {
                n_all += sids_t[i20] == ide;
            }
        }

        if (args.ne21 > ntg) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // exclusive prefix sum over the counts and parallel tile emission when ne02 is a multiple of 32
    device uint32_t * tpe_u32 = (device uint32_t *) (htpe);
    uint32_t ient = 0;

    if (sgsz == 32 && (ntg & 31) == 0 && ntg <= 1024 && ntg == FC_mul_mm_id_map0_ne02) {
        const ushort nsg = ntg >> 5;
        // 3*nsg <= 2*ne02 for all ne02 >= 32, so sg scratch never overlaps sids
        threadgroup uint32_t * sg_base = cnt;
        threadgroup uint32_t * sg_a    = cnt + nsg;
        threadgroup uint32_t * sg_b    = cnt + 2*nsg;

        const uint32_t ntile   = FC_mul_mm_id_map0_hybrid ? iq_grp_hybrid_ntile(args.ne21) : 32u;
        const uint32_t my_span = n_all + 1;
        const uint32_t my_b    = FC_mul_mm_id_map0_hybrid ? (((n_all & (ntile - 1u)) == 1u) ? 1u : 0u) : 0u;
        const uint32_t my_a    = FC_mul_mm_id_map0_hybrid ? ((n_all + ntile - 1u)/ntile - my_b) : ((n_all + 31u)/32u);

        const uint32_t p_base = simd_prefix_exclusive_sum(my_span);
        const uint32_t p_a    = simd_prefix_exclusive_sum(my_a);
        const uint32_t p_b    = FC_mul_mm_id_map0_hybrid ? simd_prefix_exclusive_sum(my_b) : 0u;

        if (tiisg == 31) {
            sg_base[sgitg] = p_base + my_span;
            sg_a[sgitg]    = p_a    + my_a;
            if (FC_mul_mm_id_map0_hybrid) {
                sg_b[sgitg] = p_b + my_b;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgitg == 0) {
            const uint32_t bv = tiisg < nsg ? sg_base[tiisg] : 0u;
            const uint32_t av = tiisg < nsg ? sg_a[tiisg]    : 0u;
            const uint32_t sv = (FC_mul_mm_id_map0_hybrid && tiisg < nsg) ? sg_b[tiisg] : 0u;

            const uint32_t bp = simd_prefix_exclusive_sum(bv);
            const uint32_t ap = simd_prefix_exclusive_sum(av);
            const uint32_t sp = FC_mul_mm_id_map0_hybrid ? simd_prefix_exclusive_sum(sv) : 0u;

            if (tiisg < nsg) {
                sg_base[tiisg] = bp;
                sg_a[tiisg]    = ap;
                if (FC_mul_mm_id_map0_hybrid) {
                    sg_b[tiisg] = sp;
                }
            }
            if (tiisg == nsg - 1) {
                if (FC_mul_mm_id_map0_hybrid) {
                    tpe_u32[0] = ap + av;
                    tpe_u32[1] = sp + sv;
                    tpe_u32[2] = (uint32_t) args.max_tiles;
                } else {
                    tpe_u32[0] = ap + av;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        ient = p_base + sg_base[sgitg];
        const uint32_t my_a0 = p_a + sg_a[sgitg];
        const uint32_t my_b0 = FC_mul_mm_id_map0_hybrid ? (p_b + sg_b[sgitg]) : 0u;

        if (n_all > 0) {
            if (FC_mul_mm_id_map0_hybrid) {
                const uint32_t NTILE = iq_grp_hybrid_ntile(args.ne21);
                const uint32_t max_tiles = (uint32_t) args.max_tiles;
                uint32_t mi = my_a0;
                for (uint32_t k = 0; k < n_all; k += NTILE) {
                    const uint32_t rem = n_all - k;
                    if (rem == 1) {
                        const uint32_t slot = max_tiles - 1 - my_b0;
                        tpe_u32[3 + 3*slot    ] = ide;
                        tpe_u32[3 + 3*slot + 1] = ient + k;
                        tpe_u32[3 + 3*slot + 2] = 1;
                    } else {
                        tpe_u32[3 + 3*mi    ] = ide;
                        tpe_u32[3 + 3*mi + 1] = ient + k;
                        tpe_u32[3 + 3*mi + 2] = rem < NTILE ? rem : NTILE;
                        mi++;
                    }
                }
            } else {
                constexpr uint32_t NTILE = 32; // must match NR1 of kernel_mul_mm_id
                uint32_t ti = my_a0;
                for (uint32_t k = 0; k < n_all; k += NTILE) {
                    tpe_u32[1 + 3*ti    ] = ide;
                    tpe_u32[1 + 3*ti + 1] = ient + k;
                    tpe_u32[1 + 3*ti + 2] = n_all - k < NTILE ? n_all - k : NTILE;
                    ti++;
                }
            }
        }
    } else {
        cnt[ide] = n_all;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tpitg == 0) {
            if (FC_mul_mm_id_map0_hybrid) {
                const uint32_t NTILE = iq_grp_hybrid_ntile(args.ne21);
                const uint32_t max_tiles = (uint32_t) args.max_tiles;

                uint32_t base   = 0;
                uint32_t n_mult = 0;
                uint32_t n_sing = 0;

                for (int e = 0; e < FC_mul_mm_id_map0_ne02; ++e) {
                    const uint32_t n = cnt[e];

                    bas[e] = base;

                    for (uint32_t k = 0; k < n; k += NTILE) {
                        const uint32_t rem = n - k;
                        if (rem == 1) {
                            const uint32_t slot = max_tiles - 1 - n_sing;
                            tpe_u32[3 + 3*slot    ] = e;
                            tpe_u32[3 + 3*slot + 1] = base + k;
                            tpe_u32[3 + 3*slot + 2] = 1;
                            n_sing++;
                        } else {
                            tpe_u32[3 + 3*n_mult    ] = e;
                            tpe_u32[3 + 3*n_mult + 1] = base + k;
                            tpe_u32[3 + 3*n_mult + 2] = rem < NTILE ? rem : NTILE;
                            n_mult++;
                        }
                    }

                    base += n + 1;
                }

                tpe_u32[0] = n_mult;
                tpe_u32[1] = n_sing;
                tpe_u32[2] = max_tiles;
            } else {
                constexpr uint32_t NTILE = 32; // must match NR1 of kernel_mul_mm_id

                uint32_t base = 0;
                uint32_t tile = 0;

                for (int e = 0; e < FC_mul_mm_id_map0_ne02; ++e) {
                    const uint32_t n = cnt[e];

                    bas[e] = base;

                    for (uint32_t k = 0; k < n; k += NTILE) {
                        tpe_u32[1 + 3*tile    ] = e;
                        tpe_u32[1 + 3*tile + 1] = base + k;
                        tpe_u32[1 + 3*tile + 2] = n - k < NTILE ? n - k : NTILE;

                        tile++;
                    }

                    base += n + 1;
                }

                tpe_u32[0] = tile;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        ient = bas[ide];
    }

    // pass 2: write the entries of this expert into its slice of the compact list
    device int32_t * ids_i32 = (device int32_t *) (hids);

    if (args.ne21 <= ntg) {
        if (n_all == 0) {
            return;
        }
        // sids already holds all args.ne21 tokens from pass 1
        for (short t = 0; t < args.ne21; t++) {
            threadgroup const uint16_t * sids_t = sids + t*ne20;

            short first = -1;
            short n_ents = 0;

            FOR_UNROLL (short i20 = 0; i20 < ne20; i20++) {
                const short hit = sids_t[i20] == ide;

                first = hit && first < 0 ? i20 : first;
                n_ents += hit;
            }

            if (n_ents > 0) {
                ids_i32[ient] = t*ne20 + first;

                if (n_ents > 1) {
                    short j = 1;

                    FOR_UNROLL (short i20 = 0; i20 < ne20; i20++) {
                        if (sids_t[i20] == ide && i20 != first) {
                            ids_i32[ient + j] = t*ne20 + i20;
                            j += 1;
                        }
                    }
                }

                ient += n_ents;
            }
        }
        return;
    }

    for (int i21 = 0; i21 < args.ne21; i21 += ntg) { // n_tokens
        if (i21 + tpitg < args.ne21) {
            device const int32_t * src2_i32 = (device const int32_t *) (src2 + (i21 + tpitg)*args.nb21);

            FOR_UNROLL (short i20 = 0; i20 < ne20; i20++) {
                const int32_t id = src2_i32[i20];
                sids[tpitg*ne20 + i20] = id == -1 ? 0xFFFF : (uint16_t) id;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (n_all > 0) {
            for (short t = 0; t < ntg; t++) {
                if (i21 + t >= args.ne21) {
                    break;
                }

                threadgroup const uint16_t * sids_t = sids + t*ne20;

                short first = -1;
                short n_ents = 0;

                FOR_UNROLL (short i20 = 0; i20 < ne20; i20++) {
                    const short hit = sids_t[i20] == ide;

                    first = hit && first < 0 ? i20 : first;
                    n_ents += hit;
                }

                if (n_ents > 0) {
                    ids_i32[ient] = (i21 + t)*ne20 + first;

                    if (n_ents > 1) {
                        short j = 1;

                        FOR_UNROLL (short i20 = 0; i20 < ne20; i20++) {
                            if (sids_t[i20] == ide && i20 != first) {
                                ids_i32[ient + j] = (i21 + t)*ne20 + i20;
                                j += 1;
                            }
                        }
                    }

                    ient += n_ents;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// kernel_mul_mm_id only writes the rows that an expert owns, so the skipped rows are zeroed here
kernel void kernel_mul_mm_id_zero(
        constant ggml_metal_kargs_mul_mm_id_zero & args,
        device const char * src2,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int i20 = tgpig.x; // slot
    const int i21 = tgpig.y; // token

    const int32_t id = ((device const int32_t *) (src2 + i21*args.nb21))[i20];

    if (id != -1) {
        return;
    }

    device float * dst_row = (device float *) (dst + i20*args.nb1 + i21*args.nb2);

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        dst_row[i0] = 0.0f;
    }
}

typedef decltype(kernel_mul_mm_id_map0<1>) kernel_mul_mm_id_map0_t;

template [[host_name("kernel_mul_mm_id_map0_ne20_1" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<1>;
template [[host_name("kernel_mul_mm_id_map0_ne20_2" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<2>;
template [[host_name("kernel_mul_mm_id_map0_ne20_3" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<3>;
template [[host_name("kernel_mul_mm_id_map0_ne20_4" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<4>;
template [[host_name("kernel_mul_mm_id_map0_ne20_5" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<5>;
template [[host_name("kernel_mul_mm_id_map0_ne20_6" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<6>;
template [[host_name("kernel_mul_mm_id_map0_ne20_7" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<7>;
template [[host_name("kernel_mul_mm_id_map0_ne20_8" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<8>;
template [[host_name("kernel_mul_mm_id_map0_ne20_9" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<9>;
template [[host_name("kernel_mul_mm_id_map0_ne20_10")]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<10>;
template [[host_name("kernel_mul_mm_id_map0_ne20_16")]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<16>;
template [[host_name("kernel_mul_mm_id_map0_ne20_22")]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<22>;

template<typename S0, typename S1, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<S0>::type &), typename T0, typename T1>
kernel void kernel_mul_mm_id(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char * src0,
        device const char * src1,
        device const char * htpe,
        device const char * hids,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    using S0_4x4 = typename value_type_4x4<S0>::type;
    using S0_8x8 = typename value_type_8x8<S0>::type;
    using S1_2x4 = typename value_type_2x4<S1>::type;
    using S1_8x8 = typename value_type_8x8<S1>::type;
    using T0_4x4 = typename value_type_4x4<T0>::type;
    using T1_2x4 = typename value_type_2x4<T1>::type;

    constexpr int NR0 = 64;
    constexpr int NR1 = 32;

    constexpr int NK  = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;

    threadgroup S0 * sa = (threadgroup S0 *)(shmem);
    threadgroup S1 * sb = (threadgroup S1 *)(shmem + NR0*NK*sizeof(S0));


    const int tile = tgpig.x; // entry tile, described by the prepass
    const int r0   = tgpig.y*NR0;

    device const uint32_t * tpe_u32 = (device const uint32_t *) (htpe);
    device const int32_t  * ids_i32 = (device const int32_t  *) (hids);

    // the prepass emits one (expert, first entry, valid rows) descriptor per tile that has
    // work - the grid is sized by a static upper bound, so the tail early exits
    if (tile >= (int) tpe_u32[0]) {
        return;
    }

    const int im  = tpe_u32[1 + 3*tile];     // expert
    const int idb = tpe_u32[1 + 3*tile + 1]; // first entry of this tile in hids

    // number of entries in this tile, always <= NR1
    const short nr1 = (short) ((tpe_u32[1 + 3*tile + 2] < NR1) ? tpe_u32[1 + 3*tile + 2] : NR1);

    // if this block is of 64x32 shape or smaller
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;

    // a thread shouldn't load data outside of the matrix
    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1; // 0 .. 63

    const short il0 = (tiitg % NL0);

    const short i13 = 0;

    const uint64_t offset0 = im*args.nb02 + i13*args.nb03;
    const short    offset1 = il0/nl;

    const short iy = 8*(tiitg % NL1);

    // skip the upper half of the token tile when the expert did not fill it
    constexpr short NR1H = NR1/2;

    S0_8x8 ma[4];
    S1_8x8 mb[2];

    simdgroup_float8x8 mc[8];

    const short lr1 = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1; // 0 .. 31

    short il = il0;

    const int id = ids_i32[idb + lr1];

    const short i11 = (id % args.ne20) % args.ne11;
    const int   i12 = (id / args.ne20);

    device const block_q * x = (device const block_q *)(src0 + args.nb01*(r0 + lr0) + offset0) + offset1;

    device const T1 * y = (device const T1 *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*i11
        + args.nb10*iy);

    const bool has_hi = nr1 > NR1H;

    for (short i = 0; i < 8; i++){
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    // simdgroups 2,3 own rows NR1H..NR1-1
    const bool sg_active = has_hi || sgitg < 2;

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        // load data and store to threadgroup memory
        if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // no need for dequantization
            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

              //const short lx = i%8;
              //const short ly = (tiitg/NL0)%8;
                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                *(sa + 64*ib + 8*ly + lx) = loop_k + 16*il + i < args.ne00 ? (S0) *((device T0 *) x + i) : (S0) 0;
            }
        } else {
            S0_4x4 temp_a;
            dequantize_func(x, il, temp_a);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

              //const short lx = i%8;
              //const short ly = (tiitg/NL0)%8;
                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                // NOTE: this is massively slower.. WTF?
                //sa[64*ib + 8*ly + lx] = temp_a[i/4][i%4];

                *(sa + 64*ib + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }

        if (FC_mul_mm_bc_inp) {
            for (short i = 0; i < 8; ++i) {
                const short sx = (tiitg%NL1);
                const short sy = (tiitg/NL1)/8;

                const short lx = i;
                const short ly = (tiitg/NL1)%8;
              //const short lx = (tiitg/NL1)%8;
              //const short ly = i;

                const short ib = 4*sx + sy;

                *(sb + 64*ib + 8*ly + lx) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) y + i) : 0;
            }
        } else {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;

          //const short dx = sx;
          //const short dy = sy;

            const short ly = (tiitg/NL1)%8;

            const short ib = 4*sx + sy;

            *(threadgroup S1_2x4 *)(sb + 64*ib + 8*ly) = (S1_2x4)(*((device T1_2x4 *) y));
        }

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;

        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            // load matrices from threadgroup memory and conduct outer products
            threadgroup const S0 * lsma = (sa + 4*64*(sgitg%2));
            threadgroup const S1 * lsmb = (sb + 2*64*(sgitg/2));

            FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {
                simdgroup_barrier(mem_flags::mem_none);

                FOR_UNROLL (short i = 0; i < 4; i++) {
                    simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
                }

                simdgroup_barrier(mem_flags::mem_none);

                FOR_UNROLL (short i = 0; i < 2; i++) {
                    simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
                }

                simdgroup_barrier(mem_flags::mem_none);

                FOR_UNROLL (short i = 0; i < 8; i++){
                    simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
                }

                lsma += 8*64;
                lsmb += 4*64;
            }
        }
    }

    // block is smaller than 64x32, we should avoid writing data outside of the matrix
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_active) {
        threadgroup float * temp_str = ((threadgroup float *) shmem) + 32*(sgitg&1) + (16*(sgitg >> 1))*NR0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], temp_str + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short j = sgitg; j < nr1; j += 4) {
        const int id = ids_i32[idb + j];

        const short ide = id % args.ne20;
        const int   idt = id / args.ne20;

        device float  * D  = (device float  *) dst + r0 + (uint64_t) ide*args.ne0 + (uint64_t) idt*args.ne1*args.ne0;
        device float4 * D4 = (device float4 *) D;

        threadgroup float  * C  = (threadgroup float  *) shmem + j*NR0;
        threadgroup float4 * C4 = (threadgroup float4 *) C;

        int i = tiisg;
        for (; i < nr0/4; i += 32) {
            *(D4 + i) = *(C4 + i);
        }

        i = (4*(nr0/4)) + tiisg;
        for (; i < nr0; i += 32) {
            *(D + i) = *(C + i);
        }
    }
}

// matrix-matrix multiplication
//

typedef decltype(kernel_mul_mm<half, half, float4x4, 1, dequantize_f32, float, float>) mul_mm_t;

template [[host_name("kernel_mul_mm_f32_f32")]] kernel mul_mm_t kernel_mul_mm<half, half, float4x4, 1, dequantize_f32, float, float>;
template [[host_name("kernel_mul_mm_f16_f32")]] kernel mul_mm_t kernel_mul_mm<half, half, half4x4,  1, dequantize_f16, half,  float>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_f32_f32_prec_bf16")]] kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, float4x4, 1, dequantize_f32, float, float>;
#endif

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_f16_f32_prec_bf16")]]     kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, half4x4,       1,     dequantize_f16,     half,  float>;
template [[host_name("kernel_mul_mm_q1_0_f32_prec_bf16")]]    kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_q1_0,    8,     dequantize_q1_0,    float, float>;
template [[host_name("kernel_mul_mm_q2_0_f32_prec_bf16")]]    kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_q2_0,    4,     dequantize_q2_0,    float, float>;
template [[host_name("kernel_mul_mm_q4_0_f32_prec_bf16")]]    kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_q4_0,    2,     dequantize_q4_0,    float, float>;
template [[host_name("kernel_mul_mm_q4_1_f32_prec_bf16")]]    kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_q4_1,    2,     dequantize_q4_1,    float, float>;
template [[host_name("kernel_mul_mm_q5_0_f32_prec_bf16")]]    kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_q5_0,    2,     dequantize_q5_0,    float, float>;
template [[host_name("kernel_mul_mm_q5_1_f32_prec_bf16")]]    kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_q5_1,    2,     dequantize_q5_1,    float, float>;
template [[host_name("kernel_mul_mm_q8_0_f32_prec_bf16")]]    kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_q8_0,    2,     dequantize_q8_0,    float, float>;
template [[host_name("kernel_mul_mm_mxfp4_f32_prec_bf16")]]   kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_mxfp4,   2,     dequantize_mxfp4,   float, float>;
template [[host_name("kernel_mul_mm_nvfp4_f32_prec_bf16")]]   kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_nvfp4,   4,     dequantize_nvfp4,   float, float>;
template [[host_name("kernel_mul_mm_f8_e4m3_f32_prec_bf16")]] kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_f8_e4m3, 2,     dequantize_f8_e4m3, float, float>;
template [[host_name("kernel_mul_mm_q2_K_f32_prec_bf16")]]    kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_q2_K,    QK_NL, dequantize_q2_K,    float, float>;
template [[host_name("kernel_mul_mm_q3_K_f32_prec_bf16")]]    kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_q3_K,    QK_NL, dequantize_q3_K,    float, float>;
template [[host_name("kernel_mul_mm_q4_K_f32_prec_bf16")]]    kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_q4_K,    QK_NL, dequantize_q4_K,    float, float>;
template [[host_name("kernel_mul_mm_q5_K_f32_prec_bf16")]]    kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_q5_K,    QK_NL, dequantize_q5_K,    float, float>;
template [[host_name("kernel_mul_mm_q6_K_f32_prec_bf16")]]    kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_q6_K,    QK_NL, dequantize_q6_K,    float, float>;
template [[host_name("kernel_mul_mm_iq2_xxs_f32_prec_bf16")]] kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, float>;
template [[host_name("kernel_mul_mm_iq2_xs_f32_prec_bf16")]]  kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, float>;
template [[host_name("kernel_mul_mm_iq3_xxs_f32_prec_bf16")]] kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, float>;
template [[host_name("kernel_mul_mm_iq3_s_f32_prec_bf16")]]   kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, float>;
template [[host_name("kernel_mul_mm_iq2_s_f32_prec_bf16")]]   kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, float>;
template [[host_name("kernel_mul_mm_iq1_s_f32_prec_bf16")]]   kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, float>;
template [[host_name("kernel_mul_mm_iq1_m_f32_prec_bf16")]]   kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, float>;
template [[host_name("kernel_mul_mm_iq4_nl_f32_prec_bf16")]]  kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_iq4_nl,  2,     dequantize_iq4_nl,  float, float>;
template [[host_name("kernel_mul_mm_iq4_xs_f32_prec_bf16")]]  kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, float>;
template [[host_name("kernel_mul_mm_tq2_0_f32_prec_bf16")]]   kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, float>;
#endif
template [[host_name("kernel_mul_mm_f32_f32_prec_f32")]]     kernel mul_mm_t kernel_mul_mm<float, float, float4x4,      1,     dequantize_f32,     float, float>;
template [[host_name("kernel_mul_mm_f16_f32_prec_f32")]]     kernel mul_mm_t kernel_mul_mm<float, float, half4x4,       1,     dequantize_f16,     half,  float>;
template [[host_name("kernel_mul_mm_q1_0_f32_prec_f32")]]    kernel mul_mm_t kernel_mul_mm<float, float, block_q1_0,    8,     dequantize_q1_0,    float, float>;
template [[host_name("kernel_mul_mm_q2_0_f32_prec_f32")]]    kernel mul_mm_t kernel_mul_mm<float, float, block_q2_0,    4,     dequantize_q2_0,    float, float>;
template [[host_name("kernel_mul_mm_q4_0_f32_prec_f32")]]    kernel mul_mm_t kernel_mul_mm<float, float, block_q4_0,    2,     dequantize_q4_0,    float, float>;
template [[host_name("kernel_mul_mm_q4_1_f32_prec_f32")]]    kernel mul_mm_t kernel_mul_mm<float, float, block_q4_1,    2,     dequantize_q4_1,    float, float>;
template [[host_name("kernel_mul_mm_q5_0_f32_prec_f32")]]    kernel mul_mm_t kernel_mul_mm<float, float, block_q5_0,    2,     dequantize_q5_0,    float, float>;
template [[host_name("kernel_mul_mm_q5_1_f32_prec_f32")]]    kernel mul_mm_t kernel_mul_mm<float, float, block_q5_1,    2,     dequantize_q5_1,    float, float>;
template [[host_name("kernel_mul_mm_q8_0_f32_prec_f32")]]    kernel mul_mm_t kernel_mul_mm<float, float, block_q8_0,    2,     dequantize_q8_0,    float, float>;
template [[host_name("kernel_mul_mm_mxfp4_f32_prec_f32")]]   kernel mul_mm_t kernel_mul_mm<float, float, block_mxfp4,   2,     dequantize_mxfp4,   float, float>;
template [[host_name("kernel_mul_mm_nvfp4_f32_prec_f32")]]   kernel mul_mm_t kernel_mul_mm<float, float, block_nvfp4,   4,     dequantize_nvfp4,   float, float>;
template [[host_name("kernel_mul_mm_f8_e4m3_f32_prec_f32")]] kernel mul_mm_t kernel_mul_mm<float, float, block_f8_e4m3, 2,     dequantize_f8_e4m3, float, float>;
template [[host_name("kernel_mul_mm_q2_K_f32_prec_f32")]]    kernel mul_mm_t kernel_mul_mm<float, float, block_q2_K,    QK_NL, dequantize_q2_K,    float, float>;
template [[host_name("kernel_mul_mm_q3_K_f32_prec_f32")]]    kernel mul_mm_t kernel_mul_mm<float, float, block_q3_K,    QK_NL, dequantize_q3_K,    float, float>;
template [[host_name("kernel_mul_mm_q4_K_f32_prec_f32")]]    kernel mul_mm_t kernel_mul_mm<float, float, block_q4_K,    QK_NL, dequantize_q4_K,    float, float>;
template [[host_name("kernel_mul_mm_q5_K_f32_prec_f32")]]    kernel mul_mm_t kernel_mul_mm<float, float, block_q5_K,    QK_NL, dequantize_q5_K,    float, float>;
template [[host_name("kernel_mul_mm_q6_K_f32_prec_f32")]]    kernel mul_mm_t kernel_mul_mm<float, float, block_q6_K,    QK_NL, dequantize_q6_K,    float, float>;
template [[host_name("kernel_mul_mm_iq2_xxs_f32_prec_f32")]] kernel mul_mm_t kernel_mul_mm<float, float, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, float>;
template [[host_name("kernel_mul_mm_iq2_xs_f32_prec_f32")]]  kernel mul_mm_t kernel_mul_mm<float, float, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, float>;
template [[host_name("kernel_mul_mm_iq3_xxs_f32_prec_f32")]] kernel mul_mm_t kernel_mul_mm<float, float, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, float>;
template [[host_name("kernel_mul_mm_iq3_s_f32_prec_f32")]]   kernel mul_mm_t kernel_mul_mm<float, float, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, float>;
template [[host_name("kernel_mul_mm_iq2_s_f32_prec_f32")]]   kernel mul_mm_t kernel_mul_mm<float, float, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, float>;
template [[host_name("kernel_mul_mm_iq1_s_f32_prec_f32")]]   kernel mul_mm_t kernel_mul_mm<float, float, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, float>;
template [[host_name("kernel_mul_mm_iq1_m_f32_prec_f32")]]   kernel mul_mm_t kernel_mul_mm<float, float, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, float>;
template [[host_name("kernel_mul_mm_iq4_nl_f32_prec_f32")]]  kernel mul_mm_t kernel_mul_mm<float, float, block_iq4_nl,  2,     dequantize_iq4_nl,  float, float>;
template [[host_name("kernel_mul_mm_iq4_xs_f32_prec_f32")]]  kernel mul_mm_t kernel_mul_mm<float, float, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, float>;
template [[host_name("kernel_mul_mm_tq2_0_f32_prec_f32")]]   kernel mul_mm_t kernel_mul_mm<float, float, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, float>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_bf16_f32_prec_f32")]] kernel mul_mm_t kernel_mul_mm<float,  float,  bfloat4x4, 1, dequantize_bf16, bfloat, float>;
template [[host_name("kernel_mul_mm_bf16_f32")]]          kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, bfloat4x4, 1, dequantize_bf16, bfloat, float>;
template [[host_name("kernel_mul_mm_bf16_bf16")]]         kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, bfloat4x4, 1, dequantize_bf16, bfloat, bfloat>;
#endif
template [[host_name("kernel_mul_mm_q1_0_f32")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q1_0,    8,     dequantize_q1_0,    float, float>;
template [[host_name("kernel_mul_mm_q2_0_f32")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q2_0,    4,     dequantize_q2_0,    float, float>;
template [[host_name("kernel_mul_mm_q4_0_f32")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q4_0,    2,     dequantize_q4_0,    float, float>;
template [[host_name("kernel_mul_mm_q4_1_f32")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q4_1,    2,     dequantize_q4_1,    float, float>;
template [[host_name("kernel_mul_mm_q5_0_f32")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q5_0,    2,     dequantize_q5_0,    float, float>;
template [[host_name("kernel_mul_mm_q5_1_f32")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q5_1,    2,     dequantize_q5_1,    float, float>;
template [[host_name("kernel_mul_mm_q8_0_f32")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q8_0,    2,     dequantize_q8_0,    float, float>;
template [[host_name("kernel_mul_mm_mxfp4_f32")]]   kernel mul_mm_t kernel_mul_mm<half, half, block_mxfp4,   2,     dequantize_mxfp4,   float, float>;
template [[host_name("kernel_mul_mm_nvfp4_f32")]]   kernel mul_mm_t kernel_mul_mm<half, half, block_nvfp4,   4,     dequantize_nvfp4,   float, float>;
template [[host_name("kernel_mul_mm_f8_e4m3_f32")]] kernel mul_mm_t kernel_mul_mm<half, half, block_f8_e4m3, 2,     dequantize_f8_e4m3, float, float>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_f8_e4m3_bf16")]] kernel mul_mm_t kernel_mul_mm<bfloat, bfloat, block_f8_e4m3, 2, dequantize_f8_e4m3, float, bfloat>;
#endif
template [[host_name("kernel_mul_mm_q2_K_f32")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q2_K,    QK_NL, dequantize_q2_K,    float, float>;
template [[host_name("kernel_mul_mm_q3_K_f32")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q3_K,    QK_NL, dequantize_q3_K,    float, float>;
template [[host_name("kernel_mul_mm_q4_K_f32")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q4_K,    QK_NL, dequantize_q4_K,    float, float>;
template [[host_name("kernel_mul_mm_q5_K_f32")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, float>;
template [[host_name("kernel_mul_mm_q6_K_f32")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q6_K,    QK_NL, dequantize_q6_K,    float, float>;
template [[host_name("kernel_mul_mm_iq2_xxs_f32")]] kernel mul_mm_t kernel_mul_mm<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, float>;
template [[host_name("kernel_mul_mm_iq2_xs_f32")]]  kernel mul_mm_t kernel_mul_mm<half, half, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, float>;
template [[host_name("kernel_mul_mm_iq3_xxs_f32")]] kernel mul_mm_t kernel_mul_mm<half, half, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, float>;
template [[host_name("kernel_mul_mm_iq3_s_f32")]]   kernel mul_mm_t kernel_mul_mm<half, half, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, float>;
template [[host_name("kernel_mul_mm_iq2_s_f32")]]   kernel mul_mm_t kernel_mul_mm<half, half, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, float>;
template [[host_name("kernel_mul_mm_iq1_s_f32")]]   kernel mul_mm_t kernel_mul_mm<half, half, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, float>;
template [[host_name("kernel_mul_mm_iq1_m_f32")]]   kernel mul_mm_t kernel_mul_mm<half, half, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, float>;
template [[host_name("kernel_mul_mm_iq4_nl_f32")]]  kernel mul_mm_t kernel_mul_mm<half, half, block_iq4_nl,  2,     dequantize_iq4_nl,  float, float>;
template [[host_name("kernel_mul_mm_iq4_xs_f32")]]  kernel mul_mm_t kernel_mul_mm<half, half, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, float>;
template [[host_name("kernel_mul_mm_tq2_0_f32")]]   kernel mul_mm_t kernel_mul_mm<half, half, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, float>;

template [[host_name("kernel_mul_mm_f32_f16")]]     kernel mul_mm_t kernel_mul_mm<half, half, float4x4,      1,     dequantize_f32,     float, half>;
template [[host_name("kernel_mul_mm_f16_f16")]]     kernel mul_mm_t kernel_mul_mm<half, half, half4x4,       1,     dequantize_f16,     half,  half>;
template [[host_name("kernel_mul_mm_q1_0_f16")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q1_0,    8,     dequantize_q1_0,    float, half>;
template [[host_name("kernel_mul_mm_q2_0_f16")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q2_0,    4,     dequantize_q2_0,    float, half>;
template [[host_name("kernel_mul_mm_q4_0_f16")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q4_0,    2,     dequantize_q4_0,    float, half>;
template [[host_name("kernel_mul_mm_q4_1_f16")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q4_1,    2,     dequantize_q4_1,    float, half>;
template [[host_name("kernel_mul_mm_q5_0_f16")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q5_0,    2,     dequantize_q5_0,    float, half>;
template [[host_name("kernel_mul_mm_q5_1_f16")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q5_1,    2,     dequantize_q5_1,    float, half>;
template [[host_name("kernel_mul_mm_q8_0_f16")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q8_0,    2,     dequantize_q8_0,    float, half>;
template [[host_name("kernel_mul_mm_mxfp4_f16")]]   kernel mul_mm_t kernel_mul_mm<half, half, block_mxfp4,   2,     dequantize_mxfp4,   float, half>;
template [[host_name("kernel_mul_mm_nvfp4_f16")]]   kernel mul_mm_t kernel_mul_mm<half, half, block_nvfp4,   4,     dequantize_nvfp4,   float, half>;
template [[host_name("kernel_mul_mm_f8_e4m3_f16")]] kernel mul_mm_t kernel_mul_mm<half, half, block_f8_e4m3, 2,     dequantize_f8_e4m3, float, half>;
template [[host_name("kernel_mul_mm_q2_K_f16")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q2_K,    QK_NL, dequantize_q2_K,    float, half>;
template [[host_name("kernel_mul_mm_q3_K_f16")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q3_K,    QK_NL, dequantize_q3_K,    float, half>;
template [[host_name("kernel_mul_mm_q4_K_f16")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q4_K,    QK_NL, dequantize_q4_K,    float, half>;
template [[host_name("kernel_mul_mm_q5_K_f16")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, half>;
template [[host_name("kernel_mul_mm_q6_K_f16")]]    kernel mul_mm_t kernel_mul_mm<half, half, block_q6_K,    QK_NL, dequantize_q6_K,    float, half>;
template [[host_name("kernel_mul_mm_iq2_xxs_f16")]] kernel mul_mm_t kernel_mul_mm<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, half>;
template [[host_name("kernel_mul_mm_iq2_xs_f16")]]  kernel mul_mm_t kernel_mul_mm<half, half, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, half>;
template [[host_name("kernel_mul_mm_iq3_xxs_f16")]] kernel mul_mm_t kernel_mul_mm<half, half, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, half>;
template [[host_name("kernel_mul_mm_iq3_s_f16")]]   kernel mul_mm_t kernel_mul_mm<half, half, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, half>;
template [[host_name("kernel_mul_mm_iq2_s_f16")]]   kernel mul_mm_t kernel_mul_mm<half, half, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, half>;
template [[host_name("kernel_mul_mm_iq1_s_f16")]]   kernel mul_mm_t kernel_mul_mm<half, half, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, half>;
template [[host_name("kernel_mul_mm_iq1_m_f16")]]   kernel mul_mm_t kernel_mul_mm<half, half, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, half>;
template [[host_name("kernel_mul_mm_iq4_nl_f16")]]  kernel mul_mm_t kernel_mul_mm<half, half, block_iq4_nl,  2,     dequantize_iq4_nl,  float, half>;
template [[host_name("kernel_mul_mm_iq4_xs_f16")]]  kernel mul_mm_t kernel_mul_mm<half, half, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, half>;
template [[host_name("kernel_mul_mm_tq2_0_f16")]]   kernel mul_mm_t kernel_mul_mm<half, half, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, half>;

//
// indirect matrix-matrix multiplication
//

typedef decltype(kernel_mul_mm_id<half, half, float4x4, 1, dequantize_f32, float, float>) mul_mm_id;

template [[host_name("kernel_mul_mm_id_f32_f32")]]     kernel mul_mm_id kernel_mul_mm_id<half, half, float4x4, 1, dequantize_f32, float, float>;
template [[host_name("kernel_mul_mm_id_f16_f32")]]     kernel mul_mm_id kernel_mul_mm_id<half, half, half4x4,  1, dequantize_f16, half,  float>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_bf16_f32")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, bfloat4x4, 1, dequantize_bf16, bfloat, float>;
#endif
template [[host_name("kernel_mul_mm_id_q1_0_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q1_0, 8, dequantize_q1_0, float, float>;
template [[host_name("kernel_mul_mm_id_q2_0_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q2_0, 4, dequantize_q2_0, float, float>;
template [[host_name("kernel_mul_mm_id_q4_0_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q4_0, 2, dequantize_q4_0, float, float>;
template [[host_name("kernel_mul_mm_id_q4_1_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q4_1, 2, dequantize_q4_1, float, float>;
template [[host_name("kernel_mul_mm_id_q5_0_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q5_0, 2, dequantize_q5_0, float, float>;
template [[host_name("kernel_mul_mm_id_q5_1_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q5_1, 2, dequantize_q5_1, float, float>;
template [[host_name("kernel_mul_mm_id_q8_0_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q8_0, 2, dequantize_q8_0, float, float>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_mxfp4_f32")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_mxfp4,   2, dequantize_mxfp4,   float, float>;
template [[host_name("kernel_mul_mm_id_nvfp4_f32")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_nvfp4,   4, dequantize_nvfp4,   float, float>;
template [[host_name("kernel_mul_mm_id_f8_e4m3_f32")]]  kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_f8_e4m3, 2, dequantize_f8_e4m3, float, float>;
template [[host_name("kernel_mul_mm_id_f8_e4m3_f16")]]  kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_f8_e4m3, 2, dequantize_f8_e4m3, float, half>;
template [[host_name("kernel_mul_mm_id_f8_e4m3_bf16")]] kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_f8_e4m3, 2, dequantize_f8_e4m3, float, bfloat>;
#else
template [[host_name("kernel_mul_mm_id_mxfp4_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half, half, block_mxfp4,   2, dequantize_mxfp4,   float, float>;
template [[host_name("kernel_mul_mm_id_nvfp4_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half, half, block_nvfp4,   4, dequantize_nvfp4,   float, float>;
template [[host_name("kernel_mul_mm_id_f8_e4m3_f32")]] kernel mul_mm_id kernel_mul_mm_id<half, half, block_f8_e4m3, 2, dequantize_f8_e4m3, float, float>;
template [[host_name("kernel_mul_mm_id_f8_e4m3_f16")]] kernel mul_mm_id kernel_mul_mm_id<half, half, block_f8_e4m3, 2, dequantize_f8_e4m3, float, half>;
#endif
template [[host_name("kernel_mul_mm_id_q2_K_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q2_K,    QK_NL, dequantize_q2_K,    float, float>;
template [[host_name("kernel_mul_mm_id_q3_K_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q3_K,    QK_NL, dequantize_q3_K,    float, float>;
template [[host_name("kernel_mul_mm_id_q4_K_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q4_K,    QK_NL, dequantize_q4_K,    float, float>;
template [[host_name("kernel_mul_mm_id_q5_K_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, float>;
template [[host_name("kernel_mul_mm_id_q6_K_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q6_K,    QK_NL, dequantize_q6_K,    float, float>;
template [[host_name("kernel_mul_mm_id_iq2_xxs_f32")]] kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, float>;
template [[host_name("kernel_mul_mm_id_iq2_xs_f32")]]  kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, float>;
template [[host_name("kernel_mul_mm_id_iq3_xxs_f32")]] kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, float>;
template [[host_name("kernel_mul_mm_id_iq3_s_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, float>;
template [[host_name("kernel_mul_mm_id_iq2_s_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, float>;
template [[host_name("kernel_mul_mm_id_iq1_s_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, float>;
template [[host_name("kernel_mul_mm_id_iq1_m_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, float>;
template [[host_name("kernel_mul_mm_id_iq4_nl_f32")]]  kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq4_nl,  2,     dequantize_iq4_nl,  float, float>;
template [[host_name("kernel_mul_mm_id_iq4_xs_f32")]]  kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, float>;
template [[host_name("kernel_mul_mm_id_tq2_0_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half, half, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, float>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_f32_f32_prec_bf16")]] kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, float4x4, 1, dequantize_f32, float, float>;
#endif

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_f16_f32_prec_bf16")]]     kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, half4x4,       1,     dequantize_f16,     half,  float>;
template [[host_name("kernel_mul_mm_id_q1_0_f32_prec_bf16")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_q1_0,    8,     dequantize_q1_0,    float, float>;
template [[host_name("kernel_mul_mm_id_q2_0_f32_prec_bf16")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_q2_0,    4,     dequantize_q2_0,    float, float>;
template [[host_name("kernel_mul_mm_id_q4_0_f32_prec_bf16")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_q4_0,    2,     dequantize_q4_0,    float, float>;
template [[host_name("kernel_mul_mm_id_q4_1_f32_prec_bf16")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_q4_1,    2,     dequantize_q4_1,    float, float>;
template [[host_name("kernel_mul_mm_id_q5_0_f32_prec_bf16")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_q5_0,    2,     dequantize_q5_0,    float, float>;
template [[host_name("kernel_mul_mm_id_q5_1_f32_prec_bf16")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_q5_1,    2,     dequantize_q5_1,    float, float>;
template [[host_name("kernel_mul_mm_id_q8_0_f32_prec_bf16")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_q8_0,    2,     dequantize_q8_0,    float, float>;
template [[host_name("kernel_mul_mm_id_q2_K_f32_prec_bf16")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_q2_K,    QK_NL, dequantize_q2_K,    float, float>;
template [[host_name("kernel_mul_mm_id_q3_K_f32_prec_bf16")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_q3_K,    QK_NL, dequantize_q3_K,    float, float>;
template [[host_name("kernel_mul_mm_id_q4_K_f32_prec_bf16")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_q4_K,    QK_NL, dequantize_q4_K,    float, float>;
template [[host_name("kernel_mul_mm_id_q5_K_f32_prec_bf16")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_q5_K,    QK_NL, dequantize_q5_K,    float, float>;
template [[host_name("kernel_mul_mm_id_q6_K_f32_prec_bf16")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_q6_K,    QK_NL, dequantize_q6_K,    float, float>;
template [[host_name("kernel_mul_mm_id_iq2_xxs_f32_prec_bf16")]] kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, float>;
template [[host_name("kernel_mul_mm_id_iq2_xs_f32_prec_bf16")]]  kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, float>;
template [[host_name("kernel_mul_mm_id_iq3_xxs_f32_prec_bf16")]] kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, float>;
template [[host_name("kernel_mul_mm_id_iq3_s_f32_prec_bf16")]]   kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, float>;
template [[host_name("kernel_mul_mm_id_iq2_s_f32_prec_bf16")]]   kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, float>;
template [[host_name("kernel_mul_mm_id_iq1_s_f32_prec_bf16")]]   kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, float>;
template [[host_name("kernel_mul_mm_id_iq1_m_f32_prec_bf16")]]   kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, float>;
template [[host_name("kernel_mul_mm_id_iq4_nl_f32_prec_bf16")]]  kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_iq4_nl,  2,     dequantize_iq4_nl,  float, float>;
template [[host_name("kernel_mul_mm_id_iq4_xs_f32_prec_bf16")]]  kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, float>;
template [[host_name("kernel_mul_mm_id_tq2_0_f32_prec_bf16")]]   kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, float>;
#endif

template [[host_name("kernel_mul_mm_id_f32_f32_prec_f32")]]    kernel mul_mm_id kernel_mul_mm_id<float, float, float4x4,      1,     dequantize_f32,     float, float>;
template [[host_name("kernel_mul_mm_id_f16_f32_prec_f32")]]    kernel mul_mm_id kernel_mul_mm_id<float, float, half4x4,       1,     dequantize_f16,     half,  float>;
template [[host_name("kernel_mul_mm_id_q1_0_f32_prec_f32")]]   kernel mul_mm_id kernel_mul_mm_id<float, float, block_q1_0,    8,     dequantize_q1_0,    float, float>;
template [[host_name("kernel_mul_mm_id_q2_0_f32_prec_f32")]]   kernel mul_mm_id kernel_mul_mm_id<float, float, block_q2_0,    4,     dequantize_q2_0,    float, float>;
template [[host_name("kernel_mul_mm_id_q4_0_f32_prec_f32")]]   kernel mul_mm_id kernel_mul_mm_id<float, float, block_q4_0,    2,     dequantize_q4_0,    float, float>;
template [[host_name("kernel_mul_mm_id_q4_1_f32_prec_f32")]]   kernel mul_mm_id kernel_mul_mm_id<float, float, block_q4_1,    2,     dequantize_q4_1,    float, float>;
template [[host_name("kernel_mul_mm_id_q5_0_f32_prec_f32")]]   kernel mul_mm_id kernel_mul_mm_id<float, float, block_q5_0,    2,     dequantize_q5_0,    float, float>;
template [[host_name("kernel_mul_mm_id_q5_1_f32_prec_f32")]]   kernel mul_mm_id kernel_mul_mm_id<float, float, block_q5_1,    2,     dequantize_q5_1,    float, float>;
template [[host_name("kernel_mul_mm_id_q8_0_f32_prec_f32")]]   kernel mul_mm_id kernel_mul_mm_id<float, float, block_q8_0,    2,     dequantize_q8_0,    float, float>;
template [[host_name("kernel_mul_mm_id_mxfp4_f32_prec_f32")]]  kernel mul_mm_id kernel_mul_mm_id<float, float, block_mxfp4,   2,     dequantize_mxfp4,   float, float>;
template [[host_name("kernel_mul_mm_id_f8_e4m3_f32_prec_f32")]]kernel mul_mm_id kernel_mul_mm_id<float, float, block_f8_e4m3, 2,     dequantize_f8_e4m3, float, float>;
template [[host_name("kernel_mul_mm_id_nvfp4_f32_prec_f32")]]  kernel mul_mm_id kernel_mul_mm_id<float, float, block_nvfp4,   4,     dequantize_nvfp4,   float, float>;
template [[host_name("kernel_mul_mm_id_q2_K_f32_prec_f32")]]   kernel mul_mm_id kernel_mul_mm_id<float, float, block_q2_K,    QK_NL, dequantize_q2_K,    float, float>;
template [[host_name("kernel_mul_mm_id_q3_K_f32_prec_f32")]]   kernel mul_mm_id kernel_mul_mm_id<float, float, block_q3_K,    QK_NL, dequantize_q3_K,    float, float>;
template [[host_name("kernel_mul_mm_id_q4_K_f32_prec_f32")]]   kernel mul_mm_id kernel_mul_mm_id<float, float, block_q4_K,    QK_NL, dequantize_q4_K,    float, float>;
template [[host_name("kernel_mul_mm_id_q5_K_f32_prec_f32")]]   kernel mul_mm_id kernel_mul_mm_id<float, float, block_q5_K,    QK_NL, dequantize_q5_K,    float, float>;
template [[host_name("kernel_mul_mm_id_q6_K_f32_prec_f32")]]   kernel mul_mm_id kernel_mul_mm_id<float, float, block_q6_K,    QK_NL, dequantize_q6_K,    float, float>;
template [[host_name("kernel_mul_mm_id_iq2_xxs_f32_prec_f32")]]kernel mul_mm_id kernel_mul_mm_id<float, float, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, float>;
template [[host_name("kernel_mul_mm_id_iq2_xs_f32_prec_f32")]] kernel mul_mm_id kernel_mul_mm_id<float, float, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, float>;
template [[host_name("kernel_mul_mm_id_iq3_xxs_f32_prec_f32")]]kernel mul_mm_id kernel_mul_mm_id<float, float, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, float>;
template [[host_name("kernel_mul_mm_id_iq3_s_f32_prec_f32")]]  kernel mul_mm_id kernel_mul_mm_id<float, float, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, float>;
template [[host_name("kernel_mul_mm_id_iq2_s_f32_prec_f32")]]  kernel mul_mm_id kernel_mul_mm_id<float, float, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, float>;
template [[host_name("kernel_mul_mm_id_iq1_s_f32_prec_f32")]]  kernel mul_mm_id kernel_mul_mm_id<float, float, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, float>;
template [[host_name("kernel_mul_mm_id_iq1_m_f32_prec_f32")]]  kernel mul_mm_id kernel_mul_mm_id<float, float, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, float>;
template [[host_name("kernel_mul_mm_id_iq4_nl_f32_prec_f32")]] kernel mul_mm_id kernel_mul_mm_id<float, float, block_iq4_nl,  2,     dequantize_iq4_nl,  float, float>;
template [[host_name("kernel_mul_mm_id_iq4_xs_f32_prec_f32")]] kernel mul_mm_id kernel_mul_mm_id<float, float, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, float>;
template [[host_name("kernel_mul_mm_id_tq2_0_f32_prec_f32")]]  kernel mul_mm_id kernel_mul_mm_id<float, float, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, float>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_bf16_f32_prec_f32")]] kernel mul_mm_id kernel_mul_mm_id<float, float, bfloat4x4, 1, dequantize_bf16, bfloat, float>;
#endif

template [[host_name("kernel_mul_mm_id_f32_f16")]]     kernel mul_mm_id kernel_mul_mm_id<half, half, float4x4,   1, dequantize_f32,  float, half>;
template [[host_name("kernel_mul_mm_id_f16_f16")]]     kernel mul_mm_id kernel_mul_mm_id<half, half, half4x4,    1, dequantize_f16,  half,  half>;
template [[host_name("kernel_mul_mm_id_q1_0_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q1_0, 8, dequantize_q1_0, float, half>;
template [[host_name("kernel_mul_mm_id_q2_0_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q2_0, 4, dequantize_q2_0, float, half>;
template [[host_name("kernel_mul_mm_id_q4_0_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q4_0, 2, dequantize_q4_0, float, half>;
template [[host_name("kernel_mul_mm_id_q4_1_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q4_1, 2, dequantize_q4_1, float, half>;
template [[host_name("kernel_mul_mm_id_q5_0_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q5_0, 2, dequantize_q5_0, float, half>;
template [[host_name("kernel_mul_mm_id_q5_1_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q5_1, 2, dequantize_q5_1, float, half>;
template [[host_name("kernel_mul_mm_id_q8_0_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q8_0, 2, dequantize_q8_0, float, half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_mxfp4_f16")]]   kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_mxfp4, 2, dequantize_mxfp4, float, half>;
template [[host_name("kernel_mul_mm_id_nvfp4_f16")]]   kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat, block_nvfp4, 4, dequantize_nvfp4, float, half>;
#else
template [[host_name("kernel_mul_mm_id_mxfp4_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half, half, block_mxfp4, 2, dequantize_mxfp4, float, half>;
template [[host_name("kernel_mul_mm_id_nvfp4_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half, half, block_nvfp4, 4, dequantize_nvfp4, float, half>;
#endif
template [[host_name("kernel_mul_mm_id_q2_K_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q2_K,    QK_NL, dequantize_q2_K,    float, half>;
template [[host_name("kernel_mul_mm_id_q3_K_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q3_K,    QK_NL, dequantize_q3_K,    float, half>;
template [[host_name("kernel_mul_mm_id_q4_K_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q4_K,    QK_NL, dequantize_q4_K,    float, half>;
template [[host_name("kernel_mul_mm_id_q5_K_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, half>;
template [[host_name("kernel_mul_mm_id_q6_K_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half, half, block_q6_K,    QK_NL, dequantize_q6_K,    float, half>;
template [[host_name("kernel_mul_mm_id_iq2_xxs_f16")]] kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, half>;
template [[host_name("kernel_mul_mm_id_iq2_xs_f16")]]  kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, half>;
template [[host_name("kernel_mul_mm_id_iq3_xxs_f16")]] kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, half>;
template [[host_name("kernel_mul_mm_id_iq3_s_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, half>;
template [[host_name("kernel_mul_mm_id_iq2_s_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, half>;
template [[host_name("kernel_mul_mm_id_iq1_s_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, half>;
template [[host_name("kernel_mul_mm_id_iq1_m_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, half>;
template [[host_name("kernel_mul_mm_id_iq4_nl_f16")]]  kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq4_nl,  2,     dequantize_iq4_nl,  float, half>;
template [[host_name("kernel_mul_mm_id_iq4_xs_f16")]]  kernel mul_mm_id kernel_mul_mm_id<half, half, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, half>;
template [[host_name("kernel_mul_mm_id_tq2_0_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half, half, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, half>;

// ============================================================================
// Grouped Expert-Batched Register-MMA MUL_MAT_ID for IQ2_XS / IQ2_S / IQ3_XXS
// (exact-int FP16 weights x exact FP32 activations -> FP32 acc, deferred xb->d,
//  threadgroup LUT, zero sa/sb barriers, optional fused gate+up+SwiGLU)
// ============================================================================

inline short iq_grp_mma_fm(ushort l) { return ((l/4) & 4) + ((l/2) % 4); }
inline short iq_grp_mma_fn(ushort l) { return ((l/4) & 2)*2 + (l % 2)*2; }

struct iq_grp_meta {
    half     sc;
    uint16_t idx0;
    uint16_t idx1;
    uint16_t idx2; // IQ3_XXS only
    uint16_t idx3; // IQ3_XXS only
    uint8_t  sg0;
    uint8_t  sg1;
};

template<int IQ_KIND, bool H4_LUT>
inline void iq_grp_load_lut(threadgroup char * shmem, ushort tiitg, ushort nth) {
    if (IQ_KIND == 0) {
        if (H4_LUT) {
            threadgroup half4 * slut = (threadgroup half4 *) shmem;
            for (int i = tiitg; i < 512; i += nth) {
                const uint64_t g = iq2xs_grid[i];
                slut[2*i + 0] = half4(as_type<uchar4>((uint32_t) g));
                slut[2*i + 1] = half4(as_type<uchar4>((uint32_t)(g >> 32)));
            }
        } else {
            threadgroup uint64_t * s = (threadgroup uint64_t *) shmem;
            for (int i = tiitg; i < 512; i += nth) {
                s[i] = iq2xs_grid[i];
            }
        }
    } else if (IQ_KIND == 1) {
        threadgroup half4 * slut = (threadgroup half4 *) shmem;
        for (int i = tiitg; i < 256; i += nth) {
            slut[i] = half4(as_type<uchar4>(iq3xxs_grid[i]));
        }
    } else {
        if (H4_LUT) {
            threadgroup half4 * slut = (threadgroup half4 *) shmem;
            for (int i = tiitg; i < 1024; i += nth) {
                const uint64_t g = iq2s_grid[i];
                slut[2*i + 0] = half4(as_type<uchar4>((uint32_t) g));
                slut[2*i + 1] = half4(as_type<uchar4>((uint32_t)(g >> 32)));
            }
        } else {
            threadgroup uint64_t * s = (threadgroup uint64_t *) shmem;
            for (int i = tiitg; i < 1024; i += nth) {
                s[i] = iq2s_grid[i];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template<int IQ_KIND>
inline iq_grp_meta iq_grp_load_meta(device const char * blk_ptr, short il) {
    iq_grp_meta m;
    const short ib32 = il >> 1;
    const short h    = il & 1;
    if (IQ_KIND == 0) {
        device const block_iq2_xs * xb = (device const block_iq2_xs *) blk_ptr;
        m.sc = (half)(1 + 2 * (int)((xb->scales[ib32] >> (4*h)) & 0xFu));
        const uint q0   = xb->qs[2*il + 0];
        const uint q1   = xb->qs[2*il + 1];
        const uint s7_0 = q0 >> 9;
        const uint s7_1 = q1 >> 9;
        m.idx0 = (uint16_t)(q0 & 511u);
        m.idx1 = (uint16_t)(q1 & 511u);
        m.idx2 = 0;
        m.idx3 = 0;
        m.sg0  = (uint8_t)(s7_0 | ((popcount(s7_0) & 1u) << 7));
        m.sg1  = (uint8_t)(s7_1 | ((popcount(s7_1) & 1u) << 7));
    } else if (IQ_KIND == 1) {
        device const block_iq3_xxs * xb = (device const block_iq3_xxs *) blk_ptr;
        device const uint16_t * gas = (device const uint16_t *)(xb->qs + QK_K/4) + 2*ib32;
        const uint32_t aux32 = (uint32_t) gas[0] | ((uint32_t) gas[1] << 16);
        m.sc = (half)(1 + 2 * (int)(aux32 >> 28));
        const uint s7_0 = (aux32 >> (14*h    )) & 127u;
        const uint s7_1 = (aux32 >> (14*h + 7)) & 127u;
        m.sg0 = (uint8_t)(s7_0 | ((popcount(s7_0) & 1u) << 7));
        m.sg1 = (uint8_t)(s7_1 | ((popcount(s7_1) & 1u) << 7));
        device const uint16_t * q16 = (device const uint16_t *) xb->qs + 2*il;
        const uint16_t qa = q16[0];
        const uint16_t qb = q16[1];
        m.idx0 = qa & 0xFFu;
        m.idx2 = qa >> 8;
        m.idx1 = qb & 0xFFu;
        m.idx3 = qb >> 8;
    } else {
        device const block_iq2_s * xb = (device const block_iq2_s *) blk_ptr;
        m.sc = (half)(1 + 2 * (int)((xb->scales[ib32] >> (4*h)) & 0xFu));
        const uint16_t qs2 = ((device const uint16_t *) xb->qs)[il];
        const uint16_t sg2 = ((device const uint16_t *)(xb->qs + QK_K/8))[il];
        const uint qh_nib  = xb->qh[ib32] >> (4*h);
        m.idx0 = (uint16_t)((qs2 & 0xFFu) | ((qh_nib << 8) & 0x300u));
        m.idx1 = (uint16_t)((qs2 >> 8)    | ((qh_nib << 6) & 0x300u));
        m.idx2 = 0;
        m.idx3 = 0;
        m.sg0  = (uint8_t)(sg2 & 0xFFu);
        m.sg1  = (uint8_t)(sg2 >> 8);
    }
    return m;
}

template<int IQ_KIND, bool H4_LUT>
inline void iq_grp_deq_part(
        thread const iq_grp_meta & m,
        short part,
        threadgroup const char * shmem,
        thread half4 & w0,
        thread half4 & w1) {
    const uint s0 = (part == 0) ? (uint) m.sg0 : ((uint) m.sg0 >> 4);
    const uint s1 = (part == 0) ? (uint) m.sg1 : ((uint) m.sg1 >> 4);
    if (IQ_KIND == 1) {
        threadgroup const half4 * slut = (threadgroup const half4 *) shmem;
        const half4 v0 = slut[(part == 0) ? m.idx0 : m.idx2];
        const half4 v1 = slut[(part == 0) ? m.idx1 : m.idx3];
        w0 = select(v0, -v0, bool4(s0 & 1u, s0 & 2u, s0 & 4u, s0 & 8u)) * m.sc;
        w1 = select(v1, -v1, bool4(s1 & 1u, s1 & 2u, s1 & 4u, s1 & 8u)) * m.sc;
    } else if (H4_LUT) {
        threadgroup const half4 * slut = (threadgroup const half4 *) shmem;
        const half4 v0 = slut[((uint) m.idx0 << 1) + part];
        const half4 v1 = slut[((uint) m.idx1 << 1) + part];
        w0 = select(v0, -v0, bool4(s0 & 1u, s0 & 2u, s0 & 4u, s0 & 8u)) * m.sc;
        w1 = select(v1, -v1, bool4(s1 & 1u, s1 & 2u, s1 & 4u, s1 & 8u)) * m.sc;
    } else {
        threadgroup const uint64_t * svalues = (threadgroup const uint64_t *) shmem;
        const uint64_t g0 = svalues[m.idx0];
        const uint64_t g1 = svalues[m.idx1];
        const half4 v0 = half4(as_type<uchar4>(part == 0 ? (uint32_t) g0 : (uint32_t)(g0 >> 32)));
        const half4 v1 = half4(as_type<uchar4>(part == 0 ? (uint32_t) g1 : (uint32_t)(g1 >> 32)));
        w0 = select(v0, -v0, bool4(s0 & 1u, s0 & 2u, s0 & 4u, s0 & 8u)) * m.sc;
        w1 = select(v1, -v1, bool4(s1 & 1u, s1 & 2u, s1 & 4u, s1 & 8u)) * m.sc;
    }
}

template<int IQ_KIND>
constexpr inline uint iq_grp_blk_bytes() {
    return (IQ_KIND == 0) ? sizeof(block_iq2_xs) : ((IQ_KIND == 1) ? sizeof(block_iq3_xxs) : sizeof(block_iq2_s));
}

template<int IQ_KIND, short NT, short R_OUTER, bool FUSED, bool H4_LUT, short FM>
inline void iq_grp_run(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char * g_mat,
        device const char * u_mat,
        device const char * src1,
        device const int32_t * ids_i32,
        device       char * dst,
        threadgroup const char * shmem,
        int   idb,
        short nr1,
        int   r0_base,
        short fm,
        short fn) {
    device const float4 * src1_f4 = (device const float4 *) src1 + 2*fm;
    uint32_t y0_off[FM];
    uint32_t y1_off[FM];
    FOR_UNROLL (short f = 0; f < FM; ++f) {
        const int   id0   = ids_i32[idb + min((short)(8*f + fn),     (short)(nr1 - 1))];
        const int   id1   = ids_i32[idb + min((short)(8*f + fn + 1), (short)(nr1 - 1))];
        const short i11_0 = (id0 % args.ne20) % args.ne11;
        const int   idt0  = id0 / args.ne20;
        const short i11_1 = (id1 % args.ne20) % args.ne11;
        const int   idt1  = id1 / args.ne20;
        y0_off[f] = (uint32_t)(((uint64_t) idt0 * args.nb12 + (uint64_t) i11_0 * args.nb11) >> 4);
        y1_off[f] = (uint32_t)(((uint64_t) idt1 * args.nb12 + (uint64_t) i11_1 * args.nb11) >> 4);
    }

    const int   nblk     = args.ne00 >> 8;
    const short fn_half  = fn >> 1;
    constexpr uint BLK_B = iq_grp_blk_bytes<IQ_KIND>();
    constexpr float post = (IQ_KIND == 1) ? 0.25f : 0.125f;

    for (short ro = 0; ro < R_OUTER; ++ro) {
        const int r0_sg = r0_base + ro * (8 * NT);
        if (r0_sg >= args.ne0) {
            break;
        }

        float acc_g[NT][FM][2];
        float acc_u[FUSED ? NT : 1][FUSED ? FM : 1][2];
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            FOR_UNROLL (short f = 0; f < FM; ++f) {
                acc_g[t][f][0] = 0.0f;
                acc_g[t][f][1] = 0.0f;
                if (FUSED) {
                    acc_u[t][f][0] = 0.0f;
                    acc_u[t][f][1] = 0.0f;
                }
            }
        }

        for (int iblk = 0; iblk < nblk; ++iblk) {
            for (short pass = 0; pass < (FUSED ? 2 : 1); ++pass) {
                device const char * mat = (pass == 0) ? g_mat : u_mat;

                simdgroup_float8x8 mp[NT][FM];
                FOR_UNROLL (short t = 0; t < NT; ++t) {
                    FOR_UNROLL (short f = 0; f < FM; ++f) {
                        mp[t][f] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                    }
                }

                for (short gs = 0; gs < 4; ++gs) {
                    const int   g  = (iblk << 2) + gs;
                    const short il = (gs << 2) + fn_half;

                    iq_grp_meta meta[NT];
                    FOR_UNROLL (short t = 0; t < NT; ++t) {
                        const int r = min(r0_sg + 8*t + fm, args.ne0 - 1);
                        meta[t] = iq_grp_load_meta<IQ_KIND>(mat + (uint64_t) r * args.nb01 + (uint64_t) iblk * BLK_B, il);
                    }

                    FOR_UNROLL (short part = 0; part < 2; ++part) {
                        half4 w0[NT], w1[NT];
                        FOR_UNROLL (short t = 0; t < NT; ++t) {
                            iq_grp_deq_part<IQ_KIND, H4_LUT>(meta[t], part, shmem, w0[t], w1[t]);
                        }

                        FOR_UNROLL (short f = 0; f < FM; ++f) {
                            const float4 a = src1_f4[y0_off[f] + 16*g + part];
                            const float4 b = src1_f4[y1_off[f] + 16*g + part];
                            FOR_UNROLL (short s = 0; s < 4; ++s) {
                                simdgroup_float8x8 mb;
                                mb.thread_elements()[0] = a[s];
                                mb.thread_elements()[1] = b[s];
                                FOR_UNROLL (short t = 0; t < NT; ++t) {
                                    simdgroup_half8x8 ma;
                                    ma.thread_elements()[0] = w0[t][s];
                                    ma.thread_elements()[1] = w1[t][s];
                                    simdgroup_multiply_accumulate(mp[t][f], ma, mb, mp[t][f]);
                                }
                            }
                        }
                    }
                }

                FOR_UNROLL (short t = 0; t < NT; ++t) {
                    const int r = min(r0_sg + 8*t + fm, args.ne0 - 1);
                    const float df = (float)(*(device const half *)(mat + (uint64_t) r * args.nb01 + (uint64_t) iblk * BLK_B));
                    FOR_UNROLL (short f = 0; f < FM; ++f) {
                        if (!FUSED || pass == 0) {
                            acc_g[t][f][0] = fma(df, mp[t][f].thread_elements()[0], acc_g[t][f][0]);
                            acc_g[t][f][1] = fma(df, mp[t][f].thread_elements()[1], acc_g[t][f][1]);
                        } else {
                            acc_u[t][f][0] = fma(df, mp[t][f].thread_elements()[0], acc_u[t][f][0]);
                            acc_u[t][f][1] = fma(df, mp[t][f].thread_elements()[1], acc_u[t][f][1]);
                        }
                    }
                }
            }
        }

        // Re-read token ids in epilogue to avoid keeping 4*FM integer registers live across the K loop.
        FOR_UNROLL (short f = 0; f < FM; ++f) {
            if (8*f + fn < nr1) {
                const int   id0  = ids_i32[idb + 8*f + fn];
                const short ide0 = id0 % args.ne20;
                const int   idt0 = id0 / args.ne20;
                device float * d0 = (device float *) dst + (uint64_t) ide0 * args.ne0 + (uint64_t) idt0 * args.ne1 * args.ne0;
                FOR_UNROLL (short t = 0; t < NT; ++t) {
                    const int r = r0_sg + 8*t + fm;
                    if (r < args.ne0) {
                        const float g = acc_g[t][f][0] * post;
                        d0[r] = FUSED ? ((g / (1.0f + exp(-g))) * (acc_u[t][f][0] * post)) : g;
                    }
                }
            }
            if (8*f + fn + 1 < nr1) {
                const int   id1  = ids_i32[idb + 8*f + fn + 1];
                const short ide1 = id1 % args.ne20;
                const int   idt1 = id1 / args.ne20;
                device float * d1 = (device float *) dst + (uint64_t) ide1 * args.ne0 + (uint64_t) idt1 * args.ne1 * args.ne0;
                FOR_UNROLL (short t = 0; t < NT; ++t) {
                    const int r = r0_sg + 8*t + fm;
                    if (r < args.ne0) {
                        const float g = acc_g[t][f][1] * post;
                        d1[r] = FUSED ? ((g / (1.0f + exp(-g))) * (acc_u[t][f][1] * post)) : g;
                    }
                }
            }
        }
    }
}

template<int IQ_KIND, short NT, short NSG, short R_OUTER, bool FUSED, bool H4_LUT, short FM_MAX>
kernel void kernel_mul_mm_id_iq_grp(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device const char * htpe,
        device const char * hids,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    device const uint32_t * tpe_u32 = (device const uint32_t *) htpe;
    const int tile = tgpig.x;
    if (tile >= (int) tpe_u32[0]) {
        return;
    }

    iq_grp_load_lut<IQ_KIND, H4_LUT>(shmem, sgitg * 32 + tiisg, NSG * 32);

    const int   im  = (int)   tpe_u32[3 + 3*tile + 0];
    const int   idb = (int)   tpe_u32[3 + 3*tile + 1];
    const short nr1 = (short) tpe_u32[3 + 3*tile + 2];

    const short fm      = iq_grp_mma_fm(tiisg);
    const short fn      = iq_grp_mma_fn(tiisg);
    const int   r0_base = (tgpig.y * NSG + sgitg) * (8 * NT * R_OUTER);
    if (r0_base >= args.ne0) {
        return;
    }

    device const char    * g_mat   = src0_gate + (uint64_t) im * args.nb02;
    device const char    * u_mat   = FUSED ? (src0_up + (uint64_t) im * args.nb02) : g_mat;
    device const int32_t * ids_i32 = (device const int32_t *) hids;

    // Dynamic active-row fragment dispatch (Splash-M1 moe_mma_live_rows pattern):
    // nr1 is uniform across the threadgroup, so inactive 8-row fragments execute zero MMAs.
    // For FM_MAX=2 (NT=1, RO=2/4), nr1<=8 uses NT=2, RO/2 (same rows/SG, full MMA ILP!).
    constexpr short NT_FM1 = (NT == 1 && R_OUTER >= 2) ? 2 : NT;
    constexpr short RO_FM1 = (NT == 1 && R_OUTER >= 2) ? (R_OUTER / 2) : R_OUTER;
    if (FM_MAX == 1) {
        iq_grp_run<IQ_KIND, NT, R_OUTER, FUSED, H4_LUT, 1>(args, g_mat, u_mat, src1, ids_i32, dst, shmem, idb, nr1, r0_base, fm, fn);
    } else if (FM_MAX == 2) {
        if (nr1 <= 8) {
            iq_grp_run<IQ_KIND, NT_FM1, RO_FM1, FUSED, H4_LUT, 1>(args, g_mat, u_mat, src1, ids_i32, dst, shmem, idb, nr1, r0_base, fm, fn);
        } else {
            iq_grp_run<IQ_KIND, NT, R_OUTER, FUSED, H4_LUT, 2>(args, g_mat, u_mat, src1, ids_i32, dst, shmem, idb, nr1, r0_base, fm, fn);
        }
    } else {
        if (nr1 <= 8) {
            iq_grp_run<IQ_KIND, NT_FM1, RO_FM1, FUSED, H4_LUT, 1>(args, g_mat, u_mat, src1, ids_i32, dst, shmem, idb, nr1, r0_base, fm, fn);
        } else if (nr1 <= 16) {
            iq_grp_run<IQ_KIND, NT, R_OUTER, FUSED, H4_LUT, 2>(args, g_mat, u_mat, src1, ids_i32, dst, shmem, idb, nr1, r0_base, fm, fn);
        } else if (nr1 <= 24) {
            iq_grp_run<IQ_KIND, NT, R_OUTER, FUSED, H4_LUT, 3>(args, g_mat, u_mat, src1, ids_i32, dst, shmem, idb, nr1, r0_base, fm, fn);
        } else {
            iq_grp_run<IQ_KIND, NT, R_OUTER, FUSED, H4_LUT, 4>(args, g_mat, u_mat, src1, ids_i32, dst, shmem, idb, nr1, r0_base, fm, fn);
        }
    }
}

typedef decltype(kernel_mul_mm_id_iq_grp<0, 2, 4, 1, false, true, 1>) mul_mm_id_iq_grp_t;

// IQ2_XS (8 KB half4 shmem: FM1=NT2,RO1; FM2=NT1,RO2 [th_max=576]; FM4=NT2,RO1 for large M>36)
template [[host_name("kernel_mul_mm_id_iq_grp_iq2_xs_f32_nt2_s4_fm1")]]        kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<0, 2, 4, 1, false, true, 1>;
template [[host_name("kernel_mul_mm_id_iq_grp_iq2_xs_f32_nt1_s4_ro2_fm2")]]    kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<0, 1, 4, 2, false, true, 2>;
template [[host_name("kernel_mul_mm_id_iq_grp_iq2_xs_f32_nt2_s4_fm4")]]        kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<0, 2, 4, 1, false, true, 4>;
template [[host_name("kernel_mul_mm_id_iq_grp_swiglu_iq2_xs_f32_nt2_s4_fm1")]] kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<0, 2, 4, 1, true,  true, 1>;
template [[host_name("kernel_mul_mm_id_iq_grp_swiglu_iq2_xs_f32_nt1_s4_ro2_fm2")]] kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<0, 1, 4, 2, true,  true, 2>;
template [[host_name("kernel_mul_mm_id_iq_grp_swiglu_iq2_xs_f32_nt2_s4_fm4")]] kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<0, 2, 4, 1, true,  true, 4>;

// IQ3_XXS (2 KB half4 shmem)
template [[host_name("kernel_mul_mm_id_iq_grp_iq3_xxs_f32_nt2_s4_fm1")]]       kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<1, 2, 4, 1, false, true, 1>;
template [[host_name("kernel_mul_mm_id_iq_grp_iq3_xxs_f32_nt1_s4_ro2_fm2")]]   kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<1, 1, 4, 2, false, true, 2>;
template [[host_name("kernel_mul_mm_id_iq_grp_iq3_xxs_f32_nt2_s4_fm4")]]       kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<1, 2, 4, 1, false, true, 4>;
template [[host_name("kernel_mul_mm_id_iq_grp_iq3_xxs_f32_nt4_s4_fm1")]]       kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<1, 4, 4, 1, false, true, 1>;
template [[host_name("kernel_mul_mm_id_iq_grp_iq3_xxs_f32_nt1_s4_ro4_fm2")]]   kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<1, 1, 4, 4, false, true, 2>;
template [[host_name("kernel_mul_mm_id_iq_grp_iq3_xxs_f32_nt2_s4_ro2_fm4")]]   kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<1, 2, 4, 2, false, true, 4>;
template [[host_name("kernel_mul_mm_id_iq_grp_swiglu_iq3_xxs_f32_nt2_s4_fm1")]]kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<1, 2, 4, 1, true,  true, 1>;
template [[host_name("kernel_mul_mm_id_iq_grp_swiglu_iq3_xxs_f32_nt1_s4_ro2_fm2")]] kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<1, 1, 4, 2, true,  true, 2>;
template [[host_name("kernel_mul_mm_id_iq_grp_swiglu_iq3_xxs_f32_nt2_s4_fm4")]] kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<1, 2, 4, 1, true,  true, 4>;

// IQ2_S (16 KB half4 shmem on Apple7+: FM2=NT1,RO2/4 [th_max=576 -> 2 TGs/core]; FM4=NT2,RO1/2 for M>36)
template [[host_name("kernel_mul_mm_id_iq_grp_iq2_s_f32_nt2_s8_h4_fm1")]]             kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<2, 2, 8, 1, false, true,  1>;
template [[host_name("kernel_mul_mm_id_iq_grp_iq2_s_f32_nt1_s8_ro2_h4_fm2")]]         kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<2, 1, 8, 2, false, true,  2>;
template [[host_name("kernel_mul_mm_id_iq_grp_iq2_s_f32_nt2_s8_h4_fm4")]]             kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<2, 2, 8, 1, false, true,  4>;
template [[host_name("kernel_mul_mm_id_iq_grp_iq2_s_f32_nt2_s8_ro2_h4_fm1")]]         kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<2, 2, 8, 2, false, true,  1>;
template [[host_name("kernel_mul_mm_id_iq_grp_iq2_s_f32_nt1_s8_ro4_h4_fm2")]]         kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<2, 1, 8, 4, false, true,  2>;
template [[host_name("kernel_mul_mm_id_iq_grp_iq2_s_f32_nt2_s8_ro2_h4_fm4")]]         kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<2, 2, 8, 2, false, true,  4>;
template [[host_name("kernel_mul_mm_id_iq_grp_swiglu_iq2_s_f32_nt2_s8_h4_fm1")]]      kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<2, 2, 8, 1, true,  true,  1>;
template [[host_name("kernel_mul_mm_id_iq_grp_swiglu_iq2_s_f32_nt1_s8_ro2_h4_fm2")]]  kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<2, 1, 8, 2, true,  true,  2>;
template [[host_name("kernel_mul_mm_id_iq_grp_swiglu_iq2_s_f32_nt2_s8_h4_fm4")]]      kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<2, 2, 8, 1, true,  true,  4>;
template [[host_name("kernel_mul_mm_id_iq_grp_iq2_s_f32_nt2_s4_u64_fm1")]]            kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<2, 2, 4, 1, false, false, 1>;
template [[host_name("kernel_mul_mm_id_iq_grp_iq2_s_f32_nt1_s4_ro2_u64_fm2")]]        kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<2, 1, 4, 2, false, false, 2>;
template [[host_name("kernel_mul_mm_id_iq_grp_iq2_s_f32_nt2_s4_u64_fm4")]]            kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<2, 2, 4, 1, false, false, 4>;
template [[host_name("kernel_mul_mm_id_iq_grp_swiglu_iq2_s_f32_nt2_s4_u64_fm1")]]     kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<2, 2, 4, 1, true,  false, 1>;
template [[host_name("kernel_mul_mm_id_iq_grp_swiglu_iq2_s_f32_nt1_s4_ro2_u64_fm2")]] kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<2, 1, 4, 2, true,  false, 2>;
template [[host_name("kernel_mul_mm_id_iq_grp_swiglu_iq2_s_f32_nt2_s4_u64_fm4")]]     kernel mul_mm_id_iq_grp_t kernel_mul_mm_id_iq_grp<2, 2, 4, 1, true,  false, 4>;
