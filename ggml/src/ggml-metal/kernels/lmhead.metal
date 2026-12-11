#include "common.h"
#include "dequantize.h"

// ============================================================================
// 1. Fused exact-FP32 DFlash-2 depthwise dynamic convolution
//    Replaces ~16 ggml ops per call (x20 calls/draft = -300 dispatches/draft).
// ============================================================================

kernel void kernel_dflash2_conv_f32_4(
        constant ggml_metal_kargs_dflash2_conv & args,
        device const char * hidden,
        device const char * dynamic,
        device const char * base,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3 ntg  [[threads_per_threadgroup]]) {
    const int c   = (int)(tgpig.x * ntg.x + tpitg.x) * 4;
    const int tok = (int)tgpig.y;
    if (c >= args.hidden_size || tok >= args.n_tokens) {
        return;
    }

    const int pos    = tok % args.block_size;
    const int g      = c / args.group_size;
    const int n_taps = min(args.kernel_size, pos + 1);

    device const float * dyn_tok = (device const float *)(dynamic + (uint64_t)tok * args.nb_d1)
                                 + args.side * (args.kernel_size * args.n_groups);
    device const char  * base_side = base + (uint64_t)args.side * args.nb_b2;

    float4 acc = float4(0.0f);
    for (int tap = 0; tap < n_taps; ++tap) {
        const float  dc = dyn_tok[tap * args.n_groups + g];
        const float4 bv = float4(*(device const packed_float4 *)((device const float *)(base_side + (uint64_t)tap * args.nb_b1) + c));
        const float4 hv = float4(*(device const packed_float4 *)((device const float *)(hidden + (uint64_t)(tok - tap) * args.nb_h1) + c));
        acc += (bv + dc) * hv;
    }

    *(device packed_float4 *)((device float *)(dst + (uint64_t)tok * args.nb_o1) + c) = packed_float4(acc);
}

kernel void kernel_dflash2_conv_f32(
        constant ggml_metal_kargs_dflash2_conv & args,
        device const char * hidden,
        device const char * dynamic,
        device const char * base,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3 ntg  [[threads_per_threadgroup]]) {
    const int c   = (int)(tgpig.x * ntg.x + tpitg.x);
    const int tok = (int)tgpig.y;
    if (c >= args.hidden_size || tok >= args.n_tokens) {
        return;
    }

    const int pos    = tok % args.block_size;
    const int g      = c / args.group_size;
    const int n_taps = min(args.kernel_size, pos + 1);

    device const float * dyn_tok = (device const float *)(dynamic + (uint64_t)tok * args.nb_d1)
                                 + args.side * (args.kernel_size * args.n_groups);
    device const char  * base_side = base + (uint64_t)args.side * args.nb_b2;

    float acc = 0.0f;
    for (int tap = 0; tap < n_taps; ++tap) {
        const float dc = dyn_tok[tap * args.n_groups + g];
        const float bv = ((device const float *)(base_side + (uint64_t)tap * args.nb_b1))[c];
        const float hv = ((device const float *)(hidden + (uint64_t)(tok - tap) * args.nb_h1))[c];
        acc += (bv + dc) * hv;
    }

    ((device float *)(dst + (uint64_t)tok * args.nb_o1))[c] = acc;
}

// ============================================================================
// 2. High-occupancy batched gather-row rescore (ggml_internal_mul_mv_gather)
//    Each SIMDgroup scores NR0 (2 for Q4_K/Q6_K, 4 for Q4_0/Q8_0) shortlisted
//    rows of token t simultaneously, reusing X[:, t] in registers at 100% SIMD occupancy.
//    Grid: (ceil(K_short / (NSG * NR0)), n_tok, 1), TG: (32, NSG, 1).
// ============================================================================

[[host_name("kernel_mul_mv_gather_q4_K_f32")]]
kernel void kernel_mul_mv_gather_q4_K_f32(
        constant ggml_metal_kargs_mul_mv_gather & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 4;
    constexpr short NR0 = 2;
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const int tok    = (int)tgpig.y;
    const int k_base = ((int)tgpig.x * NSG + (int)sgitg) * NR0;
    if (tok >= args.ne11 || k_base >= args.ne20) {
        return;
    }

    device const int32_t * ids_row = (device const int32_t *)(src2 + (uint64_t)tok * args.nb21);
    device const block_q4_K * ax[NR0];
    bool valid[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int k = k_base + row;
        const int32_t id = (k < args.ne20) ? ids_row[k] : -1;
        valid[row] = (k < args.ne20) && (id >= 0) && (id < args.ne01);
        const int32_t r_idx = valid[row] ? id : 0;
        ax[row] = (device const block_q4_K *)(src0 + (uint64_t)r_idx * args.nb01);
    }

    const short ix = tiisg / 8; // 0..3
    const short it = tiisg % 8; // 0..7
    const short iq = it / 4;    // 0 or 1
    const short ir = it % 4;    // 0..3

    const int nb = args.ne00 / QK_K;
    device const float * y4 = (device const float *)(src1 + (uint64_t)tok * args.nb11)
                            + ix * QK_K + 64 * iq + 8 * ir;

    float sumf[NR0] = { 0.f };
    const short qs_off = 32 * iq + 8 * ir;

    for (int ib = ix; ib < nb; ib += 4) {
        {
            const float4 yl0 = float4(*(device const packed_float4 *)(y4 +  0));
            const float4 yl1 = float4(*(device const packed_float4 *)(y4 +  4));
            const float4 yl2 = float4(*(device const packed_float4 *)(y4 + 32));
            const float4 yl3 = float4(*(device const packed_float4 *)(y4 + 36));
            const float4 sy01 = yl0 + yl1;
            const float4 sy23 = yl2 + yl3;
            const float sumy0 = (sy01[0] + sy01[1]) + (sy01[2] + sy01[3]);
            const float sumy1 = (sy23[0] + sy23[1]) + (sy23[2] + sy23[3]);

            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                device const block_q4_K * xb = ax[row] + ib;
                device const uint16_t * sc = (device const uint16_t *)xb->scales + iq;
                const uint16_t s_lo = sc[0] & kmask1;
                const uint16_t m_lo = sc[2] & kmask1;
                device const uint8_t * q1 = xb->qs + qs_off;
                const uchar4 vq1a = uchar4(*(device const packed_uchar4 *)(q1 + 0));
                const uchar4 vq1b = uchar4(*(device const packed_uchar4 *)(q1 + 4));
                const float s0 = dot(yl0, float4(vq1a & 0x0F)) + dot(yl1, float4(vq1b & 0x0F));
                const float s1 = dot(yl2, float4(vq1a >> 4  )) + dot(yl3, float4(vq1b >> 4  ));
                const float2 dm = float2(xb->dm);
                sumf[row] += dm.x * (s0 * float(s_lo & 0xFF) + s1 * float(s_lo >> 8)) -
                             dm.y * (sumy0 * float(m_lo & 0xFF) + sumy1 * float(m_lo >> 8));
            }
        }
        {
            const float4 yh0 = float4(*(device const packed_float4 *)(y4 + 128));
            const float4 yh1 = float4(*(device const packed_float4 *)(y4 + 132));
            const float4 yh2 = float4(*(device const packed_float4 *)(y4 + 160));
            const float4 yh3 = float4(*(device const packed_float4 *)(y4 + 164));
            const float4 sy45 = yh0 + yh1;
            const float4 sy67 = yh2 + yh3;
            const float sumy2 = (sy45[0] + sy45[1]) + (sy45[2] + sy45[3]);
            const float sumy3 = (sy67[0] + sy67[1]) + (sy67[2] + sy67[3]);

            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                device const block_q4_K * xb = ax[row] + ib;
                device const uint16_t * sc = (device const uint16_t *)xb->scales + iq;
                const uint16_t s_hi = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
                const uint16_t m_hi = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
                device const uint8_t * q2 = xb->qs + qs_off + 64;
                const uchar4 vq2a = uchar4(*(device const packed_uchar4 *)(q2 + 0));
                const uchar4 vq2b = uchar4(*(device const packed_uchar4 *)(q2 + 4));
                const float s2 = dot(yh0, float4(vq2a & 0x0F)) + dot(yh1, float4(vq2b & 0x0F));
                const float s3 = dot(yh2, float4(vq2a >> 4  )) + dot(yh3, float4(vq2b >> 4  ));
                const float2 dm = float2(xb->dm);
                sumf[row] += dm.x * (s2 * float(s_hi & 0xFF) + s3 * float(s_hi >> 8)) -
                             dm.y * (sumy2 * float(m_hi & 0xFF) + sumy3 * float(m_hi >> 8));
            }
        }
        y4 += 4 * QK_K;
    }

    device float * dst_row = (device float *)(dst + (uint64_t)tok * args.nb1);
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0 && k_base + row < args.ne20) {
            dst_row[k_base + row] = valid[row] ? tot : 0.0f;
        }
    }
}

[[host_name("kernel_mul_mv_gather_q6_K_f32")]]
kernel void kernel_mul_mv_gather_q6_K_f32(
        constant ggml_metal_kargs_mul_mv_gather & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 4;
    constexpr short NR0 = 2;

    const int tok    = (int)tgpig.y;
    const int k_base = ((int)tgpig.x * NSG + (int)sgitg) * NR0;
    if (tok >= args.ne11 || k_base >= args.ne20) {
        return;
    }

    device const int32_t * ids_row = (device const int32_t *)(src2 + (uint64_t)tok * args.nb21);
    device const block_q6_K * ax[NR0];
    bool valid[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int k = k_base + row;
        const int32_t id = (k < args.ne20) ? ids_row[k] : -1;
        valid[row] = (k < args.ne20) && (id >= 0) && (id < args.ne01);
        const int32_t r_idx = valid[row] ? id : 0;
        ax[row] = (device const block_q6_K *)(src0 + (uint64_t)r_idx * args.nb01);
    }

    const int nb = args.ne00 / QK_K;
    device const float * yy = (device const float *)(src1 + (uint64_t)tok * args.nb11);

    float sumf[NR0] = { 0.f };

    const short ix  = tiisg / 16;
    const short tid = tiisg % 16;
    const short ip  = tid / 8;
    const short il  = tid % 8;
    const short l0  = 4 * il;
    const short is  = 8 * ip + l0 / 16;

    const short y_offset   = 128 * ip + l0;
    const short q_offset_l =  64 * ip + l0;
    const short q_offset_h =  32 * ip + l0;

    for (int i = ix; i < nb; i += 2) {
        device const float * y = yy + i * QK_K + y_offset;

        const float4 y0 = float4(*(device const packed_float4 *)(y +  0));
        const float4 y1 = float4(*(device const packed_float4 *)(y + 32));
        const float4 y2 = float4(*(device const packed_float4 *)(y + 64));
        const float4 y3 = float4(*(device const packed_float4 *)(y + 96));

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const block_q6_K * xb = ax[row] + i;
            const uchar4 vq1 = as_type<uchar4>(ushort2(*(device const packed_ushort2 *)(xb->ql + q_offset_l     )));
            const uchar4 vq2 = as_type<uchar4>(ushort2(*(device const packed_ushort2 *)(xb->ql + q_offset_l + 32)));
            const uchar4 vqh = as_type<uchar4>(ushort2(*(device const packed_ushort2 *)(xb->qh + q_offset_h     )));

            const float s0 = dot(y0, float4(char4((vq1 & 0x0F) | ((vqh & 0x03) << 4)) - 32));
            const float s1 = dot(y1, float4(char4((vq2 & 0x0F) | ((vqh & 0x0C) << 2)) - 32));
            const float s2 = dot(y2, float4(char4((vq1 >> 4  ) | ((vqh & 0x30)     )) - 32));
            const float s3 = dot(y3, float4(char4((vq2 >> 4  ) | ((vqh & 0xC0) >> 2)) - 32));

            device const int8_t * sc = xb->scales + is;
            sumf[row] += (float)xb->d * (s0 * sc[0] + s1 * sc[2] + s2 * sc[4] + s3 * sc[6]);
        }
    }

    device float * dst_row = (device float *)(dst + (uint64_t)tok * args.nb1);
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0 && k_base + row < args.ne20) {
            dst_row[k_base + row] = valid[row] ? tot : 0.0f;
        }
    }
}

[[host_name("kernel_mul_mv_gather_q4_0_f32")]]
kernel void kernel_mul_mv_gather_q4_0_f32(
        constant ggml_metal_kargs_mul_mv_gather & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 4;
    constexpr short NR0 = 4;

    const int tok    = (int)tgpig.y;
    const int k_base = ((int)tgpig.x * NSG + (int)sgitg) * NR0;
    if (tok >= args.ne11 || k_base >= args.ne20) {
        return;
    }

    device const int32_t * ids_row = (device const int32_t *)(src2 + (uint64_t)tok * args.nb21);
    device const block_q4_0 * ax[NR0];
    bool valid[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int k = k_base + row;
        const int32_t id = (k < args.ne20) ? ids_row[k] : -1;
        valid[row] = (k < args.ne20) && (id >= 0) && (id < args.ne01);
        const int32_t r_idx = valid[row] ? id : 0;
        ax[row] = (device const block_q4_0 *)(src0 + (uint64_t)r_idx * args.nb01);
    }

    const int   nb = args.ne00 / QK4_0;
    const short ix = tiisg / 2;         // 0..15
    const short il = (tiisg % 2) * 8;   // 0 or 8

    device const float * yb = (device const float *)(src1 + (uint64_t)tok * args.nb11)
                            + ix * QK4_0 + il;

    float sumf[NR0] = { 0.f };

    for (int ib = ix; ib < nb; ib += 16) {
        const float4 yl0 = float4(*(device const packed_float4 *)(yb +  0));
        const float4 yl1 = float4(*(device const packed_float4 *)(yb +  4));
        const float4 yh0 = float4(*(device const packed_float4 *)(yb + 16));
        const float4 yh1 = float4(*(device const packed_float4 *)(yb + 20));
        const float4 sy  = (yl0 + yl1) + (yh0 + yh1);
        const float sumy = (sy.x + sy.y) + (sy.z + sy.w);

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const block_q4_0 * xb = ax[row] + ib;
            const uchar4 q0 = uchar4(*(device const packed_uchar4 *)(xb->qs + il + 0));
            const uchar4 q1 = uchar4(*(device const packed_uchar4 *)(xb->qs + il + 4));
            const float s = dot(yl0, float4(q0 & 0x0F)) + dot(yl1, float4(q1 & 0x0F))
                          + dot(yh0, float4(q0 >> 4  )) + dot(yh1, float4(q1 >> 4  ));
            sumf[row] += float(xb->d) * (s - 8.0f * sumy);
        }

        yb += 16 * QK4_0;
    }

    device float * dst_row = (device float *)(dst + (uint64_t)tok * args.nb1);
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0 && k_base + row < args.ne20) {
            dst_row[k_base + row] = valid[row] ? tot : 0.0f;
        }
    }
}

[[host_name("kernel_mul_mv_gather_q8_0_f32")]]
kernel void kernel_mul_mv_gather_q8_0_f32(
        constant ggml_metal_kargs_mul_mv_gather & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 4;
    constexpr short NR0 = 4;

    const int tok    = (int)tgpig.y;
    const int k_base = ((int)tgpig.x * NSG + (int)sgitg) * NR0;
    if (tok >= args.ne11 || k_base >= args.ne20) {
        return;
    }

    device const int32_t * ids_row = (device const int32_t *)(src2 + (uint64_t)tok * args.nb21);
    device const block_q8_0 * ax[NR0];
    bool valid[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int k = k_base + row;
        const int32_t id = (k < args.ne20) ? ids_row[k] : -1;
        valid[row] = (k < args.ne20) && (id >= 0) && (id < args.ne01);
        const int32_t r_idx = valid[row] ? id : 0;
        ax[row] = (device const block_q8_0 *)(src0 + (uint64_t)r_idx * args.nb01);
    }

    const int   nb = args.ne00 / QK8_0;
    const short ix = tiisg / 4;         // 0..7
    const short il = (tiisg % 4) * 8;   // 0, 8, 16, 24

    device const float * yb = (device const float *)(src1 + (uint64_t)tok * args.nb11)
                            + ix * QK8_0 + il;

    float sumf[NR0] = { 0.f };

    for (int ib = ix; ib < nb; ib += 8) {
        const float4 y0 = float4(*(device const packed_float4 *)(yb + 0));
        const float4 y1 = float4(*(device const packed_float4 *)(yb + 4));

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const block_q8_0 * xb = ax[row] + ib;
            const char4 q0 = char4(*(device const packed_char4 *)(xb->qs + il + 0));
            const char4 q1 = char4(*(device const packed_char4 *)(xb->qs + il + 4));
            sumf[row] += float(xb->d) * (dot(y0, float4(q0)) + dot(y1, float4(q1)));
        }

        yb += 8 * QK8_0;
    }

    device float * dst_row = (device float *)(dst + (uint64_t)tok * args.nb1);
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0 && k_base + row < args.ne20) {
            dst_row[k_base + row] = valid[row] ? tot : 0.0f;
        }
    }
}

// ============================================================================
// 3. Fast Q1_0 coarse scan kernels for Apple7: Coalesced Four-Russians Nibble-LUT
//    - 4 lanes cooperate per output row (reading 16 contiguous bytes of qs[0..15]
//      in a single coalesced 16B load!), each doing just 8 LUT lookups/block.
//    - Each 4-lane group owns NR0 rows so 128..256 threads cover 64..128 rows/TG,
//      fully amortizing the nibble-LUT build across all rows!
//    - Uses half4 LUT for n=2..8 (4-8 KB shmem, 2x FP16 ALU, high th_max) with
//      FP32 per-block scale accumulation.
// ============================================================================

constant short FC_lmhead_q1_nsg  [[function_constant(FC_LMHEAD + 0)]];
constant short FC_lmhead_q1_ne12 [[function_constant(FC_LMHEAD + 1)]];
constant short FC_lmhead_q1_r2   [[function_constant(FC_LMHEAD + 2)]];
constant short FC_lmhead_q1_r3   [[function_constant(FC_LMHEAD + 3)]];

// n = 1: 4 blocks (128 nibbles = 8 KB float LUT) per barrier, 4 lanes/row x NR0=4 -> 128 rows/TG
[[host_name("kernel_lmhead_q1_0_lut1_f32")]]
kernel void kernel_lmhead_q1_0_lut1_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup float * lut [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tpitg[[thread_index_in_threadgroup]]) {
    constexpr int NR0 = 4;
    constexpr int GROUPS_PER_TG = 32; // 128 threads / 4 lanes per row
    constexpr int ROWS_PER_TG   = GROUPS_PER_TG * NR0; // 128 rows/TG

    const int grp   = (int)(tpitg >> 2); // 0..31
    const int lane4 = (int)(tpitg & 3);  // 0..3 (handles bytes 4*lane4..+3 = 8 nibbles)
    const int row0  = (int)tgpig.x * ROWS_PER_TG + grp * NR0;
    const int r1    = (int)tgpig.y;
    const int im    = (int)tgpig.z;

    const uint i12 = im % FC_lmhead_q1_ne12;
    const uint i13 = im / FC_lmhead_q1_ne12;

    const uint64_t batch_off0 = (i12 / FC_lmhead_q1_r2) * args.nb02 + (i13 / FC_lmhead_q1_r3) * args.nb03;
    const uint64_t offset1    = (uint64_t)r1 * args.nb11 + i12 * args.nb12 + i13 * args.nb13;

    device const block_q1_0 * ax[NR0];
    FOR_UNROLL (int r = 0; r < NR0; ++r) {
        const int rc = min(row0 + r, args.ne01 - 1);
        ax[r] = (device const block_q1_0 *)(src0 + (uint64_t)rc * args.nb01 + batch_off0);
    }
    device const float * y = (device const float *)(src1 + offset1);

    const int nb = args.ne00 / QK1_0;
    float acc[NR0] = { 0.0f };

    for (int ib0 = 0; ib0 < nb; ib0 += 4) {
        const int n_blk = min(4, nb - ib0);
        const int n_nib = n_blk * 32;

        if ((int)tpitg < n_nib) {
            const float4 yv = float4(*(device const packed_float4 *)(y + ib0 * QK1_0 + (int)tpitg * 4));
            const float a0 = yv.x, a1 = yv.y, a2 = yv.z, a3 = yv.w;
            const float p01 = a0 + a1, m01 = a0 - a1;
            const float p23 = a2 + a3, m23 = a2 - a3;
            threadgroup float * l = lut + (int)tpitg * 16;
            l[ 0] = -p01 - p23; l[ 1] =  m01 - p23; l[ 2] = -m01 - p23; l[ 3] =  p01 - p23;
            l[ 4] = -p01 + m23; l[ 5] =  m01 + m23; l[ 6] = -m01 + m23; l[ 7] =  p01 + m23;
            l[ 8] = -p01 - m23; l[ 9] =  m01 - m23; l[10] = -m01 - m23; l[11] =  p01 - m23;
            l[12] = -p01 + p23; l[13] =  m01 + p23; l[14] = -m01 + p23; l[15] =  p01 + p23;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int b = 0; b < n_blk; ++b) {
            threadgroup const float * lb = lut + b * 512 + lane4 * 128;
            FOR_UNROLL (int r = 0; r < NR0; ++r) {
                device const block_q1_0 * xb = ax[r] + ib0 + b;
                const ushort2 q2 = ushort2(*(device const packed_ushort2 *)(xb->qs + lane4 * 4));
                const uint w0 = (uint)q2.x;
                const uint w1 = (uint)q2.y;
                float s = (lb[  0 + ((w0 >>  0) & 0xFu)] + lb[ 16 + ((w0 >>  4) & 0xFu)])
                        + (lb[ 32 + ((w0 >>  8) & 0xFu)] + lb[ 48 + ((w0 >> 12) & 0xFu)])
                        + (lb[ 64 + ((w1 >>  0) & 0xFu)] + lb[ 80 + ((w1 >>  4) & 0xFu)])
                        + (lb[ 96 + ((w1 >>  8) & 0xFu)] + lb[112 + ((w1 >> 12) & 0xFu)]);
                acc[r] = fma(float(xb->d), s, acc[r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float * dst_f32 = (device float *)dst + (uint64_t)im * args.ne0 * args.ne1 + (uint64_t)r1 * args.ne0;
    FOR_UNROLL (int r = 0; r < NR0; ++r) {
        float tot = acc[r];
        tot += simd_shuffle_xor(tot, 1);
        tot += simd_shuffle_xor(tot, 2);
        if (lane4 == 0 && row0 + r < args.ne01) {
            dst_f32[row0 + r] = tot;
        }
    }
}

// n = 2..4: 2 blocks (64 nibbles = 8 KB half4 LUT) per barrier, 256 threads (4 lanes/row x NR0=2 -> 128 rows/TG, th_max=1024)
[[host_name("kernel_lmhead_q1_0_lut4_f32")]]
kernel void kernel_lmhead_q1_0_lut4_f32(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup half4 * lut [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tpitg[[thread_index_in_threadgroup]]) {
    constexpr int NR0 = 2;
    constexpr int GROUPS_PER_TG = 64; // 256 threads / 4 lanes per row
    constexpr int ROWS_PER_TG   = GROUPS_PER_TG * NR0; // 128 rows/TG

    const int grp   = (int)(tpitg >> 2); // 0..63
    const int lane4 = (int)(tpitg & 3);  // 0..3
    const int row0  = (int)tgpig.x * ROWS_PER_TG + grp * NR0;
    const int r1_0  = (int)tgpig.y * 4;
    const int im    = (int)tgpig.z;

    const uint i12 = im % FC_lmhead_q1_ne12;
    const uint i13 = im / FC_lmhead_q1_ne12;

    const uint64_t batch_off0 = (i12 / FC_lmhead_q1_r2) * args.nb02 + (i13 / FC_lmhead_q1_r3) * args.nb03;
    const uint64_t batch_off1 = i12 * args.nb12 + i13 * args.nb13;

    device const block_q1_0 * ax[NR0];
    FOR_UNROLL (int r = 0; r < NR0; ++r) {
        const int rc = min(row0 + r, args.ne01 - 1);
        ax[r] = (device const block_q1_0 *)(src0 + (uint64_t)rc * args.nb01 + batch_off0);
    }

    const int nb = args.ne00 / QK1_0;
    float4 acc[NR0] = { float4(0.0f) };

    // 256 threads: nib_id = 0..63 (2 blocks), sub_id = 0..3 (4 entries per thread)
    const int nib_id = (int)tpitg >> 2;
    const int sub_id = (int)tpitg & 3;

    for (int ib0 = 0; ib0 < nb; ib0 += 2) {
        const int n_blk = min(2, nb - ib0);
        if (nib_id < n_blk * 32) {
            const int k0 = ib0 * QK1_0 + nib_id * 4;
            device const float * y0 = (device const float *)(src1 + batch_off1 + (uint64_t)min(r1_0 + 0, args.ne11 - 1) * args.nb11) + k0;
            device const float * y1 = (device const float *)(src1 + batch_off1 + (uint64_t)min(r1_0 + 1, args.ne11 - 1) * args.nb11) + k0;
            device const float * y2 = (device const float *)(src1 + batch_off1 + (uint64_t)min(r1_0 + 2, args.ne11 - 1) * args.nb11) + k0;
            device const float * y3 = (device const float *)(src1 + batch_off1 + (uint64_t)min(r1_0 + 3, args.ne11 - 1) * args.nb11) + k0;
            const half4 v0 = half4(float4(*(device const packed_float4 *)y0));
            const half4 v1 = half4(float4(*(device const packed_float4 *)y1));
            const half4 v2 = half4(float4(*(device const packed_float4 *)y2));
            const half4 v3 = half4(float4(*(device const packed_float4 *)y3));
            const half4 a0 = half4(v0.x, v1.x, v2.x, v3.x);
            const half4 a1 = half4(v0.y, v1.y, v2.y, v3.y);
            const half4 a2 = half4(v0.z, v1.z, v2.z, v3.z);
            const half4 a3 = half4(v0.w, v1.w, v2.w, v3.w);
            const half4 hi = ((sub_id & 1) ? a2 : -a2) + ((sub_id & 2) ? a3 : -a3);
            const half4 p01 = a0 + a1, m01 = a0 - a1;
            threadgroup half4 * l = lut + nib_id * 16 + sub_id * 4;
            l[0] = hi - p01; l[1] = hi + m01; l[2] = hi - m01; l[3] = hi + p01;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int b = 0; b < n_blk; ++b) {
            threadgroup const half4 * lb = lut + b * 512 + lane4 * 128;
            FOR_UNROLL (int r = 0; r < NR0; ++r) {
                device const block_q1_0 * xb = ax[r] + ib0 + b;
                const ushort2 q2 = ushort2(*(device const packed_ushort2 *)(xb->qs + lane4 * 4));
                const uint w0 = (uint)q2.x;
                const uint w1 = (uint)q2.y;
                half4 s = (lb[  0 + ((w0 >>  0) & 0xFu)] + lb[ 16 + ((w0 >>  4) & 0xFu)])
                        + (lb[ 32 + ((w0 >>  8) & 0xFu)] + lb[ 48 + ((w0 >> 12) & 0xFu)])
                        + (lb[ 64 + ((w1 >>  0) & 0xFu)] + lb[ 80 + ((w1 >>  4) & 0xFu)])
                        + (lb[ 96 + ((w1 >>  8) & 0xFu)] + lb[112 + ((w1 >> 12) & 0xFu)]);
                acc[r] = fma(float4(float(xb->d)), float4(s), acc[r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float * dst_f32 = (device float *)dst + (uint64_t)im * args.ne0 * args.ne1;
    FOR_UNROLL (int r = 0; r < NR0; ++r) {
        float4 tot = acc[r];
        tot += simd_shuffle_xor(tot, 1);
        tot += simd_shuffle_xor(tot, 2);
        const int row = row0 + r;
        if (lane4 == 0 && row < args.ne01) {
            if (r1_0 + 0 < args.ne11) dst_f32[(uint64_t)(r1_0 + 0) * args.ne0 + row] = tot.x;
            if (r1_0 + 1 < args.ne11) dst_f32[(uint64_t)(r1_0 + 1) * args.ne0 + row] = tot.y;
            if (r1_0 + 2 < args.ne11) dst_f32[(uint64_t)(r1_0 + 2) * args.ne0 + row] = tot.z;
            if (r1_0 + 3 < args.ne11) dst_f32[(uint64_t)(r1_0 + 3) * args.ne0 + row] = tot.w;
        }
    }
}

// n = 5..8: 1 block (32 nibbles = 8 KB half4x2 LUT) per barrier, 256 threads (4 lanes/row x NR0=1 -> 64 rows/TG, th_max=1024)
[[host_name("kernel_lmhead_q1_0_lut8_f32")]]
kernel void kernel_lmhead_q1_0_lut8_f32(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup half4 * lut [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tpitg[[thread_index_in_threadgroup]]) {
    constexpr int ROWS_PER_TG = 64; // 256 threads / 4 lanes per row

    const int grp   = (int)(tpitg >> 2); // 0..63
    const int lane4 = (int)(tpitg & 3);  // 0..3
    const int row   = (int)tgpig.x * ROWS_PER_TG + grp;
    const int r1_0  = (int)tgpig.y * 8;
    const int im    = (int)tgpig.z;

    const uint i12 = im % FC_lmhead_q1_ne12;
    const uint i13 = im / FC_lmhead_q1_ne12;

    const uint64_t batch_off0 = (i12 / FC_lmhead_q1_r2) * args.nb02 + (i13 / FC_lmhead_q1_r3) * args.nb03;
    const uint64_t batch_off1 = i12 * args.nb12 + i13 * args.nb13;

    const int rc = min(row, args.ne01 - 1);
    device const block_q1_0 * ax = (device const block_q1_0 *)(src0 + (uint64_t)rc * args.nb01 + batch_off0);

    const int nb = args.ne00 / QK1_0;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    // 256 threads: nib_id = 0..31, sub_id = 0..3, half_tok = 0 (lut0) or 1 (lut1)
    const int nib_id   = (int)tpitg >> 3;        // 0..31
    const int half_tok = ((int)tpitg >> 2) & 1;  // 0 or 1
    const int sub_id   = (int)tpitg & 3;         // 0..3
    threadgroup half4 * lut0 = lut;              // 512 half4 = 4 KB (tokens 0..3)
    threadgroup half4 * lut1 = lut + 512;        // 512 half4 = 4 KB (tokens 4..7)
    const int tok_base = r1_0 + half_tok * 4;

    for (int ib = 0; ib < nb; ++ib) {
        {
            const int k0 = ib * QK1_0 + nib_id * 4;
            device const float * y0 = (device const float *)(src1 + batch_off1 + (uint64_t)min(tok_base + 0, args.ne11 - 1) * args.nb11) + k0;
            device const float * y1 = (device const float *)(src1 + batch_off1 + (uint64_t)min(tok_base + 1, args.ne11 - 1) * args.nb11) + k0;
            device const float * y2 = (device const float *)(src1 + batch_off1 + (uint64_t)min(tok_base + 2, args.ne11 - 1) * args.nb11) + k0;
            device const float * y3 = (device const float *)(src1 + batch_off1 + (uint64_t)min(tok_base + 3, args.ne11 - 1) * args.nb11) + k0;
            const half4 v0 = half4(float4(*(device const packed_float4 *)y0));
            const half4 v1 = half4(float4(*(device const packed_float4 *)y1));
            const half4 v2 = half4(float4(*(device const packed_float4 *)y2));
            const half4 v3 = half4(float4(*(device const packed_float4 *)y3));
            const half4 a0 = half4(v0.x, v1.x, v2.x, v3.x);
            const half4 a1 = half4(v0.y, v1.y, v2.y, v3.y);
            const half4 a2 = half4(v0.z, v1.z, v2.z, v3.z);
            const half4 a3 = half4(v0.w, v1.w, v2.w, v3.w);
            const half4 hi = ((sub_id & 1) ? a2 : -a2) + ((sub_id & 2) ? a3 : -a3);
            const half4 p01 = a0 + a1, m01 = a0 - a1;
            threadgroup half4 * l = (half_tok ? lut1 : lut0) + nib_id * 16 + sub_id * 4;
            l[0] = hi - p01; l[1] = hi + m01; l[2] = hi - m01; l[3] = hi + p01;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half4 * lb0 = lut0 + lane4 * 128;
        threadgroup const half4 * lb1 = lut1 + lane4 * 128;
        device const block_q1_0 * xb = ax + ib;
        const ushort2 q2 = ushort2(*(device const packed_ushort2 *)(xb->qs + lane4 * 4));
        const uint w0 = (uint)q2.x;
        const uint w1 = (uint)q2.y;
        const uint i0 =   0 + ((w0 >>  0) & 0xFu);
        const uint i1 =  16 + ((w0 >>  4) & 0xFu);
        const uint i2 =  32 + ((w0 >>  8) & 0xFu);
        const uint i3 =  48 + ((w0 >> 12) & 0xFu);
        const uint i4 =  64 + ((w1 >>  0) & 0xFu);
        const uint i5 =  80 + ((w1 >>  4) & 0xFu);
        const uint i6 =  96 + ((w1 >>  8) & 0xFu);
        const uint i7 = 112 + ((w1 >> 12) & 0xFu);
        const half4 s0 = ((lb0[i0] + lb0[i1]) + (lb0[i2] + lb0[i3]))
                       + ((lb0[i4] + lb0[i5]) + (lb0[i6] + lb0[i7]));
        const half4 s1 = ((lb1[i0] + lb1[i1]) + (lb1[i2] + lb1[i3]))
                       + ((lb1[i4] + lb1[i5]) + (lb1[i6] + lb1[i7]));
        const float4 df = float4(float(xb->d));
        acc0 = fma(df, float4(s0), acc0);
        acc1 = fma(df, float4(s1), acc1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float * dst_f32 = (device float *)dst + (uint64_t)im * args.ne0 * args.ne1;
    acc0 += simd_shuffle_xor(acc0, 1); acc0 += simd_shuffle_xor(acc0, 2);
    acc1 += simd_shuffle_xor(acc1, 1); acc1 += simd_shuffle_xor(acc1, 2);
    if (lane4 == 0 && row < args.ne01) {
        if (r1_0 + 0 < args.ne11) dst_f32[(uint64_t)(r1_0 + 0) * args.ne0 + row] = acc0.x;
        if (r1_0 + 1 < args.ne11) dst_f32[(uint64_t)(r1_0 + 1) * args.ne0 + row] = acc0.y;
        if (r1_0 + 2 < args.ne11) dst_f32[(uint64_t)(r1_0 + 2) * args.ne0 + row] = acc0.z;
        if (r1_0 + 3 < args.ne11) dst_f32[(uint64_t)(r1_0 + 3) * args.ne0 + row] = acc0.w;
        if (r1_0 + 4 < args.ne11) dst_f32[(uint64_t)(r1_0 + 4) * args.ne0 + row] = acc1.x;
        if (r1_0 + 5 < args.ne11) dst_f32[(uint64_t)(r1_0 + 5) * args.ne0 + row] = acc1.y;
        if (r1_0 + 6 < args.ne11) dst_f32[(uint64_t)(r1_0 + 6) * args.ne0 + row] = acc1.z;
        if (r1_0 + 7 < args.ne11) dst_f32[(uint64_t)(r1_0 + 7) * args.ne0 + row] = acc1.w;
    }
}

// ============================================================================
// 4. Multi-TG parallel 11-bit radix top-k for large vocab (V >= 16384, nrows <= 16)
//    Spreads each 248K row across P TGs (all 16 GPU cores!) with 2048-bin radix
//    (3 passes instead of 4, 8x less shmem atomic contention than 256-bin radix).
//
//    Per-row scratch layout (LMHEAD_TOPK_ROW_UINTS = 2304 uint32_t = 9216 bytes):
//      [0 .. 2047]       : global histogram (2048 uint32_t)
//      [2048 .. 2051]    : state: [0]=prefix, [1]=desired, [2]=above_total, [3]=tie_total
//      [2052 .. 2115]    : per-TG above count / exclusive offset (max 64 TGs)
//      [2116 .. 2179]    : per-TG tie   count / exclusive offset (max 64 TGs)
// ============================================================================

constexpr constant uint LMHEAD_TOPK_ROW_UINTS = 2304u;
constexpr constant uint LMHEAD_TOPK_STATE_OFF = 2048u;
constexpr constant uint LMHEAD_TOPK_CA_OFF    = 2052u;
constexpr constant uint LMHEAD_TOPK_CT_OFF    = 2116u;

static inline uint lmhead_f2ui(float x) {
    uint y = as_type<uint>(x);
    return ((y & 0x80000000u) != 0u) ? (y ^ 0xFFFFFFFFu) : (y | 0x80000000u);
}

[[host_name("kernel_lmhead_top_k_init")]]
kernel void kernel_lmhead_top_k_init(
        constant ggml_metal_kargs_top_k_par & args,
        device uint * scratch,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3 ntg  [[threads_per_threadgroup]]) {
    const uint row = tgpig.x;
    device uint * s = scratch + row * LMHEAD_TOPK_ROW_UINTS;
    for (uint i = tpitg.x; i < 2048u; i += ntg.x) {
        s[i] = 0u;
    }
    if (tpitg.x == 0u) {
        s[LMHEAD_TOPK_STATE_OFF + 0u] = 0u;
        s[LMHEAD_TOPK_STATE_OFF + 1u] = (uint)args.top_k;
        s[LMHEAD_TOPK_STATE_OFF + 2u] = 0u;
        s[LMHEAD_TOPK_STATE_OFF + 3u] = 0u;
    }
}

[[host_name("kernel_lmhead_top_k_hist")]]
kernel void kernel_lmhead_top_k_hist(
        constant ggml_metal_kargs_top_k_par & args,
        device const char * src0,
        device atomic_uint * scratch,
        threadgroup atomic_uint * histo [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3 ntg  [[threads_per_threadgroup]]) {
    const uint tg   = tgpig.x;
    const uint row  = tgpig.y;
    const uint tid  = tpitg.x;
    const uint ntgx = ntg.x;

    const uint ncols = (uint)args.ne00;
    const uint npart = (uint)args.n_part;
    const uint chunk = (ncols + npart - 1u) / npart;
    const uint lo    = min(tg * chunk, ncols);
    const uint hi    = min(lo + chunk, ncols);

    const uint i01 = row % (uint)args.ne01;
    const uint tmp = row / (uint)args.ne01;
    const uint i02 = tmp % (uint)args.ne02;
    const uint i03 = tmp / (uint)args.ne02;

    device const float * src0_row = (device const float *)(src0 + args.nb01 * i01 + args.nb02 * i02 + args.nb03 * i03);
    device atomic_uint * g_row    = scratch + row * LMHEAD_TOPK_ROW_UINTS;

    const uint shift   = (uint)args.shift;
    const uint nbins   = (uint)args.nbins;
    const uint mask    = nbins - 1u;
    const uint hi_mask = (uint)args.hi_mask;
    const uint prefix  = atomic_load_explicit(&g_row[LMHEAD_TOPK_STATE_OFF + 0u], memory_order_relaxed) & hi_mask;

    for (uint i = tid; i < nbins; i += ntgx) {
        atomic_store_explicit(&histo[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (hi_mask == 0u) {
        // First pass: every element contributes -> vectorized float4 loads!
        const uint lo4 = (lo + 3u) & ~3u;
        const uint hi4 = hi & ~3u;
        for (uint i = lo + tid; i < min(lo4, hi); i += ntgx) {
            const uint k = lmhead_f2ui(src0_row[i]);
            atomic_fetch_add_explicit(&histo[(k >> shift) & mask], 1u, memory_order_relaxed);
        }
        for (uint i = lo4 + tid * 4u; i < hi4; i += ntgx * 4u) {
            const float4 v = float4(*(device const packed_float4 *)(src0_row + i));
            const uint k0 = lmhead_f2ui(v.x);
            const uint k1 = lmhead_f2ui(v.y);
            const uint k2 = lmhead_f2ui(v.z);
            const uint k3 = lmhead_f2ui(v.w);
            atomic_fetch_add_explicit(&histo[(k0 >> shift) & mask], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&histo[(k1 >> shift) & mask], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&histo[(k2 >> shift) & mask], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&histo[(k3 >> shift) & mask], 1u, memory_order_relaxed);
        }
        for (uint i = max(hi4, lo4) + tid; i < hi; i += ntgx) {
            const uint k = lmhead_f2ui(src0_row[i]);
            atomic_fetch_add_explicit(&histo[(k >> shift) & mask], 1u, memory_order_relaxed);
        }
    } else {
        const uint lo4 = (lo + 3u) & ~3u;
        const uint hi4 = hi & ~3u;
        for (uint i = lo + tid; i < min(lo4, hi); i += ntgx) {
            const uint k = lmhead_f2ui(src0_row[i]);
            if ((k & hi_mask) == prefix) {
                atomic_fetch_add_explicit(&histo[(k >> shift) & mask], 1u, memory_order_relaxed);
            }
        }
        for (uint i = lo4 + tid * 4u; i < hi4; i += ntgx * 4u) {
            const float4 v = float4(*(device const packed_float4 *)(src0_row + i));
            const uint k0 = lmhead_f2ui(v.x);
            const uint k1 = lmhead_f2ui(v.y);
            const uint k2 = lmhead_f2ui(v.z);
            const uint k3 = lmhead_f2ui(v.w);
            if ((k0 & hi_mask) == prefix) atomic_fetch_add_explicit(&histo[(k0 >> shift) & mask], 1u, memory_order_relaxed);
            if ((k1 & hi_mask) == prefix) atomic_fetch_add_explicit(&histo[(k1 >> shift) & mask], 1u, memory_order_relaxed);
            if ((k2 & hi_mask) == prefix) atomic_fetch_add_explicit(&histo[(k2 >> shift) & mask], 1u, memory_order_relaxed);
            if ((k3 & hi_mask) == prefix) atomic_fetch_add_explicit(&histo[(k3 >> shift) & mask], 1u, memory_order_relaxed);
        }
        for (uint i = max(hi4, lo4) + tid; i < hi; i += ntgx) {
            const uint k = lmhead_f2ui(src0_row[i]);
            if ((k & hi_mask) == prefix) {
                atomic_fetch_add_explicit(&histo[(k >> shift) & mask], 1u, memory_order_relaxed);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < nbins; i += ntgx) {
        const uint c = atomic_load_explicit(&histo[i], memory_order_relaxed);
        if (c != 0u) {
            atomic_fetch_add_explicit(&g_row[i], c, memory_order_relaxed);
        }
    }
}

// 1 TG (256 threads = 8 warps) per row: scans nbins (2048 or 1024) top-down, updates prefix/desired, clears g_hist.
[[host_name("kernel_lmhead_top_k_scan")]]
kernel void kernel_lmhead_top_k_scan(
        constant ggml_metal_kargs_top_k_par & args,
        device uint * scratch,
        threadgroup uint * sh_warp [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3 ntg  [[threads_per_threadgroup]]) {
    const uint row   = tgpig.x;
    const uint tid   = tpitg.x;
    const uint lane  = tid & 31u;
    const uint warp  = tid >> 5u;
    const uint nbins = (uint)args.nbins;
    const uint shift = (uint)args.shift;

    device uint * s = scratch + row * LMHEAD_TOPK_ROW_UINTS;
    const uint desired = s[LMHEAD_TOPK_STATE_OFF + 1u];

    // 256 threads each own (nbins / 256) consecutive top-down bins (8 for 2048, 4 for 1024)
    const uint per_t = nbins >> 8u; // 8 or 4
    const uint top   = (nbins - 1u) - tid * per_t;

    uint c[8];
    uint sum = 0u;
    for (uint j = 0u; j < per_t; ++j) {
        const uint v = s[top - j];
        c[j] = v;
        sum += v;
        s[top - j] = 0u; // clear histogram for next pass
    }

    const uint w_excl = simd_prefix_exclusive_sum(sum);
    const uint w_tot  = simd_sum(sum);
    if (lane == 0u) {
        sh_warp[warp] = w_tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        const uint wt = (tid < 8u) ? sh_warp[tid] : 0u;
        const uint we = simd_prefix_exclusive_sum(wt);
        if (tid < 8u) {
            sh_warp[tid] = we;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint base_t = sh_warp[warp] + w_excl;
    if (base_t < desired && base_t + sum >= desired) {
        uint acc = base_t;
        uint b   = top;
        for (uint j = 0u; j < per_t; ++j) {
            if (acc + c[j] >= desired) {
                b = top - j;
                break;
            }
            acc += c[j];
        }
        s[LMHEAD_TOPK_STATE_OFF + 0u] |= (b << shift);
        s[LMHEAD_TOPK_STATE_OFF + 1u]  = desired - acc;
    }
}

// Count above/tie per TG chunk (zero atomics!)
[[host_name("kernel_lmhead_top_k_count")]]
kernel void kernel_lmhead_top_k_count(
        constant ggml_metal_kargs_top_k_par & args,
        device const char * src0,
        device uint * scratch,
        threadgroup uint * sh_cnt [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3 ntg  [[threads_per_threadgroup]]) {
    const uint tg   = tgpig.x;
    const uint row  = tgpig.y;
    const uint tid  = tpitg.x;
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;
    const uint nw   = ntg.x >> 5u;

    const uint ncols = (uint)args.ne00;
    const uint npart = (uint)args.n_part;
    const uint chunk = (ncols + npart - 1u) / npart;
    const uint lo    = min(tg * chunk, ncols);
    const uint hi    = min(lo + chunk, ncols);

    const uint i01 = row % (uint)args.ne01;
    const uint tmp = row / (uint)args.ne01;
    const uint i02 = tmp % (uint)args.ne02;
    const uint i03 = tmp / (uint)args.ne02;

    device const float * src0_row = (device const float *)(src0 + args.nb01 * i01 + args.nb02 * i02 + args.nb03 * i03);
    device uint * s = scratch + row * LMHEAD_TOPK_ROW_UINTS;
    const uint threshold = s[LMHEAD_TOPK_STATE_OFF + 0u];

    uint ca = 0u;
    uint ct = 0u;
    for (uint i = lo + tid; i < hi; i += ntg.x) {
        const uint k = lmhead_f2ui(src0_row[i]);
        ca += (k >  threshold) ? 1u : 0u;
        ct += (k == threshold) ? 1u : 0u;
    }

    const uint wca = simd_sum(ca);
    const uint wct = simd_sum(ct);
    if (lane == 0u) {
        sh_cnt[warp]      = wca;
        sh_cnt[32u + warp] = wct;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        const uint sa = (tid < nw) ? sh_cnt[tid]       : 0u;
        const uint st = (tid < nw) ? sh_cnt[32u + tid] : 0u;
        const uint ta = simd_sum(sa);
        const uint tt = simd_sum(st);
        if (tid == 0u) {
            s[LMHEAD_TOPK_CA_OFF + tg] = ta;
            s[LMHEAD_TOPK_CT_OFF + tg] = tt;
        }
    }
}

// 1 warp per row: exclusive prefix sum over per-TG above & tie counts
[[host_name("kernel_lmhead_top_k_prefix")]]
kernel void kernel_lmhead_top_k_prefix(
        constant ggml_metal_kargs_top_k_par & args,
        device uint * scratch,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    const uint row   = tgpig.x;
    const uint npart = (uint)args.n_part; // <= 32
    device uint * s  = scratch + row * LMHEAD_TOPK_ROW_UINTS;

    const uint ca = (tiisg < npart) ? s[LMHEAD_TOPK_CA_OFF + tiisg] : 0u;
    const uint ct = (tiisg < npart) ? s[LMHEAD_TOPK_CT_OFF + tiisg] : 0u;
    const uint ea = simd_prefix_exclusive_sum(ca);
    const uint et = simd_prefix_exclusive_sum(ct);
    const uint ta = simd_sum(ca);
    const uint tt = simd_sum(ct);

    if (tiisg < npart) {
        s[LMHEAD_TOPK_CA_OFF + tiisg] = ea;
        s[LMHEAD_TOPK_CT_OFF + tiisg] = et;
    }
    if (tiisg == 0u) {
        s[LMHEAD_TOPK_STATE_OFF + 2u] = ta;
        s[LMHEAD_TOPK_STATE_OFF + 3u] = tt;
    }
}

// Deterministic parallel compaction across P TGs per row
[[host_name("kernel_lmhead_top_k_compact")]]
kernel void kernel_lmhead_top_k_compact(
        constant ggml_metal_kargs_top_k_par & args,
        device const char * src0,
        device    int32_t * dst,
        device const uint * scratch,
        threadgroup  uint * sh_cnt [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3 ntg  [[threads_per_threadgroup]]) {
    const uint tg   = tgpig.x;
    const uint row  = tgpig.y;
    const uint tid  = tpitg.x;
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;
    const uint nw   = ntg.x >> 5u;

    const uint ncols = (uint)args.ne00;
    const uint top_k = (uint)args.top_k;
    const uint npart = (uint)args.n_part;
    const uint chunk = (ncols + npart - 1u) / npart;
    const uint lo    = min(tg * chunk, ncols);
    const uint hi    = min(lo + chunk, ncols);

    const uint i01 = row % (uint)args.ne01;
    const uint tmp = row / (uint)args.ne01;
    const uint i02 = tmp % (uint)args.ne02;
    const uint i03 = tmp / (uint)args.ne02;

    device const float * src0_row = (device const float *)(src0 + args.nb01 * i01 + args.nb02 * i02 + args.nb03 * i03);
    device int32_t     * dst_row  = dst + (uint64_t)row * top_k;
    device const uint  * s        = scratch + row * LMHEAD_TOPK_ROW_UINTS;

    const uint threshold   = s[LMHEAD_TOPK_STATE_OFF + 0u];
    const uint above_total = s[LMHEAD_TOPK_STATE_OFF + 2u];
    const uint tie_total   = s[LMHEAD_TOPK_STATE_OFF + 3u];
    const uint tg_base_a   = s[LMHEAD_TOPK_CA_OFF + tg];
    const uint tg_base_t   = above_total + s[LMHEAD_TOPK_CT_OFF + tg];

    const uint clen  = hi > lo ? hi - lo : 0u;
    const uint wspan = (clen + nw - 1u) / nw;
    const uint wlo   = min(lo + warp * wspan, hi);
    const uint whi   = min(wlo + wspan, hi);
    const uint wlen  = whi > wlo ? whi - wlo : 0u;
    const uint nstep = (wlen + 31u) >> 5u;

    uint ca = 0u;
    uint ct = 0u;
    for (uint i = wlo + lane; i < whi; i += 32u) {
        const uint k = lmhead_f2ui(src0_row[i]);
        ca += (k >  threshold) ? 1u : 0u;
        ct += (k == threshold) ? 1u : 0u;
    }

    const uint wca = simd_sum(ca);
    const uint wct = simd_sum(ct);
    if (lane == 0u) {
        sh_cnt[warp]       = wca;
        sh_cnt[32u + warp] = wct;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        const uint sa = (tid < nw) ? sh_cnt[tid]       : 0u;
        const uint st = (tid < nw) ? sh_cnt[32u + tid] : 0u;
        const uint ea = simd_prefix_exclusive_sum(sa);
        const uint et = simd_prefix_exclusive_sum(st);
        if (tid < nw) {
            sh_cnt[tid]       = ea;
            sh_cnt[32u + tid] = et;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint base_wa = tg_base_a + sh_cnt[warp];
    const uint base_wt = tg_base_t + sh_cnt[32u + warp];
    const uint excl_a  = simd_prefix_exclusive_sum(ca);
    const uint excl_t  = simd_prefix_exclusive_sum(ct);

    if (tie_total <= top_k - above_total) {
        uint na = 0u;
        uint nt = 0u;
        for (uint i = wlo + lane; i < whi; i += 32u) {
            const uint k = lmhead_f2ui(src0_row[i]);
            if (k > threshold) {
                dst_row[base_wa + excl_a + na] = (int32_t)i;
                ++na;
            } else if (k == threshold) {
                dst_row[base_wt + excl_t + nt] = (int32_t)i;
                ++nt;
            }
        }
    } else {
        uint na = 0u;
        for (uint i = wlo + lane; i < whi; i += 32u) {
            if (lmhead_f2ui(src0_row[i]) > threshold) {
                dst_row[base_wa + excl_a + na] = (int32_t)i;
                ++na;
            }
        }
        if (base_wt < top_k) {
            uint tt = 0u;
            for (uint stp = 0u; stp < nstep; ++stp) {
                const uint i   = wlo + 32u * stp + lane;
                const bool ok  = i < whi;
                const bool t   = ok && (lmhead_f2ui(src0_row[i]) == threshold);
                const uint pos = base_wt + tt + simd_prefix_exclusive_sum((uint)t);
                if (t && pos < top_k) {
                    dst_row[pos] = (int32_t)i;
                }
                tt += simd_sum((uint)t);
                if (base_wt + tt >= top_k) {
                    break;
                }
            }
        }
    }
}
