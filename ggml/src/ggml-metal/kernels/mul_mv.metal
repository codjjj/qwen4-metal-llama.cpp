#include "common.h"
#include "dequantize.h"
// Q1_0 dot product: dot = d * (2 * Σ(yl[i] where bit=1) - sumy)
inline float block_q_n_dot_y(device const block_q1_0 * qb_curr, float sumy, thread float * yl, int il) {
    device const uint8_t * qs = qb_curr->qs + il / 8;
    const uint8_t b0 = qs[0];
    const uint8_t b1 = qs[1];

    float acc = 0.0f;

    acc += select(0.0f, yl[ 0], bool(b0 & 0x01));
    acc += select(0.0f, yl[ 1], bool(b0 & 0x02));
    acc += select(0.0f, yl[ 2], bool(b0 & 0x04));
    acc += select(0.0f, yl[ 3], bool(b0 & 0x08));
    acc += select(0.0f, yl[ 4], bool(b0 & 0x10));
    acc += select(0.0f, yl[ 5], bool(b0 & 0x20));
    acc += select(0.0f, yl[ 6], bool(b0 & 0x40));
    acc += select(0.0f, yl[ 7], bool(b0 & 0x80));

    acc += select(0.0f, yl[ 8], bool(b1 & 0x01));
    acc += select(0.0f, yl[ 9], bool(b1 & 0x02));
    acc += select(0.0f, yl[10], bool(b1 & 0x04));
    acc += select(0.0f, yl[11], bool(b1 & 0x08));
    acc += select(0.0f, yl[12], bool(b1 & 0x10));
    acc += select(0.0f, yl[13], bool(b1 & 0x20));
    acc += select(0.0f, yl[14], bool(b1 & 0x40));
    acc += select(0.0f, yl[15], bool(b1 & 0x80));

    return qb_curr->d * (2.0f * acc - sumy);
}

// Q2_0 dot: d * (sum_lo(y) + 2*sum_hi(y) - sumy) via per-bit conditional adds
inline float block_q_n_dot_y(device const block_q2_0 * qb_curr, float sumy, thread float * yl, int il) {
    device const uint8_t * qs = qb_curr->qs + (il / 4);
    const uint8_t b0 = qs[0];
    const uint8_t b1 = qs[1];
    const uint8_t b2 = qs[2];
    const uint8_t b3 = qs[3];

    // Accumulate where low bit is set (bits 0,2,4,6 of each byte)
    float acc_lo = 0.0f;
    acc_lo += select(0.0f, yl[ 0], bool(b0 & 0x01));
    acc_lo += select(0.0f, yl[ 1], bool(b0 & 0x04));
    acc_lo += select(0.0f, yl[ 2], bool(b0 & 0x10));
    acc_lo += select(0.0f, yl[ 3], bool(b0 & 0x40));
    acc_lo += select(0.0f, yl[ 4], bool(b1 & 0x01));
    acc_lo += select(0.0f, yl[ 5], bool(b1 & 0x04));
    acc_lo += select(0.0f, yl[ 6], bool(b1 & 0x10));
    acc_lo += select(0.0f, yl[ 7], bool(b1 & 0x40));
    acc_lo += select(0.0f, yl[ 8], bool(b2 & 0x01));
    acc_lo += select(0.0f, yl[ 9], bool(b2 & 0x04));
    acc_lo += select(0.0f, yl[10], bool(b2 & 0x10));
    acc_lo += select(0.0f, yl[11], bool(b2 & 0x40));
    acc_lo += select(0.0f, yl[12], bool(b3 & 0x01));
    acc_lo += select(0.0f, yl[13], bool(b3 & 0x04));
    acc_lo += select(0.0f, yl[14], bool(b3 & 0x10));
    acc_lo += select(0.0f, yl[15], bool(b3 & 0x40));

    // Accumulate where high bit is set (bits 1,3,5,7 of each byte)
    float acc_hi = 0.0f;
    acc_hi += select(0.0f, yl[ 0], bool(b0 & 0x02));
    acc_hi += select(0.0f, yl[ 1], bool(b0 & 0x08));
    acc_hi += select(0.0f, yl[ 2], bool(b0 & 0x20));
    acc_hi += select(0.0f, yl[ 3], bool(b0 & 0x80));
    acc_hi += select(0.0f, yl[ 4], bool(b1 & 0x02));
    acc_hi += select(0.0f, yl[ 5], bool(b1 & 0x08));
    acc_hi += select(0.0f, yl[ 6], bool(b1 & 0x20));
    acc_hi += select(0.0f, yl[ 7], bool(b1 & 0x80));
    acc_hi += select(0.0f, yl[ 8], bool(b2 & 0x02));
    acc_hi += select(0.0f, yl[ 9], bool(b2 & 0x08));
    acc_hi += select(0.0f, yl[10], bool(b2 & 0x20));
    acc_hi += select(0.0f, yl[11], bool(b2 & 0x80));
    acc_hi += select(0.0f, yl[12], bool(b3 & 0x02));
    acc_hi += select(0.0f, yl[13], bool(b3 & 0x08));
    acc_hi += select(0.0f, yl[14], bool(b3 & 0x20));
    acc_hi += select(0.0f, yl[15], bool(b3 & 0x80));

    return qb_curr->d * (acc_lo + 2.0f * acc_hi - sumy);
}

// function for calculate inner product between half a q4_0 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q4 quants begin (0 or QK4_0/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q4_0 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs = ((device const uint16_t *) qb_curr + 1 + il/2);

    for (int i = 0; i < 8; i += 2) {
        acc[0] += yl[i + 0] * (qs[i / 2] & 0x000F);
        acc[1] += yl[i + 1] * (qs[i / 2] & 0x0F00);
        acc[2] += yl[i + 8] * (qs[i / 2] & 0x00F0);
        acc[3] += yl[i + 9] * (qs[i / 2] & 0xF000);
    }

    return d * (sumy * -8.f + acc[0] + acc[1] + acc[2] + acc[3]);
}

// function for calculate inner product between half a q4_1 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q4 quants begin (0 or QK4_0/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q4_1 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;
    float m = qb_curr->m;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs = ((device const uint16_t *) qb_curr + 2 + il/2);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * (qs[i / 2] & 0x000F);
        acc[1] += yl[i + 1] * (qs[i / 2] & 0x0F00);
        acc[2] += yl[i + 8] * (qs[i / 2] & 0x00F0);
        acc[3] += yl[i + 9] * (qs[i / 2] & 0xF000);
    }

    return d * (acc[0] + acc[1] + acc[2] + acc[3]) + sumy * m;
}

// function for calculate inner product between half a q5_0 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q5 quants begin (0 or QK5_0/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q5_0 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs =  ((device const uint16_t *)qb_curr + 3 + il/2);
           const uint32_t   qh = *((device const uint32_t *)qb_curr->qh);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * ((qs[i / 2] & 0x000F) | ((qh >> (i+0+il        ) << 4 ) & 0x00010));
        acc[1] += yl[i + 1] * ((qs[i / 2] & 0x0F00) | ((qh >> (i+1+il        ) << 12) & 0x01000));
        acc[2] += yl[i + 8] * ((qs[i / 2] & 0x00F0) | ((qh >> (i+0+il+QK5_0/2) << 8 ) & 0x00100));
        acc[3] += yl[i + 9] * ((qs[i / 2] & 0xF000) | ((qh >> (i+1+il+QK5_0/2) << 16) & 0x10000));
    }

    return d * (sumy * -16.f + acc[0] + acc[1] + acc[2] + acc[3]);
}

// function for calculate inner product between half a q5_1 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q5 quants begin (0 or QK5_1/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q5_1 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;
    float m = qb_curr->m;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs =  ((device const uint16_t *)qb_curr + 4 + il/2);
           const uint32_t   qh = *((device const uint32_t *)qb_curr->qh);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * ((qs[i / 2] & 0x000F) | ((qh >> (i+0+il        ) << 4 ) & 0x00010));
        acc[1] += yl[i + 1] * ((qs[i / 2] & 0x0F00) | ((qh >> (i+1+il        ) << 12) & 0x01000));
        acc[2] += yl[i + 8] * ((qs[i / 2] & 0x00F0) | ((qh >> (i+0+il+QK5_0/2) << 8 ) & 0x00100));
        acc[3] += yl[i + 9] * ((qs[i / 2] & 0xF000) | ((qh >> (i+1+il+QK5_0/2) << 16) & 0x10000));
    }

    return d * (acc[0] + acc[1] + acc[2] + acc[3]) + sumy * m;
}

template<short NR0>
static inline void helper_mv_reduce_and_write(
        device float * dst_f32,
        float sumf[NR0],
        const int r0,
        const int ne01,
        ushort tiisg,
        ushort sgitg,
        short  nsg,
        threadgroup char * shmem) {
    constexpr short NW = N_SIMDWIDTH;

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        sumf[row] = simd_sum(sumf[row]);
    }

    if (nsg == 1) {
        if (tiisg == 0) {
            for (short row = 0; row < NR0 && r0 + row < ne01; ++row) {
                dst_f32[r0 + row] = sumf[row];
            }
        }
        return;
    }

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    if (tiisg == 0) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            shmem_f32[row * NW + sgitg] = sumf[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        for (short row = 0; row < NR0 && r0 + row < ne01; ++row) {
            const float v = tiisg < (ushort) nsg ? shmem_f32[row * NW + tiisg] : 0.0f;
            const float tot = simd_sum(v);

            if (tiisg == 0) {
                dst_f32[r0 + row] = tot;
            }
        }
    }
}

constant short FC_mul_mv_nsg   [[function_constant(FC_MUL_MV + 0)]];
constant short FC_mul_mv_nxpsg [[function_constant(FC_MUL_MV + 1)]];
constant short FC_mul_mv_ne12  [[function_constant(FC_MUL_MV + 2)]];
constant short FC_mul_mv_r2    [[function_constant(FC_MUL_MV + 3)]];
constant short FC_mul_mv_r3    [[function_constant(FC_MUL_MV + 4)]];
constant bool  FC_mul_mv_split [[function_constant(FC_MUL_MV + 5)]];

template<typename block_q_type, short NR0, typename args_t>
void mul_vec_q_n_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 16;

    const int nb = args.ne00/QK4_0;

    const int r0 = (tgpig.x*NSG + sgitg)*NR0;
  //const int r0 =  tgpig.x*NR0;
    const int r1 =  tgpig.y;
    const int im =  tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const block_q_type * x = (device const block_q_type *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    // pointers to src0 rows
    device const block_q_type * ax[NR0];
    FOR_UNROLL (int row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const block_q_type *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = {0.f};

    const short ix = (tiisg/(NW/NQ));
    const short il = (tiisg%(NW/NQ))*8;

    //const int ib0 = sgitg*NQ + ix;
    const int ib0 = ix;

    float yl[16]; // src1 vector cache

    //device const float * yb = y + ix*QK4_0 + il;
    device const float * yb = y + ib0*QK4_0 + il;

    // each thread in a SIMD group deals with half a block.
    //for (int ib = ib0; ib < nb; ib += NSG*NQ) {
    for (int ib = ib0; ib < nb; ib += NQ) {
        float sumy[2] = { 0.f, 0.f };

        FOR_UNROLL (short i = 0; i < 8; i += 2) {
            sumy[0]  += yb[i +  0] + yb[i +  1];
            yl[i + 0] = yb[i +  0];
            yl[i + 1] = yb[i +  1]/256.f;

            sumy[1]  += yb[i + 16] + yb[i + 17];
            yl[i + 8] = yb[i + 16]/16.f;
            yl[i + 9] = yb[i + 17]/4096.f;
        }

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy[0] + sumy[1], yl, il);
        }

        yb += QK4_0 * 16;
        //yb += NSG*NQ*QK4_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    //helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);

    for (int row = 0; row < NR0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && r0 + row < args.ne01) {
            dst_f32[r0 + row] = tot;
        }
    }
}

template<int nr0, typename args_t>
void kernel_mul_mv_q1_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK1_0;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q1_0 * ax[nr0];
    for (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (first_row + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const block_q1_0 *) ((device char *) src0 + offset0);
    }

    float yl[16];
    float sumf[nr0] = {0.f};

    const short ix = (tiisg/8);
    const short il = (tiisg%8)*16;

    device const float * yb = y + ix*QK1_0 + il;

    for (int ib = ix; ib < nb; ib += N_SIMDWIDTH/8) {
        float sumy = 0.f;

        FOR_UNROLL (short i = 0; i < 16; i++) {
            yl[i] = yb[i];
            sumy += yb[i];
        }

        FOR_UNROLL (short row = 0; row < nr0; row++) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy, yl, il);
        }

        yb += QK1_0 * (N_SIMDWIDTH/8);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_q1_0_f32")]]
kernel void kernel_mul_mv_q1_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q1_0_f32_impl<N_R0_Q1_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q2_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK2_0;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q2_0 * ax[nr0];
    for (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (first_row + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const block_q2_0 *) ((device char *) src0 + offset0);
    }

    float yl[16];
    float sumf[nr0] = {0.f};

    // group 64: 4 sub-blocks of 16 weights per Q2_0 block
    const short ix = (tiisg/4);
    const short il = (tiisg%4)*16;

    device const float * yb = y + ix*QK2_0 + il;

    for (int ib = ix; ib < nb; ib += N_SIMDWIDTH/4) {
        float sumy = 0.f;

        FOR_UNROLL (short i = 0; i < 16; i++) {
            yl[i] = yb[i];
            sumy += yb[i];
        }

        FOR_UNROLL (short row = 0; row < nr0; row++) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy, yl, il);
        }

        yb += QK2_0 * (N_SIMDWIDTH/4);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_q2_0_f32")]]
kernel void kernel_mul_mv_q2_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q2_0_f32_impl<N_R0_Q2_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q4_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q4_0, N_R0_Q4_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q4_1_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
     mul_vec_q_n_f32_impl<block_q4_1, N_R0_Q4_1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q5_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q5_0, N_R0_Q5_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q5_1_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q5_1, N_R0_Q5_1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<short NR0, typename args_t>
void kernel_mul_mv_q8_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00/QK8_0;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const block_q8_0 * x = (device const block_q8_0 *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    // pointers to src0 rows
    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = sgitg*NQ + ix;

    float yl[NQ];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    // each thread in a SIMD group deals with NQ quants at a time
    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        for (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq*ax[row][ib].d;
        }

        yb += NSG*NQ*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, NSG, shmem);
}

[[host_name("kernel_mul_mv_q8_0_f32")]]
kernel void kernel_mul_mv_q8_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// mat-vec kernel processing in chunks of float4
// chpb - chunks per quantization block
template<short r1ptg, typename q_t, short chpb, void (*deq_t4)(device const q_t *, short, thread float4 &) >
void kernel_mul_mv_ext_q4_f32_impl(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG   = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;

    const short chpt = 4; // chunks per thread

  //const short nxpsg = (32);
    const short nypsg = (32/nxpsg);

    const short tx = tiisg%nxpsg;
    const short ty = tiisg/nxpsg;

    const int i01 = tgpig.x*(nypsg*NSG) + nypsg*sgitg + ty;
    const int i11 = tgpig.y*r1ptg;
    const int i1m = tgpig.z;

    const int i12 = i1m%FC_mul_mv_ne12;
    const int i13 = i1m/FC_mul_mv_ne12;

    const uint64_t offset0 = i01*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = i11*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const q_t * xq = (i01 < args.ne01) ? (device const q_t *) (src0 + offset0) + tx/chpb : (device const q_t *) src0;

    device const float4 * y4[r1ptg];

    for (int ir1 = 0; ir1 < r1ptg; ++ir1) {
        y4[ir1] = (i11 + ir1 < args.ne11) ? (device const float4 *) (src1 + offset1 + ir1*args.nb11) + tx : (device const float4 *) src1;
    }

    float sumf[r1ptg] = { [ 0 ... r1ptg - 1 ] = 0.0f };

    short cch = tx%chpb; // current chunk index

    for (int ich = tx; 4*ich < args.ne00; ich += chpt*nxpsg) {
        float4 lx[chpt];

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
            deq_t4(xq, cch, lx[ch]);

            cch += nxpsg;
            if (cch >= chpb) {
                xq  += cch/chpb;
                cch %= chpb;
            }
        }

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
#pragma unroll(r1ptg)
            for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
                sumf[ir1] += dot(lx[ch], y4[ir1][ch*nxpsg]);
            }
        }

#pragma unroll(r1ptg)
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            y4[ir1] += chpt*nxpsg;
        }
    }

    // reduce only the threads in each row
    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
        if (nxpsg >= 32) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1], 16);
        }
        if (nxpsg >= 16) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  8);
        }
        if (nxpsg >= 8) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  4);
        }
        if (nxpsg >= 4) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  2);
        }
        if (nxpsg >= 2) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  1);
        }

        //sumf[ir1] = simd_sum(sumf[ir1]);
    }

    if (tx == 0) {
        for (short ir1 = 0; ir1 < r1ptg && i11 + ir1 < args.ne11; ++ir1) {
            device float * dst_f32 = (device float *) dst + (uint64_t)i1m*args.ne0*args.ne1 + (uint64_t)(i11 + ir1)*args.ne0;

            if (i01 < args.ne01) {
                dst_f32[i01] = sumf[ir1];
            }
        }
    }
}

// mat-vec kernel processing in chunks of float4x4
template<short r1ptg, typename q_t, short chpb, void (*deq_t4x4)(device const q_t *, short, thread float4x4 &) >
void kernel_mul_mv_ext_q4x4_f32_impl(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG   = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;

    const short chpt = 1;

  //const short nxpsg = (32);
    const short nypsg = (32/nxpsg);

    const short tx = tiisg%nxpsg;
    const short ty = tiisg/nxpsg;

    const int i01 = tgpig.x*(nypsg*NSG) + nypsg*sgitg + ty;
    const int i11 = tgpig.y*r1ptg;
    const int i1m = tgpig.z;

    const int i12 = i1m%FC_mul_mv_ne12;
    const int i13 = i1m/FC_mul_mv_ne12;

    const uint64_t offset0 = i01*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = i11*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const q_t * xq = (i01 < args.ne01) ? (device const q_t *) (src0 + offset0) + tx/chpb : (device const q_t *) src0;

    device const float4x4 * y4x4[r1ptg];

    for (int ir1 = 0; ir1 < r1ptg; ++ir1) {
        y4x4[ir1] = (i11 + ir1 < args.ne11) ? (device const float4x4 *) (src1 + offset1 + ir1*args.nb11) + tx : (device const float4x4 *) src1;
    }

    float sumf[r1ptg] = { [ 0 ... r1ptg - 1 ] = 0.0f };

    short cch = tx%chpb;

    for (int ich = tx; 16*ich < args.ne00; ich += chpt*nxpsg) {
        float4x4 lx[chpt];

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
            deq_t4x4(xq, cch, lx[ch]);

            cch += nxpsg;
            if (cch >= chpb) {
                xq  += cch/chpb;
                cch %= chpb;
            }
        }

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
#pragma unroll(r1ptg)
            for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
                sumf[ir1] +=
                    dot(lx[ch][0], y4x4[ir1][ch*nxpsg][0]) +
                    dot(lx[ch][1], y4x4[ir1][ch*nxpsg][1]) +
                    dot(lx[ch][2], y4x4[ir1][ch*nxpsg][2]) +
                    dot(lx[ch][3], y4x4[ir1][ch*nxpsg][3]);

            }
        }

#pragma unroll(r1ptg)
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            y4x4[ir1] += chpt*nxpsg;
        }
    }

    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
        if (nxpsg >= 32) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1], 16);
        }
        if (nxpsg >= 16) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  8);
        }
        if (nxpsg >= 8) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  4);
        }
        if (nxpsg >= 4) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  2);
        }
        if (nxpsg >= 2) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  1);
        }

        //sumf[ir1] = simd_sum(sumf[ir1]);
    }

    if (tx == 0) {
        for (short ir1 = 0; ir1 < r1ptg && i11 + ir1 < args.ne11; ++ir1) {
            device float * dst_f32 = (device float *) dst + (uint64_t)i1m*args.ne0*args.ne1 + (uint64_t)(i11 + ir1)*args.ne0;

            if (i01 < args.ne01) {
                dst_f32[i01] = sumf[ir1];
            }
        }
    }
}

// dispatchers needed for compile-time nxpsg
// epb - elements per quantization block
template<short r1ptg, typename q_t, short epb, void (*deq_t4)(device const q_t *, short, thread float4 &)>
kernel void kernel_mul_mv_ext_q4_f32_disp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_ext_q4_f32_impl<r1ptg, q_t, epb/4, deq_t4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

template<short r1ptg, typename q_t, short epb, void (*deq_t4x4)(device const q_t *, short, thread float4x4 &)>
kernel void kernel_mul_mv_ext_q4x4_f32_disp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_ext_q4x4_f32_impl<r1ptg, q_t, epb/16, deq_t4x4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_ext_q4_f32_disp  <2, block_q8_0, 32,  dequantize_q8_0_t4>) mul_mv_ext_q4_f32_t;
typedef decltype(kernel_mul_mv_ext_q4x4_f32_disp<2, block_q4_K, 256, dequantize_q4_K>)    mul_mv_ext_q4x4_f32_t;

template [[host_name("kernel_mul_mv_ext_f32_f32_r1_2")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, float4,       4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_3")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, float4,       4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_4")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, float4,       4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_5")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, float4,       4,  dequantize_f32_t4>;

template [[host_name("kernel_mul_mv_ext_f16_f32_r1_2")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, half4,        4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_3")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, half4,        4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_4")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, half4,        4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_5")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, half4,        4,  dequantize_f16_t4>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, bfloat4,      4,  dequantize_bf16_t4>;
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, bfloat4,      4,  dequantize_bf16_t4>;
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, bfloat4,      4,  dequantize_bf16_t4>;
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, bfloat4,      4,  dequantize_bf16_t4>;
#endif

template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q1_0,   128, dequantize_q1_0_t4>;
template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q1_0,   128, dequantize_q1_0_t4>;
template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q1_0,   128, dequantize_q1_0_t4>;
template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q1_0,   128, dequantize_q1_0_t4>;

template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q2_0,    64, dequantize_q2_0_t4>;
template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q2_0,    64, dequantize_q2_0_t4>;
template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q2_0,    64, dequantize_q2_0_t4>;
template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q2_0,    64, dequantize_q2_0_t4>;

template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q4_0,   32, dequantize_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q4_0,   32, dequantize_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q4_0,   32, dequantize_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q4_0,   32, dequantize_q4_0_t4>;

template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q4_1,   32, dequantize_q4_1_t4>;
template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q4_1,   32, dequantize_q4_1_t4>;
template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q4_1,   32, dequantize_q4_1_t4>;
template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q4_1,   32, dequantize_q4_1_t4>;

template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q5_0,   32, dequantize_q5_0_t4>;
template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q5_0,   32, dequantize_q5_0_t4>;
template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q5_0,   32, dequantize_q5_0_t4>;
template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q5_0,   32, dequantize_q5_0_t4>;

template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q5_1,   32, dequantize_q5_1_t4>;
template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q5_1,   32, dequantize_q5_1_t4>;
template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q5_1,   32, dequantize_q5_1_t4>;
template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q5_1,   32, dequantize_q5_1_t4>;

template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q8_0,   32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q8_0,   32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q8_0,   32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q8_0,   32, dequantize_q8_0_t4>;

template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_2")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_mxfp4,  32, dequantize_mxfp4_t4>;
template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_3")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_mxfp4,  32, dequantize_mxfp4_t4>;
template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_4")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_mxfp4,  32, dequantize_mxfp4_t4>;
template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_5")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_mxfp4,  32, dequantize_mxfp4_t4>;

template [[host_name("kernel_mul_mv_ext_nvfp4_f32_r1_2")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_nvfp4,  64, dequantize_nvfp4_t4>;
template [[host_name("kernel_mul_mv_ext_nvfp4_f32_r1_3")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_nvfp4,  64, dequantize_nvfp4_t4>;
template [[host_name("kernel_mul_mv_ext_nvfp4_f32_r1_4")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_nvfp4,  64, dequantize_nvfp4_t4>;
template [[host_name("kernel_mul_mv_ext_nvfp4_f32_r1_5")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_nvfp4,  64, dequantize_nvfp4_t4>;

template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_2")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_iq4_nl, 32, dequantize_iq4_nl_t4>;
template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_3")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_iq4_nl, 32, dequantize_iq4_nl_t4>;
template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_4")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_iq4_nl, 32, dequantize_iq4_nl_t4>;
template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_5")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_iq4_nl, 32, dequantize_iq4_nl_t4>;

template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q4_K, 256, dequantize_q4_K>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q4_K, 256, dequantize_q4_K>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q4_K, 256, dequantize_q4_K>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q4_K, 256, dequantize_q4_K>;

template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q5_K, 256, dequantize_q5_K>;
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q5_K, 256, dequantize_q5_K>;
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q5_K, 256, dequantize_q5_K>;
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q5_K, 256, dequantize_q5_K>;

template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q6_K, 256, dequantize_q6_K>;
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q6_K, 256, dequantize_q6_K>;
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q6_K, 256, dequantize_q6_K>;
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q6_K, 256, dequantize_q6_K>;

template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q2_K, 256, dequantize_q2_K>;
template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q2_K, 256, dequantize_q2_K>;
template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q2_K, 256, dequantize_q2_K>;
template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q2_K, 256, dequantize_q2_K>;

template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q3_K, 256, dequantize_q3_K>;
template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q3_K, 256, dequantize_q3_K>;
template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q3_K, 256, dequantize_q3_K>;
template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q3_K, 256, dequantize_q3_K>;

template<typename T0, typename T1, short NR0, typename args_t>
void kernel_mul_mv_t_t_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB = 32;
    constexpr short NF = 8;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const T0 * x = (device const T0 *) (src0 + offset0);
    device const T1 * y = (device const T1 *) (src1 + offset1);

    // pointers to src0 rows
    device const T0 * ax [NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const T0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    T1 yl[NF];

    device const T1 * yb = y + (ib0*NB + il*NF);

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const T0 * xb = ax[row] + (ib*NB + il*NF);

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF; ++i) {
                sumq += xb[i] * yl[i];
            }

            sumf[row] += sumq;
        }

        yb += NSG*NF*NW;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += ax[row][i] * y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, NSG, shmem);
}

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
      //case 1: kernel_mul_mv_t_t_impl<T0, T1, 1, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_t_t_impl<T0, T1, 2, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 3: kernel_mul_mv_t_t_impl<T0, T1, 3, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 4: kernel_mul_mv_t_t_impl<T0, T1, 4, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    }
}

template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_disp<T0, T1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_t_t<half, half>) mul_mv_t_t;

template [[host_name("kernel_mul_mv_f32_f32")]]   kernel mul_mv_t_t kernel_mul_mv_t_t<float, float>;
template [[host_name("kernel_mul_mv_f16_f32")]]   kernel mul_mv_t_t kernel_mul_mv_t_t<half,  float>;
template [[host_name("kernel_mul_mv_f16_f16")]]   kernel mul_mv_t_t kernel_mul_mv_t_t<half,  half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_bf16_f32")]]  kernel mul_mv_t_t kernel_mul_mv_t_t<bfloat, float>;
template [[host_name("kernel_mul_mv_bf16_bf16")]] kernel mul_mv_t_t kernel_mul_mv_t_t<bfloat, bfloat>;
template [[host_name("kernel_mul_mv_f32_bf16")]]  kernel mul_mv_t_t kernel_mul_mv_t_t<float,  bfloat>;
#endif

template<typename T0, typename T1, short NR0, typename args_t>
void kernel_mul_mv_t_t_4_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    using T04 = typename value_type_4<T0>::type;
    using T14 = typename value_type_4<T1>::type;

    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t batch_off0 = (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1    = r1*args.nb11 + i12*args.nb12 + i13*args.nb13;

    device const T1  * y  = (device const T1  *) (src1 + offset1);
    device const T14 * y4 = (device const T14 *) (src1 + offset1);

    // pointers to src0 rows
    device const T0  * ax [NR0];
    device const T04 * ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int rr = min(r0 + row, args.ne01 - 1);
        const uint64_t offset0 = (uint64_t) rr * args.nb01 + batch_off0;

        ax [row] = (device const T0  *) ((device const char *) src0 + offset0);
        ax4[row] = (device const T04 *) ((device const char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    T14 yl4[NF4];

    device const T14 * yb4 = y4 + (ib0*NB + il*NF)/4;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF4; ++i) {
            yl4[i] = yb4[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const T04 * xb4 = ax4[row] + (ib*NB + il*NF)/4;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                sumq += dot(float4(xb4[i]), float4(yl4[i]));
            }

            sumf[row] += sumq;
        }

        yb4 += NSG*NF*NW/4;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += ax[row][i] * y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, NSG, shmem);
}

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_4_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
      //case 1: kernel_mul_mv_t_t_4_impl<T0, T1, 1, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_t_t_4_impl<T0, T1, 2, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 3: kernel_mul_mv_t_t_4_impl<T0, T1, 3, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 4: kernel_mul_mv_t_t_4_impl<T0, T1, 4, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    };
}

template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t_4(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_4_disp<T0, T1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_t_t_4<half, half>) mul_mv_t_t_4;

template [[host_name("kernel_mul_mv_f32_f32_4")]]   kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<float, float>;
template [[host_name("kernel_mul_mv_f16_f32_4")]]   kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<half,  float>;
template [[host_name("kernel_mul_mv_f16_f16_4")]]   kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<half,  half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_bf16_f32_4")]]  kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<bfloat, float>;
template [[host_name("kernel_mul_mv_bf16_bf16_4")]] kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<bfloat, bfloat>;
template [[host_name("kernel_mul_mv_f32_bf16_4")]]  kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<float,  bfloat>;
#endif

template<short NR0, typename T1, typename args_t>
void kernel_mul_mv_f8_e4m3_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB = 32;
    constexpr short NF = 8;

    threadgroup float * lut = (threadgroup float *) shmem;
    for (int i = tiisg + sgitg*NW; i < 256; i += NSG*NW) {
        lut[i] = f8_e4m3_to_fp32((uint8_t) i);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const T1 * y = (device const T1 *) (src1 + offset1);

    device const uint8_t * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const uint8_t *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short row = 0; row < NR0; row++) {
            device const uint8_t * xb = ax[row] + ib*NB + il*NF;
            device const T1      * yb = y       + ib*NB + il*NF;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF; ++i) {
                sumq += lut[xb[i]] * (float) yb[i];
            }

            sumf[row] += sumq;
        }
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += lut[ax[row][i]] * (float) y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, NSG, shmem + 256*sizeof(float));
}

template<typename T1, typename args_t>
void kernel_mul_mv_f8_e4m3_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
        case 2: kernel_mul_mv_f8_e4m3_impl<2, T1, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    }
}

template<typename T1>
kernel void kernel_mul_mv_f8_e4m3(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_f8_e4m3_disp<T1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_f8_e4m3<float>) mul_mv_f8_e4m3;

template [[host_name("kernel_mul_mv_f8_e4m3_f32")]]  kernel mul_mv_f8_e4m3 kernel_mul_mv_f8_e4m3<float>;
template [[host_name("kernel_mul_mv_f8_e4m3_f16")]]  kernel mul_mv_f8_e4m3 kernel_mul_mv_f8_e4m3<half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_f8_e4m3_bf16")]] kernel mul_mv_f8_e4m3 kernel_mul_mv_f8_e4m3<bfloat>;
#endif

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_short_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg) {
    const int n0 = args.nr0;
    const int n1 = 32/n0;

    const int r0 = tgpig.x*n0 + tiisg%n0;
    const int r1 = tgpig.y*n1 + tiisg/n0;
    const int im = tgpig.z;

    if (tiisg >= n0*n1 || r0 >= args.ne01 || r1 >= args.ne11) {
        return;
    }

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

    device const T0 * x = (device const T0 *) (src0 + offset0);

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1;

    const uint64_t offset1 = r1*args.nb11 + (i12   )*args.nb12 + (i13   )*args.nb13;

    device const T1 * y = (device const T1 *) (src1 + offset1);

    float res = 0.0f;

    for (int i = 0; i < args.ne00; ++i) {
        res += (float) x[i] * (float) y[i];
    }

    dst_f32[(uint64_t)r1*args.ne0 + r0] = res;
}

template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t_short(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    kernel_mul_mv_t_t_short_impl<T0, T1, constant ggml_metal_kargs_mul_mv &>(
        args,
        src0,
        src1,
        dst,
        tgpig,
        tiisg);
}

typedef decltype(kernel_mul_mv_t_t_short<half, half>) mul_mv_t_t_short_t;

template [[host_name("kernel_mul_mv_f32_f32_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<float, float>;
template [[host_name("kernel_mul_mv_f16_f32_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<half,  float>;
template [[host_name("kernel_mul_mv_f16_f16_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<half,  half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_bf16_f32_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<bfloat, float>;
template [[host_name("kernel_mul_mv_bf16_bf16_short")]] kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<bfloat, bfloat>;
template [[host_name("kernel_mul_mv_f32_bf16_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<float,  bfloat>;
#endif

template<int nr0, typename args_t>
void kernel_mul_mv_q2_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q2_K * x = (device const block_q2_K *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    const short ix = tiisg/8;  // 0...3
    const short it = tiisg%8;  // 0...7
    const short iq = it/4;     // 0 or 1
    const short ir = it%4;     // 0...3
    const short is = (8*ir)/16;// 0 or 1

    device const float * y4 = y + ix * QK_K + 128 * iq + 8 * ir;

    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i+ 0] = y4[i+ 0]; sumy[0] += yl[i+ 0];
            yl[i+ 8] = y4[i+32]; sumy[1] += yl[i+ 8];
            yl[i+16] = y4[i+64]; sumy[2] += yl[i+16];
            yl[i+24] = y4[i+96]; sumy[3] += yl[i+24];
        }

        device const uint8_t  * sc = (device const uint8_t  *)x[ib].scales + 8*iq + is;
        device const uint16_t * qs = (device const uint16_t *)x[ib].qs + 16 * iq + 4 * ir;
        device const half     * dh = &x[ib].d;

        for (short row = 0; row < nr0; row++) {
            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};
            for (int i = 0; i < 8; i += 2) {
                acc1[0] += yl[i+ 0] * (qs[i/2] & 0x0003);
                acc2[0] += yl[i+ 1] * (qs[i/2] & 0x0300);
                acc1[1] += yl[i+ 8] * (qs[i/2] & 0x000c);
                acc2[1] += yl[i+ 9] * (qs[i/2] & 0x0c00);
                acc1[2] += yl[i+16] * (qs[i/2] & 0x0030);
                acc2[2] += yl[i+17] * (qs[i/2] & 0x3000);
                acc1[3] += yl[i+24] * (qs[i/2] & 0x00c0);
                acc2[3] += yl[i+25] * (qs[i/2] & 0xc000);
            }
            float dall = dh[0];
            float dmin = dh[1] * 1.f/16.f;
            sumf[row] += dall * ((acc1[0] + 1.f/256.f * acc2[0]) * (sc[0] & 0xF) * 1.f/ 1.f +
                                 (acc1[1] + 1.f/256.f * acc2[1]) * (sc[2] & 0xF) * 1.f/ 4.f +
                                 (acc1[2] + 1.f/256.f * acc2[2]) * (sc[4] & 0xF) * 1.f/16.f +
                                 (acc1[3] + 1.f/256.f * acc2[3]) * (sc[6] & 0xF) * 1.f/64.f) -
                         dmin * (sumy[0] * (sc[0] & 0xF0) + sumy[1] * (sc[2] & 0xF0) + sumy[2] * (sc[4] & 0xF0) + sumy[3] * (sc[6] & 0xF0));

            qs += args.nb01/2;
            sc += args.nb01;
            dh += args.nb01/2;
        }

        y4 += 4 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_q2_K_f32")]]
kernel void kernel_mul_mv_q2_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q2_K_f32_impl<N_R0_Q2_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q3_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q3_K * x = (device const block_q3_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float yl[32];

    //const uint16_t kmask1 = 0x3030;
    //const uint16_t kmask2 = 0x0f0f;

    const short tid = tiisg/4;
    const short ix  = tiisg%4;
    const short ip  = tid/4;          // 0 or 1
    const short il  = 2*((tid%4)/2);  // 0 or 2
    const short ir  = tid%2;
    const short l0  = 8*ir;

    // One would think that the Metal compiler would figure out that ip and il can only have
    // 4 possible states, and optimize accordingly. Well, no. It needs help, and we do it
    // with these two tales.
    //
    // Possible masks for the high bit
    const ushort4 mm[4] = {{0x0001, 0x0100, 0x0002, 0x0200},  // ip = 0, il = 0
                           {0x0004, 0x0400, 0x0008, 0x0800},  // ip = 0, il = 2
                           {0x0010, 0x1000, 0x0020, 0x2000},  // ip = 1, il = 0
                           {0x0040, 0x4000, 0x0080, 0x8000}}; // ip = 1, il = 2

    // Possible masks for the low 2 bits
    const int4 qm[2] = {{0x0003, 0x0300, 0x000c, 0x0c00}, {0x0030, 0x3000, 0x00c0, 0xc000}};

    const ushort4 hm = mm[2*ip + il/2];

    const short shift = 2*il;

    const float v1 = il == 0 ? 4.f : 64.f;
    const float v2 = 4.f * v1;

    const uint16_t s_shift1 = 4*ip;
    const uint16_t s_shift2 = s_shift1 + il;

    const short q_offset = 32*ip + l0;
    const short y_offset = 128*ip + 32*il + l0;

    device const float * y1 = yy + ix*QK_K + y_offset;

    uint32_t scales32, aux32;
    thread uint16_t * scales16 = (thread uint16_t *)&scales32;
    thread const int8_t * scales = (thread const int8_t *)&scales32;

    float sumf1[nr0] = {0.f};
    float sumf2[nr0] = {0.f};

    for (int i = ix; i < nb; i += 4) {
        for (short l = 0; l < 8; ++l) {
            yl[l+ 0] = y1[l+ 0];
            yl[l+ 8] = y1[l+16];
            yl[l+16] = y1[l+32];
            yl[l+24] = y1[l+48];
        }

        device const uint16_t * q = (device const uint16_t *)(x[i].qs + q_offset);
        device const uint16_t * h = (device const uint16_t *)(x[i].hmask + l0);
        device const uint16_t * a = (device const uint16_t *)(x[i].scales);
        device const half * dh = &x[i].d;

        for (short row = 0; row < nr0; ++row) {
            const float d_all = (float)dh[0];

            scales16[0] = a[4];
            scales16[1] = a[5];
            aux32 = ((scales32 >> s_shift2) << 4) & 0x30303030;
            scales16[0] = a[il+0];
            scales16[1] = a[il+1];
            scales32 = ((scales32 >> s_shift1) & 0x0f0f0f0f) | aux32;

            float s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0;
            for (short l = 0; l < 8; l += 2) {
                const int32_t qs = q[l/2];
                s1 += yl[l+0] * (qs & qm[il/2][0]);
                s2 += yl[l+1] * (qs & qm[il/2][1]);
                s3 += ((h[l/2] & hm[0]) ? 0.f : yl[l+0]) + ((h[l/2] & hm[1]) ? 0.f : yl[l+1]);
                s4 += yl[l+16] * (qs & qm[il/2][2]);
                s5 += yl[l+17] * (qs & qm[il/2][3]);
                s6 += ((h[l/2] & hm[2]) ? 0.f : yl[l+16]) + ((h[l/2] & hm[3]) ? 0.f : yl[l+17]);
            }
            float d1 = d_all * (s1 + 1.f/256.f * s2 - s3*v1);
            float d2 = d_all * (s4 + 1.f/256.f * s5 - s6*v2);
            sumf1[row] += d1 * (scales[0] - 32);
            sumf2[row] += d2 * (scales[2] - 32);

            s1 = s2 = s3 = s4 = s5 = s6 = 0;
            for (short l = 0; l < 8; l += 2) {
                const int32_t qs = q[l/2+8];
                s1 += yl[l+8] * (qs & qm[il/2][0]);
                s2 += yl[l+9] * (qs & qm[il/2][1]);
                s3 += ((h[l/2+8] & hm[0]) ? 0.f : yl[l+8]) + ((h[l/2+8] & hm[1]) ? 0.f : yl[l+9]);
                s4 += yl[l+24] * (qs & qm[il/2][2]);
                s5 += yl[l+25] * (qs & qm[il/2][3]);
                s6 += ((h[l/2+8] & hm[2]) ? 0.f : yl[l+24]) + ((h[l/2+8] & hm[3]) ? 0.f : yl[l+25]);
            }
            d1 = d_all * (s1 + 1.f/256.f * s2 - s3*v1);
            d2 = d_all * (s4 + 1.f/256.f * s5 - s6*v2);
            sumf1[row] += d1 * (scales[1] - 32);
            sumf2[row] += d2 * (scales[3] - 32);

            q  += args.nb01/2;
            h  += args.nb01/2;
            a  += args.nb01/2;
            dh += args.nb01/2;
        }

        y1 += 4 * QK_K;
    }

    for (int row = 0; row < nr0; ++row) {
        const float sumf = (sumf1[row] + 0.25f * sumf2[row]) / (1 << shift);
        sumf1[row] = simd_sum(sumf);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    if (tiisg == 0) {
        for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
            dst_f32[first_row + row] = sumf1[row];
        }
    }
}

[[host_name("kernel_mul_mv_q3_K_f32")]]
kernel void kernel_mul_mv_q3_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q3_K_f32_impl<N_R0_Q3_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0>
inline void mul_mv_q4_K_accum_8lane(
        device const block_q4_K * const ax[nr0],
        device const float * y4,
        int ib,
        short iq,
        short qs_off,
        thread float (&sumf)[nr0]) {
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    // Phase 1: first 128 weights (yl0..3) — keeps live y regs to 16 floats for th_max=1024
    {
        const float4 yl0 = float4(*(device const packed_float4 *)(y4 +  0));
        const float4 yl1 = float4(*(device const packed_float4 *)(y4 +  4));
        const float4 yl2 = float4(*(device const packed_float4 *)(y4 + 32));
        const float4 yl3 = float4(*(device const packed_float4 *)(y4 + 36));
        const float4 sy01 = yl0 + yl1;
        const float4 sy23 = yl2 + yl3;
        const float sumy0 = sy01[0] + sy01[1] + sy01[2] + sy01[3];
        const float sumy1 = sy23[0] + sy23[1] + sy23[2] + sy23[3];

        FOR_UNROLL (short row = 0; row < nr0; ++row) {
            device const block_q4_K * xb = ax[row] + ib;
            device const uint16_t * sc = (device const uint16_t *) xb->scales + iq;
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
    // Phase 2: second 128 weights (yh0..3)
    {
        const float4 yh0 = float4(*(device const packed_float4 *)(y4 + 128));
        const float4 yh1 = float4(*(device const packed_float4 *)(y4 + 132));
        const float4 yh2 = float4(*(device const packed_float4 *)(y4 + 160));
        const float4 yh3 = float4(*(device const packed_float4 *)(y4 + 164));
        const float4 sy45 = yh0 + yh1;
        const float4 sy67 = yh2 + yh3;
        const float sumy2 = sy45[0] + sy45[1] + sy45[2] + sy45[3];
        const float sumy3 = sy67[0] + sy67[1] + sy67[2] + sy67[3];

        FOR_UNROLL (short row = 0; row < nr0; ++row) {
            device const block_q4_K * xb = ax[row] + ib;
            device const uint16_t * sc = (device const uint16_t *) xb->scales + iq;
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
}

template<int nr0, typename args_t>
void kernel_mul_mv_q4_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short ix = tiisg/8;  // 0...3
    const short it = tiisg%8;  // 0...7
    const short iq = it/4;     // 0 or 1
    const short ir = it%4;     // 0...3

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t batch_off0 = (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1    =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q4_K * ax[nr0];
    FOR_UNROLL (short row = 0; row < nr0; ++row) {
        const int r_idx = min(first_row + row, args.ne01 - 1);
        ax[row] = (device const block_q4_K *) (src0 + (uint64_t)r_idx*args.nb01 + batch_off0);
    }

    device const float * y4 = (device const float *) (src1 + offset1) + ix * QK_K + 64 * iq + 8 * ir;

    float sumf[nr0] = { 0.f };

    const short qs_off = 32 * iq + 8 * ir;

    for (int ib = ix; ib < nb; ib += 4) {
        // Phase 1: first 128 weights (yl0..3) — keeps live y regs to 16 floats for th_max=1024
        {
            const float4 yl0 = float4(*(device const packed_float4 *)(y4 +  0));
            const float4 yl1 = float4(*(device const packed_float4 *)(y4 +  4));
            const float4 yl2 = float4(*(device const packed_float4 *)(y4 + 32));
            const float4 yl3 = float4(*(device const packed_float4 *)(y4 + 36));
            const float4 sy01 = yl0 + yl1;
            const float4 sy23 = yl2 + yl3;
            const float sumy0 = sy01[0] + sy01[1] + sy01[2] + sy01[3];
            const float sumy1 = sy23[0] + sy23[1] + sy23[2] + sy23[3];

            FOR_UNROLL (short row = 0; row < nr0; ++row) {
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
        // Phase 2: second 128 weights (yh0..3)
        {
            const float4 yh0 = float4(*(device const packed_float4 *)(y4 + 128));
            const float4 yh1 = float4(*(device const packed_float4 *)(y4 + 132));
            const float4 yh2 = float4(*(device const packed_float4 *)(y4 + 160));
            const float4 yh3 = float4(*(device const packed_float4 *)(y4 + 164));
            const float4 sy45 = yh0 + yh1;
            const float4 sy67 = yh2 + yh3;
            const float sumy2 = sy45[0] + sy45[1] + sy45[2] + sy45[3];
            const float sumy3 = sy67[0] + sy67[1] + sy67[2] + sy67[3];

            FOR_UNROLL (short row = 0; row < nr0; ++row) {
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

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

template<short NR0>
inline void kernel_mul_mv_q4_K_f32_sk_impl(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const int nb = args.ne00 / QK_K;

    const int r0 = tgpig.x * NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const uint64_t batch_off0 = (i12 / FC_mul_mv_r2) * args.nb02 + (i13 / FC_mul_mv_r3) * args.nb03;
    const uint64_t offset1    = (uint64_t) r1 * args.nb11 + i12 * args.nb12 + i13 * args.nb13;

    device const block_q4_K * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r_idx = min(r0 + row, args.ne01 - 1);
        ax[row] = (device const block_q4_K *) (src0 + (uint64_t) r_idx * args.nb01 + batch_off0);
    }

    const short ix     = tiisg / 8;
    const short it     = tiisg % 8;
    const short iq     = it / 4;
    const short ir     = it % 4;
    const short qs_off = 32 * iq + 8 * ir;

    const int ib0 = sgitg * 4 + ix;
    device const float * y4 = (device const float *) (src1 + offset1) + ib0 * QK_K + 64 * iq + 8 * ir;

    float sumf[NR0] = { 0.0f };

    for (int ib = ib0; ib < nb; ib += NSG * 4) {
        mul_mv_q4_K_accum_8lane<NR0>(ax, y4, ib, iq, qs_off, sumf);
        y4 += NSG * 4 * QK_K;
    }

    threadgroup float * sh = (threadgroup float *) shmem;
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const float s = simd_sum(sumf[row]);
        if (tiisg == 0) {
            sh[row * NSG + sgitg] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        device float * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) r1 * args.ne0;
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const float v = tiisg < (ushort) NSG ? sh[row * NSG + tiisg] : 0.0f;
            const float tot = simd_sum(v);
            if (tiisg == 0 && r0 + row < args.ne01) {
                dst_f32[r0 + row] = tot;
            }
        }
    }
}

[[host_name("kernel_mul_mv_q4_K_f32_sk")]]
kernel void kernel_mul_mv_q4_K_f32_sk(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    if (args.nr0 == 1) {
        kernel_mul_mv_q4_K_f32_sk_impl<1>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_q4_K_f32_sk_impl<2>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

template<int nr0, typename args_t>
void kernel_mul_mv_q4_K_f32_split_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K; // 1 or 2

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t batch_off0 = (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1    = r1*args.nb11 + i12*args.nb12 + i13*args.nb13;

    const short ntx     = 8 * nb;
    const short nrep    = 32 / ntx;
    const short row_grp = tiisg / ntx;
    const short lane    = tiisg % ntx;
    const short ix      = lane / 8;
    const short tid     = lane % 8;
    const short iq      = tid / 4;
    const short ir      = tid % 4;

    const short row0 = (nr0 * row_grp      ) / nrep;
    const short row1 = (nr0 * (row_grp + 1)) / nrep;

    const short l0       = 8*ir;
    const short q_offset = 32*iq + l0;
    const short y_offset = 64*iq + l0;

    device const float * yy = (device const float *) (src1 + offset1);
    device const float * y1 = yy + ix*QK_K + y_offset;
    device const float * y2 = y1 + 128;

    const float4 yl0 = float4(*(device const packed_float4 *)(y1 +  0));
    const float4 yl1 = float4(*(device const packed_float4 *)(y1 +  4));
    const float4 yl2 = float4(*(device const packed_float4 *)(y1 + 32));
    const float4 yl3 = float4(*(device const packed_float4 *)(y1 + 36));
    const float4 yh0 = float4(*(device const packed_float4 *)(y2 +  0));
    const float4 yh1 = float4(*(device const packed_float4 *)(y2 +  4));
    const float4 yh2 = float4(*(device const packed_float4 *)(y2 + 32));
    const float4 yh3 = float4(*(device const packed_float4 *)(y2 + 36));

    const float4 sumy = {
        yl0.x + yl0.y + yl0.z + yl0.w + yl1.x + yl1.y + yl1.z + yl1.w,
        yl2.x + yl2.y + yl2.z + yl2.w + yl3.x + yl3.y + yl3.z + yl3.w,
        yh0.x + yh0.y + yh0.z + yh0.w + yh1.x + yh1.y + yh1.z + yh1.w,
        yh2.x + yh2.y + yh2.z + yh2.w + yh3.x + yh3.y + yh3.z + yh3.w,
    };

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *) sc16;

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (short row = row0; row < row1; ++row) {
        const int r_idx = min(first_row + row, args.ne01 - 1);
        device const block_q4_K * xb = (device const block_q4_K *) (src0 + (uint64_t)r_idx*args.nb01 + batch_off0) + ix;

        device const uint16_t * a = (device const uint16_t *) xb->scales + iq;
        sc16[0] = a[0] & kmask1;
        sc16[1] = a[2] & kmask1;
        sc16[2] = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
        sc16[3] = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);

        device const uint8_t * q1 = xb->qs + q_offset;
        device const uint8_t * q2 = q1 + 64;

        const uchar4 q1a = uchar4(*(device const packed_uchar4 *)(q1 + 0));
        const uchar4 q1b = uchar4(*(device const packed_uchar4 *)(q1 + 4));
        const uchar4 q2a = uchar4(*(device const packed_uchar4 *)(q2 + 0));
        const uchar4 q2b = uchar4(*(device const packed_uchar4 *)(q2 + 4));

        const float acc0 = dot(yl0, float4(q1a & 0x0F)) + dot(yl1, float4(q1b & 0x0F));
        const float acc1 = dot(yl2, float4(q1a >> 4  )) + dot(yl3, float4(q1b >> 4  ));
        const float acc2 = dot(yh0, float4(q2a & 0x0F)) + dot(yh1, float4(q2b & 0x0F));
        const float acc3 = dot(yh2, float4(q2a >> 4  )) + dot(yh3, float4(q2b >> 4  ));

        const float2 dm = float2(xb->dm);
        float val = dm.x * (sc8[0]*acc0 + sc8[1]*acc1 + sc8[4]*acc2 + sc8[5]*acc3)
                  - dm.y * (sumy[0]*sc8[2] + sumy[1]*sc8[3] + sumy[2]*sc8[6] + sumy[3]*sc8[7]);

        val += simd_shuffle_xor(val, 1);
        val += simd_shuffle_xor(val, 2);
        val += simd_shuffle_xor(val, 4);
        if (ntx == 16) {
            val += simd_shuffle_xor(val, 8);
        }
        if (lane == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = val;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_q4_K_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_q4_K_f32_split_impl<N_R0_Q4_K_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_q4_K_f32_impl<N_R0_Q4_K, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_q4_K_f32")]]
kernel void kernel_mul_mv_q4_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q4_K_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

inline void mul_mv_q5_K_dot_sub(uint q, uint hs, float4 ya, float4 yb, thread float & d0, thread float & d1) {
    const half2 w0e = as_type<half2>(((q << 4) & 0x00F000F0u) | ((hs << 8) & 0x01000100u) | 0x3C003C00u);
    const half2 w0o = as_type<half2>(((q >> 4) & 0x00F000F0u) | ((hs     ) & 0x01000100u) | 0x3C003C00u);
    const half2 w1e = as_type<half2>(((q     ) & 0x00F000F0u) | ((hs << 7) & 0x01000100u) | 0x3C003C00u);
    const half2 w1o = as_type<half2>(((q >> 8) & 0x00F000F0u) | ((hs >> 1) & 0x01000100u) | 0x3C003C00u);
    d0 += fma(float(w0e.x), ya.x, fma(float(w0e.y), ya.z, fma(float(w0o.x), ya.y, float(w0o.y) * ya.w)));
    d1 += fma(float(w1e.x), yb.x, fma(float(w1e.y), yb.z, fma(float(w1o.x), yb.y, float(w1o.y) * yb.w)));
}

template<int nr0, typename args_t>
void kernel_mul_mv_q5_K_f32_split_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K; // 1 or 2

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t batch_off0 = (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1    = r1*args.nb11 + i12*args.nb12 + i13*args.nb13;

    const short ntx     = 8 * nb;       // 8 (nb=1) or 16 (nb=2)
    const short nrep    = 32 / ntx;     // 4 (nb=1) or 2 (nb=2)
    const short row_grp = tiisg / ntx;
    const short lane    = tiisg % ntx;
    const short ix      = lane / 8;     // block index within row (0 or 0..1)
    const short tid     = lane % 8;     // 0..7
    const short iq      = tid / 4;      // 0 or 1
    const short ir      = tid % 4;      // 0..3

    const short row0 = (nr0 * row_grp      ) / nrep;
    const short row1 = (nr0 * (row_grp + 1)) / nrep;

    const short l0       = 8*ir;
    const short q_offset = 32*iq + l0;
    const short y_offset = 64*iq + l0;
    const short sh0      = 2*iq;

    device const float * yy = (device const float *) (src1 + offset1);
    device const float * y1 = yy + ix*QK_K + y_offset;
    device const float * y2 = y1 + 128;

    const float4 yl0 = float4(*(device const packed_float4 *)(y1 +  0));
    const float4 yl1 = float4(*(device const packed_float4 *)(y1 +  4));
    const float4 yl2 = float4(*(device const packed_float4 *)(y1 + 32));
    const float4 yl3 = float4(*(device const packed_float4 *)(y1 + 36));
    const float4 yh0 = float4(*(device const packed_float4 *)(y2 +  0));
    const float4 yh1 = float4(*(device const packed_float4 *)(y2 +  4));
    const float4 yh2 = float4(*(device const packed_float4 *)(y2 + 32));
    const float4 yh3 = float4(*(device const packed_float4 *)(y2 + 36));

    const float4 sumy = {
        yl0.x + yl0.y + yl0.z + yl0.w + yl1.x + yl1.y + yl1.z + yl1.w,
        yl2.x + yl2.y + yl2.z + yl2.w + yl3.x + yl3.y + yl3.z + yl3.w,
        yh0.x + yh0.y + yh0.z + yh0.w + yh1.x + yh1.y + yh1.z + yh1.w,
        yh2.x + yh2.y + yh2.z + yh2.w + yh3.x + yh3.y + yh3.z + yh3.w,
    };

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *) sc16;

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (short row = row0; row < row1; ++row) {
        const int r_idx = min(first_row + row, args.ne01 - 1);
        device const block_q5_K * xb = (device const block_q5_K *) (src0 + (uint64_t)r_idx*args.nb01 + batch_off0) + ix;

        device const uint16_t * a = (device const uint16_t *) xb->scales + iq;
        sc16[0] = a[0] & kmask1;
        sc16[1] = a[2] & kmask1;
        sc16[2] = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
        sc16[3] = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);

        const uint2 q1 = *(device const uint2 *)(xb->qs + q_offset);
        const uint2 q2 = *(device const uint2 *)(xb->qs + q_offset + 64);
        const uint2 qh = *(device const uint2 *)(xb->qh + l0);
        const uint  h0a = qh.x >> sh0,       h0b = qh.y >> sh0;
        const uint  h2a = qh.x >> (sh0 + 4), h2b = qh.y >> (sh0 + 4);

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        mul_mv_q5_K_dot_sub(q1.x, h0a, yl0, yl2, acc0, acc1);
        mul_mv_q5_K_dot_sub(q1.y, h0b, yl1, yl3, acc0, acc1);
        mul_mv_q5_K_dot_sub(q2.x, h2a, yh0, yh2, acc2, acc3);
        mul_mv_q5_K_dot_sub(q2.y, h2b, yh1, yh3, acc2, acc3);

        const float2 dm = float2(xb->dm);
        float val = dm.x * 64.0f * (float(sc8[0]) * (acc0 - sumy[0]) + float(sc8[1]) * (acc1 - sumy[1])
                                  + float(sc8[4]) * (acc2 - sumy[2]) + float(sc8[5]) * (acc3 - sumy[3]))
                  - dm.y * (sumy[0]*sc8[2] + sumy[1]*sc8[3] + sumy[2]*sc8[6] + sumy[3]*sc8[7]);

        val += simd_shuffle_xor(val, 1);
        val += simd_shuffle_xor(val, 2);
        val += simd_shuffle_xor(val, 4);
        if (ntx == 16) {
            val += simd_shuffle_xor(val, 8);
        }
        if (lane == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = val;
        }
    }
}

// Phase-split 8-lane/block Q5_K core (4 blocks/iter/SG, 16 live y floats -> th_max=1024, zero divergence)
template<int nr0>
inline void mul_mv_q5_K_accum_8lane(
        device const block_q5_K * const ax[nr0],
        device const float * y1,
        int ib,
        short iq,
        short q_offset,
        short l0,
        short sh0,
        thread float (&sumf)[nr0]) {
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    // Phase 1: first 128 weights
    {
        const float4 yl0 = float4(*(device const packed_float4 *)(y1 +  0));
        const float4 yl1 = float4(*(device const packed_float4 *)(y1 +  4));
        const float4 yl2 = float4(*(device const packed_float4 *)(y1 + 32));
        const float4 yl3 = float4(*(device const packed_float4 *)(y1 + 36));
        const float4 sy01 = yl0 + yl1;
        const float4 sy23 = yl2 + yl3;
        const float sumy0 = (sy01.x + sy01.y) + (sy01.z + sy01.w);
        const float sumy1 = (sy23.x + sy23.y) + (sy23.z + sy23.w);

        FOR_UNROLL (short row = 0; row < nr0; ++row) {
            device const block_q5_K * xb = ax[row] + ib;
            device const uint16_t * sc = (device const uint16_t *) xb->scales + iq;
            const uint16_t s_lo = sc[0] & kmask1;
            const uint16_t m_lo = sc[2] & kmask1;
            const uint2 q1 = *(device const uint2 *)(xb->qs + q_offset);
            const uint2 qh = *(device const uint2 *)(xb->qh + l0);
            float acc0 = 0.0f, acc1 = 0.0f;
            mul_mv_q5_K_dot_sub(q1.x, qh.x >> sh0, yl0, yl2, acc0, acc1);
            mul_mv_q5_K_dot_sub(q1.y, qh.y >> sh0, yl1, yl3, acc0, acc1);
            const float2 dm = float2(xb->dm);
            sumf[row] += fma(dm.x * 64.0f, fma(float(s_lo & 0xFF), acc0 - sumy0, float(s_lo >> 8) * (acc1 - sumy1)),
                            -dm.y * fma(float(m_lo & 0xFF), sumy0, float(m_lo >> 8) * sumy1));
        }
    }
    // Phase 2: second 128 weights
    {
        const float4 yh0 = float4(*(device const packed_float4 *)(y1 + 128));
        const float4 yh1 = float4(*(device const packed_float4 *)(y1 + 132));
        const float4 yh2 = float4(*(device const packed_float4 *)(y1 + 160));
        const float4 yh3 = float4(*(device const packed_float4 *)(y1 + 164));
        const float4 sy45 = yh0 + yh1;
        const float4 sy67 = yh2 + yh3;
        const float sumy2 = (sy45.x + sy45.y) + (sy45.z + sy45.w);
        const float sumy3 = (sy67.x + sy67.y) + (sy67.z + sy67.w);

        FOR_UNROLL (short row = 0; row < nr0; ++row) {
            device const block_q5_K * xb = ax[row] + ib;
            device const uint16_t * sc = (device const uint16_t *) xb->scales + iq;
            const uint16_t s_hi = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            const uint16_t m_hi = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
            const uint2 q2 = *(device const uint2 *)(xb->qs + q_offset + 64);
            const uint2 qh = *(device const uint2 *)(xb->qh + l0);
            float acc2 = 0.0f, acc3 = 0.0f;
            mul_mv_q5_K_dot_sub(q2.x, qh.x >> (sh0 + 4), yh0, yh2, acc2, acc3);
            mul_mv_q5_K_dot_sub(q2.y, qh.y >> (sh0 + 4), yh1, yh3, acc2, acc3);
            const float2 dm = float2(xb->dm);
            sumf[row] += fma(dm.x * 64.0f, fma(float(s_hi & 0xFF), acc2 - sumy2, float(s_hi >> 8) * (acc3 - sumy3)),
                            -dm.y * fma(float(m_hi & 0xFF), sumy2, float(m_hi >> 8) * sumy3));
        }
    }
}

template<int nr0, typename args_t>
void kernel_mul_mv_q5_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t batch_off0 = (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1    = r1*args.nb11 + i12*args.nb12 + i13*args.nb13;

    device const block_q5_K * ax[nr0];
    FOR_UNROLL (short row = 0; row < nr0; ++row) {
        const int r_idx = min(first_row + row, args.ne01 - 1);
        ax[row] = (device const block_q5_K *) (src0 + (uint64_t)r_idx*args.nb01 + batch_off0);
    }
    device const float * yy = (device const float *) (src1 + offset1);

    float sumf[nr0] = { 0.f };

    const short ix       = tiisg / 8;
    const short tid      = tiisg % 8;
    const short iq       = tid / 4;
    const short ir       = tid % 4;
    const short l0       = 8 * ir;
    const short q_offset = 32 * iq + l0;
    const short y_offset = 64 * iq + l0;
    const short sh0      = 2 * iq;

    device const float * y1 = yy + ix * QK_K + y_offset;

    for (int ib = ix; ib < nb; ib += 4) {
        mul_mv_q5_K_accum_8lane<nr0>(ax, y1, ib, iq, q_offset, l0, sh0, sumf);
        y1 += 4 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = tot;
        }
    }
}

template<short NR0>
inline void kernel_mul_mv_q5_K_f32_sk_impl(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const int nb = args.ne00 / QK_K;

    const int r0 = tgpig.x * NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const uint64_t batch_off0 = (i12 / FC_mul_mv_r2) * args.nb02 + (i13 / FC_mul_mv_r3) * args.nb03;
    const uint64_t offset1    = (uint64_t) r1 * args.nb11 + i12 * args.nb12 + i13 * args.nb13;

    device const block_q5_K * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r_idx = min(r0 + row, args.ne01 - 1);
        ax[row] = (device const block_q5_K *) (src0 + (uint64_t) r_idx * args.nb01 + batch_off0);
    }

    const short ix       = tiisg / 8;
    const short tid      = tiisg % 8;
    const short iq       = tid / 4;
    const short ir       = tid % 4;
    const short l0       = 8 * ir;
    const short q_offset = 32 * iq + l0;
    const short y_offset = 64 * iq + l0;
    const short sh0      = 2 * iq;

    const int ib0 = sgitg * 4 + ix;
    device const float * y1 = (device const float *) (src1 + offset1) + ib0 * QK_K + y_offset;

    float sumf[NR0] = { 0.0f };

    for (int ib = ib0; ib < nb; ib += NSG * 4) {
        mul_mv_q5_K_accum_8lane<NR0>(ax, y1, ib, iq, q_offset, l0, sh0, sumf);
        y1 += NSG * 4 * QK_K;
    }

    threadgroup float * sh = (threadgroup float *) shmem;
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const float s = simd_sum(sumf[row]);
        if (tiisg == 0) {
            sh[row * NSG + sgitg] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        device float * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) r1 * args.ne0;
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const float v = tiisg < (ushort) NSG ? sh[row * NSG + tiisg] : 0.0f;
            const float tot = simd_sum(v);
            if (tiisg == 0 && r0 + row < args.ne01) {
                dst_f32[r0 + row] = tot;
            }
        }
    }
}

[[host_name("kernel_mul_mv_q5_K_f32_sk")]]
kernel void kernel_mul_mv_q5_K_f32_sk(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    if (args.nr0 == 1) {
        kernel_mul_mv_q5_K_f32_sk_impl<1>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_q5_K_f32_sk_impl<2>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

// 4-row-tiled SoA Q5_K plane kernel for LLAMA_REPACK_HC_Q5K=1 (hc_*_down_inject, M=1):
// tile4 layout (704 B = 4 * 176 B): meta[4][16] @ 0, qh[4][32] @ 64, qs_lo[4][64] @ 192, qs_hi[4][64] @ 448.
[[host_name("kernel_mul_mv_q5kp4_dn_f32")]]
kernel void kernel_mul_mv_q5kp4_dn_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    const int nb = args.ne00 / QK_K;

    const int tile_id = tgpig.x;
    const int r0 = tile_id * 4;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;
    const uint64_t offset1 = (uint64_t) r1 * args.nb11 + i12 * args.nb12 + i13 * args.nb13;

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
    device const char  * tile_base = src0 + (uint64_t) tile_id * (uint64_t) nb * 704u;
    device const float * y1        = (device const float *) (src1 + offset1) + ib0 * QK_K + y_offset;

    float sumf[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (int ib = ib0; ib < nb; ib += NSG * 4) {
        device const char * tp = tile_base + (uint64_t) ib * 704u;
        // Phase 1: first 128 weights across all 4 contiguous rows in tile
        {
            const float4 yl0 = float4(*(device const packed_float4 *)(y1 +  0));
            const float4 yl1 = float4(*(device const packed_float4 *)(y1 +  4));
            const float4 yl2 = float4(*(device const packed_float4 *)(y1 + 32));
            const float4 yl3 = float4(*(device const packed_float4 *)(y1 + 36));
            const float4 sy01 = yl0 + yl1;
            const float4 sy23 = yl2 + yl3;
            const float sumy0 = (sy01.x + sy01.y) + (sy01.z + sy01.w);
            const float sumy1 = (sy23.x + sy23.y) + (sy23.z + sy23.w);

            FOR_UNROLL (short r = 0; r < 4; ++r) {
                device const char     * mp = tp + 16 * r;
                device const uint16_t * sc = (device const uint16_t *) (mp + 4) + iq;
                const uint16_t s_lo = sc[0] & kmask1;
                const uint16_t m_lo = sc[2] & kmask1;
                const uint2 q1 = *(device const uint2 *)(tp + 192 + 64 * r + q_offset);
                const uint2 qh = *(device const uint2 *)(tp +  64 + 32 * r + l0);
                float acc0 = 0.0f, acc1 = 0.0f;
                mul_mv_q5_K_dot_sub(q1.x, qh.x >> sh0, yl0, yl2, acc0, acc1);
                mul_mv_q5_K_dot_sub(q1.y, qh.y >> sh0, yl1, yl3, acc0, acc1);
                const float2 dm = float2(*(device const half2 *) mp);
                sumf[r] += fma(dm.x * 64.0f, fma(float(s_lo & 0xFF), acc0 - sumy0, float(s_lo >> 8) * (acc1 - sumy1)),
                              -dm.y * fma(float(m_lo & 0xFF), sumy0, float(m_lo >> 8) * sumy1));
            }
        }
        // Phase 2: second 128 weights across all 4 contiguous rows in tile
        {
            const float4 yh0 = float4(*(device const packed_float4 *)(y1 + 128));
            const float4 yh1 = float4(*(device const packed_float4 *)(y1 + 132));
            const float4 yh2 = float4(*(device const packed_float4 *)(y1 + 160));
            const float4 yh3 = float4(*(device const packed_float4 *)(y1 + 164));
            const float4 sy45 = yh0 + yh1;
            const float4 sy67 = yh2 + yh3;
            const float sumy2 = (sy45.x + sy45.y) + (sy45.z + sy45.w);
            const float sumy3 = (sy67.x + sy67.y) + (sy67.z + sy67.w);

            FOR_UNROLL (short r = 0; r < 4; ++r) {
                device const char     * mp = tp + 16 * r;
                device const uint16_t * sc = (device const uint16_t *) (mp + 4) + iq;
                const uint16_t s_hi = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
                const uint16_t m_hi = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
                const uint2 q2 = *(device const uint2 *)(tp + 448 + 64 * r + q_offset);
                const uint2 qh = *(device const uint2 *)(tp +  64 + 32 * r + l0);
                float acc2 = 0.0f, acc3 = 0.0f;
                mul_mv_q5_K_dot_sub(q2.x, qh.x >> (sh0 + 4), yh0, yh2, acc2, acc3);
                mul_mv_q5_K_dot_sub(q2.y, qh.y >> (sh0 + 4), yh1, yh3, acc2, acc3);
                const float2 dm = float2(*(device const half2 *) mp);
                sumf[r] += fma(dm.x * 64.0f, fma(float(s_hi & 0xFF), acc2 - sumy2, float(s_hi >> 8) * (acc3 - sumy3)),
                              -dm.y * fma(float(m_hi & 0xFF), sumy2, float(m_hi >> 8) * sumy3));
            }
        }
        y1 += NSG * 4 * QK_K;
    }

    threadgroup float * sh = (threadgroup float *) shmem;
    FOR_UNROLL (short r = 0; r < 4; ++r) {
        const float s = simd_sum(sumf[r]);
        if (tiisg == 0) {
            sh[r * NSG + sgitg] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        device float * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) r1 * args.ne0;
        FOR_UNROLL (short r = 0; r < 4; ++r) {
            const float v = tiisg < (ushort) NSG ? sh[r * NSG + tiisg] : 0.0f;
            const float tot = simd_sum(v);
            if (tiisg == 0 && r0 + r < args.ne01) {
                dst_f32[r0 + r] = tot;
            }
        }
    }
}

// Standalone M=1 kernel for stream-interleaved .q5kp4_up (if HC_UP_PRE fusion is disabled)
[[host_name("kernel_mul_mv_q5kp4_up_f32")]]
kernel void kernel_mul_mv_q5kp4_up_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    const int n_embd = args.ne01 / 4;
    const int c_base = ((int) tgpig.x * NSG + sgitg) * 2;
    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;
    const uint64_t offset1 = (uint64_t) r1 * args.nb11 + i12 * args.nb12 + i13 * args.nb13;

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

    device const float * y1 = (device const float *) (src1 + offset1) + y_offset;
    float val[2] = { 0.0f, 0.0f };

    {
        const float4 yl0 = float4(*(device const packed_float4 *)(y1 +  0));
        const float4 yl1 = float4(*(device const packed_float4 *)(y1 +  4));
        const float4 yl2 = float4(*(device const packed_float4 *)(y1 + 32));
        const float4 yl3 = float4(*(device const packed_float4 *)(y1 + 36));
        const float4 sy01 = yl0 + yl1;
        const float4 sy23 = yl2 + yl3;
        const float sumy0 = (sy01.x + sy01.y) + (sy01.z + sy01.w);
        const float sumy1 = (sy23.x + sy23.y) + (sy23.z + sy23.w);
        FOR_UNROLL (int dr = 0; dr < 2; ++dr) {
            const int c = min(c_base + dr, n_embd - 1);
            device const char     * tp = src0 + (uint64_t) c * 704u;
            device const char     * mp = tp + 16 * ih;
            device const uint16_t * sc = (device const uint16_t *) (mp + 4) + iq;
            const uint16_t s_lo = sc[0] & kmask1;
            const uint16_t m_lo = sc[2] & kmask1;
            const uint2 q1 = *(device const uint2 *)(tp + 192 + 64 * ih + q_offset);
            const uint2 qh = *(device const uint2 *)(tp +  64 + 32 * ih + l0);
            float acc0 = 0.0f, acc1 = 0.0f;
            mul_mv_q5_K_dot_sub(q1.x, qh.x >> sh0, yl0, yl2, acc0, acc1);
            mul_mv_q5_K_dot_sub(q1.y, qh.y >> sh0, yl1, yl3, acc0, acc1);
            const float2 dm = float2(*(device const half2 *) mp);
            val[dr] = fma(dm.x * 64.0f, fma(float(s_lo & 0xFF), acc0 - sumy0, float(s_lo >> 8) * (acc1 - sumy1)),
                         -dm.y * fma(float(m_lo & 0xFF), sumy0, float(m_lo >> 8) * sumy1));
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
        FOR_UNROLL (int dr = 0; dr < 2; ++dr) {
            const int c = min(c_base + dr, n_embd - 1);
            device const char     * tp = src0 + (uint64_t) c * 704u;
            device const char     * mp = tp + 16 * ih;
            device const uint16_t * sc = (device const uint16_t *) (mp + 4) + iq;
            const uint16_t s_hi = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            const uint16_t m_hi = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
            const uint2 q2 = *(device const uint2 *)(tp + 448 + 64 * ih + q_offset);
            const uint2 qh = *(device const uint2 *)(tp +  64 + 32 * ih + l0);
            float acc2 = 0.0f, acc3 = 0.0f;
            mul_mv_q5_K_dot_sub(q2.x, qh.x >> (sh0 + 4), yh0, yh2, acc2, acc3);
            mul_mv_q5_K_dot_sub(q2.y, qh.y >> (sh0 + 4), yh1, yh3, acc2, acc3);
            const float2 dm = float2(*(device const half2 *) mp);
            val[dr] += fma(dm.x * 64.0f, fma(float(s_hi & 0xFF), acc2 - sumy2, float(s_hi >> 8) * (acc3 - sumy3)),
                          -dm.y * fma(float(m_hi & 0xFF), sumy2, float(m_hi >> 8) * sumy3));
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) r1 * args.ne0;
    FOR_UNROLL (int dr = 0; dr < 2; ++dr) {
        const int c = c_base + dr;
        if (c >= n_embd) break;
        float v = val[dr];
        v += simd_shuffle_xor(v, 1);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 4);
        if (tid == 0) {
            dst_f32[ih * n_embd + c] = v;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_q5_K_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_q5_K_f32_split_impl<N_R0_Q5_K_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_q5_K_f32_impl<N_R0_Q5_K, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_q5_K_f32")]]
kernel void kernel_mul_mv_q5_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q5_K_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

// 16-lane/block Q6_K dot using Apple7 normal FP16 nibble6_operand (0x3C00 - 1.5h) + 64-bit ushort4 scales load
inline float mul_mv_q6_K_dot16(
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

template<int nr0, typename args_t>
void kernel_mul_mv_q6_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t batch_off0 = (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1    = r1*args.nb11 + i12*args.nb12 + i13*args.nb13;

    device const block_q6_K * ax[nr0];
    FOR_UNROLL (short row = 0; row < nr0; ++row) {
        const int r_idx = min(first_row + row, args.ne01 - 1);
        ax[row] = (device const block_q6_K *) (src0 + (uint64_t)r_idx*args.nb01 + batch_off0);
    }
    device const float * yy = (device const float *) (src1 + offset1);

    float sumf[nr0] = { 0.f };

    // Coalesced mapping: lanes 0..15 -> block ix=0, lanes 16..31 -> block ix=1
    const short ix  = tiisg / 16;
    const short tid = tiisg % 16;
    const short ip  = tid / 8;         // 0 or 1
    const short il  = tid % 8;         // 0..7
    const short l0  = 4*il;
    const short sb8 = (il >> 2) * 8;

    const short y_offset   = 128*ip + l0;
    const short q_offset_l =  64*ip + l0;
    const short q_offset_h =  32*ip + l0;

    for (int i = ix; i < nb; i += 2) {
        device const float * y = yy + i * QK_K + y_offset;

        const float4 y0 = float4(*(device const packed_float4 *)(y +  0));
        const float4 y1 = float4(*(device const packed_float4 *)(y + 32));
        const float4 y2 = float4(*(device const packed_float4 *)(y + 64));
        const float4 y3 = float4(*(device const packed_float4 *)(y + 96));

        FOR_UNROLL (short row = 0; row < nr0; ++row) {
            sumf[row] += mul_mv_q6_K_dot16(ax[row] + i, y0, y1, y2, y3, ip, q_offset_l, q_offset_h, sb8);
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

template<short NR0>
inline void kernel_mul_mv_q6_K_f32_sk_impl(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const int nb = args.ne00 / QK_K;

    const int r0 = tgpig.x * NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const uint64_t batch_off0 = (i12 / FC_mul_mv_r2) * args.nb02 + (i13 / FC_mul_mv_r3) * args.nb03;
    const uint64_t offset1    = (uint64_t) r1 * args.nb11 + i12 * args.nb12 + i13 * args.nb13;

    device const block_q6_K * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r_idx = min(r0 + row, args.ne01 - 1);
        ax[row] = (device const block_q6_K *) (src0 + (uint64_t) r_idx * args.nb01 + batch_off0);
    }

    const short ix  = tiisg / 16;
    const short tid = tiisg % 16;
    const short ip  = tid / 8;
    const short il  = tid % 8;
    const short l0  = 4 * il;
    const short sb8 = (il >> 2) * 8;

    const short y_offset   = 128 * ip + l0;
    const short q_offset_l =  64 * ip + l0;
    const short q_offset_h =  32 * ip + l0;

    device const float * yy = (device const float *) (src1 + offset1);
    float sumf[NR0] = { 0.0f };

    for (int i = sgitg * 2 + ix; i < nb; i += NSG * 2) {
        device const float * y = yy + i * QK_K + y_offset;
        const float4 y0 = float4(*(device const packed_float4 *)(y +  0));
        const float4 y1 = float4(*(device const packed_float4 *)(y + 32));
        const float4 y2 = float4(*(device const packed_float4 *)(y + 64));
        const float4 y3 = float4(*(device const packed_float4 *)(y + 96));

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sumf[row] += mul_mv_q6_K_dot16(ax[row] + i, y0, y1, y2, y3, ip, q_offset_l, q_offset_h, sb8);
        }
    }

    threadgroup float * sh = (threadgroup float *) shmem;
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const float s = simd_sum(sumf[row]);
        if (tiisg == 0) {
            sh[row * NSG + sgitg] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        device float * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) r1 * args.ne0;
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const float v = tiisg < (ushort) NSG ? sh[row * NSG + tiisg] : 0.0f;
            const float tot = simd_sum(v);
            if (tiisg == 0 && r0 + row < args.ne01) {
                dst_f32[r0 + row] = tot;
            }
        }
    }
}

[[host_name("kernel_mul_mv_q6_K_f32_sk")]]
kernel void kernel_mul_mv_q6_K_f32_sk(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    if (args.nr0 == 1) {
        kernel_mul_mv_q6_K_f32_sk_impl<1>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_q6_K_f32_sk_impl<2>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_q6_K_f32")]]
kernel void kernel_mul_mv_q6_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q6_K_f32_impl<N_R0_Q6_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

// ======================= "True" 2-bit

template<int nr0, typename args_t>
void kernel_mul_mv_iq2_xxs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_xxs * x = (device const block_iq2_xxs *) (src0 + offset0);
    device const float         * y = (device const float         *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint64_t * svalues = (threadgroup uint64_t *)(shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *)(svalues + 256);
    {
        int nval = 4;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq2xxs_grid[pos + i];
        nval = 2;
        pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) ssigns[pos+i] = ksigns_iq2xs[pos+i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_xxs * xr = x + ibl;
        device const uint16_t * q2 = xr->qs + 4 * ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            device const uint8_t * aux8 = (device const uint8_t *)q2;
            const uint32_t aux32 = q2[2] | (q2[3] << 16);
            const float d = db * (0.5f + (aux32 >> 28));

            float sum = 0;
            for (short l = 0; l < 4; ++l) {
                const threadgroup uint8_t * grid = (const threadgroup uint8_t *)(svalues + aux8[l]);
                const uint8_t signs = ssigns[(aux32 >> 7*l) & 127];
                for (short j = 0; j < 8; ++j) {
                    sum += yl[8*l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            sumf[row] += d * sum;

            dh += args.nb01/2;
            q2 += args.nb01/2;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq2_xxs_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq2_xxs_f32_impl<N_R0_IQ2_XXS_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq2_xxs_f32_impl<N_R0_IQ2_XXS, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq2_xxs_f32")]]
kernel void kernel_mul_mv_iq2_xxs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_iq2_xxs_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// Fast 32-weight-per-lane LUT loaders & core loops for IQ2_XS / IQ2_S / IQ3_XXS
inline void iq_load_lut_iq2_xs(threadgroup char * shmem, ushort tiitg, ushort nth) {
    threadgroup uint64_t * svalues = (threadgroup uint64_t *) shmem;
    for (int i = tiitg; i < 512; i += nth) {
        svalues[i] = iq2xs_grid[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void iq_load_lut_iq2_s(threadgroup char * shmem, ushort tiitg, ushort nth) {
    threadgroup uint64_t * svalues = (threadgroup uint64_t *) shmem;
    for (int i = tiitg; i < 1024; i += nth) {
        svalues[i] = iq2s_grid[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void iq_load_lut_iq3_xxs(threadgroup char * shmem, ushort tiitg, ushort nth) {
    threadgroup uint32_t * s_grid = (threadgroup uint32_t *) shmem;
    for (int i = tiitg; i < 256; i += nth) {
        s_grid[i] = iq3xxs_grid[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template<int NTX, int NR0_LANE>
void mul_mv_iq2_xs_core(
        device const char * src0_mat,
        device const float * y,
        device float * dst_f32,
        int ne00,
        int ne01,
        uint64_t nb01,
        threadgroup char * shmem,
        int r0,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    iq_load_lut_iq2_xs(shmem, sgitg * 32 + tiisg, NSG * 32);

    constexpr short NR0 = (NTX == 32) ? NR0_LANE : (NR0_LANE * (32 / NTX));
    const short ix   = (NTX == 32) ? tiisg : (tiisg & (NTX - 1));
    const short irep = (NTX == 32) ? 0     : (tiisg / NTX);

    const int base_row = (r0 * NSG + sgitg) * NR0 + irep * NR0_LANE;
    if (base_row >= ne01) {
        return;
    }

    device const block_iq2_xs * x = (device const block_iq2_xs *)(src0_mat + (uint64_t) base_row * nb01);
    threadgroup const uint64_t * svalues = (threadgroup const uint64_t *) shmem;

    float yl[32];
    float sumf[NR0_LANE] = { 0.0f };

    const int nb32 = (NTX == 32) ? (ne00 >> 5) : NTX;
    for (int ib32 = ix; ib32 < nb32; ib32 += NTX) {
        device const float4 * yv = (device const float4 *)(y + (ib32 << 5));
        for (short i = 0; i < 8; ++i) {
            const float4 v = yv[i];
            yl[4 * i + 0] = v.x;
            yl[4 * i + 1] = v.y;
            yl[4 * i + 2] = v.z;
            yl[4 * i + 3] = v.w;
        }

        const int ibl = ib32 >> 3;
        const int ib  = ib32 & 7;
        device const block_iq2_xs * xr = x + ibl;
        device const uint16_t     * q2 = xr->qs + 4 * ib;
        device const uint8_t      * sc = xr->scales + ib;
        device const half         * dh = &xr->d;

        for (short row = 0; row < NR0_LANE; ++row) {
            const float db = (float) dh[0];
            const float d1 = db * (0.5f + (float)(sc[0] & 0xFu));
            const float d2 = db * (0.5f + (float)(sc[0] >>  4));

            float sum1 = 0.0f;
            float sum2 = 0.0f;
            for (short l = 0; l < 2; ++l) {
                const uint q     = q2[l];
                const uint s7    = q >> 9;
                const uint signs = s7 | ((popcount(s7) & 1u) << 7);
                const uint64_t g64 = svalues[q & 511u];
                const uchar4 g0  = as_type<uchar4>((uint32_t) g64);
                const uchar4 g1  = as_type<uchar4>((uint32_t)(g64 >> 32));
                sum1 = fma((signs & 0x01u) ? -yl[8 * l + 0] : yl[8 * l + 0], (float) g0.x, sum1);
                sum1 = fma((signs & 0x02u) ? -yl[8 * l + 1] : yl[8 * l + 1], (float) g0.y, sum1);
                sum1 = fma((signs & 0x04u) ? -yl[8 * l + 2] : yl[8 * l + 2], (float) g0.z, sum1);
                sum1 = fma((signs & 0x08u) ? -yl[8 * l + 3] : yl[8 * l + 3], (float) g0.w, sum1);
                sum1 = fma((signs & 0x10u) ? -yl[8 * l + 4] : yl[8 * l + 4], (float) g1.x, sum1);
                sum1 = fma((signs & 0x20u) ? -yl[8 * l + 5] : yl[8 * l + 5], (float) g1.y, sum1);
                sum1 = fma((signs & 0x40u) ? -yl[8 * l + 6] : yl[8 * l + 6], (float) g1.z, sum1);
                sum1 = fma((signs & 0x80u) ? -yl[8 * l + 7] : yl[8 * l + 7], (float) g1.w, sum1);
            }
            for (short l = 2; l < 4; ++l) {
                const uint q     = q2[l];
                const uint s7    = q >> 9;
                const uint signs = s7 | ((popcount(s7) & 1u) << 7);
                const uint64_t g64 = svalues[q & 511u];
                const uchar4 g0  = as_type<uchar4>((uint32_t) g64);
                const uchar4 g1  = as_type<uchar4>((uint32_t)(g64 >> 32));
                sum2 = fma((signs & 0x01u) ? -yl[8 * l + 0] : yl[8 * l + 0], (float) g0.x, sum2);
                sum2 = fma((signs & 0x02u) ? -yl[8 * l + 1] : yl[8 * l + 1], (float) g0.y, sum2);
                sum2 = fma((signs & 0x04u) ? -yl[8 * l + 2] : yl[8 * l + 2], (float) g0.z, sum2);
                sum2 = fma((signs & 0x08u) ? -yl[8 * l + 3] : yl[8 * l + 3], (float) g0.w, sum2);
                sum2 = fma((signs & 0x10u) ? -yl[8 * l + 4] : yl[8 * l + 4], (float) g1.x, sum2);
                sum2 = fma((signs & 0x20u) ? -yl[8 * l + 5] : yl[8 * l + 5], (float) g1.y, sum2);
                sum2 = fma((signs & 0x40u) ? -yl[8 * l + 6] : yl[8 * l + 6], (float) g1.z, sum2);
                sum2 = fma((signs & 0x80u) ? -yl[8 * l + 7] : yl[8 * l + 7], (float) g1.w, sum2);
            }

            sumf[row] += d1 * sum1 + d2 * sum2;

            const uint64_t step = (base_row + row + 1 < ne01) ? nb01 : 0;
            dh += step / 2;
            q2 += step / 2;
            sc += step;
        }
        if (NTX < 32) {
            break;
        }
    }

    for (short row = 0; row < NR0_LANE; ++row) {
        float s = sumf[row];
        if (NTX == 32) {
            s = simd_sum(s);
        } else {
            if (NTX == 16) {
                s += simd_shuffle_xor(s, 8);
            }
            s += simd_shuffle_xor(s, 4);
            s += simd_shuffle_xor(s, 2);
            s += simd_shuffle_xor(s, 1);
        }
        if (ix == 0 && base_row + row < ne01) {
            dst_f32[base_row + row] = s * 0.25f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq2_xs_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    device const char  * src0_mat = src0 + (i12 / FC_mul_mv_r2) * args.nb02 + (i13 / FC_mul_mv_r3) * args.nb03;
    device const float * y        = (device const float *)(src1 + (uint64_t) r1 * args.nb11 + i12 * args.nb12 + i13 * args.nb13);
    device float       * dst_f32  = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) r1 * args.ne0;

    if (FC_mul_mv_split) {
        if (FC_mul_mv_nxpsg == 16) {
            mul_mv_iq2_xs_core<16, 4>(src0_mat, y, dst_f32, args.ne00, args.ne01, args.nb01, shmem, tgpig.x, tiisg, sgitg);
        } else {
            mul_mv_iq2_xs_core<8, 2>(src0_mat, y, dst_f32, args.ne00, args.ne01, args.nb01, shmem, tgpig.x, tiisg, sgitg);
        }
    } else {
        mul_mv_iq2_xs_core<32, 4>(src0_mat, y, dst_f32, args.ne00, args.ne01, args.nb01, shmem, tgpig.x, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq2_xs_f32")]]
kernel void kernel_mul_mv_iq2_xs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_xs_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int NTX, int NR0_LANE>
void mul_mv_iq3_xxs_core(
        device const char * src0_mat,
        device const float * y,
        device float * dst_f32,
        int ne00,
        int ne01,
        uint64_t nb01,
        threadgroup char * shmem,
        int r0,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    iq_load_lut_iq3_xxs(shmem, sgitg * 32 + tiisg, NSG * 32);

    constexpr short NR0 = (NTX == 32) ? NR0_LANE : (NR0_LANE * (32 / NTX));
    const short ix   = (NTX == 32) ? tiisg : (tiisg & (NTX - 1));
    const short irep = (NTX == 32) ? 0     : (tiisg / NTX);

    const int base_row = (r0 * NSG + sgitg) * NR0 + irep * NR0_LANE;
    if (base_row >= ne01) {
        return;
    }

    device const block_iq3_xxs * x = (device const block_iq3_xxs *)(src0_mat + (uint64_t) base_row * nb01);
    threadgroup const uint32_t * s_grid = (threadgroup const uint32_t *) shmem;

    float yl[32];
    float sumf[NR0_LANE] = { 0.0f };

    const int nb32 = (NTX == 32) ? (ne00 >> 5) : NTX;
    for (int ib32 = ix; ib32 < nb32; ib32 += NTX) {
        device const float4 * yv = (device const float4 *)(y + (ib32 << 5));
        for (short i = 0; i < 8; ++i) {
            const float4 v = yv[i];
            yl[4 * i + 0] = v.x;
            yl[4 * i + 1] = v.y;
            yl[4 * i + 2] = v.z;
            yl[4 * i + 3] = v.w;
        }

        const int ibl = ib32 >> 3;
        const int ib  = ib32 & 7;
        device const block_iq3_xxs * xr  = x + ibl;
        device const uint8_t       * q3  = xr->qs + 8 * ib;
        device const uint16_t      * gas = (device const uint16_t *)(xr->qs + QK_K / 4) + 2 * ib;
        device const half          * dh  = &xr->d;

        for (short row = 0; row < NR0_LANE; ++row) {
            const float db = (float) dh[0];
            const uint32_t aux32 = (uint32_t) gas[0] | ((uint32_t) gas[1] << 16);
            const float d = db * (0.5f + (float)(aux32 >> 28));

            float sum = 0.0f;
            for (short l = 0; l < 4; ++l) {
                const uint s7    = (aux32 >> (7 * l)) & 127u;
                const uint signs = s7 | ((popcount(s7) & 1u) << 7);
                const uchar4 g0  = as_type<uchar4>(s_grid[q3[2 * l + 0]]);
                const uchar4 g1  = as_type<uchar4>(s_grid[q3[2 * l + 1]]);
                sum = fma((signs & 0x01u) ? -yl[8 * l + 0] : yl[8 * l + 0], (float) g0.x, sum);
                sum = fma((signs & 0x02u) ? -yl[8 * l + 1] : yl[8 * l + 1], (float) g0.y, sum);
                sum = fma((signs & 0x04u) ? -yl[8 * l + 2] : yl[8 * l + 2], (float) g0.z, sum);
                sum = fma((signs & 0x08u) ? -yl[8 * l + 3] : yl[8 * l + 3], (float) g0.w, sum);
                sum = fma((signs & 0x10u) ? -yl[8 * l + 4] : yl[8 * l + 4], (float) g1.x, sum);
                sum = fma((signs & 0x20u) ? -yl[8 * l + 5] : yl[8 * l + 5], (float) g1.y, sum);
                sum = fma((signs & 0x40u) ? -yl[8 * l + 6] : yl[8 * l + 6], (float) g1.z, sum);
                sum = fma((signs & 0x80u) ? -yl[8 * l + 7] : yl[8 * l + 7], (float) g1.w, sum);
            }

            if (NTX < 32) {
                sumf[row] = d * sum;
            } else {
                sumf[row] = fma(d, sum, sumf[row]);
            }

            const uint64_t step = (base_row + row + 1 < ne01) ? nb01 : 0;
            dh  += step / 2;
            q3  += step;
            gas += step / 2;
        }
        if (NTX < 32) {
            break;
        }
    }

    for (short row = 0; row < NR0_LANE; ++row) {
        float s = sumf[row];
        if (NTX == 32) {
            s = simd_sum(s);
        } else {
            if (NTX == 16) {
                s += simd_shuffle_xor(s, 8);
            }
            s += simd_shuffle_xor(s, 4);
            s += simd_shuffle_xor(s, 2);
            s += simd_shuffle_xor(s, 1);
        }
        if (ix == 0 && base_row + row < ne01) {
            dst_f32[base_row + row] = s * 0.5f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq3_xxs_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    device const char  * src0_mat = src0 + (i12 / FC_mul_mv_r2) * args.nb02 + (i13 / FC_mul_mv_r3) * args.nb03;
    device const float * y        = (device const float *)(src1 + (uint64_t) r1 * args.nb11 + i12 * args.nb12 + i13 * args.nb13);
    device float       * dst_f32  = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) r1 * args.ne0;

    if (FC_mul_mv_split) {
        if (FC_mul_mv_nxpsg == 16) {
            mul_mv_iq3_xxs_core<16, 4>(src0_mat, y, dst_f32, args.ne00, args.ne01, args.nb01, shmem, tgpig.x, tiisg, sgitg);
        } else {
            mul_mv_iq3_xxs_core<8, 2>(src0_mat, y, dst_f32, args.ne00, args.ne01, args.nb01, shmem, tgpig.x, tiisg, sgitg);
        }
    } else {
        mul_mv_iq3_xxs_core<32, 4>(src0_mat, y, dst_f32, args.ne00, args.ne01, args.nb01, shmem, tgpig.x, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq3_xxs_f32")]]
kernel void kernel_mul_mv_iq3_xxs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_xxs_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq3_s_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq3_s * x = (device const block_iq3_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint32_t * svalues = (threadgroup uint32_t *) shmem;
    {
        int nval = 8;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq3s_grid[pos + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq3_s * xr = x + ibl;
        device const uint8_t * qs = xr->qs + 8 * ib;
        device const uint8_t * qh = xr->qh + ib;
        device const uint8_t * sc = xr->scales + (ib/2);
        device const uint8_t * signs = xr->signs + 4 * ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            const float d = db * (1 + 2*((sc[0] >> 4*(ib%2)) & 0xf));

            float2 sum = {0};
            for (short l = 0; l < 4; ++l) {
                const threadgroup uint32_t * table1 = qh[0] & kmask_iq2xs[2*l+0] ? svalues + 256 : svalues;
                const threadgroup uint32_t * table2 = qh[0] & kmask_iq2xs[2*l+1] ? svalues + 256 : svalues;
                const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(table1 + qs[2*l+0]);
                const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(table2 + qs[2*l+1]);
                for (short j = 0; j < 4; ++j) {
                    sum[0] += yl[8*l + j + 0] * grid1[j] * select(1, -1, signs[l] & kmask_iq2xs[j+0]);
                    sum[1] += yl[8*l + j + 4] * grid2[j] * select(1, -1, signs[l] & kmask_iq2xs[j+4]);
                }
            }
            sumf[row] += d * (sum[0] + sum[1]);

            dh    += args.nb01/2;
            qs    += args.nb01;
            qh    += args.nb01;
            sc    += args.nb01;
            signs += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq3_s_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq3_s_f32_impl<N_R0_IQ3_S_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq3_s_f32_impl<N_R0_IQ3_S, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq3_s_f32")]]
kernel void kernel_mul_mv_iq3_s_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_s_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int NTX, int NR0_LANE>
void mul_mv_iq2_s_core(
        device const char * src0_mat,
        device const float * y,
        device float * dst_f32,
        int ne00,
        int ne01,
        uint64_t nb01,
        threadgroup char * shmem,
        int r0,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    iq_load_lut_iq2_s(shmem, sgitg * 32 + tiisg, NSG * 32);

    constexpr short NR0 = (NTX == 32) ? NR0_LANE : (NR0_LANE * (32 / NTX));
    const short ix   = (NTX == 32) ? tiisg : (tiisg & (NTX - 1));
    const short irep = (NTX == 32) ? 0     : (tiisg / NTX);

    const int base_row = (r0 * NSG + sgitg) * NR0 + irep * NR0_LANE;
    if (base_row >= ne01) {
        return;
    }

    device const block_iq2_s * x = (device const block_iq2_s *)(src0_mat + (uint64_t) base_row * nb01);
    threadgroup const uint64_t * svalues = (threadgroup const uint64_t *) shmem;

    float yl[32];
    float sumf[NR0_LANE] = { 0.0f };

    const int nb32 = (NTX == 32) ? (ne00 >> 5) : NTX;
    for (int ib32 = ix; ib32 < nb32; ib32 += NTX) {
        device const float4 * yv = (device const float4 *)(y + (ib32 << 5));
        for (short i = 0; i < 8; ++i) {
            const float4 v = yv[i];
            yl[4 * i + 0] = v.x;
            yl[4 * i + 1] = v.y;
            yl[4 * i + 2] = v.z;
            yl[4 * i + 3] = v.w;
        }

        const int ibl = ib32 >> 3;
        const int ib  = ib32 & 7;
        device const block_iq2_s * xr = x + ibl;
        device const uint8_t     * qs = xr->qs + 4 * ib;
        device const uint8_t     * sg = qs + QK_K / 8;
        device const uint8_t     * qh = xr->qh + ib;
        device const uint8_t     * sc = xr->scales + ib;
        device const half        * dh = &xr->d;

        for (short row = 0; row < NR0_LANE; ++row) {
            const float db = (float) dh[0];
            const float d1 = db * (0.5f + (float)(sc[0] & 0xFu));
            const float d2 = db * (0.5f + (float)(sc[0] >>  4));
            const uint qhv = qh[0];

            float sum1 = 0.0f;
            float sum2 = 0.0f;
            for (short l = 0; l < 2; ++l) {
                const uint idx1 = qs[l] | ((qhv << (8 - 2 * l)) & 0x300u);
                const uint sg1  = sg[l];
                const uint64_t g1 = svalues[idx1];
                const uchar4 a0 = as_type<uchar4>((uint32_t) g1);
                const uchar4 a1 = as_type<uchar4>((uint32_t)(g1 >> 32));
                sum1 = fma((sg1 & 0x01u) ? -yl[8 * l + 0] : yl[8 * l + 0], (float) a0.x, sum1);
                sum1 = fma((sg1 & 0x02u) ? -yl[8 * l + 1] : yl[8 * l + 1], (float) a0.y, sum1);
                sum1 = fma((sg1 & 0x04u) ? -yl[8 * l + 2] : yl[8 * l + 2], (float) a0.z, sum1);
                sum1 = fma((sg1 & 0x08u) ? -yl[8 * l + 3] : yl[8 * l + 3], (float) a0.w, sum1);
                sum1 = fma((sg1 & 0x10u) ? -yl[8 * l + 4] : yl[8 * l + 4], (float) a1.x, sum1);
                sum1 = fma((sg1 & 0x20u) ? -yl[8 * l + 5] : yl[8 * l + 5], (float) a1.y, sum1);
                sum1 = fma((sg1 & 0x40u) ? -yl[8 * l + 6] : yl[8 * l + 6], (float) a1.z, sum1);
                sum1 = fma((sg1 & 0x80u) ? -yl[8 * l + 7] : yl[8 * l + 7], (float) a1.w, sum1);
            }
            for (short l = 2; l < 4; ++l) {
                const uint idx2 = qs[l] | ((qhv << (8 - 2 * l)) & 0x300u);
                const uint sg2  = sg[l];
                const uint64_t g2 = svalues[idx2];
                const uchar4 b0 = as_type<uchar4>((uint32_t) g2);
                const uchar4 b1 = as_type<uchar4>((uint32_t)(g2 >> 32));
                sum2 = fma((sg2 & 0x01u) ? -yl[8 * l + 0] : yl[8 * l + 0], (float) b0.x, sum2);
                sum2 = fma((sg2 & 0x02u) ? -yl[8 * l + 1] : yl[8 * l + 1], (float) b0.y, sum2);
                sum2 = fma((sg2 & 0x04u) ? -yl[8 * l + 2] : yl[8 * l + 2], (float) b0.z, sum2);
                sum2 = fma((sg2 & 0x08u) ? -yl[8 * l + 3] : yl[8 * l + 3], (float) b0.w, sum2);
                sum2 = fma((sg2 & 0x10u) ? -yl[8 * l + 4] : yl[8 * l + 4], (float) b1.x, sum2);
                sum2 = fma((sg2 & 0x20u) ? -yl[8 * l + 5] : yl[8 * l + 5], (float) b1.y, sum2);
                sum2 = fma((sg2 & 0x40u) ? -yl[8 * l + 6] : yl[8 * l + 6], (float) b1.z, sum2);
                sum2 = fma((sg2 & 0x80u) ? -yl[8 * l + 7] : yl[8 * l + 7], (float) b1.w, sum2);
            }

            if (NTX < 32) {
                sumf[row] = fma(d1, sum1, d2 * sum2);
            } else {
                sumf[row] += d1 * sum1 + d2 * sum2;
            }

            const uint64_t step = (base_row + row + 1 < ne01) ? nb01 : 0;
            dh += step / 2;
            qs += step;
            sg += step;
            qh += step;
            sc += step;
        }
        if (NTX < 32) {
            break;
        }
    }

    for (short row = 0; row < NR0_LANE; ++row) {
        float s = sumf[row];
        if (NTX == 32) {
            s = simd_sum(s);
        } else {
            if (NTX == 16) {
                s += simd_shuffle_xor(s, 8);
            }
            s += simd_shuffle_xor(s, 4);
            s += simd_shuffle_xor(s, 2);
            s += simd_shuffle_xor(s, 1);
        }
        if (ix == 0 && base_row + row < ne01) {
            dst_f32[base_row + row] = s * 0.25f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq2_s_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    device const char  * src0_mat = src0 + (i12 / FC_mul_mv_r2) * args.nb02 + (i13 / FC_mul_mv_r3) * args.nb03;
    device const float * y        = (device const float *)(src1 + (uint64_t) r1 * args.nb11 + i12 * args.nb12 + i13 * args.nb13);
    device float       * dst_f32  = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) r1 * args.ne0;

    if (FC_mul_mv_split) {
        if (FC_mul_mv_nxpsg == 16) {
            mul_mv_iq2_s_core<16, 4>(src0_mat, y, dst_f32, args.ne00, args.ne01, args.nb01, shmem, tgpig.x, tiisg, sgitg);
        } else {
            mul_mv_iq2_s_core<8, 2>(src0_mat, y, dst_f32, args.ne00, args.ne01, args.nb01, shmem, tgpig.x, tiisg, sgitg);
        }
    } else {
        mul_mv_iq2_s_core<32, 4>(src0_mat, y, dst_f32, args.ne00, args.ne01, args.nb01, shmem, tgpig.x, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq2_s_f32")]]
kernel void kernel_mul_mv_iq2_s_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_s_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq1_s_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq1_s * x = (device const block_iq1_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        float sumy = 0;
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
            sumy += yl[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq1_s * xr = x + ibl;
        device const uint8_t  * qs = xr->qs + 4 * ib;
        device const uint16_t * qh = xr->qh + ib;
        device const half     * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            constant uint8_t * grid1 = (constant uint8_t *)(iq1s_grid_gpu + (qs[0] | ((qh[0] << 8) & 0x700)));
            constant uint8_t * grid2 = (constant uint8_t *)(iq1s_grid_gpu + (qs[1] | ((qh[0] << 5) & 0x700)));
            constant uint8_t * grid3 = (constant uint8_t *)(iq1s_grid_gpu + (qs[2] | ((qh[0] << 2) & 0x700)));
            constant uint8_t * grid4 = (constant uint8_t *)(iq1s_grid_gpu + (qs[3] | ((qh[0] >> 1) & 0x700)));

            float sum = 0;
            for (short j = 0; j < 4; ++j) {
                sum += yl[j+ 0] * (grid1[j] & 0xf) + yl[j+ 4] * (grid1[j] >> 4)
                     + yl[j+ 8] * (grid2[j] & 0xf) + yl[j+12] * (grid2[j] >> 4)
                     + yl[j+16] * (grid3[j] & 0xf) + yl[j+20] * (grid3[j] >> 4)
                     + yl[j+24] * (grid4[j] & 0xf) + yl[j+28] * (grid4[j] >> 4);
            }
            sumf[row] += (float)dh[0] * (sum + sumy * (qh[0] & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA)) * (2*((qh[0] >> 12) & 7) + 1);

            dh += args.nb01/2;
            qs += args.nb01;
            qh += args.nb01/2;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq1_s_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq1_s_f32_impl<N_R0_IQ1_S_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq1_s_f32_impl<N_R0_IQ1_S, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq1_s_f32")]]
kernel void kernel_mul_mv_iq1_s_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq1_s_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq1_m_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq1_m * x = (device const block_iq1_m *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    device const float * y4 = y + 32 * ix;

    iq1m_scale_t scale;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        float4 sumy = {0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i+ 0] = y4[i+ 0]; sumy[0] += yl[i+ 0];
            yl[i+ 8] = y4[i+ 8]; sumy[1] += yl[i+ 8];
            yl[i+16] = y4[i+16]; sumy[2] += yl[i+16];
            yl[i+24] = y4[i+24]; sumy[3] += yl[i+24];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq1_m * xr = x + ibl;
        device const uint8_t  * qs = xr->qs + 4 * ib;
        device const uint8_t  * qh = xr->qh + 2 * ib;
        device const uint16_t * sc = (device const uint16_t *)xr->scales;

        for (short row = row0; row < row1; row++) {
            scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);

            constant uint8_t * grid1 = (constant uint8_t *)(iq1s_grid_gpu + (qs[0] | ((qh[0] << 8) & 0x700)));
            constant uint8_t * grid2 = (constant uint8_t *)(iq1s_grid_gpu + (qs[1] | ((qh[0] << 4) & 0x700)));
            constant uint8_t * grid3 = (constant uint8_t *)(iq1s_grid_gpu + (qs[2] | ((qh[1] << 8) & 0x700)));
            constant uint8_t * grid4 = (constant uint8_t *)(iq1s_grid_gpu + (qs[3] | ((qh[1] << 4) & 0x700)));

            float2 sum = {0.f};
            for (short j = 0; j < 4; ++j) {
                sum[0] += yl[j+ 0] * (grid1[j] & 0xf) + yl[j+ 4] * (grid1[j] >> 4)
                        + yl[j+ 8] * (grid2[j] & 0xf) + yl[j+12] * (grid2[j] >> 4);
                sum[1] += yl[j+16] * (grid3[j] & 0xf) + yl[j+20] * (grid3[j] >> 4)
                        + yl[j+24] * (grid4[j] & 0xf) + yl[j+28] * (grid4[j] >> 4);
            }
            const float delta1 = sumy[0] * (qh[0] & 0x08 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA) + sumy[1] * (qh[0] & 0x80 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);
            const float delta2 = sumy[2] * (qh[1] & 0x08 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA) + sumy[3] * (qh[1] & 0x80 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);

            sumf[row] += (float)scale.f16 * ((sum[0] + delta1) * (2*((sc[ib/2] >> (6*(ib%2)+0)) & 7) + 1) +
                                             (sum[1] + delta2) * (2*((sc[ib/2] >> (6*(ib%2)+3)) & 7) + 1));

            sc += args.nb01/2;
            qs += args.nb01;
            qh += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq1_m_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq1_m_f32_impl<N_R0_IQ1_M_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq1_m_f32_impl<N_R0_IQ1_M, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq1_m_f32")]]
kernel void kernel_mul_mv_iq1_m_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq1_m_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int NR0, typename args_t>
void kernel_mul_mv_iq4_nl_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq4_nl * x = (device const block_iq4_nl *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    const int nb   = args.ne00/QK4_NL;
    const int ns01 = args.nb01/args.nb00;

    const short ix = tiisg/2;  // 0...15
    const short it = tiisg%2;  // 0 or 1

    shmem_f32[tiisg] = kvalues_iq4nl_f[tiisg%16];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 yl[4];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix*QK4_NL + it*8;

    uint32_t aux32[2];
    thread const uint8_t * q8 = (thread const uint8_t *)aux32;

    float4 qf1, qf2;

    // [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += 16) {
        device const float4 * y4 = (device const float4 *)yb;
        yl[0] = y4[0];
        yl[1] = y4[4];
        yl[2] = y4[1];
        yl[3] = y4[5];

        for (short row = 0; row < NR0; row++) {
            device const block_iq4_nl & xb = x[row*ns01 + ib];
            device const uint16_t * q4 = (device const uint16_t *)(xb.qs + 8*it);

            float4 acc1 = {0.f}, acc2 = {0.f};

            aux32[0] = q4[0] | (q4[1] << 16);
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[0] * qf1;
            acc2 += yl[1] * qf2;

            aux32[0] = q4[2] | (q4[3] << 16);
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[2] * qf1;
            acc2 += yl[3] * qf2;

            acc1 += acc2;

            sumf[row] += (float)xb.d * (acc1[0] + acc1[1] + acc1[2] + acc1[3]);
        }

        yb += 16 * QK4_NL;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_iq4_nl_f32")]]
kernel void kernel_mul_mv_iq4_nl_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_nl_f32_impl<N_R0_IQ4_NL, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int NR0, typename args_t>
void kernel_mul_mv_iq4_xs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq4_xs * x = (device const block_iq4_xs *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    const int nb   = args.ne00/QK_K;
    const int ns01 = args.nb01/args.nb00;

    const short ix = tiisg/16;  // 0 or 1
    const short it = tiisg%16;  // 0...15
    const short ib = it/2;
    const short il = it%2;

    shmem_f32[tiisg] = kvalues_iq4nl_f[tiisg%16];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 yl[4];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix * QK_K + ib * 32 + il * 8;

    uint32_t aux32[2];
    thread const uint8_t * q8 = (thread const uint8_t *)aux32;

    float4 qf1, qf2;

    // [TAG_MUL_MV_WEIRD]
    for (int ibl = ix; ibl < nb && ibl < ns01; ibl += 2) {
        device const float4 * y4 = (device const float4 *)yb;
        yl[0] = y4[0];
        yl[1] = y4[4];
        yl[2] = y4[1];
        yl[3] = y4[5];

        for (short row = 0; row < NR0; ++row) {
            device const block_iq4_xs & xb = x[row*ns01 + ibl];
            device const uint32_t * q4 = (device const uint32_t *)(xb.qs + 16*ib + 8*il);

            float4 acc1 = {0.f}, acc2 = {0.f};

            aux32[0] = (q4[0]     ) & 0x0f0f0f0f;
            aux32[1] = (q4[0] >> 4) & 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[0] * qf1;
            acc2 += yl[1] * qf2;

            aux32[0] = (q4[1]     ) & 0x0f0f0f0f;
            aux32[1] = (q4[1] >> 4) & 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[2] * qf1;
            acc2 += yl[3] * qf2;

            acc1 += acc2;

            const int ls = (((xb.scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((xb.scales_h >> 2*ib) & 3) << 4)) - 32;
            sumf[row] += (float)xb.d * ls * (acc1[0] + acc1[1] + acc1[2] + acc1[3]);
        }

        yb += 2 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_iq4_xs_f32")]]
kernel void kernel_mul_mv_iq4_xs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_xs_f32_impl<N_R0_IQ4_XS, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// decode the E2M1 value in the low nibble of n, scaled by 2^-14, without a lookup table: the 3 magnitude bits
// land in the fp16 exponent/mantissa (e=0 gives the 0.5 subnormal). same decode as MLX's fp4_e2m1
static inline half e2m1_dq1(uint32_t n) {
    const half c = as_type<half>(ushort((n & 7) << 9));
    return (n & 8) ? -c : c;
}

// low / high nibbles of the 4 bytes of w, in byte order, scaled by 2^-14
static inline float4 e2m1_lo4(uint32_t w) {
    return float4(e2m1_dq1(w), e2m1_dq1(w >> 8), e2m1_dq1(w >> 16), e2m1_dq1(w >> 24));
}

static inline float4 e2m1_hi4(uint32_t w) {
    return float4(e2m1_dq1(w >> 4), e2m1_dq1(w >> 12), e2m1_dq1(w >> 20), e2m1_dq1(w >> 28));
}

template<int NR0, typename args_t>
void kernel_mul_mv_mxfp4_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_mxfp4 * x = (device const block_mxfp4 *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    const int nb   = args.ne00/QK_MXFP4;
    const int ns01 = args.nb01/args.nb00; // this can be larger than nb for permuted src0 tensors

    const short ix = tiisg/2;  // 0...15
    const short it = tiisg%2;  // 0 or 1

    float4 yl[4];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix*QK_MXFP4 + it*8;

    // note: just the check `ib < nb` is enough, but adding the redundant `&& ib < ns01` check makes the kernel a bit faster
    //       no idea why that is - needs some deeper investigation [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += 16) {
        device const float4 * y4 = (device const float4 *) yb;

        yl[0] = y4[0];
        yl[1] = y4[4];
        yl[2] = y4[1];
        yl[3] = y4[5];

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const block_mxfp4 & xb = x[row*ns01 + ib];
            device const uint8_t     * q2 = (device const uint8_t *)(xb.qs + 8*it);

            // blocks are 17 bytes, so the 8 quant bytes are only byte aligned: read the aligned words that cover them
            // and funnel-shift. the third word is read only when needed so no word past the block end is touched
            device const uint32_t * pw = (device const uint32_t *)((ulong) q2 & ~3ul);
            const uint sh = ((uint)(ulong) q2 & 3u)*8;
            const uint32_t a = pw[0];
            const uint32_t b = pw[1];
            const uint32_t c = pw[sh ? 2 : 1];
            const uint32_t w0 = (a >> sh) | ((b << 1) << (31 - sh));
            const uint32_t w1 = (b >> sh) | ((c << 1) << (31 - sh));

            float4 acc1 = yl[0]*e2m1_lo4(w0);
            float4 acc2 = yl[1]*e2m1_hi4(w0);
            float4 acc3 = yl[2]*e2m1_lo4(w1);
            float4 acc4 = yl[3]*e2m1_hi4(w1);

            acc1 = (acc1 + acc3) + (acc2 + acc4);

            // 16384 undoes the 2^-14 of the decode
            sumf[row] += (e8m0_to_fp32(xb.e)*16384.0f) * ((acc1[0] + acc1[1]) + (acc1[2] + acc1[3]));
        }

        yb += 16 * QK_MXFP4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_mxfp4_f32")]]
kernel void kernel_mul_mv_mxfp4_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_mxfp4_f32_impl<N_R0_MXFP4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// NVFP4: a 64-weight block holds four 16-weight sub-blocks, each scaled by its own UE4M3 value.
// a thread handles the two sub-blocks of one half of the block, so 16 blocks per loop iteration
template<int NR0, typename args_t>
void kernel_mul_mv_nvfp4_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_nvfp4 * x = (device const block_nvfp4 *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    const int nb   = args.ne00/QK_NVFP4;
    const int ns01 = args.nb01/args.nb00; // this can be larger than nb for permuted src0 tensors

    const short ix = tiisg/2;  // 0...15
    const short it = tiisg%2;  // 0 or 1

    float4 yl[8];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix*QK_NVFP4 + it*32;

    // note: just the check `ib < nb` is enough, but adding the redundant `&& ib < ns01` check makes the kernel a bit faster
    //       no idea why that is - needs some deeper investigation [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += 16) {
        device const float4 * y4 = (device const float4 *) yb;

        yl[0] = y4[0];
        yl[1] = y4[2];
        yl[2] = y4[1];
        yl[3] = y4[3];
        yl[4] = y4[4];
        yl[5] = y4[6];
        yl[6] = y4[5];
        yl[7] = y4[7];

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const block_nvfp4 & xb = x[row*ns01 + ib];

            // a block is 36 bytes, so its 16 quant bytes are 4-byte aligned and read as four words
            device const uint32_t * pw = (device const uint32_t *)(xb.qs + 16*it);

            const uint32_t w0 = pw[0];
            const uint32_t w1 = pw[1];
            const uint32_t w2 = pw[2];
            const uint32_t w3 = pw[3];

            float4 acc1 = yl[0]*e2m1_lo4(w0);
            float4 acc2 = yl[1]*e2m1_hi4(w0);
            float4 acc3 = yl[2]*e2m1_lo4(w1);
            float4 acc4 = yl[3]*e2m1_hi4(w1);

            float4 acc5 = yl[4]*e2m1_lo4(w2);
            float4 acc6 = yl[5]*e2m1_hi4(w2);
            float4 acc7 = yl[6]*e2m1_lo4(w3);
            float4 acc8 = yl[7]*e2m1_hi4(w3);

            acc1 = (acc1 + acc3) + (acc2 + acc4);
            acc5 = (acc5 + acc7) + (acc6 + acc8);

            // 16384 undoes the 2^-14 of the decode
            sumf[row] += ue4m3_to_fp32(xb.d[2*it + 0])*16384.0f*((acc1[0] + acc1[1]) + (acc1[2] + acc1[3])) +
                         ue4m3_to_fp32(xb.d[2*it + 1])*16384.0f*((acc5[0] + acc5[1]) + (acc5[2] + acc5[3]));
        }

        yb += 16 * QK_NVFP4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_nvfp4_f32")]]
kernel void kernel_mul_mv_nvfp4_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_nvfp4_f32_impl<N_R0_NVFP4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_tq2_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_tq2_0 * ax[nr0];
    for (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (first_row + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const block_tq2_0 *) ((device char *) src0 + offset0);
    }

    float sumf[nr0] = {0.f};

    // 8 threads per block, NBLOCK blocks per pass, 2 halves per block per pass
    constexpr short NBLOCK = 4;

    constexpr short NB = N_SIMDWIDTH/NBLOCK; // threads per block

    const short blk = tiisg / NB;    // 0..NBLOCK-1, block handled by this thread
    const short htg = tiisg % NB;    // 0..NB-1, thread within block (0..7)

    // byte and y base offsets within the block (32 elements per thread, 4 per byte)
    device const float4 * yb4 = (device const float4 *)(y + 4*htg + blk*QK_K);

    // hoisted per-byte coefficients (from y) and total y-sum, shared across rows
    // ref: https://github.com/ggml-org/llama.cpp/pull/26980
    float4 coef[4];

    for (int ib = blk; ib < nb; ib += NBLOCK) {
        FOR_UNROLL (short h0 = 0; h0 < 2; ++h0) {
            const float4 y0 = yb4[ 0 + 32*h0];
            const float4 y1 = yb4[ 8 + 32*h0];
            const float4 y2 = yb4[16 + 32*h0];
            const float4 y3 = yb4[24 + 32*h0];

            float sumy = 0.f;
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                coef[j] = float4(
                        y0[j],
                        y1[j] - 4.0f*y0[j],
                        y2[j] - 4.0f*y1[j],
                        y3[j] - 4.0f*y2[j]);

                sumy += (y0[j] + y1[j]) + (y2[j] + y3[j]);
            }

            FOR_UNROLL (short row = 0; row < nr0; ++row) {
                device const block_tq2_0 & xb = ax[row][ib];
                device const uchar * qs = xb.qs + 4*htg + 32*h0;

                float sum = -sumy;
                FOR_UNROLL (short j = 0; j < 4; ++j) {
                    // express the 2-bit field shifts (v>>2, v>>4, v>>6) as float floor ops
                    const float v = (float)qs[j];

                    const float f0 = v;
                    const float f1 = floor(v*0.25f);    // v>>2
                    const float f2 = floor(v*0.0625);   // v>>4
                    const float f3 = floor(v*0.015625); // v>>6

                    sum += coef[j][0]*f0 + coef[j][1]*f1 + coef[j][2]*f2 + coef[j][3]*f3;
                }

                sumf[row] += xb.d * sum;
            }
        }

        yb4 += QK_K * NBLOCK / 4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_tq2_0_f32")]]
kernel void kernel_mul_mv_tq2_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_tq2_0_f32_impl<N_R0_TQ2_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

//
// matrix-vector multiplication
//

typedef void (kernel_mul_mv_disp_t)(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg);

typedef void (kernel_mul_mv2_disp_t)(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg);

template<kernel_mul_mv_disp_t disp_fn>
void mmv_fn(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg) {
    disp_fn(args, src0, src1, dst, tgpig, tiisg);
}

template<kernel_mul_mv2_disp_t disp_fn>
void mmv_fn(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg) {
    disp_fn(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(mmv_fn<kernel_mul_mv_t_t_disp<half, half, ggml_metal_kargs_mul_mv>>) mul_mv_disp_fn_t;

template<mul_mv_disp_fn_t disp_fn>
kernel void kernel_mul_mv_id(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const int iid1 = tgpig.z/args.nei0;
    const int idx  = tgpig.z%args.nei0;

    tgpig.z = 0;

    const int32_t i02 = ((device const int32_t *) (ids + iid1*args.nbi1))[idx];

    const int64_t i11 = idx % args.ne11;
    const int64_t i12 = iid1;

    const int64_t i1 = idx;
    const int64_t i2 = i12;

    device char * dst_cur = dst + (i1*args.ne0 + i2*args.ne1*args.ne0)*sizeof(float);

    if (i02 == -1) {
        if (tgpig.x == 0 && tgpig.y == 0) {
            device float * dst_f32 = (device float *) dst_cur;
            const ushort nth = ntg.x*ntg.y*ntg.z;
            for (int i0 = tiitg; i0 < args.ne0; i0 += nth) {
                dst_f32[i0] = 0.0f;
            }
        }
        return;
    }

    device const char * src0_cur = src0s + i02*args.nb02;
    device const char * src1_cur = src1  + i11*args.nb11 + i12*args.nb12;

    ggml_metal_kargs_mul_mv args0 = {
        /*.ne00 =*/ args.ne00,
        /*.ne01 =*/ args.ne01,
        /*.ne02 =*/ 1, // args.ne02,
        /*.nb00 =*/ args.nb00,
        /*.nb01 =*/ args.nb01,
        /*.nb02 =*/ args.nb02,
        /*.nb03 =*/ args.nb02, // args.ne02 == 1
        /*.ne10 =*/ args.ne10,
        /*.ne11 =*/ 1, // args.ne11,
        /*.ne12 =*/ 1, // args.ne12,
        /*.nb10 =*/ args.nb10,
        /*.nb11 =*/ args.nb11,
        /*.nb12 =*/ args.nb12,
        /*.nb13 =*/ args.nb12, // ne12 == 1
        /*.ne0  =*/ args.ne0,
        /*.ne1  =*/ 1, // args.ne1,
        /*.nr0  =*/ args.nr0,
        /*.r2   =*/ 1,
        /*.r3   =*/ 1,
    };

    disp_fn(
        args0,
        /* src0 */ src0_cur,
        /* src1 */ src1_cur,
        /* dst  */ dst_cur,
        shmem,
        tgpig,
        tiitg,
        tiisg,
        sgitg);
}

typedef decltype(kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<float, float>>>) kernel_mul_mv_id_t;

typedef decltype(kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<float, float>>>) kernel_mul_mv_id_4_t;

template [[host_name("kernel_mul_mv_id_f32_f32")]]     kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<float, float>>>;
template [[host_name("kernel_mul_mv_id_f16_f32")]]     kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<half,  float>>>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_id_bf16_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<bfloat, float>>>;
#endif
template [[host_name("kernel_mul_mv_id_f32_f32_4")]]   kernel kernel_mul_mv_id_4_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<float, float>>>;
template [[host_name("kernel_mul_mv_id_f16_f32_4")]]   kernel kernel_mul_mv_id_4_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<half,  float>>>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_id_bf16_f32_4")]]  kernel kernel_mul_mv_id_4_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<bfloat, float>>>;
#endif

template [[host_name("kernel_mul_mv_id_f8_e4m3_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_f8_e4m3_disp<float>>>;
template [[host_name("kernel_mul_mv_id_f8_e4m3_f16")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_f8_e4m3_disp<half>>>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_id_f8_e4m3_bf16")]] kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_f8_e4m3_disp<bfloat>>>;
#endif

template [[host_name("kernel_mul_mv_id_q8_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0>>>;

template [[host_name("kernel_mul_mv_id_q1_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q1_0_f32_impl<N_R0_Q1_0>>>;
template [[host_name("kernel_mul_mv_id_q2_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q2_0_f32_impl<N_R0_Q2_0>>>;
template [[host_name("kernel_mul_mv_id_q4_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q4_0, N_R0_Q4_0>>>;
template [[host_name("kernel_mul_mv_id_q4_1_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q4_1, N_R0_Q4_1>>>;
template [[host_name("kernel_mul_mv_id_q5_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q5_0, N_R0_Q5_0>>>;
template [[host_name("kernel_mul_mv_id_q5_1_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q5_1, N_R0_Q5_1>>>;

template [[host_name("kernel_mul_mv_id_mxfp4_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_mxfp4_f32_impl<N_R0_MXFP4>>>;
template [[host_name("kernel_mul_mv_id_nvfp4_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_nvfp4_f32_impl<N_R0_NVFP4>>>;

template [[host_name("kernel_mul_mv_id_q2_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q2_K_f32_impl   <N_R0_Q2_K>>>;
template [[host_name("kernel_mul_mv_id_q3_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q3_K_f32_impl   <N_R0_Q3_K>>>;
template [[host_name("kernel_mul_mv_id_q4_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q4_K_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_q5_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q5_K_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_q6_K_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q6_K_f32_impl   <N_R0_Q6_K>>>;
template [[host_name("kernel_mul_mv_id_iq1_s_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq1_s_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq1_m_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq1_m_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq2_xxs_f32")]] kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq2_xxs_f32_disp<ggml_metal_kargs_mul_mv>>>;
// Direct zero-copy MUL_MAT_ID entrypoints for IQ2_XS / IQ2_S / IQ3_XXS
// (avoids constructing the 19-field ggml_metal_kargs_mul_mv copy on stack/registers)
template<int IQ_KIND>
kernel void kernel_mul_mv_id_iq_f32(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const int iid1 = tgpig.z / args.nei0;
    const int idx  = tgpig.z % args.nei0;

    const int32_t i02 = ((device const int32_t *)(ids + (uint64_t) iid1 * args.nbi1))[idx];

    device float * dst_f32 = (device float *)(dst + ((uint64_t) idx * args.ne0 + (uint64_t) iid1 * args.ne1 * args.ne0) * sizeof(float));

    if (i02 == -1) {
        if (tgpig.x == 0) {
            const ushort nth = ntg.x * ntg.y * ntg.z;
            for (int i0 = tiitg; i0 < args.ne0; i0 += nth) {
                dst_f32[i0] = 0.0f;
            }
        }
        return;
    }

    const int64_t i11 = idx % args.ne11;
    device const char  * src0_mat = src0s + (uint64_t) i02 * args.nb02;
    device const float * y        = (device const float *)(src1 + (uint64_t) i11 * args.nb11 + (uint64_t) iid1 * args.nb12);

    if (IQ_KIND == 0) {
        if (FC_mul_mv_split) {
            if (FC_mul_mv_nxpsg == 16) {
                mul_mv_iq2_xs_core<16, 4>(src0_mat, y, dst_f32, args.ne00, args.ne01, args.nb01, shmem, tgpig.x, tiisg, sgitg);
            } else {
                mul_mv_iq2_xs_core<8, 2>(src0_mat, y, dst_f32, args.ne00, args.ne01, args.nb01, shmem, tgpig.x, tiisg, sgitg);
            }
        } else {
            mul_mv_iq2_xs_core<32, 4>(src0_mat, y, dst_f32, args.ne00, args.ne01, args.nb01, shmem, tgpig.x, tiisg, sgitg);
        }
    } else if (IQ_KIND == 1) {
        if (FC_mul_mv_split) {
            if (FC_mul_mv_nxpsg == 16) {
                mul_mv_iq3_xxs_core<16, 4>(src0_mat, y, dst_f32, args.ne00, args.ne01, args.nb01, shmem, tgpig.x, tiisg, sgitg);
            } else {
                mul_mv_iq3_xxs_core<8, 2>(src0_mat, y, dst_f32, args.ne00, args.ne01, args.nb01, shmem, tgpig.x, tiisg, sgitg);
            }
        } else {
            mul_mv_iq3_xxs_core<32, 4>(src0_mat, y, dst_f32, args.ne00, args.ne01, args.nb01, shmem, tgpig.x, tiisg, sgitg);
        }
    } else {
        if (FC_mul_mv_split) {
            if (FC_mul_mv_nxpsg == 16) {
                mul_mv_iq2_s_core<16, 4>(src0_mat, y, dst_f32, args.ne00, args.ne01, args.nb01, shmem, tgpig.x, tiisg, sgitg);
            } else {
                mul_mv_iq2_s_core<8, 2>(src0_mat, y, dst_f32, args.ne00, args.ne01, args.nb01, shmem, tgpig.x, tiisg, sgitg);
            }
        } else {
            mul_mv_iq2_s_core<32, 4>(src0_mat, y, dst_f32, args.ne00, args.ne01, args.nb01, shmem, tgpig.x, tiisg, sgitg);
        }
    }
}

template [[host_name("kernel_mul_mv_id_iq2_xs_f32")]]  kernel void kernel_mul_mv_id_iq_f32<0>(constant ggml_metal_kargs_mul_mv_id &, device const char *, device const char *, device char *, device const char *, threadgroup char *, uint3, ushort, ushort, ushort, ushort3);
template [[host_name("kernel_mul_mv_id_iq3_xxs_f32")]] kernel void kernel_mul_mv_id_iq_f32<1>(constant ggml_metal_kargs_mul_mv_id &, device const char *, device const char *, device char *, device const char *, threadgroup char *, uint3, ushort, ushort, ushort, ushort3);
template [[host_name("kernel_mul_mv_id_iq3_s_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq3_s_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq2_s_f32")]]   kernel void kernel_mul_mv_id_iq_f32<2>(constant ggml_metal_kargs_mul_mv_id &, device const char *, device const char *, device char *, device const char *, threadgroup char *, uint3, ushort, ushort, ushort, ushort3);
template [[host_name("kernel_mul_mv_id_iq4_nl_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq4_nl_f32_impl <N_R0_IQ4_NL>>>;
template [[host_name("kernel_mul_mv_id_iq4_xs_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq4_xs_f32_impl <N_R0_IQ4_XS>>>;
template [[host_name("kernel_mul_mv_id_tq2_0_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_tq2_0_f32_impl  <N_R0_TQ2_0>>>;

// ============================================================================
// Fused gate + up + SwiGLU MUL_MAT_ID for IQ2_XS / IQ2_S / IQ3_XXS (exact FP32)
// ============================================================================

// Inline macros keep yl[32] directly indexed in local scope for full Metal LLVM SROA
#define IQ_ACC8_F32(ACC, YL, OFF, G0, G1, SG) do { \
    ACC = fma(((SG) & 0x01u) ? -(YL)[(OFF) + 0] : (YL)[(OFF) + 0], (float)(G0).x, ACC); \
    ACC = fma(((SG) & 0x02u) ? -(YL)[(OFF) + 1] : (YL)[(OFF) + 1], (float)(G0).y, ACC); \
    ACC = fma(((SG) & 0x04u) ? -(YL)[(OFF) + 2] : (YL)[(OFF) + 2], (float)(G0).z, ACC); \
    ACC = fma(((SG) & 0x08u) ? -(YL)[(OFF) + 3] : (YL)[(OFF) + 3], (float)(G0).w, ACC); \
    ACC = fma(((SG) & 0x10u) ? -(YL)[(OFF) + 4] : (YL)[(OFF) + 4], (float)(G1).x, ACC); \
    ACC = fma(((SG) & 0x20u) ? -(YL)[(OFF) + 5] : (YL)[(OFF) + 5], (float)(G1).y, ACC); \
    ACC = fma(((SG) & 0x40u) ? -(YL)[(OFF) + 6] : (YL)[(OFF) + 6], (float)(G1).z, ACC); \
    ACC = fma(((SG) & 0x80u) ? -(YL)[(OFF) + 7] : (YL)[(OFF) + 7], (float)(G1).w, ACC); \
} while (0)

// Single-body pass loop avoids duplicating dequant instructions in fused gate+up kernels (keeps th_max high!)
#define IQ_ROWS_M1_F32_PASS(IQ_KIND, FUSED, G_MAT, U_MAT, SUM_G, SUM_U, NR0_LANE, BASE_ROW, NE01, NB01, IBL, IB, YL, SHMEM) do { \
    for (short pass = 0; pass < ((FUSED) ? 2 : 1); ++pass) { \
        device const char * mat_p = (pass == 0) ? (G_MAT) : (U_MAT); \
        if ((IQ_KIND) == 0) { \
            threadgroup const uint64_t * svalues = (threadgroup const uint64_t *)(SHMEM); \
            device const block_iq2_xs * xr = (device const block_iq2_xs *)(mat_p + (uint64_t)(BASE_ROW) * (NB01)) + (IBL); \
            device const uint16_t * q2 = xr->qs + 4 * (IB); \
            device const uint8_t  * sc = xr->scales + (IB); \
            device const half     * dh = &xr->d; \
            for (short row = 0; row < (NR0_LANE); ++row) { \
                const float db = (float) dh[0]; \
                const float d1 = db * (0.5f + (float)(sc[0] & 0xFu)); \
                const float d2 = db * (0.5f + (float)(sc[0] >>  4)); \
                float sum1 = 0.0f, sum2 = 0.0f; \
                for (short l = 0; l < 2; ++l) { \
                    const uint q = q2[l]; \
                    const uint s7 = q >> 9; \
                    const uint signs = s7 | ((popcount(s7) & 1u) << 7); \
                    const uint64_t g64 = svalues[q & 511u]; \
                    const uchar4 g0 = as_type<uchar4>((uint32_t) g64); \
                    const uchar4 g1 = as_type<uchar4>((uint32_t)(g64 >> 32)); \
                    IQ_ACC8_F32(sum1, YL, 8 * l, g0, g1, signs); \
                } \
                for (short l = 2; l < 4; ++l) { \
                    const uint q = q2[l]; \
                    const uint s7 = q >> 9; \
                    const uint signs = s7 | ((popcount(s7) & 1u) << 7); \
                    const uint64_t g64 = svalues[q & 511u]; \
                    const uchar4 g0 = as_type<uchar4>((uint32_t) g64); \
                    const uchar4 g1 = as_type<uchar4>((uint32_t)(g64 >> 32)); \
                    IQ_ACC8_F32(sum2, YL, 8 * l, g0, g1, signs); \
                } \
                const float v = fma(d1, sum1, d2 * sum2); \
                if (!(FUSED) || pass == 0) { (SUM_G)[row] += v; } else { (SUM_U)[row] += v; } \
                const uint64_t step = ((BASE_ROW) + row + 1 < (NE01)) ? (NB01) : 0; \
                dh += step / 2; q2 += step / 2; sc += step; \
            } \
        } else if ((IQ_KIND) == 1) { \
            threadgroup const uint32_t * s_grid = (threadgroup const uint32_t *)(SHMEM); \
            device const block_iq3_xxs * xr = (device const block_iq3_xxs *)(mat_p + (uint64_t)(BASE_ROW) * (NB01)) + (IBL); \
            device const uint8_t  * q3  = xr->qs + 8 * (IB); \
            device const uint16_t * gas = (device const uint16_t *)(xr->qs + QK_K / 4) + 2 * (IB); \
            device const half     * dh  = &xr->d; \
            for (short row = 0; row < (NR0_LANE); ++row) { \
                const float db = (float) dh[0]; \
                const uint32_t aux32 = (uint32_t) gas[0] | ((uint32_t) gas[1] << 16); \
                const float d = db * (0.5f + (float)(aux32 >> 28)); \
                float sum = 0.0f; \
                for (short l = 0; l < 4; ++l) { \
                    const uint s7 = (aux32 >> (7 * l)) & 127u; \
                    const uint signs = s7 | ((popcount(s7) & 1u) << 7); \
                    const uchar4 g0 = as_type<uchar4>(s_grid[q3[2 * l + 0]]); \
                    const uchar4 g1 = as_type<uchar4>(s_grid[q3[2 * l + 1]]); \
                    IQ_ACC8_F32(sum, YL, 8 * l, g0, g1, signs); \
                } \
                const float v = d * sum; \
                if (!(FUSED) || pass == 0) { (SUM_G)[row] += v; } else { (SUM_U)[row] += v; } \
                const uint64_t step = ((BASE_ROW) + row + 1 < (NE01)) ? (NB01) : 0; \
                dh += step / 2; q3 += step; gas += step / 2; \
            } \
        } else { \
            threadgroup const uint64_t * svalues = (threadgroup const uint64_t *)(SHMEM); \
            device const block_iq2_s * xr = (device const block_iq2_s *)(mat_p + (uint64_t)(BASE_ROW) * (NB01)) + (IBL); \
            device const uint8_t * qs = xr->qs + 4 * (IB); \
            device const uint8_t * sg = qs + QK_K / 8; \
            device const uint8_t * qh = xr->qh + (IB); \
            device const uint8_t * sc = xr->scales + (IB); \
            device const half    * dh = &xr->d; \
            for (short row = 0; row < (NR0_LANE); ++row) { \
                const float db = (float) dh[0]; \
                const float d1 = db * (0.5f + (float)(sc[0] & 0xFu)); \
                const float d2 = db * (0.5f + (float)(sc[0] >>  4)); \
                const uint qhv = qh[0]; \
                float sum1 = 0.0f, sum2 = 0.0f; \
                for (short l = 0; l < 2; ++l) { \
                    const uint idx = qs[l] | ((qhv << (8 - 2 * l)) & 0x300u); \
                    const uint signs = sg[l]; \
                    const uint64_t g64 = svalues[idx]; \
                    const uchar4 g0 = as_type<uchar4>((uint32_t) g64); \
                    const uchar4 g1 = as_type<uchar4>((uint32_t)(g64 >> 32)); \
                    IQ_ACC8_F32(sum1, YL, 8 * l, g0, g1, signs); \
                } \
                for (short l = 2; l < 4; ++l) { \
                    const uint idx = qs[l] | ((qhv << (8 - 2 * l)) & 0x300u); \
                    const uint signs = sg[l]; \
                    const uint64_t g64 = svalues[idx]; \
                    const uchar4 g0 = as_type<uchar4>((uint32_t) g64); \
                    const uchar4 g1 = as_type<uchar4>((uint32_t)(g64 >> 32)); \
                    IQ_ACC8_F32(sum2, YL, 8 * l, g0, g1, signs); \
                } \
                const float v = fma(d1, sum1, d2 * sum2); \
                if (!(FUSED) || pass == 0) { (SUM_G)[row] += v; } else { (SUM_U)[row] += v; } \
                const uint64_t step = ((BASE_ROW) + row + 1 < (NE01)) ? (NB01) : 0; \
                dh += step / 2; qs += step; sg += step; qh += step; sc += step; \
            } \
        } \
    } \
} while (0)

template<int IQ_KIND>
inline void iq_load_lut_kind(threadgroup char * shmem, ushort tiitg, ushort nth) {
    if (IQ_KIND == 0) {
        iq_load_lut_iq2_xs(shmem, tiitg, nth);
    } else if (IQ_KIND == 1) {
        iq_load_lut_iq3_xxs(shmem, tiitg, nth);
    } else {
        iq_load_lut_iq2_s(shmem, tiitg, nth);
    }
}

template<int NTX>
inline float iq_simd_reduce(float s) {
    if (NTX == 32) {
        return simd_sum(s);
    }
    if (NTX == 16) {
        s += simd_shuffle_xor(s, 8);
    }
    s += simd_shuffle_xor(s, 4);
    s += simd_shuffle_xor(s, 2);
    s += simd_shuffle_xor(s, 1);
    return s;
}

// Pure M=1 exact FP32 core (used by n=1 fused SwiGLU AND by grouped M=1 singletons!)
template<int IQ_KIND, int NTX, int NR0_LANE, bool FUSED>
void mul_mv_iq_m1_body(
        device const char * g_mat,
        device const char * u_mat,
        device const float * y,
        device float * dst_f32,
        int ne00,
        int ne01,
        uint64_t nb01,
        threadgroup char * shmem,
        int r0,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    iq_load_lut_kind<IQ_KIND>(shmem, sgitg * 32 + tiisg, NSG * 32);

    constexpr short NR0 = (NTX == 32) ? NR0_LANE : (NR0_LANE * (32 / NTX));
    const short ix   = (NTX == 32) ? tiisg : (tiisg & (NTX - 1));
    const short irep = (NTX == 32) ? 0     : (tiisg / NTX);

    const int base_row = (r0 * NSG + sgitg) * NR0 + irep * NR0_LANE;
    if (base_row >= ne01) {
        return;
    }

    float yl[32];
    float sum_g[NR0_LANE] = { 0.0f };
    float sum_u[FUSED ? NR0_LANE : 1] = { 0.0f };

    const int nb32 = (NTX == 32) ? (ne00 >> 5) : NTX;
    for (int ib32 = ix; ib32 < nb32; ib32 += NTX) {
        device const float4 * yv = (device const float4 *)(y + (ib32 << 5));
        for (short i = 0; i < 8; ++i) {
            const float4 v = yv[i];
            yl[4 * i + 0] = v.x;
            yl[4 * i + 1] = v.y;
            yl[4 * i + 2] = v.z;
            yl[4 * i + 3] = v.w;
        }

        const int ibl = ib32 >> 3;
        const int ib  = ib32 & 7;
        IQ_ROWS_M1_F32_PASS(IQ_KIND, FUSED, g_mat, u_mat, sum_g, sum_u, NR0_LANE, base_row, ne01, nb01, ibl, ib, yl, shmem);

        if (NTX < 32) {
            break;
        }
    }

    constexpr float post = (IQ_KIND == 1) ? 0.5f : 0.25f;
    for (short row = 0; row < NR0_LANE; ++row) {
        const float g = iq_simd_reduce<NTX>(sum_g[row]) * post;
        if (FUSED) {
            const float u = iq_simd_reduce<NTX>(sum_u[row]) * post;
            if (ix == 0 && base_row + row < ne01) {
                dst_f32[base_row + row] = (g / (1.0f + exp(-g))) * u;
            }
        } else {
            if (ix == 0 && base_row + row < ne01) {
                dst_f32[base_row + row] = g;
            }
        }
    }
}

template<int IQ_KIND>
kernel void kernel_mul_mv_id_swiglu_iq_f32(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const int iid1 = tgpig.z / args.nei0;
    const int idx  = tgpig.z % args.nei0;

    const int32_t i02 = ((device const int32_t *)(ids + (uint64_t) iid1 * args.nbi1))[idx];

    device float * dst_f32 = (device float *)(dst + ((uint64_t) idx * args.ne0 + (uint64_t) iid1 * args.ne1 * args.ne0) * sizeof(float));

    if (i02 == -1) {
        if (tgpig.x == 0) {
            const ushort nth = ntg.x * ntg.y * ntg.z;
            for (int i0 = tiitg; i0 < args.ne0; i0 += nth) {
                dst_f32[i0] = 0.0f;
            }
        }
        return;
    }

    const int64_t i11 = idx % args.ne11;
    device const char  * g_mat = src0_gate + (uint64_t) i02 * args.nb02;
    device const char  * u_mat = src0_up   + (uint64_t) i02 * args.nb02;
    device const float * y     = (device const float *)(src1 + (uint64_t) i11 * args.nb11 + (uint64_t) iid1 * args.nb12);

    if (FC_mul_mv_split) {
        if (FC_mul_mv_nxpsg == 16) {
            mul_mv_iq_m1_body<IQ_KIND, 16, 4, true>(g_mat, u_mat, y, dst_f32, args.ne00, args.ne01, args.nb01, shmem, tgpig.x, tiisg, sgitg);
        } else {
            mul_mv_iq_m1_body<IQ_KIND, 8, 2, true>(g_mat, u_mat, y, dst_f32, args.ne00, args.ne01, args.nb01, shmem, tgpig.x, tiisg, sgitg);
        }
    } else {
        mul_mv_iq_m1_body<IQ_KIND, 32, 4, true>(g_mat, u_mat, y, dst_f32, args.ne00, args.ne01, args.nb01, shmem, tgpig.x, tiisg, sgitg);
    }
}

template [[host_name("kernel_mul_mv_id_swiglu_iq2_xs_f32")]]  kernel void kernel_mul_mv_id_swiglu_iq_f32<0>(constant ggml_metal_kargs_mul_mv_id &, device const char *, device const char *, device const char *, device char *, device const char *, threadgroup char *, uint3, ushort, ushort, ushort, ushort3);
template [[host_name("kernel_mul_mv_id_swiglu_iq3_xxs_f32")]] kernel void kernel_mul_mv_id_swiglu_iq_f32<1>(constant ggml_metal_kargs_mul_mv_id &, device const char *, device const char *, device const char *, device char *, device const char *, threadgroup char *, uint3, ushort, ushort, ushort, ushort3);
template [[host_name("kernel_mul_mv_id_swiglu_iq2_s_f32")]]   kernel void kernel_mul_mv_id_swiglu_iq_f32<2>(constant ggml_metal_kargs_mul_mv_id &, device const char *, device const char *, device const char *, device char *, device const char *, threadgroup char *, uint3, ushort, ushort, ushort, ushort3);

// Singleton M=1 expert dispatcher reading backward singleton entries emitted by hybrid kernel_mul_mm_id_map0.
// Runs concurrently with kernel_mul_mm_id_iq_grp on disjoint output rows so singletons pay zero MMA overhead.
template<int IQ_KIND, bool FUSED>
kernel void kernel_mul_mv_id_iq_single_f32(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst,
        device const char * htpe,
        device const char * hids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    device const uint32_t * tpe_u32 = (device const uint32_t *) htpe;
    const uint32_t n_sing = tpe_u32[1];
    if (tgpig.z >= n_sing) {
        return;
    }

    const uint32_t max_tiles = tpe_u32[2];
    const uint32_t slot      = max_tiles - 1 - tgpig.z;
    const int32_t  i02       = (int32_t) tpe_u32[3 + 3*slot + 0];
    const int32_t  idb       = (int32_t) tpe_u32[3 + 3*slot + 1];

    const int32_t  id   = ((device const int32_t *) hids)[idb];
    const int      iid1 = id / args.nei0;
    const int      idx  = id % args.nei0;
    const int64_t  i11  = idx % args.ne11;

    device const char  * g_mat   = src0_gate + (uint64_t) i02 * args.nb02;
    device const char  * u_mat   = FUSED ? (src0_up + (uint64_t) i02 * args.nb02) : g_mat;
    device const float * y       = (device const float *)(src1 + (uint64_t) i11 * args.nb11 + (uint64_t) iid1 * args.nb12);
    device float       * dst_f32 = (device float *)(dst + ((uint64_t) idx * args.ne0 + (uint64_t) iid1 * args.ne1 * args.ne0) * sizeof(float));

    if (FC_mul_mv_split) {
        if (FC_mul_mv_nxpsg == 16) {
            mul_mv_iq_m1_body<IQ_KIND, 16, 4, FUSED>(g_mat, u_mat, y, dst_f32, args.ne00, args.ne01, args.nb01, shmem, tgpig.x, tiisg, sgitg);
        } else {
            mul_mv_iq_m1_body<IQ_KIND, 8, 2, FUSED>(g_mat, u_mat, y, dst_f32, args.ne00, args.ne01, args.nb01, shmem, tgpig.x, tiisg, sgitg);
        }
    } else {
        mul_mv_iq_m1_body<IQ_KIND, 32, 4, FUSED>(g_mat, u_mat, y, dst_f32, args.ne00, args.ne01, args.nb01, shmem, tgpig.x, tiisg, sgitg);
    }
}

template [[host_name("kernel_mul_mv_id_iq_single_iq2_xs_f32")]]        kernel void kernel_mul_mv_id_iq_single_f32<0, false>(constant ggml_metal_kargs_mul_mv_id &, device const char *, device const char *, device const char *, device char *, device const char *, device const char *, threadgroup char *, uint3, ushort, ushort);
template [[host_name("kernel_mul_mv_id_iq_single_iq3_xxs_f32")]]       kernel void kernel_mul_mv_id_iq_single_f32<1, false>(constant ggml_metal_kargs_mul_mv_id &, device const char *, device const char *, device const char *, device char *, device const char *, device const char *, threadgroup char *, uint3, ushort, ushort);
template [[host_name("kernel_mul_mv_id_iq_single_iq2_s_f32")]]         kernel void kernel_mul_mv_id_iq_single_f32<2, false>(constant ggml_metal_kargs_mul_mv_id &, device const char *, device const char *, device const char *, device char *, device const char *, device const char *, threadgroup char *, uint3, ushort, ushort);
template [[host_name("kernel_mul_mv_id_iq_single_swiglu_iq2_xs_f32")]] kernel void kernel_mul_mv_id_iq_single_f32<0, true >(constant ggml_metal_kargs_mul_mv_id &, device const char *, device const char *, device const char *, device char *, device const char *, device const char *, threadgroup char *, uint3, ushort, ushort);
template [[host_name("kernel_mul_mv_id_iq_single_swiglu_iq3_xxs_f32")]]kernel void kernel_mul_mv_id_iq_single_f32<1, true >(constant ggml_metal_kargs_mul_mv_id &, device const char *, device const char *, device const char *, device char *, device const char *, device const char *, threadgroup char *, uint3, ushort, ushort);
template [[host_name("kernel_mul_mv_id_iq_single_swiglu_iq2_s_f32")]]  kernel void kernel_mul_mv_id_iq_single_f32<2, true >(constant ggml_metal_kargs_mul_mv_id &, device const char *, device const char *, device const char *, device char *, device const char *, device const char *, threadgroup char *, uint3, ushort, ushort);

#undef IQ_ACC8_F32
#undef IQ_ROWS_M1_F32_PASS
