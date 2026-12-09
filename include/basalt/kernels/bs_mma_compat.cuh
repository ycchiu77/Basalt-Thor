#pragma once
// include/basalt/kernels/bs_mma_compat.cuh - the block-scaled warp MMAs of sm_120a / sm_121a
// (mma.sync ... kind::mxf4nvf4 / kind::mxf8f6f4 .block_scale) on a GPU that has no such instruction: Jetson Thor
// (sm_110a), whose block-scaled tensor-core path is tcgen05 only. BASALT_BS_MMA_EMULATED is 1 there.
//
// Both emulations take the operands in the exact registers the native instruction takes (same fragments, same scale
// words with byte-id / thread-id selector 0 for the FP4 form), so a call site only swaps the asm for a call:
//
//  - mxf4nvf4, scale_vec::4X, m16n8k64, E2M1 x E2M1, UE4M3 scale per 16 k: each thread's E2M1 codes are converted to
//    f16 with their block's scale folded in (exact: a 2-bit E2M1 mantissa times a 3-bit UE4M3 mantissa fits f16, and
//    6 * 448 and 0.5 * 2^-9 stay inside its range), then four m16n8k16 f16 MMAs with f32 accumulation sum the 64 k.
//    The k of a register is the same for A and B (the PTX fragment layout), so the four MMAs pair every A value with
//    its B value; only the summation order differs from the hardware's.
//  - mxf8f6f4, scale_vec::1X, m16n8k32, E4M3 x E4M3, UE8M0 scale per row / column: the plain E4M3 m16n8k32 MMA
//    (sm_89+, same fragments) into zero, then each result times its row's and column's power of two, added to c.
//
// Scale words, as the PTX ISA lays them out for M = 16 / N = 8 with thread-id 0: row g of A in lane 4g, row g + 8 in
// lane 4g + 1; column n of B in lane 4n. byte-id selects the byte of the word (the k block for 1X).
#include <cstdint>
#include <cuda_fp16.h>

#if defined(BASALT_CUDA_CC) && BASALT_CUDA_CC == 110
#define BASALT_BS_MMA_EMULATED 1
#else
#define BASALT_BS_MMA_EMULATED 0
#endif

namespace basalt::kernels::bs_compat {

__device__ __forceinline__ void mma_f16_m16n8k16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// eight E2M1 codes (one word, the first in the low nibble of byte 0) as four f16 pairs, each times `s`
__device__ __forceinline__ void e2m1x8_scaled(uint32_t w, __half2 s, uint32_t (&d)[4]) {
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n"
        " cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(w));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        __half2 h = __hmul2(*reinterpret_cast<__half2*>(&d[j]), s);
        d[j] = *reinterpret_cast<uint32_t*>(&h);
    }
}

// byte `i` of a scale word as a UE4M3 value in f16 (UE4M3 is E4M3 with the sign bit clear), broadcast to both halves
__device__ __forceinline__ __half2 ue4m3_h2(uint32_t word, int i) {
    const uint16_t b = (uint16_t) ((word >> (8 * i)) & 0x7Fu);
    uint32_t r;
    asm("{ .reg .b16 h; mov.b16 h, %1; cvt.rn.f16x2.e4m3x2 %0, h; }" : "=r"(r) : "h"(b));
    __half lo = __ushort_as_half((unsigned short) (r & 0xFFFFu));
    return __halves2half2(lo, lo);
}

// c += A (16 x 64 E2M1, UE4M3 per 16) * B (64 x 8 E2M1, UE4M3 per 16); sfa / sfb as the native instruction takes them
// with both selectors 0
__device__ __forceinline__ void mma_mxf4nvf4_4x(float (&c)[4], const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                                unsigned sfb) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const uint32_t sa_lo = __shfl_sync(0xffffffffu, sfa, 4 * g);       // row g
    const uint32_t sa_hi = __shfl_sync(0xffffffffu, sfa, 4 * g + 1);   // row g + 8
    const uint32_t sb = __shfl_sync(0xffffffffu, sfb, 4 * g);          // column g
    const int k0 = t >> 1, k1 = 2 + (t >> 1);                          // the 16-blocks of registers 0 / 2 (A), 0 / 1 (B)
    uint32_t p[8], q[8], r[8];   // row g, row g + 8, column g: eight f16 pairs each
    e2m1x8_scaled(a[0], ue4m3_h2(sa_lo, k0), *reinterpret_cast<uint32_t(*)[4]>(&p[0]));
    e2m1x8_scaled(a[2], ue4m3_h2(sa_lo, k1), *reinterpret_cast<uint32_t(*)[4]>(&p[4]));
    e2m1x8_scaled(a[1], ue4m3_h2(sa_hi, k0), *reinterpret_cast<uint32_t(*)[4]>(&q[0]));
    e2m1x8_scaled(a[3], ue4m3_h2(sa_hi, k1), *reinterpret_cast<uint32_t(*)[4]>(&q[4]));
    e2m1x8_scaled(b0, ue4m3_h2(sb, k0), *reinterpret_cast<uint32_t(*)[4]>(&r[0]));
    e2m1x8_scaled(b1, ue4m3_h2(sb, k1), *reinterpret_cast<uint32_t(*)[4]>(&r[4]));
    float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int m = 0; m < 4; ++m) mma_f16_m16n8k16(d, p[2 * m], q[2 * m], p[2 * m + 1], q[2 * m + 1], r[2 * m], r[2 * m + 1]);
#pragma unroll
    for (int i = 0; i < 4; ++i) c[i] += d[i];
}
__device__ __forceinline__ void mma_mxf4nvf4_4x(float& c0, float& c1, float& c2, float& c3, const unsigned* a,
                                                unsigned b0, unsigned b1, unsigned sfa, unsigned sfb) {
    float c[4] = {c0, c1, c2, c3};
    mma_mxf4nvf4_4x(c, a, b0, b1, sfa, sfb);
    c0 = c[0]; c1 = c[1]; c2 = c[2]; c3 = c[3];
}

// UE8M0 byte as a float power of two (0 -> 2^-127, the hardware's value; 0xFF is NaN)
__device__ __forceinline__ float ue8m0_f(uint32_t word, int i) {
    const uint32_t e = (word >> (8 * i)) & 0xFFu;
    if (e == 0) return __uint_as_float(0x00400000u);
    if (e == 0xFFu) return __uint_as_float(0x7FC00000u);
    return __uint_as_float(e << 23);
}

// c += A (16 x 32 E4M3, UE8M0 per row) * B (32 x 8 E4M3, UE8M0 per column); thread-id selector 0, byte-id `bid`
__device__ __forceinline__ void mma_mxf8_e4m3_1x(float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1,
                                                 unsigned a2, unsigned a3, unsigned b0, unsigned b1, unsigned sfa,
                                                 unsigned sfb, int bid) {
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const uint32_t sa_lo = __shfl_sync(0xffffffffu, sfa, 4 * g);
    const uint32_t sa_hi = __shfl_sync(0xffffffffu, sfa, 4 * g + 1);
    const uint32_t sb0 = __shfl_sync(0xffffffffu, sfb, 4 * (2 * t));       // column 2t
    const uint32_t sb1 = __shfl_sync(0xffffffffu, sfb, 4 * (2 * t + 1));   // column 2t + 1
    const float ra = ue8m0_f(sa_lo, bid), rb = ue8m0_f(sa_hi, bid), ca = ue8m0_f(sb0, bid), cb = ue8m0_f(sb1, bid);
    c0 += d0 * (ra * ca);
    c1 += d1 * (ra * cb);
    c2 += d2 * (rb * ca);
    c3 += d3 * (rb * cb);
}

// the unit-scale form (both scales 0x7F = 1.0): the plain E4M3 MMA, accumulating into c
__device__ __forceinline__ void mma_e4m3_unit(float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1,
                                              unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

}  // namespace basalt::kernels::bs_compat
