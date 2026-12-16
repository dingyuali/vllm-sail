// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Shared FP8 (E4M3) -> FP16 MMA helpers for Step-5 native decode kernels on M890.
#pragma once

#include <hggc_fp16.h>
#include <hggc_fp8.h>
#include <cstdint>

#include "step5_native_device.cuh"

namespace step5_dsa_native {

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float a, float b) {
#if __HGGC_ARCH__ >= 150
  return __hg_cvt_float2_to_fp8x2(make_float2(a, b), __HG_SATFINITE, __HG_E4M3);
#else
  (void)a;
  (void)b;
  return 0u;
#endif
}

__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(float a, float b, float c, float d) {
  const uint16_t lo = f32x2_to_e4m3x2(a, b);
  const uint16_t hi = f32x2_to_e4m3x2(c, d);
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ void mma_fp8(MmaAccumulator& d, const MmaOperand& a,
                                        const MmaOperand& b, const MmaAccumulator& c) {
#if __HGGC_ARCH__ >= 150
  asm volatile(
      "ppu.tc02.mma.sync.aligned.m16n16k32.row.col.f32.e4m3.e4m3.f32 "
      "{ %0, %1, %2, %3, %4, %5, %6, %7 }, "
      "{ %8, %9, %10, %11 }, "
      "{ %12, %13, %14, %15 }, "
      "{ %16, %17, %18, %19, %20, %21, %22, %23 };\n\t"
      : "=f"(d.x[0]), "=f"(d.x[1]), "=f"(d.x[2]), "=f"(d.x[3]), "=f"(d.x[4]), "=f"(d.x[5]),
        "=f"(d.x[6]), "=f"(d.x[7])
      : "r"(a.x[0]), "r"(a.x[1]), "r"(a.x[2]), "r"(a.x[3]), "r"(b.x[0]), "r"(b.x[1]), "r"(b.x[2]),
        "r"(b.x[3]), "f"(c.x[0]), "f"(c.x[1]), "f"(c.x[2]), "f"(c.x[3]), "f"(c.x[4]), "f"(c.x[5]),
        "f"(c.x[6]), "f"(c.x[7]));
#else
  (void)d;
  (void)a;
  (void)b;
  (void)c;
#endif
}

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint16_t x) {
#if __HGGC_ARCH__ >= 150
  uint32_t f16x2;
  asm("{ppu.cvt.rn.f16x2.e4m3x2 %0, %1;}\n" : "=r"(f16x2) : "h"(x));
  return f16x2;
#else
  (void)x;
  return 0u;
#endif
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t x) {
  const __ppu_bfloat162 b2 = *reinterpret_cast<const __ppu_bfloat162*>(&x);
  const float2 f2 = __bfloat1622float2(b2);
  const __half2 h2 = __floats2half2_rn(f2.x, f2.y);
  return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ void mma_f16(MmaAccumulator& d, const MmaOperand& a,
                                        const MmaOperand& b, const MmaAccumulator& c) {
#if __HGGC_ARCH__ >= 150
  asm volatile(
      "ppu.tc02.mma.sync.aligned.m16n16k16.row.col.f32.f16.f16.f32 "
      "{ %0, %1, %2, %3, %4, %5, %6, %7 }, "
      "{ %8, %9, %10, %11 }, "
      "{ %12, %13, %14, %15 }, "
      "{ %16, %17, %18, %19, %20, %21, %22, %23 };\n\t"
      : "=f"(d.x[0]), "=f"(d.x[1]), "=f"(d.x[2]), "=f"(d.x[3]), "=f"(d.x[4]), "=f"(d.x[5]),
        "=f"(d.x[6]), "=f"(d.x[7])
      : "r"(a.x[0]), "r"(a.x[1]), "r"(a.x[2]), "r"(a.x[3]), "r"(b.x[0]), "r"(b.x[1]), "r"(b.x[2]),
        "r"(b.x[3]), "f"(c.x[0]), "f"(c.x[1]), "f"(c.x[2]), "f"(c.x[3]), "f"(c.x[4]), "f"(c.x[5]),
        "f"(c.x[6]), "f"(c.x[7]));
#else
  (void)d;
  (void)a;
  (void)b;
  (void)c;
#endif
}

__device__ __forceinline__ void ldm_x4_u16(MmaOperand& f, const uint16_t* p) {
#if __HGGC_ARCH__ >= 150
  auto* d = f.x;
  const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
  asm volatile(
      "ppu.tc02.ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n\t"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a));
#else
  (void)f;
  (void)p;
#endif
}

__device__ __forceinline__ void ldm_x4_trans_u16(MmaOperand& f, const uint16_t* p) {
#if __HGGC_ARCH__ >= 150
  auto* d = f.x;
  const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
  asm volatile(
      "ppu.tc02.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n\t"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a));
#else
  (void)f;
  (void)p;
#endif
}

__device__ __forceinline__ void dequant_k_pair(const MmaOperand& raw,
                                               MmaOperand& k_lo,
                                               MmaOperand& k_hi) {
  k_lo.x[0] = e4m3x2_to_f16x2(static_cast<uint16_t>(raw.x[0] & 0xFFFFu));
  k_lo.x[1] = e4m3x2_to_f16x2(static_cast<uint16_t>(raw.x[0] >> 16));
  k_lo.x[2] = e4m3x2_to_f16x2(static_cast<uint16_t>(raw.x[2] & 0xFFFFu));
  k_lo.x[3] = e4m3x2_to_f16x2(static_cast<uint16_t>(raw.x[2] >> 16));
  k_hi.x[0] = e4m3x2_to_f16x2(static_cast<uint16_t>(raw.x[1] & 0xFFFFu));
  k_hi.x[1] = e4m3x2_to_f16x2(static_cast<uint16_t>(raw.x[1] >> 16));
  k_hi.x[2] = e4m3x2_to_f16x2(static_cast<uint16_t>(raw.x[3] & 0xFFFFu));
  k_hi.x[3] = e4m3x2_to_f16x2(static_cast<uint16_t>(raw.x[3] >> 16));
}

__device__ __forceinline__ void dequant_v_pair(const MmaOperand& raw,
                                               MmaOperand& v_even,
                                               MmaOperand& v_odd) {
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const uint16_t even_pair =
        static_cast<uint16_t>(__byte_perm(raw.x[m], 0u, 0x0020u));
    const uint16_t odd_pair =
        static_cast<uint16_t>(__byte_perm(raw.x[m], 0u, 0x0031u));
    v_even.x[m] = e4m3x2_to_f16x2(even_pair);
    v_odd.x[m] = e4m3x2_to_f16x2(odd_pair);
  }
}

// Reorder interleaved (even, odd) channel accumulators into contiguous 16-channel
// MMA fragment layout matching standard BF16 epilogue / merge kernels.
template <int Halves>
__device__ __forceinline__ void reorder_fp8_output_pair(MmaAccumulator& out_lo,
                                                        MmaAccumulator& out_hi,
                                                        int lane,
                                                        float v_scale) {
  const int t0 = lane & 3;
  const int base_lane = lane & ~3;
  const int src0 = base_lane + (t0 >> 1);
  const int src1 = base_lane + 2 + (t0 >> 1);
  const bool hi_half = (t0 & 1) != 0;
  MmaAccumulator res_lo{}, res_hi{};
#pragma unroll
  for (int tau = 0; tau < Halves; ++tau) {
    const float e0 = out_lo.x[2 * tau + 0] * v_scale;
    const float e1 = out_lo.x[2 * tau + 1] * v_scale;
    const float o0 = out_hi.x[2 * tau + 0] * v_scale;
    const float o1 = out_hi.x[2 * tau + 1] * v_scale;
    const float e2 = out_lo.x[2 * tau + 4] * v_scale;
    const float e3 = out_lo.x[2 * tau + 5] * v_scale;
    const float o2 = out_hi.x[2 * tau + 4] * v_scale;
    const float o3 = out_hi.x[2 * tau + 5] * v_scale;

    const float s0_e0 = __shfl_sync(0xffffffffu, e0, src0);
    const float s0_e1 = __shfl_sync(0xffffffffu, e1, src0);
    const float s0_o0 = __shfl_sync(0xffffffffu, o0, src0);
    const float s0_o1 = __shfl_sync(0xffffffffu, o1, src0);
    const float s1_e0 = __shfl_sync(0xffffffffu, e0, src1);
    const float s1_e1 = __shfl_sync(0xffffffffu, e1, src1);
    const float s1_o0 = __shfl_sync(0xffffffffu, o0, src1);
    const float s1_o1 = __shfl_sync(0xffffffffu, o1, src1);
    const float s2_e2 = __shfl_sync(0xffffffffu, e2, src0);
    const float s2_e3 = __shfl_sync(0xffffffffu, e3, src0);
    const float s2_o2 = __shfl_sync(0xffffffffu, o2, src0);
    const float s2_o3 = __shfl_sync(0xffffffffu, o3, src0);
    const float s3_e2 = __shfl_sync(0xffffffffu, e2, src1);
    const float s3_e3 = __shfl_sync(0xffffffffu, e3, src1);
    const float s3_o2 = __shfl_sync(0xffffffffu, o2, src1);
    const float s3_o3 = __shfl_sync(0xffffffffu, o3, src1);

    res_lo.x[2 * tau + 0] = hi_half ? s0_e1 : s0_e0;
    res_lo.x[2 * tau + 1] = hi_half ? s0_o1 : s0_o0;
    res_lo.x[2 * tau + 4] = hi_half ? s1_e1 : s1_e0;
    res_lo.x[2 * tau + 5] = hi_half ? s1_o1 : s1_o0;
    res_hi.x[2 * tau + 0] = hi_half ? s2_e3 : s2_e2;
    res_hi.x[2 * tau + 1] = hi_half ? s2_o3 : s2_o2;
    res_hi.x[2 * tau + 4] = hi_half ? s3_e3 : s3_e2;
    res_hi.x[2 * tau + 5] = hi_half ? s3_o3 : s3_o2;
  }
  out_lo = res_lo;
  out_hi = res_hi;
}

// Quantize BF16 query row (8*Halves heads x 192 dim) once per warp into 6 FP8
// m16n16k32 A-fragments using per-head dynamic absmax scaling (full 448 E4M3 range).
template <int Halves>
__device__ __forceinline__ void load_and_quant_query_fp8(
    const __ppu_bfloat16* q_row, int64_t qh, int head, int t0,
    MmaOperand qfrag[6], float q_scale[Halves]) {
#pragma unroll
  for (int pair = 0; pair < 6; ++pair) clear_fragment(qfrag[pair]);
  float qf[Halves][6][8];
  float absmax[Halves];
#pragma unroll
  for (int tau = 0; tau < Halves; ++tau) {
    absmax[tau] = 0.f;
    const auto* base = q_row + (head + tau * 8) * qh;
#pragma unroll
    for (int pair = 0; pair < 6; ++pair) {
      const auto* src = base + 32 * pair;
      const uint32_t w0 = *reinterpret_cast<const uint32_t*>(src + 4 * t0);
      const uint32_t w1 = *reinterpret_cast<const uint32_t*>(src + 4 * t0 + 2);
      const uint32_t w2 = *reinterpret_cast<const uint32_t*>(src + 16 + 4 * t0);
      const uint32_t w3 =
          *reinterpret_cast<const uint32_t*>(src + 16 + 4 * t0 + 2);
      const float2 f0 =
          __bfloat1622float2(*reinterpret_cast<const __ppu_bfloat162*>(&w0));
      const float2 f1 =
          __bfloat1622float2(*reinterpret_cast<const __ppu_bfloat162*>(&w1));
      const float2 f2 =
          __bfloat1622float2(*reinterpret_cast<const __ppu_bfloat162*>(&w2));
      const float2 f3 =
          __bfloat1622float2(*reinterpret_cast<const __ppu_bfloat162*>(&w3));
      qf[tau][pair][0] = f0.x;
      qf[tau][pair][1] = f0.y;
      qf[tau][pair][2] = f1.x;
      qf[tau][pair][3] = f1.y;
      qf[tau][pair][4] = f2.x;
      qf[tau][pair][5] = f2.y;
      qf[tau][pair][6] = f3.x;
      qf[tau][pair][7] = f3.y;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        absmax[tau] = fmaxf(absmax[tau], fabsf(qf[tau][pair][k]));
      }
    }
    const float hmax = head_max(absmax[tau]);
    const float sc = fmaxf(hmax * (1.f / 448.f), 1e-12f);
    const float inv = 1.f / sc;
    q_scale[tau] = sc;
#pragma unroll
    for (int pair = 0; pair < 6; ++pair) {
      qfrag[pair].x[tau] = f32x4_to_e4m3x4(
          qf[tau][pair][0] * inv, qf[tau][pair][1] * inv,
          qf[tau][pair][2] * inv, qf[tau][pair][3] * inv);
      qfrag[pair].x[tau + 2] = f32x4_to_e4m3x4(
          qf[tau][pair][4] * inv, qf[tau][pair][5] * inv,
          qf[tau][pair][6] * inv, qf[tau][pair][7] * inv);
    }
  }
}

__device__ __forceinline__ void pack_v_fp8_pair(const MmaOperand& r0,
                                                const MmaOperand& r1,
                                                MmaOperand& v_even,
                                                MmaOperand& v_odd) {
  v_even.x[0] = __byte_perm(r0.x[0], r0.x[1], 0x6420u);
  v_even.x[1] = __byte_perm(r1.x[0], r1.x[1], 0x6420u);
  v_even.x[2] = __byte_perm(r0.x[2], r0.x[3], 0x6420u);
  v_even.x[3] = __byte_perm(r1.x[2], r1.x[3], 0x6420u);
  v_odd.x[0] = __byte_perm(r0.x[0], r0.x[1], 0x7531u);
  v_odd.x[1] = __byte_perm(r1.x[0], r1.x[1], 0x7531u);
  v_odd.x[2] = __byte_perm(r0.x[2], r0.x[3], 0x7531u);
  v_odd.x[3] = __byte_perm(r1.x[2], r1.x[3], 0x7531u);
}

}  // namespace step5_dsa_native
