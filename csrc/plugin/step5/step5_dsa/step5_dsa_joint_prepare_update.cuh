// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Native HGGC 1-launch fused DSA Decode Joint Prepare + CSA Update Verify for
// Step-5 on Zhenwu M890 (PPU 1.5).
//
// Fuses Triton _joint_slot_first (Main QK-Norm+RoPE+KV scatter + Indexer Q/K
// Norm+RoPE+FP8 quant) with HGGC step5_dsa_update_verify_kernel into a single
// 256-thread (8-warp) kernel launch:
// - Wave-0 CTAs (blockIdx.x < requests): per-request fused Indexer K LayerNorm
//   + NeoX RoPE (32/32 lanes active, 1x uint4) overlapped with parallel Ring
//   and Z HBM prefetches -> direct register/TSM handoff into 8-warp parallel
//   CSA Tail Ring & Mean Summary update (eliminating the second launch and the
//   index_k HBM write-then-read round-trip).
// - Indexer Q CTAs: 8 warps handle 2 tokens x 4 heads (or 1 token x 8 heads)
//   with 32/32 active lanes, hardware FP8 uint2 stores, and inline pad zeroing.
// - Main Q/KV CTAs: specialized compile-time geometry for (16Q/4idx/32rot) and
//   (8Q/8idx/64rot) with zero runtime divisions/loops and paired uint4 loads.
#pragma once

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <hggc_bf16.h>
#include <hggc_fp8.h>
#include <hggc_runtime.h>
#include <torch/all.h>

#include <cmath>
#include <cstdint>
#include <optional>

#include "step5_dsa_update_verify.cuh"

namespace step5_dsa_decode_fused {

__device__ __forceinline__ float jpu_warp_sum32(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float2 jpu_round_bf16_pair(float a, float b) {
  __ppu_bfloat162 const p = __floats2bfloat162_rn(a, b);
  return __bfloat1622float2(p);
}

__device__ __forceinline__ void jpu_unpack_bf16x8(uint4 raw, float out[8]) {
  float2 const f0 =
      __bfloat1622float2(*reinterpret_cast<const __ppu_bfloat162*>(&raw.x));
  float2 const f1 =
      __bfloat1622float2(*reinterpret_cast<const __ppu_bfloat162*>(&raw.y));
  float2 const f2 =
      __bfloat1622float2(*reinterpret_cast<const __ppu_bfloat162*>(&raw.z));
  float2 const f3 =
      __bfloat1622float2(*reinterpret_cast<const __ppu_bfloat162*>(&raw.w));
  out[0] = f0.x;
  out[1] = f0.y;
  out[2] = f1.x;
  out[3] = f1.y;
  out[4] = f2.x;
  out[5] = f2.y;
  out[6] = f3.x;
  out[7] = f3.y;
}

__device__ __forceinline__ uint4 jpu_pack_bf16x8(const float in[8]) {
  __ppu_bfloat162 const b0 = __floats2bfloat162_rn(in[0], in[1]);
  __ppu_bfloat162 const b1 = __floats2bfloat162_rn(in[2], in[3]);
  __ppu_bfloat162 const b2 = __floats2bfloat162_rn(in[4], in[5]);
  __ppu_bfloat162 const b3 = __floats2bfloat162_rn(in[6], in[7]);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&b0),
                    *reinterpret_cast<const uint32_t*>(&b1),
                    *reinterpret_cast<const uint32_t*>(&b2),
                    *reinterpret_cast<const uint32_t*>(&b3));
}

__device__ __forceinline__ uint16_t jpu_cvt_fp8_pair(float2 v,
                                                     float inv_scale) {
#if __HGGC_ARCH__ >= 150
  float2 const s = make_float2(v.x * inv_scale, v.y * inv_scale);
  return __hg_cvt_float2_to_fp8x2(s, __HG_SATFINITE, __HG_E4M3);
#else
  uint8_t const b0 = uv_bf16_to_e4m3_fn(__float2bfloat16_rn(v.x * inv_scale));
  uint8_t const b1 = uv_bf16_to_e4m3_fn(__float2bfloat16_rn(v.y * inv_scale));
  return uint16_t(b0) | (uint16_t(b1) << 8);
#endif
}

__device__ __forceinline__ uint2 jpu_pack_fp8x8(const float v[8],
                                                float inv_scale) {
  uint16_t const p0 = jpu_cvt_fp8_pair(make_float2(v[0], v[1]), inv_scale);
  uint16_t const p1 = jpu_cvt_fp8_pair(make_float2(v[2], v[3]), inv_scale);
  uint16_t const p2 = jpu_cvt_fp8_pair(make_float2(v[4], v[5]), inv_scale);
  uint16_t const p3 = jpu_cvt_fp8_pair(make_float2(v[6], v[7]), inv_scale);
  return make_uint2(uint32_t(p0) | (uint32_t(p1) << 16),
                    uint32_t(p2) | (uint32_t(p3) << 16));
}

__device__ __forceinline__ void jpu_load_vec8(const void* ptr, bool is_f32,
                                              int lane, float out[8]) {
  if (is_f32) {
    float4 const* fp = reinterpret_cast<const float4*>(ptr);
    float4 const a = fp[lane * 2];
    float4 const b = fp[lane * 2 + 1];
    out[0] = a.x;
    out[1] = a.y;
    out[2] = a.z;
    out[3] = a.w;
    out[4] = b.x;
    out[5] = b.y;
    out[6] = b.z;
    out[7] = b.w;
  } else {
    uint4 const raw = reinterpret_cast<const uint4*>(ptr)[lane];
    jpu_unpack_bf16x8(raw, out);
  }
}

__device__ __forceinline__ void jpu_fast_divmod_slot(int64_t slot,
                                                     int block_size,
                                                     int64_t& page,
                                                     int64_t& off_in_page) {
  if (slot <= 0x7fffffffLL) {
    uint32_t const s = static_cast<uint32_t>(slot);
    if (block_size == 192) {
      uint32_t const u = s >> 6;
      uint32_t const p =
          static_cast<uint32_t>((uint64_t(u) * 0xAAAAAAABull) >> 33);
      page = int64_t(p);
      off_in_page = int64_t(s - p * 192u);
      return;
    }
    if ((block_size & (block_size - 1)) == 0) {
      uint32_t const mask = static_cast<uint32_t>(block_size - 1);
      page = int64_t(s >> (__ffs(block_size) - 1));
      off_in_page = int64_t(s & mask);
      return;
    }
    uint32_t const bs = static_cast<uint32_t>(block_size);
    uint32_t const p = s / bs;
    page = int64_t(p);
    off_in_page = int64_t(s - p * bs);
    return;
  }
  page = slot / block_size;
  off_in_page = slot % block_size;
}

template <int kRotDim>
__device__ __forceinline__ void jpu_load_rope8(const void* rope_ptr,
                                               int64_t rope_stride, int64_t pos,
                                               bool rope_f32, int lane,
                                               float c[8], float s[8]) {
  constexpr int kHalfRot = kRotDim / 2;
  constexpr int kHalfLanes = kHalfRot / 8;  // 2 for rot=32, 4 for rot=64
  constexpr int kRotLanes = kRotDim / 8;    // 4 for rot=32, 8 for rot=64
  if (lane >= kRotLanes) return;
  int const j_lane = lane & (kHalfLanes - 1);
  int64_t const base = pos * rope_stride;
  if (rope_f32) {
    float4 const* rp = reinterpret_cast<const float4*>(
        static_cast<const float*>(rope_ptr) + base);
    float4 const c0 = rp[j_lane * 2];
    float4 const c1 = rp[j_lane * 2 + 1];
    float4 const s0 = rp[(kHalfRot / 4) + j_lane * 2];
    float4 const s1 = rp[(kHalfRot / 4) + j_lane * 2 + 1];
    c[0] = c0.x;
    c[1] = c0.y;
    c[2] = c0.z;
    c[3] = c0.w;
    c[4] = c1.x;
    c[5] = c1.y;
    c[6] = c1.z;
    c[7] = c1.w;
    s[0] = s0.x;
    s[1] = s0.y;
    s[2] = s0.z;
    s[3] = s0.w;
    s[4] = s1.x;
    s[5] = s1.y;
    s[6] = s1.z;
    s[7] = s1.w;
  } else {
    uint4 const* rp = reinterpret_cast<const uint4*>(
        static_cast<const __ppu_bfloat16*>(rope_ptr) + base);
    jpu_unpack_bf16x8(rp[j_lane], c);
    jpu_unpack_bf16x8(rp[kHalfLanes + j_lane], s);
  }
}

template <int kRotDim, bool kExplicitFma = false>
__device__ __forceinline__ void jpu_apply_partial_rope_inplace(
    float y[8], const float c[8], const float s[8], int lane,
    bool native_rope) {
  constexpr int kHalfLanes = kRotDim / 16;  // 2 for rot=32, 4 for rot=64
  constexpr int kRotLanes = kRotDim / 8;    // 4 for rot=32, 8 for rot=64
  float const sign = (lane < kHalfLanes) ? -1.0f : 1.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float const p = __shfl_xor_sync(0xffffffffu, y[i], kHalfLanes);
    if (lane < kRotLanes) {
      if constexpr (kExplicitFma) {
        // Main path matches qknorm_rope_cache.py (EXPLICIT_FMA=True):
        // tl.fma(sign * partner, sin, y * cos).
        y[i] = __fmaf_rn(sign * p, s[i], __fmul_rn(y[i], c[i]));
      } else {
        // Indexer path matches soft_fp8.py (enable_fp_fusion=False).
        float first = __fmul_rn(y[i], c[i]);
        float second = __fmul_rn(sign * p, s[i]);
        if (native_rope) {
          first = __bfloat162float(__float2bfloat16_rn(first));
          second = __bfloat162float(__float2bfloat16_rn(second));
        }
        y[i] = __fadd_rn(first, second);
      }
    }
  }
}

__device__ __forceinline__ uint4 jpu_norm_rope_main_head(
    uint4 raw, bool active24, const float w[8], const float c[8],
    const float s[8], float eps, int lane) {
  float x[8];
  float ss = 0.0f;
  if (active24) {
    jpu_unpack_bf16x8(raw, x);
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(x[i], x[i], ss);
  }
  float const rstd = rsqrtf(jpu_warp_sum32(ss) * (1.0f / 192.0f) + eps);
  if (active24) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 const r = jpu_round_bf16_pair(x[2 * i] * rstd * w[2 * i],
                                           x[2 * i + 1] * rstd * w[2 * i + 1]);
      x[2 * i] = r.x;
      x[2 * i + 1] = r.y;
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = 0.0f;
  }
  jpu_apply_partial_rope_inplace<64, true>(x, c, s, lane, false);
  return jpu_pack_bf16x8(x);
}

template <int kIdxRot>
__device__ __forceinline__ uint4 jpu_norm_rope_idx_k(
    uint4 raw, const void* __restrict__ i_k_weight,
    const void* __restrict__ i_k_bias, bool i_w_f32,
    const void* __restrict__ i_rope_ptr, int64_t i_rope_stride, bool i_rope_f32,
    int64_t pos, __ppu_bfloat16* __restrict__ i_k_out, int row, int lane,
    float i_eps, bool i_native_rope) {
  float x[8];
  jpu_unpack_bf16x8(raw, x);
  float const sum_x = jpu_warp_sum32(x[0] + x[1] + x[2] + x[3] + x[4] + x[5] +
                                     x[6] + x[7]);
  float const mean_k = sum_x * (1.0f / 256.0f);
  float var_sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    x[i] -= mean_k;
    var_sq = fmaf(x[i], x[i], var_sq);
  }
  float const inv = rsqrtf(jpu_warp_sum32(var_sq) * (1.0f / 256.0f) + i_eps);
  float kw[8], kb[8];
  jpu_load_vec8(i_k_weight, i_w_f32, lane, kw);
  jpu_load_vec8(i_k_bias, i_w_f32, lane, kb);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 const r = jpu_round_bf16_pair(
        fmaf(kw[2 * i], x[2 * i] * inv, kb[2 * i]),
        fmaf(kw[2 * i + 1], x[2 * i + 1] * inv, kb[2 * i + 1]));
    x[2 * i] = r.x;
    x[2 * i + 1] = r.y;
  }

  float c[8], s[8];
  jpu_load_rope8<kIdxRot>(i_rope_ptr, i_rope_stride, pos, i_rope_f32, lane, c,
                          s);
  jpu_apply_partial_rope_inplace<kIdxRot>(x, c, s, lane, i_native_rope);
  uint4 const kv_reg = jpu_pack_bf16x8(x);
  reinterpret_cast<uint4*>(i_k_out + int64_t(row) * 256)[lane] = kv_reg;
  return kv_reg;
}

// kMode == 0: m_nq=16, i_heads=4, i_pad_heads=8, i_rotary=32 (TP8)
// kMode == 1: m_nq=8,  i_heads=8, i_pad_heads=8, i_rotary=64 (TP16)
template <bool kFp8Kv, int kMode>
__global__ __launch_bounds__(256, 2) void step5_dsa_joint_prepare_update_kernel(
    const __ppu_bfloat16* __restrict__ i_q_ptr,
    const __ppu_bfloat16* __restrict__ i_k_ptr,
    const void* __restrict__ i_w_ptr, const void* __restrict__ i_q_weight,
    const void* __restrict__ i_k_weight, const void* __restrict__ i_k_bias,
    const void* __restrict__ i_rope_ptr, const int64_t* __restrict__ pos_ptr,
    uint8_t* __restrict__ i_q_out, __ppu_bfloat16* __restrict__ i_k_out,
    float* __restrict__ i_w_out, const __ppu_bfloat16* __restrict__ i_z_ptr,
    const int64_t* __restrict__ i_slots_ptr,
    const int32_t* __restrict__ qstart_ptr,
    const int32_t* __restrict__ seqlens_ptr,
    const int64_t* __restrict__ ringbase_ptr, uint8_t* __restrict__ mean_ptr,
    __ppu_bfloat16* __restrict__ ring_ptr,
    const __ppu_bfloat16* __restrict__ m_qkv_ptr,
    const void* __restrict__ m_q_weight, const void* __restrict__ m_k_weight,
    const void* __restrict__ m_rope_ptr, const int64_t* __restrict__ m_slots_ptr,
    void* __restrict__ m_key_cache, void* __restrict__ m_value_cache,
    __ppu_bfloat16* __restrict__ m_q_out, __ppu_bfloat16* __restrict__ m_k_out,
    int64_t i_q_stride, int64_t i_k_stride, int64_t i_w_stride,
    int64_t i_z_stride, int64_t i_rope_stride, int64_t mean_block,
    int64_t m_qkv_stride, int64_t m_rope_stride, int64_t kb_s, int64_t kt_s,
    int64_t kh_s, int64_t vb_s, int64_t vt_s, int64_t vh_s, int requests,
    int tokens, int m_slot_count, int ring_capacity, int block_size,
    int num_idxq_ctas, float i_eps, float i_weight_bias, float m_eps,
    float m_weight_bias, bool i_w_f32, bool i_weights_f32, bool i_rope_f32,
    bool i_native_rope, bool m_w_f32, bool m_rope_f32,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    bool scale_is_inv) {
  constexpr int kMainNQ = (kMode == 0) ? 16 : 8;
  constexpr int kIdxHeads = (kMode == 0) ? 4 : 8;
  constexpr int kIdxPad = 8;
  constexpr int kIdxRot = (kMode == 0) ? 32 : 64;

  __shared__ uint4 sh_k[8][32];
  __shared__ uint4 sh_z[8][32];
  __shared__ float sh_rmax[8];

  int const bid = int(blockIdx.x);
  int const tid = int(threadIdx.x);
  int const lane = tid & 31;
  int const warp = tid >> 5;  // 0..7

  // =========================================================================
  // Group 0 (Wave 0): Per-request fused Indexer K Norm+RoPE + CSA Update Verify
  // =========================================================================
  if (bid < requests) {
    int const req = bid;
    int const start = qstart_ptr[req];
    int const end = qstart_ptr[req + 1];
    if (start < 0 || end < start || end > tokens) return;
    int const count = end - start;
    if (count <= 0) return;

    if (count <= 8) {
      int64_t const base = ringbase_ptr[start];
      int const seq = (base >= 0) ? seqlens_ptr[req] : 0;
      int const first_pos = seq - count;

      int close_pos = -1;
      int64_t close_slot = -1;
      if (base >= 0) {
        int const cand_close_pos = (first_pos & ~7) + 7;
        if (cand_close_pos < seq && cand_close_pos >= 7) {
          int const c_idx = cand_close_pos - first_pos;
          int64_t const c_slot = i_slots_ptr[start + c_idx];
          if (c_slot >= 0) {
            close_pos = cand_close_pos;
            close_slot = c_slot;
          }
        }
      }

      // Overlap HBM loads: prefetch raw_k, zv_reg (warps < count) AND older
      // Ring rows (when closing) before running LayerNorm+RoPE.
      uint4 raw_k{};
      uint4 zv_reg{};
      int64_t pos_row = 0;
      int64_t ring_write_off = -1;
      int const row = start + warp;
      int64_t const slot = (warp < count) ? i_slots_ptr[row] : int64_t(-1);
      if (warp < count) {
        raw_k = reinterpret_cast<const uint4*>(
            i_k_ptr + int64_t(row) * i_k_stride)[lane];
        pos_row = pos_ptr[row];
        if (base >= 0 && slot >= 0) {
          zv_reg = reinterpret_cast<const uint4*>(
              i_z_ptr + int64_t(row) * i_z_stride)[lane];
          int const pos = first_pos + warp;
          ring_write_off = (base + (pos % ring_capacity)) * 512;
        }
      }
      if (close_pos >= 0) {
        int const p = (close_pos - 7) + warp;
        if (p < first_pos || i_slots_ptr[start + (p - first_pos)] < 0) {
          int64_t const ring_off = (base + (p % ring_capacity)) * 512;
          sh_k[warp][lane] =
              reinterpret_cast<const uint4*>(ring_ptr + ring_off)[lane];
          sh_z[warp][lane] =
              reinterpret_cast<const uint4*>(ring_ptr + ring_off + 256)[lane];
        }
      }

      uint4 kv_reg{};
      if (warp < count) {
        kv_reg = jpu_norm_rope_idx_k<kIdxRot>(
            raw_k, i_k_weight, i_k_bias, i_w_f32, i_rope_ptr, i_rope_stride,
            i_rope_f32, pos_row, i_k_out, row, lane, i_eps, i_native_rope);
        if (close_pos >= 0 && slot >= 0) {
          int const pos = first_pos + warp;
          if (pos >= close_pos - 7 && pos <= close_pos) {
            int const r8 = pos - (close_pos - 7);
            sh_k[r8][lane] = kv_reg;
            sh_z[r8][lane] = zv_reg;
          }
        }
      }

      if (base < 0) return;

      if (close_pos < 0) {
        if (ring_write_off >= 0) {
          reinterpret_cast<uint4*>(ring_ptr + ring_write_off)[lane] = kv_reg;
          reinterpret_cast<uint4*>(ring_ptr + ring_write_off + 256)[lane] =
              zv_reg;
        }
        return;
      }

      __syncthreads();

      if (ring_write_off >= 0) {
        reinterpret_cast<uint4*>(ring_ptr + ring_write_off)[lane] = kv_reg;
        reinterpret_cast<uint4*>(ring_ptr + ring_write_off + 256)[lane] =
            zv_reg;
      }

      {
        uint4 const zv = sh_z[warp][lane];
        __ppu_bfloat162 const* zp =
            reinterpret_cast<const __ppu_bfloat162*>(&zv);
        float2 const f0 = __bfloat1622float2(zp[0]);
        float2 const f1 = __bfloat1622float2(zp[1]);
        float2 const f2 = __bfloat1622float2(zp[2]);
        float2 const f3 = __bfloat1622float2(zp[3]);
        float const lm = uv_max_nan(
            uv_max_nan(uv_max_nan(f0.x, f0.y), uv_max_nan(f1.x, f1.y)),
            uv_max_nan(uv_max_nan(f2.x, f2.y), uv_max_nan(f3.x, f3.y)));
        float const rm = uv_warp_max32(lm);
        if (lane == 0) sh_rmax[warp] = rm;
      }
      __syncthreads();

      float gmax = sh_rmax[0];
#pragma unroll
      for (int r = 1; r < 8; ++r) gmax = uv_max_nan(gmax, sh_rmax[r]);

      float num = 0.0f;
      float den = 0.0f;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        float const kf = __bfloat162float(
            reinterpret_cast<const __ppu_bfloat16*>(sh_k[r])[tid]);
        float const zf = __bfloat162float(
            reinterpret_cast<const __ppu_bfloat16*>(sh_z[r])[tid]);
        float const w = __expf(zf - gmax);
        num += w * kf;
        den += w;
      }

      __ppu_bfloat16 const s_bf16 =
          __float2bfloat16_rn(__fdiv_rn(num, uv_max_nan(den, 1e-20f)));
      int64_t page, off_in_page;
      jpu_fast_divmod_slot(close_slot, block_size, page, off_in_page);
      int64_t const addr = page * mean_block + (off_in_page >> 3) * 256;
      mean_ptr[addr + tid] = uv_bf16_to_e4m3_fn(s_bf16);
      return;
    }

    // General fallback for count > 8.
    for (int r = warp; r < count; r += 8) {
      int const rr = start + r;
      uint4 const raw = reinterpret_cast<const uint4*>(
          i_k_ptr + int64_t(rr) * i_k_stride)[lane];
      jpu_norm_rope_idx_k<kIdxRot>(raw, i_k_weight, i_k_bias, i_w_f32,
                                   i_rope_ptr, i_rope_stride, i_rope_f32,
                                   pos_ptr[rr], i_k_out, rr, lane, i_eps,
                                   i_native_rope);
    }
    __syncthreads();
    int64_t const base = ringbase_ptr[start];
    if (base < 0) return;
    int const seq = seqlens_ptr[req];
    int const first_pos = seq - count;
    for (int r = 0; r < count; ++r) {
      int const row = start + r;
      int64_t const slot = i_slots_ptr[row];
      if (slot >= 0) {
        int const pos = first_pos + r;
        int64_t const ring_off = (base + (pos % ring_capacity)) * 512;
        ring_ptr[ring_off + tid] = i_k_out[int64_t(row) * 256 + tid];
        ring_ptr[ring_off + 256 + tid] =
            i_z_ptr[int64_t(row) * i_z_stride + tid];
        if ((pos & 7) == 7 && pos >= 7) {
          __syncthreads();
          float num = 0.0f;
          float den = 0.0f;
          float mx = -INFINITY;
          for (int p = pos - 7; p <= pos; ++p) {
            int64_t const ro = (base + (p % ring_capacity)) * 512;
            float const kf = __bfloat162float(ring_ptr[ro + tid]);
            float const zf = __bfloat162float(ring_ptr[ro + 256 + tid]);
            float const rmax = uv_block_max256(zf, lane, warp, sh_rmax);
            float const umax = uv_max_nan(mx, rmax);
            float const sc = (den > 0.0f) ? __expf(mx - umax) : 0.0f;
            float const w = __expf(zf - umax);
            num = num * sc + w * kf;
            den = den * sc + w;
            mx = umax;
          }
          __ppu_bfloat16 const s_bf16 =
              __float2bfloat16_rn(__fdiv_rn(num, uv_max_nan(den, 1e-20f)));
          int64_t page, off_in_page;
          jpu_fast_divmod_slot(slot, block_size, page, off_in_page);
          int64_t const addr = page * mean_block + (off_in_page >> 3) * 256;
          mean_ptr[addr + tid] = uv_bf16_to_e4m3_fn(s_bf16);
        }
      }
      __syncthreads();
    }
    return;
  }

  // =========================================================================
  // Group 1: Indexer Q Norm+RoPE+FP8 Quant + WOut + inline Pad Zeroing
  // =========================================================================
  int const bid1 = bid - requests;
  if (bid1 < num_idxq_ctas) {
    int const tok = (kMode == 0) ? (bid1 * 2 + (warp >> 2)) : bid1;
    int const head = (kMode == 0) ? (warp & 3) : warp;
    if (tok >= tokens) return;

    uint4 const raw = reinterpret_cast<const uint4*>(
        i_q_ptr + int64_t(tok) * i_q_stride + int64_t(head) * 256)[lane];
    float x[8];
    jpu_unpack_bf16x8(raw, x);
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(x[i], x[i], ss);
    float const inv = rsqrtf(jpu_warp_sum32(ss) * (1.0f / 256.0f) + i_eps);

    float iqw[8];
    jpu_load_vec8(i_q_weight, i_w_f32, lane, iqw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 const r =
          jpu_round_bf16_pair(x[2 * i] * inv * (iqw[2 * i] + i_weight_bias),
                              x[2 * i + 1] * inv *
                                  (iqw[2 * i + 1] + i_weight_bias));
      x[2 * i] = r.x;
      x[2 * i + 1] = r.y;
    }

    float c[8], s[8];
    int64_t const pos = pos_ptr[tok];
    jpu_load_rope8<kIdxRot>(i_rope_ptr, i_rope_stride, pos, i_rope_f32, lane, c,
                            s);
    jpu_apply_partial_rope_inplace<kIdxRot>(x, c, s, lane, i_native_rope);
    uint4 const q_bf16 = jpu_pack_bf16x8(x);
    jpu_unpack_bf16x8(q_bf16, x);

    int64_t const q_off = int64_t(tok) * kIdxPad + head;
    reinterpret_cast<uint2*>(i_q_out + q_off * 256)[lane] =
        jpu_pack_fp8x8(x, 1.0f);
    if (lane == 0) {
      constexpr float kInvSqrtH = (kMode == 0) ? 0.5f : 0.3535533905932738f;
      int64_t const w_in_off = int64_t(tok) * i_w_stride + head;
      float const w_raw =
          i_weights_f32
              ? static_cast<const float*>(i_w_ptr)[w_in_off]
              : __bfloat162float(
                    static_cast<const __ppu_bfloat16*>(i_w_ptr)[w_in_off]);
      i_w_out[q_off] = w_raw * kInvSqrtH;
    }

    if constexpr (kIdxPad > kIdxHeads) {
      int64_t const p_off = int64_t(tok) * kIdxPad + (kIdxHeads + head);
      reinterpret_cast<uint2*>(i_q_out + p_off * 256)[lane] =
          make_uint2(0u, 0u);
      if (lane == 0) i_w_out[p_off] = 0.0f;
    }
    return;
  }

  // =========================================================================
  // Group 2a: Main Q Heads (D=192, rot=64) — 1 CTA per token, zero loops!
  // =========================================================================
  int const bid2 = bid1 - num_idxq_ctas;
  bool const active24 = (lane < 24);
  if (bid2 < tokens) {
    int const tok = bid2;
    const __ppu_bfloat16* qkv_row = m_qkv_ptr + int64_t(tok) * m_qkv_stride;
    __ppu_bfloat16* q_out_row = m_q_out + int64_t(tok) * kMainNQ * 192;

    if constexpr (kMode == 0) {
      // 16 Q heads: 8 warps x 2 heads, issue BOTH uint4 loads up front!
      int const h0 = warp * 2;
      uint4 raw0{}, raw1{};
      if (active24) {
        raw0 = reinterpret_cast<const uint4*>(qkv_row + int64_t(h0) * 192)[lane];
        raw1 = reinterpret_cast<const uint4*>(qkv_row +
                                              int64_t(h0 + 1) * 192)[lane];
      }
      float qw[8];
      if (active24) {
        jpu_load_vec8(m_q_weight, m_w_f32, lane, qw);
#pragma unroll
        for (int i = 0; i < 8; ++i) qw[i] += m_weight_bias;
      }
      float c[8], s[8];
      int64_t const pos = pos_ptr[tok];
      jpu_load_rope8<64>(m_rope_ptr, m_rope_stride, pos, m_rope_f32, lane, c, s);

      uint4 const out0 =
          jpu_norm_rope_main_head(raw0, active24, qw, c, s, m_eps, lane);
      uint4 const out1 =
          jpu_norm_rope_main_head(raw1, active24, qw, c, s, m_eps, lane);
      if (active24) {
        reinterpret_cast<uint4*>(q_out_row + int64_t(h0) * 192)[lane] = out0;
        reinterpret_cast<uint4*>(q_out_row + int64_t(h0 + 1) * 192)[lane] =
            out1;
      }
    } else {
      // 8 Q heads: 8 warps x 1 head.
      uint4 raw0{};
      if (active24) {
        raw0 =
            reinterpret_cast<const uint4*>(qkv_row + int64_t(warp) * 192)[lane];
      }
      float qw[8];
      if (active24) {
        jpu_load_vec8(m_q_weight, m_w_f32, lane, qw);
#pragma unroll
        for (int i = 0; i < 8; ++i) qw[i] += m_weight_bias;
      }
      float c[8], s[8];
      int64_t const pos = pos_ptr[tok];
      jpu_load_rope8<64>(m_rope_ptr, m_rope_stride, pos, m_rope_f32, lane, c, s);
      uint4 const out0 =
          jpu_norm_rope_main_head(raw0, active24, qw, c, s, m_eps, lane);
      if (active24) {
        reinterpret_cast<uint4*>(q_out_row + int64_t(warp) * 192)[lane] = out0;
      }
    }
    return;
  }

  // =========================================================================
  // Group 2b: Main K & V Heads (4 tokens per 8-warp CTA: even=K, odd=V)
  // =========================================================================
  int const kv_cta = bid2 - tokens;
  int const tok = kv_cta * 4 + (warp >> 1);
  if (tok >= tokens) return;
  bool const is_k = ((warp & 1) == 0);
  int64_t const slot = (tok < m_slot_count) ? m_slots_ptr[tok] : int64_t(-1);
  const __ppu_bfloat16* qkv_row = m_qkv_ptr + int64_t(tok) * m_qkv_stride;

  if (is_k) {
    uint4 raw{};
    if (active24) {
      raw = reinterpret_cast<const uint4*>(qkv_row + int64_t(kMainNQ) * 192)[lane];
    }
    float kw[8];
    if (active24) {
      jpu_load_vec8(m_k_weight, m_w_f32, lane, kw);
#pragma unroll
      for (int i = 0; i < 8; ++i) kw[i] += m_weight_bias;
    }
    float c[8], s[8];
    int64_t const pos = pos_ptr[tok];
    jpu_load_rope8<64>(m_rope_ptr, m_rope_stride, pos, m_rope_f32, lane, c, s);
    uint4 const k_packed =
        jpu_norm_rope_main_head(raw, active24, kw, c, s, m_eps, lane);

    if (active24) {
      reinterpret_cast<uint4*>(m_k_out + int64_t(tok) * 192)[lane] = k_packed;
      if (slot >= 0) {
        int64_t page, off_in_page;
        jpu_fast_divmod_slot(slot, block_size, page, off_in_page);
        int64_t const k_off = page * kb_s + off_in_page * kt_s;
        if constexpr (kFp8Kv) {
          float const ks = *k_scale;
          float const inv_k = scale_is_inv ? ks : (1.0f / ks);
          float kf[8];
          jpu_unpack_bf16x8(k_packed, kf);
          reinterpret_cast<uint2*>(static_cast<uint8_t*>(m_key_cache) +
                                   k_off)[lane] = jpu_pack_fp8x8(kf, inv_k);
        } else {
          reinterpret_cast<uint4*>(static_cast<__ppu_bfloat16*>(m_key_cache) +
                                   k_off)[lane] = k_packed;
        }
      }
    }
  } else {
    if (!active24 || slot < 0) return;
    uint4 const v_raw = reinterpret_cast<const uint4*>(
        qkv_row + int64_t(kMainNQ + 1) * 192)[lane];
    int64_t page, off_in_page;
    jpu_fast_divmod_slot(slot, block_size, page, off_in_page);
    int64_t const v_off = page * vb_s + off_in_page * vt_s;
    if constexpr (kFp8Kv) {
      float const vs = *v_scale;
      float const inv_v = scale_is_inv ? vs : (1.0f / vs);
      float vf[8];
      jpu_unpack_bf16x8(v_raw, vf);
      reinterpret_cast<uint2*>(static_cast<uint8_t*>(m_value_cache) +
                               v_off)[lane] = jpu_pack_fp8x8(vf, inv_v);
    } else {
      reinterpret_cast<uint4*>(static_cast<__ppu_bfloat16*>(m_value_cache) +
                               v_off)[lane] = v_raw;
    }
  }
}

void step5_dsa_joint_prepare_update(
    torch::Tensor const& i_q, torch::Tensor const& i_k,
    torch::Tensor const& i_w, torch::Tensor const& i_q_weight,
    torch::Tensor const& i_k_weight, torch::Tensor const& i_k_bias,
    torch::Tensor const& i_rope, torch::Tensor const& positions,
    torch::Tensor& i_q_out, torch::Tensor& i_k_out, torch::Tensor& i_w_out,
    torch::Tensor const& i_z, torch::Tensor const& i_slots,
    torch::Tensor const& query_start_loc, torch::Tensor const& seq_lens,
    torch::Tensor const& ring_base, torch::Tensor& mean, torch::Tensor& ring,
    torch::Tensor const& m_qkv, torch::Tensor const& m_q_weight,
    torch::Tensor const& m_k_weight, torch::Tensor const& m_rope,
    torch::Tensor const& m_slots, torch::Tensor& m_key_cache,
    torch::Tensor& m_value_cache, torch::Tensor& m_q_out,
    torch::Tensor& m_k_out, int64_t m_nq, int64_t ring_capacity, double i_eps,
    double i_weight_bias, bool i_native_rope, double m_eps,
    double m_weight_bias, std::optional<torch::Tensor> const& k_scale,
    std::optional<torch::Tensor> const& v_scale, bool scale_is_inv) {
  int const tokens = static_cast<int>(i_q.size(0));
  int const requests = static_cast<int>(seq_lens.size(0));
  if (tokens <= 0 || requests <= 0) return;

  TORCH_CHECK(i_q.dim() == 2 && (i_q.size(1) % 256) == 0,
              "step5_dsa_joint_prepare_update: i_q must be [tokens, i_heads*256]");
  int const i_heads = static_cast<int>(i_q.size(1) / 256);
  int const i_pad_heads = static_cast<int>(i_q_out.size(2));
  int const i_rotary = static_cast<int>(i_rope.size(1));
  bool const mode0 =
      (m_nq == 16 && i_heads == 4 && i_pad_heads == 8 && i_rotary == 32);
  bool const mode1 =
      (m_nq == 8 && i_heads == 8 && i_pad_heads == 8 && i_rotary == 64);
  TORCH_CHECK(mode0 || mode1,
              "step5_dsa_joint_prepare_update: expected (16,4,8,32) or (8,8,8,64)");
  TORCH_CHECK(i_q.is_cuda() && i_k.is_cuda() && i_w.is_cuda() &&
                  i_q_weight.is_cuda() && i_k_weight.is_cuda() &&
                  i_k_bias.is_cuda() && i_rope.is_cuda() &&
                  positions.is_cuda() && i_q_out.is_cuda() &&
                  i_k_out.is_cuda() && i_w_out.is_cuda() && i_z.is_cuda() &&
                  i_slots.is_cuda() && query_start_loc.is_cuda() &&
                  seq_lens.is_cuda() && ring_base.is_cuda() &&
                  mean.is_cuda() && ring.is_cuda() && m_qkv.is_cuda() &&
                  m_q_weight.is_cuda() && m_k_weight.is_cuda() &&
                  m_rope.is_cuda() && m_slots.is_cuda() &&
                  m_key_cache.is_cuda() && m_value_cache.is_cuda() &&
                  m_q_out.is_cuda() && m_k_out.is_cuda(),
              "step5_dsa_joint_prepare_update: all tensors must be CUDA");
  auto const dev = i_q.device();
  TORCH_CHECK(i_k.device() == dev && i_w.device() == dev &&
                  i_q_weight.device() == dev && i_k_weight.device() == dev &&
                  i_k_bias.device() == dev && i_rope.device() == dev &&
                  positions.device() == dev && i_q_out.device() == dev &&
                  i_k_out.device() == dev && i_w_out.device() == dev &&
                  i_z.device() == dev && i_slots.device() == dev &&
                  query_start_loc.device() == dev && seq_lens.device() == dev &&
                  ring_base.device() == dev && mean.device() == dev &&
                  ring.device() == dev && m_qkv.device() == dev &&
                  m_q_weight.device() == dev && m_k_weight.device() == dev &&
                  m_rope.device() == dev && m_slots.device() == dev &&
                  m_key_cache.device() == dev &&
                  m_value_cache.device() == dev && m_q_out.device() == dev &&
                  m_k_out.device() == dev,
              "step5_dsa_joint_prepare_update: device mismatch");
  TORCH_CHECK(i_q.dim() == 2 && i_q.stride(1) == 1 &&
                  i_q.scalar_type() == torch::kBFloat16 &&
                  (i_q.stride(0) & 7) == 0 &&
                  (reinterpret_cast<uintptr_t>(i_q.data_ptr()) & 15) == 0 &&
                  i_k.dim() == 2 && i_k.size(0) == tokens &&
                  i_k.size(1) == 256 && i_k.stride(1) == 1 &&
                  i_k.scalar_type() == torch::kBFloat16 &&
                  (i_k.stride(0) & 7) == 0 &&
                  (reinterpret_cast<uintptr_t>(i_k.data_ptr()) & 15) == 0 &&
                  i_w.dim() == 2 && i_w.size(0) == tokens &&
                  i_w.size(1) == i_heads && i_w.stride(1) == 1 &&
                  (i_w.scalar_type() == torch::kFloat32 ||
                   i_w.scalar_type() == torch::kBFloat16) &&
                  (i_z.dim() == 2 || i_z.dim() == 3) && i_z.size(0) == tokens &&
                  i_z.size(-1) == 256 && i_z.stride(-1) == 1 &&
                  i_z.scalar_type() == torch::kBFloat16 &&
                  (i_z.stride(0) & 7) == 0 &&
                  (reinterpret_cast<uintptr_t>(i_z.data_ptr()) & 15) == 0,
              "step5_dsa_joint_prepare_update: invalid indexer inputs");
  TORCH_CHECK(i_q_weight.is_contiguous() && i_q_weight.dim() == 1 &&
                  i_q_weight.size(0) == 256 &&
                  i_k_weight.is_contiguous() && i_k_weight.dim() == 1 &&
                  i_k_weight.size(0) == 256 && i_k_bias.is_contiguous() &&
                  i_k_bias.dim() == 1 && i_k_bias.size(0) == 256 &&
                  i_k_weight.scalar_type() == i_q_weight.scalar_type() &&
                  i_k_bias.scalar_type() == i_q_weight.scalar_type() &&
                  (i_q_weight.scalar_type() == torch::kBFloat16 ||
                   i_q_weight.scalar_type() == torch::kFloat32) &&
                  (reinterpret_cast<uintptr_t>(i_q_weight.data_ptr()) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(i_k_weight.data_ptr()) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(i_k_bias.data_ptr()) & 15) == 0 &&
                  i_rope.dim() == 2 && i_rope.stride(1) == 1 &&
                  (i_rope.stride(0) & 7) == 0 &&
                  (reinterpret_cast<uintptr_t>(i_rope.data_ptr()) & 15) == 0 &&
                  (i_rope.scalar_type() == torch::kBFloat16 ||
                   i_rope.scalar_type() == torch::kFloat32),
              "step5_dsa_joint_prepare_update: invalid indexer weights/rope");
  TORCH_CHECK(m_qkv.dim() == 2 && m_qkv.size(0) == tokens &&
                  m_qkv.size(1) == (m_nq + 2) * 192 && m_qkv.stride(1) == 1 &&
                  m_qkv.scalar_type() == torch::kBFloat16 &&
                  (m_qkv.stride(0) & 7) == 0 &&
                  (reinterpret_cast<uintptr_t>(m_qkv.data_ptr()) & 15) == 0 &&
                  m_q_weight.is_contiguous() && m_q_weight.dim() == 1 &&
                  m_q_weight.size(0) == 192 && m_k_weight.is_contiguous() &&
                  m_k_weight.dim() == 1 && m_k_weight.size(0) == 192 &&
                  m_k_weight.scalar_type() == m_q_weight.scalar_type() &&
                  (m_q_weight.scalar_type() == torch::kBFloat16 ||
                   m_q_weight.scalar_type() == torch::kFloat32) &&
                  (reinterpret_cast<uintptr_t>(m_q_weight.data_ptr()) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(m_k_weight.data_ptr()) & 15) == 0 &&
                  m_rope.dim() == 2 && m_rope.size(1) == 64 &&
                  m_rope.stride(1) == 1 && (m_rope.stride(0) & 7) == 0 &&
                  (reinterpret_cast<uintptr_t>(m_rope.data_ptr()) & 15) == 0 &&
                  (m_rope.scalar_type() == torch::kBFloat16 ||
                   m_rope.scalar_type() == torch::kFloat32),
              "step5_dsa_joint_prepare_update: invalid main inputs/weights/rope");
  TORCH_CHECK(positions.is_contiguous() && positions.dim() == 1 &&
                  positions.size(0) == tokens &&
                  positions.scalar_type() == torch::kInt64 &&
                  i_slots.is_contiguous() && i_slots.dim() == 1 &&
                  i_slots.size(0) >= tokens &&
                  i_slots.scalar_type() == torch::kInt64 &&
                  m_slots.is_contiguous() && m_slots.dim() == 1 &&
                  m_slots.size(0) <= tokens &&
                  m_slots.scalar_type() == torch::kInt64 &&
                  query_start_loc.is_contiguous() &&
                  query_start_loc.dim() == 1 &&
                  query_start_loc.size(0) >= requests + 1 &&
                  query_start_loc.scalar_type() == torch::kInt32 &&
                  seq_lens.is_contiguous() && seq_lens.dim() == 1 &&
                  seq_lens.scalar_type() == torch::kInt32 &&
                  ring_base.is_contiguous() && ring_base.dim() == 1 &&
                  ring_base.size(0) >= tokens &&
                  ring_base.scalar_type() == torch::kInt64 && ring_capacity > 0,
              "step5_dsa_joint_prepare_update: invalid metadata tensors");
  TORCH_CHECK(i_q_out.is_contiguous() && i_q_out.dim() == 4 &&
                  i_q_out.size(0) == tokens && i_q_out.size(1) == 1 &&
                  i_q_out.size(3) == 256 &&
                  (i_q_out.scalar_type() == torch::kFloat8_e4m3fn ||
                   i_q_out.scalar_type() == torch::kUInt8) &&
                  (reinterpret_cast<uintptr_t>(i_q_out.data_ptr()) & 7) == 0 &&
                  i_k_out.is_contiguous() && i_k_out.dim() == 3 &&
                  i_k_out.size(0) == tokens && i_k_out.size(1) == 1 &&
                  i_k_out.size(2) == 256 &&
                  i_k_out.scalar_type() == torch::kBFloat16 &&
                  (reinterpret_cast<uintptr_t>(i_k_out.data_ptr()) & 15) == 0 &&
                  i_w_out.is_contiguous() && i_w_out.dim() == 3 &&
                  i_w_out.size(0) == tokens && i_w_out.size(1) == 1 &&
                  i_w_out.size(2) == i_pad_heads &&
                  i_w_out.scalar_type() == torch::kFloat32 &&
                  m_q_out.is_contiguous() && m_q_out.dim() == 2 &&
                  m_q_out.size(0) == tokens && m_q_out.size(1) == m_nq * 192 &&
                  m_q_out.scalar_type() == torch::kBFloat16 &&
                  (reinterpret_cast<uintptr_t>(m_q_out.data_ptr()) & 15) == 0 &&
                  m_k_out.is_contiguous() && m_k_out.dim() == 2 &&
                  m_k_out.size(0) == tokens && m_k_out.size(1) == 192 &&
                  m_k_out.scalar_type() == torch::kBFloat16 &&
                  (reinterpret_cast<uintptr_t>(m_k_out.data_ptr()) & 15) == 0,
              "step5_dsa_joint_prepare_update: invalid output tensors");
  TORCH_CHECK(mean.dim() == 3 && mean.size(2) == 256 && mean.stride(1) == 256 &&
                  mean.stride(2) == 1 && mean.scalar_type() == torch::kUInt8,
              "step5_dsa_joint_prepare_update: invalid mean tensor");
  TORCH_CHECK(ring.dim() == 2 && ring.size(1) == 512 && ring.is_contiguous() &&
                  ring.scalar_type() == torch::kBFloat16 &&
                  ring_capacity >= 8 &&
                  (reinterpret_cast<uintptr_t>(ring.data_ptr()) & 15) == 0,
              "step5_dsa_joint_prepare_update: invalid ring tensor");

  bool const fp8_kv = m_key_cache.scalar_type() != torch::kBFloat16;
  int64_t const kv_align = fp8_kv ? 8 : 16;
  TORCH_CHECK(
      m_key_cache.dim() == 4 && m_value_cache.sizes() == m_key_cache.sizes() &&
          m_key_cache.size(2) == 1 && m_key_cache.size(3) == 192 &&
          m_key_cache.stride(3) == 1 && m_value_cache.stride(3) == 1 &&
          m_key_cache.scalar_type() == m_value_cache.scalar_type() &&
          (!fp8_kv || m_key_cache.scalar_type() == torch::kFloat8_e4m3fn ||
           m_key_cache.scalar_type() == torch::kByte) &&
          (reinterpret_cast<uintptr_t>(m_key_cache.data_ptr()) & (kv_align - 1)) == 0 &&
          (reinterpret_cast<uintptr_t>(m_value_cache.data_ptr()) & (kv_align - 1)) == 0 &&
          (m_key_cache.stride(0) & 7) == 0 && (m_key_cache.stride(1) & 7) == 0 &&
          (m_key_cache.stride(2) & 7) == 0 && (m_value_cache.stride(0) & 7) == 0 &&
          (m_value_cache.stride(1) & 7) == 0 && (m_value_cache.stride(2) & 7) == 0,
      "step5_dsa_joint_prepare_update: invalid kv cache geometry or alignment");
  bool const i_w_f32 = i_q_weight.scalar_type() == torch::kFloat32;
  bool const i_weights_f32 = i_w.scalar_type() == torch::kFloat32;
  bool const i_rope_f32 = i_rope.scalar_type() == torch::kFloat32;
  bool const m_w_f32 = m_q_weight.scalar_type() == torch::kFloat32;
  bool const m_rope_f32 = m_rope.scalar_type() == torch::kFloat32;

  int const block_size = static_cast<int>(m_key_cache.size(1));
  TORCH_CHECK(block_size == static_cast<int>(mean.size(1) * 8),
              "step5_dsa_joint_prepare_update: mean/kv block_size mismatch");
  if (fp8_kv) {
    TORCH_CHECK(k_scale.has_value() && v_scale.has_value() &&
                    k_scale->is_cuda() && v_scale->is_cuda() &&
                    k_scale->device() == dev && v_scale->device() == dev &&
                    k_scale->numel() >= 1 && v_scale->numel() >= 1 &&
                    k_scale->scalar_type() == torch::kFloat32 &&
                    v_scale->scalar_type() == torch::kFloat32,
                "step5_dsa_joint_prepare_update: FP8 KV requires FP32 scales");
  }

  int const num_idxq_ctas = mode0 ? ((tokens + 1) / 2) : tokens;
  int const num_main_kv_ctas = (tokens + 3) / 4;
  int const total_ctas = requests + num_idxq_ctas + tokens + num_main_kv_ctas;

  c10::cuda::CUDAGuard guard(i_q.device());
  auto stream = get_current_cuda_stream(i_q.device().index());
  float const* ks_ptr = fp8_kv ? k_scale->data_ptr<float>() : nullptr;
  float const* vs_ptr = fp8_kv ? v_scale->data_ptr<float>() : nullptr;

#define LAUNCH_JPU(FPKV, MODE)                                                 \
  step5_dsa_joint_prepare_update_kernel<FPKV, MODE>                            \
      <<<total_ctas, 256, 0, stream>>>(                                        \
          reinterpret_cast<const __ppu_bfloat16*>(i_q.data_ptr()),             \
          reinterpret_cast<const __ppu_bfloat16*>(i_k.data_ptr()),             \
          i_w.data_ptr(), i_q_weight.data_ptr(), i_k_weight.data_ptr(),        \
          i_k_bias.data_ptr(), i_rope.data_ptr(),                              \
          positions.data_ptr<int64_t>(),                                       \
          static_cast<uint8_t*>(i_q_out.data_ptr()),                           \
          reinterpret_cast<__ppu_bfloat16*>(i_k_out.data_ptr()),               \
          i_w_out.data_ptr<float>(),                                           \
          reinterpret_cast<const __ppu_bfloat16*>(i_z.data_ptr()),             \
          i_slots.data_ptr<int64_t>(), query_start_loc.data_ptr<int32_t>(),    \
          seq_lens.data_ptr<int32_t>(), ring_base.data_ptr<int64_t>(),         \
          mean.data_ptr<uint8_t>(),                                            \
          reinterpret_cast<__ppu_bfloat16*>(ring.data_ptr()),                  \
          reinterpret_cast<const __ppu_bfloat16*>(m_qkv.data_ptr()),           \
          m_q_weight.data_ptr(), m_k_weight.data_ptr(), m_rope.data_ptr(),     \
          m_slots.data_ptr<int64_t>(), m_key_cache.data_ptr(),                 \
          m_value_cache.data_ptr(),                                            \
          reinterpret_cast<__ppu_bfloat16*>(m_q_out.data_ptr()),               \
          reinterpret_cast<__ppu_bfloat16*>(m_k_out.data_ptr()),               \
          i_q.stride(0), i_k.stride(0), i_w.stride(0), i_z.stride(0),          \
          i_rope.stride(0), mean.stride(0), m_qkv.stride(0), m_rope.stride(0), \
          m_key_cache.stride(0), m_key_cache.stride(1), m_key_cache.stride(2), \
          m_value_cache.stride(0), m_value_cache.stride(1),                    \
          m_value_cache.stride(2), requests, tokens,                           \
          static_cast<int>(m_slots.numel()), static_cast<int>(ring_capacity),  \
          block_size, num_idxq_ctas, static_cast<float>(i_eps),                \
          static_cast<float>(i_weight_bias), static_cast<float>(m_eps),        \
          static_cast<float>(m_weight_bias), i_w_f32, i_weights_f32,           \
          i_rope_f32, i_native_rope, m_w_f32, m_rope_f32, ks_ptr, vs_ptr,      \
          scale_is_inv)

  if (!fp8_kv) {
    if (mode0) {
      LAUNCH_JPU(false, 0);
    } else {
      LAUNCH_JPU(false, 1);
    }
  } else {
    if (mode0) {
      LAUNCH_JPU(true, 0);
    } else {
      LAUNCH_JPU(true, 1);
    }
  }
#undef LAUNCH_JPU
  hggcError_t const error = hggcGetLastError();
  TORCH_CHECK(error == hggcSuccess,
              "Step5 DSA joint_prepare_update launch failed: ",
              hggcGetErrorString(error));
}

}  // namespace step5_dsa_decode_fused
