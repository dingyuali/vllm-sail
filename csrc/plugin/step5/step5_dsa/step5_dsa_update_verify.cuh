// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Native HGGC 8-warp parallel CSA summary update for Step-5 MTP verify.
// Replaces the serial 4-token Triton _update_verify kernel:
// - 8 warps (256 threads), 1 warp per row with 128-bit uint4 vectorized
//   loads/stores (8 BF16 elements per thread).
// - All new tokens write Ring in parallel, and for closing requests (~50%)
//   all older rows of the 8-token region are loaded in a single parallel
//   memory wave (2 __syncthreads() total vs 8 serial barriers in Triton).
// - Falls back to exact sequential replay for count > 8.
#pragma once

#include <c10/cuda/CUDAGuard.h>
#include <hggc_bf16.h>
#include <hggc_runtime.h>
#include <torch/all.h>

#include <cmath>
#include <cstdint>

#include "common.h"

namespace step5_dsa_decode_fused {

__device__ __forceinline__ float uv_max_nan(float a, float b) {
  return (isnan(a) || isnan(b)) ? NAN : fmaxf(a, b);
}

__device__ __forceinline__ uint8_t uv_bf16_to_e4m3_fn(__ppu_bfloat16 bf) {
  float const x = __bfloat162float(bf);
  if (isnan(x)) return 0x7Fu;
  uint32_t const raw = __float_as_uint(x);
  uint32_t const sign = (raw >> 24) & 0x80u;
  float mag = fabsf(x);
  if (mag > 448.0f) mag = 448.0f;
  uint32_t const bits = __float_as_uint(mag);
  uint32_t const code =
      (mag < 0.015625f)
          ? static_cast<uint32_t>(rintf(mag * 512.0f))
          : (((bits + 0x7FFFFu + ((bits >> 20) & 1u)) >> 20) - (120u << 3));
  return static_cast<uint8_t>(code | sign);
}

__device__ __forceinline__ float uv_warp_max32(float v) {
#pragma unroll
  for (int s = 16; s >= 1; s >>= 1) {
    v = uv_max_nan(v, __shfl_xor_sync(0xffffffffu, v, s));
  }
  return v;
}

__device__ __forceinline__ float uv_block_max256(float v, int lane, int warp,
                                                 float* sh_rmax) {
  v = uv_warp_max32(v);
  if (lane == 0) sh_rmax[warp] = v;
  __syncthreads();
  float m = sh_rmax[0];
#pragma unroll
  for (int w = 1; w < 8; ++w) m = uv_max_nan(m, sh_rmax[w]);
  __syncthreads();
  return m;
}

__global__ __launch_bounds__(256, 2) void step5_dsa_update_verify_kernel(
    const __ppu_bfloat16* __restrict__ key_ptr,
    const __ppu_bfloat16* __restrict__ z_ptr,
    const int64_t* __restrict__ slots_ptr,
    const int32_t* __restrict__ qstart_ptr,
    const int32_t* __restrict__ seqlens_ptr,
    const int64_t* __restrict__ ringbase_ptr, uint8_t* __restrict__ mean_ptr,
    __ppu_bfloat16* __restrict__ ring_ptr, int64_t key_row_stride,
    int64_t z_row_stride, int ring_capacity, int64_t mean_block,
    int block_size) {
  __shared__ uint4 sh_k[8][32];
  __shared__ uint4 sh_z[8][32];
  __shared__ float sh_rmax[8];

  int const req = blockIdx.x;
  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;  // 0..7 (1 warp per row)

  int const start = qstart_ptr[req];
  int const end = qstart_ptr[req + 1];
  int const count = end - start;
  if (count <= 0) return;

  int64_t const base = ringbase_ptr[start];
  if (base < 0) return;
  int const seq = seqlens_ptr[req];
  int const first_pos = seq - count;

  // Fast path: count <= 8 (standard MTP verify, e.g. MTP=3 -> count=4).
  // At most one 8-token region can close in [first_pos, seq - 1].
  if (count <= 8) {
    int close_pos = -1;
    int64_t close_slot = -1;
    int const cand_close_pos = (first_pos & ~7) + 7;
    if (cand_close_pos < seq && cand_close_pos >= 7) {
      int const c_idx = cand_close_pos - first_pos;
      int64_t const c_slot = slots_ptr[start + c_idx];
      if (c_slot >= 0) {
        close_pos = cand_close_pos;
        close_slot = c_slot;
      }
    }

    // Step 1: Load new tokens into registers (and stage rows <= close_pos into
    // TSM). Defer writing to Ring until after older Ring rows are read so
    // wrap-around at ring_capacity == 8 never clobbers [close_pos - 7 ..].
    uint4 kv_reg{};
    uint4 zv_reg{};
    int64_t ring_write_off = -1;
    if (warp < count) {
      int const row = start + warp;
      int64_t const slot = slots_ptr[row];
      if (slot >= 0) {
        int const pos = first_pos + warp;
        kv_reg = reinterpret_cast<const uint4*>(
            key_ptr + int64_t(row) * key_row_stride)[lane];
        zv_reg = reinterpret_cast<const uint4*>(
            z_ptr + int64_t(row) * z_row_stride)[lane];
        ring_write_off = (base + (pos % ring_capacity)) * 512;
        if (close_pos >= 0 && pos >= close_pos - 7 && pos <= close_pos) {
          int const r8 = pos - (close_pos - 7);
          sh_k[r8][lane] = kv_reg;
          sh_z[r8][lane] = zv_reg;
        }
      }
    }

    if (close_pos < 0) {
      if (ring_write_off >= 0) {
        reinterpret_cast<uint4*>(ring_ptr + ring_write_off)[lane] = kv_reg;
        reinterpret_cast<uint4*>(ring_ptr + ring_write_off + 256)[lane] = zv_reg;
      }
      return;
    }

    // Step 2: Parallel Ring reads for rows not staged in Step 1 (older rows
    // before first_pos, or inactive slots with slot < 0 that keep Ring data).
    int const p = (close_pos - 7) + warp;
    if (p < first_pos || slots_ptr[start + (p - first_pos)] < 0) {
      int64_t const ring_off = (base + (p % ring_capacity)) * 512;
      sh_k[warp][lane] = reinterpret_cast<const uint4*>(ring_ptr + ring_off)[lane];
      sh_z[warp][lane] =
          reinterpret_cast<const uint4*>(ring_ptr + ring_off + 256)[lane];
    }
    __syncthreads();

    // All old Ring rows are now safely in TSM; commit new tokens to Ring.
    if (ring_write_off >= 0) {
      reinterpret_cast<uint4*>(ring_ptr + ring_write_off)[lane] = kv_reg;
      reinterpret_cast<uint4*>(ring_ptr + ring_write_off + 256)[lane] = zv_reg;
    }

    // Parallel per-row max across all 8 warps.
    {
      uint4 const zv = sh_z[warp][lane];
      __ppu_bfloat162 const* zp = reinterpret_cast<const __ppu_bfloat162*>(&zv);
      float2 const f0 = __bfloat1622float2(zp[0]);
      float2 const f1 = __bfloat1622float2(zp[1]);
      float2 const f2 = __bfloat1622float2(zp[2]);
      float2 const f3 = __bfloat1622float2(zp[3]);
      float const lm =
          uv_max_nan(uv_max_nan(uv_max_nan(f0.x, f0.y), uv_max_nan(f1.x, f1.y)),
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
      float const kf =
          __bfloat162float(reinterpret_cast<const __ppu_bfloat16*>(sh_k[r])[tid]);
      float const zf =
          __bfloat162float(reinterpret_cast<const __ppu_bfloat16*>(sh_z[r])[tid]);
      float const w = __expf(zf - gmax);
      num += w * kf;
      den += w;
    }

    __ppu_bfloat16 const s_bf16 =
        __float2bfloat16_rn(__fdiv_rn(num, uv_max_nan(den, 1e-20f)));
    int64_t const addr = (close_slot / block_size) * mean_block +
                         ((close_slot % block_size) / 8) * 256;
    mean_ptr[addr + tid] = uv_bf16_to_e4m3_fn(s_bf16);
    return;
  }

  // General fallback for count > 8 (may close multiple regions in one request).
  for (int r = 0; r < count; ++r) {
    int const row = start + r;
    int64_t const slot = slots_ptr[row];
    if (slot >= 0) {
      int const pos = first_pos + r;
      int64_t const ring_off = (base + (pos % ring_capacity)) * 512;
      ring_ptr[ring_off + tid] = key_ptr[int64_t(row) * key_row_stride + tid];
      ring_ptr[ring_off + 256 + tid] = z_ptr[int64_t(row) * z_row_stride + tid];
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
        int64_t const addr =
            (slot / block_size) * mean_block + ((slot % block_size) / 8) * 256;
        mean_ptr[addr + tid] = uv_bf16_to_e4m3_fn(s_bf16);
      }
    }
    __syncthreads();
  }
}

void step5_dsa_update_verify(torch::Tensor const& key, torch::Tensor const& z,
                             torch::Tensor const& slots,
                             torch::Tensor const& query_start_loc,
                             torch::Tensor const& seq_lens,
                             torch::Tensor const& ring_base,
                             torch::Tensor& mean, torch::Tensor& ring,
                             int64_t ring_capacity) {
  TORCH_CHECK(key.is_cuda() && z.is_cuda() && slots.is_cuda() &&
                  query_start_loc.is_cuda() && seq_lens.is_cuda() &&
                  ring_base.is_cuda() && mean.is_cuda() && ring.is_cuda(),
              "step5_dsa_update_verify requires PPU/CUDA tensors");
  TORCH_CHECK(key.scalar_type() == torch::kBFloat16 &&
                  z.scalar_type() == torch::kBFloat16 &&
                  ring.scalar_type() == torch::kBFloat16 &&
                  mean.scalar_type() == torch::kUInt8,
              "step5_dsa_update_verify expects BF16 key/z/ring and uint8 mean");
  TORCH_CHECK(key.dim() == 3 && z.dim() == 3 && key.size(2) == 256 &&
                  z.size(2) == 256 && key.stride(2) == 1 && z.stride(2) == 1 &&
                  (key.stride(0) & 7) == 0 && (z.stride(0) & 7) == 0,
              "key/z must be [rows, 1, 256] BF16 with 16B-aligned row stride");
  TORCH_CHECK(mean.dim() == 3 && mean.size(2) == 256 && mean.stride(1) == 256 &&
                  mean.stride(2) == 1,
              "mean must be [blocks, rpb, 256] uint8");
  TORCH_CHECK(ring.dim() == 2 && ring.size(1) == 512 && ring.is_contiguous(),
              "ring must be contiguous [rows, 512] BF16");
  TORCH_CHECK(slots.scalar_type() == torch::kInt64 && slots.is_contiguous() &&
                  ring_base.scalar_type() == torch::kInt64 &&
                  ring_base.is_contiguous() &&
                  query_start_loc.scalar_type() == torch::kInt32 &&
                  query_start_loc.is_contiguous() &&
                  seq_lens.scalar_type() == torch::kInt32 &&
                  seq_lens.is_contiguous() && ring_capacity > 0,
              "invalid metadata tensors for step5_dsa_update_verify");

  int const requests = static_cast<int>(seq_lens.size(0));
  if (requests <= 0) return;

  c10::cuda::CUDAGuard guard(key.device());
  auto stream = get_current_cuda_stream(key.device().index());
  int const block_size = static_cast<int>(mean.size(1) * 8);
  step5_dsa_update_verify_kernel<<<requests, 256, 0, stream>>>(
      reinterpret_cast<const __ppu_bfloat16*>(key.data_ptr()),
      reinterpret_cast<const __ppu_bfloat16*>(z.data_ptr()),
      slots.data_ptr<int64_t>(), query_start_loc.data_ptr<int32_t>(),
      seq_lens.data_ptr<int32_t>(), ring_base.data_ptr<int64_t>(),
      mean.data_ptr<uint8_t>(),
      reinterpret_cast<__ppu_bfloat16*>(ring.data_ptr()), key.stride(0),
      z.stride(0), static_cast<int>(ring_capacity), mean.stride(0), block_size);
  hggcError_t const error = hggcGetLastError();
  TORCH_CHECK(error == hggcSuccess,
              "Step5 DSA update_verify launch failed: ",
              hggcGetErrorString(error));
}

}  // namespace step5_dsa_decode_fused
