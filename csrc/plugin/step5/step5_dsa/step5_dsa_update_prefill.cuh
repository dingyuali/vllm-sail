// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Native HGGC CSA prefill summary update & tail-ring writer for Step-5 on M890.
// Replaces Triton _update_prefill + _write_ring:
// - meta_rows <= 8192: 8-warp parallel CTA per 8 rows (all 8 rows loaded in 1
//   parallel uint4 memory wave into 8 KB TSM, 8 __expf/thread).
// - meta_rows > 8192: zero-SMEM 1-warp-per-8-rows (4 warps/CTA, 32-lane warp
//   online softmax, 64-bit coalesced FP8 store) to maximize SM throughput.
// - Back-to-back warp-ballot write_ring kernel inside the same C++ op preserves
//   strict Ring read-before-write ordering for long chunks with both open head
//   and open tail.
#pragma once

#include <c10/cuda/CUDAGuard.h>
#include <hggc_bf16.h>
#include <hggc_runtime.h>
#include <torch/all.h>

#include <cmath>
#include <cstdint>

#include "common.h"
#include "step5_dsa_update_verify.cuh"

namespace step5_dsa_decode_fused {
namespace update_prefill_detail {

__device__ __forceinline__ void accumulate_row_8(float num[8], float den[8],
                                                 float& mx, uint4 kv,
                                                 uint4 zv) {
  __ppu_bfloat162 const* kp = reinterpret_cast<__ppu_bfloat162 const*>(&kv);
  __ppu_bfloat162 const* zp = reinterpret_cast<__ppu_bfloat162 const*>(&zv);
  float kf[8];
  float zf[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 const k2 = __bfloat1622float2(kp[i]);
    float2 const z2 = __bfloat1622float2(zp[i]);
    kf[2 * i] = k2.x;
    kf[2 * i + 1] = k2.y;
    zf[2 * i] = z2.x;
    zf[2 * i + 1] = z2.y;
  }
  float const lm = uv_max_nan(
      uv_max_nan(uv_max_nan(zf[0], zf[1]), uv_max_nan(zf[2], zf[3])),
      uv_max_nan(uv_max_nan(zf[4], zf[5]), uv_max_nan(zf[6], zf[7])));
  float const rmax = uv_warp_max32(lm);
  float const umax = uv_max_nan(mx, rmax);
  float const exp_delta = (mx > -INFINITY) ? __expf(mx - umax) : 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float const sc = (den[j] > 0.0f) ? exp_delta : 0.0f;
    float const w = __expf(zf[j] - umax);
    num[j] = __fadd_rn(__fmul_rn(num[j], sc), __fmul_rn(w, kf[j]));
    den[j] = __fadd_rn(__fmul_rn(den[j], sc), w);
  }
  mx = umax;
}

template <typename PosT>
__global__ __launch_bounds__(128) void step5_dsa_update_prefill_1w_kernel(
    const __ppu_bfloat16* __restrict__ key_ptr,
    const __ppu_bfloat16* __restrict__ z_ptr,
    const int64_t* __restrict__ metadata_ptr,
    const PosT* __restrict__ positions_ptr,
    const int64_t* __restrict__ ringbase_ptr, uint8_t* __restrict__ mean_ptr,
    const __ppu_bfloat16* __restrict__ ring_ptr, int64_t meta_rows,
    int64_t pos_stride, int64_t key_row_stride, int64_t z_row_stride,
    int ring_capacity, int64_t mean_block, int regions_per_block) {
  int const warp_global = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  int const lane = threadIdx.x & 31;
  int64_t const row_base = static_cast<int64_t>(warp_global) * 8;
  if (row_base >= meta_rows) return;

  bool is_closing = false;
  if (lane < 8 && (row_base + lane) < meta_rows) {
    const int64_t* m = metadata_ptr + (row_base + lane) * 10;
    if (__ldg(m) >= 0 && __ldg(m + 9) >= 0) {
      is_closing = true;
    }
  }
  uint32_t mask = __ballot_sync(0xffffffffu, is_closing);
  while (mask != 0u) {
    int const bit = __ffs(static_cast<int>(mask)) - 1;
    mask &= mask - 1u;
    int64_t const idx = row_base + bit;
    const int64_t* m = metadata_ptr + idx * 10;
    int64_t const region = __ldg(m);
    int64_t const first = __ldg(m + 1);

    float num[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float den[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float mx = -INFINITY;

    if (first > 0 && first < 8) {
      int64_t const head = __ldg(m + 2 + first);
      int64_t const pos =
          static_cast<int64_t>(__ldg(positions_ptr + head * pos_stride));
      int64_t const base = __ldg(ringbase_ptr + head);
      for (int64_t p = pos - first; p < pos; ++p) {
        int64_t mod = p % ring_capacity;
        if (mod < 0) mod += ring_capacity;
        int64_t const ring_off = (base + mod) * 512;
        uint4 const kv = reinterpret_cast<const uint4*>(ring_ptr + ring_off)[lane];
        uint4 const zv =
            reinterpret_cast<const uint4*>(ring_ptr + ring_off + 256)[lane];
        accumulate_row_8(num, den, mx, kv, zv);
      }
    }

    for (int offset = 0; offset < 8; ++offset) {
      int64_t const row = __ldg(m + 2 + offset);
      if (row >= 0) {
        uint4 const kv =
            reinterpret_cast<const uint4*>(key_ptr + row * key_row_stride)[lane];
        uint4 const zv =
            reinterpret_cast<const uint4*>(z_ptr + row * z_row_stride)[lane];
        accumulate_row_8(num, den, mx, kv, zv);
      }
    }

    uint64_t packed8 = 0ull;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      __ppu_bfloat16 const s_bf16 =
          __float2bfloat16_rn(__fdiv_rn(num[j], uv_max_nan(den[j], 1e-20f)));
      packed8 |= static_cast<uint64_t>(uv_bf16_to_e4m3_fn(s_bf16)) << (j * 8);
    }
    int64_t const blk = region / regions_per_block;
    int64_t const sub = region - blk * regions_per_block;
    int64_t const addr = blk * mean_block + sub * 256;
    reinterpret_cast<uint64_t*>(mean_ptr + addr)[lane] = packed8;
  }
}

template <typename PosT>
__global__ __launch_bounds__(256, 2) void step5_dsa_update_prefill_8w_kernel(
    const __ppu_bfloat16* __restrict__ key_ptr,
    const __ppu_bfloat16* __restrict__ z_ptr,
    const int64_t* __restrict__ metadata_ptr,
    const PosT* __restrict__ positions_ptr,
    const int64_t* __restrict__ ringbase_ptr, uint8_t* __restrict__ mean_ptr,
    const __ppu_bfloat16* __restrict__ ring_ptr, int64_t meta_rows,
    int64_t pos_stride, int64_t key_row_stride, int64_t z_row_stride,
    int ring_capacity, int64_t mean_block, int regions_per_block) {
  __shared__ uint4 sh_k[8][32];
  __shared__ uint4 sh_z[8][32];
  __shared__ float sh_rmax[8];
  __shared__ uint8_t sh_valid[8];

  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;
  int64_t const row_base = static_cast<int64_t>(blockIdx.x) * 8;
  if (row_base >= meta_rows) return;

  bool is_closing = false;
  if (lane < 8 && (row_base + lane) < meta_rows) {
    const int64_t* m = metadata_ptr + (row_base + lane) * 10;
    if (__ldg(m) >= 0 && __ldg(m + 9) >= 0) {
      is_closing = true;
    }
  }
  uint32_t mask = __ballot_sync(0xffffffffu, is_closing);
  while (mask != 0u) {
    int const bit = __ffs(static_cast<int>(mask)) - 1;
    mask &= mask - 1u;
    int64_t const idx = row_base + bit;
    const int64_t* m = metadata_ptr + idx * 10;
    int64_t const region = __ldg(m);
    int64_t const first = __ldg(m + 1);

    bool valid = false;
    uint4 kv_reg{};
    uint4 zv_reg{};
    if (first < 8 && warp < first) {
      int64_t const head = __ldg(m + 2 + first);
      int64_t const pos =
          static_cast<int64_t>(__ldg(positions_ptr + head * pos_stride));
      int64_t const base = __ldg(ringbase_ptr + head);
      int64_t p = pos - first + warp;
      int64_t mod = p % ring_capacity;
      if (mod < 0) mod += ring_capacity;
      int64_t const ring_off = (base + mod) * 512;
      kv_reg = reinterpret_cast<const uint4*>(ring_ptr + ring_off)[lane];
      zv_reg = reinterpret_cast<const uint4*>(ring_ptr + ring_off + 256)[lane];
      valid = true;
    } else {
      int64_t const row = __ldg(m + 2 + warp);
      if (row >= 0) {
        kv_reg =
            reinterpret_cast<const uint4*>(key_ptr + row * key_row_stride)[lane];
        zv_reg =
            reinterpret_cast<const uint4*>(z_ptr + row * z_row_stride)[lane];
        valid = true;
      }
    }

    float rmax = -INFINITY;
    if (valid) {
      sh_k[warp][lane] = kv_reg;
      sh_z[warp][lane] = zv_reg;
      __ppu_bfloat162 const* zp =
          reinterpret_cast<__ppu_bfloat162 const*>(&zv_reg);
      float2 const f0 = __bfloat1622float2(zp[0]);
      float2 const f1 = __bfloat1622float2(zp[1]);
      float2 const f2 = __bfloat1622float2(zp[2]);
      float2 const f3 = __bfloat1622float2(zp[3]);
      float const lm =
          uv_max_nan(uv_max_nan(uv_max_nan(f0.x, f0.y), uv_max_nan(f1.x, f1.y)),
                     uv_max_nan(uv_max_nan(f2.x, f2.y), uv_max_nan(f3.x, f3.y)));
      rmax = uv_warp_max32(lm);
    }
    if (lane == 0) {
      sh_rmax[warp] = rmax;
      sh_valid[warp] = valid ? 1u : 0u;
    }
    __syncthreads();

    float gmax = -INFINITY;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (sh_valid[r]) gmax = uv_max_nan(gmax, sh_rmax[r]);
    }

    float num = 0.0f;
    float den = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (sh_valid[r]) {
        float const kf = __bfloat162float(
            reinterpret_cast<const __ppu_bfloat16*>(sh_k[r])[tid]);
        float const zf = __bfloat162float(
            reinterpret_cast<const __ppu_bfloat16*>(sh_z[r])[tid]);
        float const w = __expf(zf - gmax);
        num = __fadd_rn(num, __fmul_rn(w, kf));
        den = __fadd_rn(den, w);
      }
    }

    __ppu_bfloat16 const s_bf16 =
        __float2bfloat16_rn(__fdiv_rn(num, uv_max_nan(den, 1e-20f)));
    int64_t const blk = region / regions_per_block;
    int64_t const sub = region - blk * regions_per_block;
    int64_t const addr = blk * mean_block + sub * 256;
    mean_ptr[addr + tid] = uv_bf16_to_e4m3_fn(s_bf16);

    if (mask != 0u) __syncthreads();
  }
}

__global__ __launch_bounds__(128) void step5_dsa_write_ring_kernel(
    const __ppu_bfloat16* __restrict__ key_ptr,
    const __ppu_bfloat16* __restrict__ z_ptr,
    const int64_t* __restrict__ ring_slots_ptr,
    __ppu_bfloat16* __restrict__ ring_ptr, int64_t ring_rows,
    int64_t key_row_stride, int64_t z_row_stride) {
  int const warp_global = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  int const lane = threadIdx.x & 31;
  int64_t const row_base = static_cast<int64_t>(warp_global) * 32;
  if (row_base >= ring_rows) return;

  int64_t const scan_row = row_base + lane;
  int64_t const slot =
      (scan_row < ring_rows) ? __ldg(ring_slots_ptr + scan_row) : -1;
  uint32_t mask = __ballot_sync(0xffffffffu, slot >= 0);
  while (mask != 0u) {
    int const bit = __ffs(static_cast<int>(mask)) - 1;
    mask &= mask - 1u;
    int64_t const r = row_base + bit;
    int64_t const s = __shfl_sync(0xffffffffu, slot, bit);
    uint4 const kv =
        reinterpret_cast<const uint4*>(key_ptr + r * key_row_stride)[lane];
    uint4 const zv =
        reinterpret_cast<const uint4*>(z_ptr + r * z_row_stride)[lane];
    reinterpret_cast<uint4*>(ring_ptr + s * 512)[lane] = kv;
    reinterpret_cast<uint4*>(ring_ptr + s * 512 + 256)[lane] = zv;
  }
}

template <typename PosT>
void dispatch_update_prefill(const __ppu_bfloat16* k_ptr,
                             const __ppu_bfloat16* z_ptr,
                             const int64_t* meta_ptr, const PosT* pos_ptr,
                             const int64_t* rbase_ptr, uint8_t* mean_ptr,
                             const __ppu_bfloat16* ring_ptr, int64_t meta_rows,
                             int64_t pos_stride, int64_t k_stride,
                             int64_t z_stride, int ring_capacity,
                             int64_t mean_block, int rpb,
                             hggcStream_t stream) {
  if (meta_rows <= 8192) {
    int const grid = static_cast<int>((meta_rows + 7) / 8);
    step5_dsa_update_prefill_8w_kernel<PosT><<<grid, 256, 0, stream>>>(
        k_ptr, z_ptr, meta_ptr, pos_ptr, rbase_ptr, mean_ptr, ring_ptr,
        meta_rows, pos_stride, k_stride, z_stride, ring_capacity, mean_block,
        rpb);
  } else {
    int const grid = static_cast<int>((meta_rows + 31) / 32);
    step5_dsa_update_prefill_1w_kernel<PosT><<<grid, 128, 0, stream>>>(
        k_ptr, z_ptr, meta_ptr, pos_ptr, rbase_ptr, mean_ptr, ring_ptr,
        meta_rows, pos_stride, k_stride, z_stride, ring_capacity, mean_block,
        rpb);
  }
}

}  // namespace update_prefill_detail

void step5_dsa_update_prefill(torch::Tensor const& key, torch::Tensor const& z,
                              torch::Tensor const& metadata,
                              torch::Tensor const& positions,
                              torch::Tensor const& ring_base,
                              torch::Tensor const& ring_slots,
                              torch::Tensor& mean, torch::Tensor& ring,
                              int64_t ring_capacity) {
  step5_dsa::check_devices(
      key, {z, metadata, positions, ring_base, ring_slots, mean, ring});
  step5_dsa::check_output(mean, {key, z, metadata, positions, ring_base, ring_slots});
  step5_dsa::check_output(ring, {key, z, metadata, positions, ring_base, ring_slots});
  at::assert_no_overlap(mean, ring);
  TORCH_CHECK(key.scalar_type() == torch::kBFloat16 &&
                  z.scalar_type() == torch::kBFloat16 &&
                  ring.scalar_type() == torch::kBFloat16 &&
                  mean.scalar_type() == torch::kUInt8,
              "step5_dsa_update_prefill expects BF16 key/z/ring and uint8 mean");
  TORCH_CHECK(key.dim() == 3 && z.dim() == 3 && key.size(1) == 1 &&
                  z.size(1) == 1 && key.size(2) == 256 && z.size(2) == 256 &&
                  key.stride(0) >= 0 && z.stride(0) >= 0 &&
                  key.stride(2) == 1 && z.stride(2) == 1 &&
                  (key.stride(0) & 7) == 0 && (z.stride(0) & 7) == 0 &&
                  (reinterpret_cast<uintptr_t>(key.data_ptr()) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(z.data_ptr()) & 15) == 0,
              "key/z must be 16B-aligned [rows, 1, 256] BF16");
  TORCH_CHECK(mean.dim() == 3 && mean.size(1) > 0 && mean.size(2) == 256 &&
                  mean.stride(0) >= 0 && mean.stride(1) == 256 &&
                  mean.stride(2) == 1 && (mean.stride(0) & 7) == 0 &&
                  (reinterpret_cast<uintptr_t>(mean.data_ptr()) & 7) == 0,
              "mean must be 8B-aligned [blocks, rpb, 256] uint8");
  TORCH_CHECK(ring.dim() == 2 && ring.size(1) == 512 && ring.is_contiguous() &&
                  (reinterpret_cast<uintptr_t>(ring.data_ptr()) & 15) == 0,
              "ring must be 16B-aligned contiguous [rows, 512] BF16");
  TORCH_CHECK(metadata.dim() == 2 && metadata.size(1) == 10 &&
                  metadata.scalar_type() == torch::kInt64 &&
                  metadata.is_contiguous() && positions.dim() == 1 &&
                  positions.stride(0) >= 0 &&
                  (positions.scalar_type() == torch::kInt64 ||
                   positions.scalar_type() == torch::kInt32) &&
                  ring_base.dim() == 1 &&
                  ring_base.scalar_type() == torch::kInt64 &&
                  ring_base.is_contiguous() && ring_slots.dim() == 1 &&
                  ring_slots.scalar_type() == torch::kInt64 &&
                  ring_slots.is_contiguous() && ring_capacity > 0 &&
                  ring_capacity <= std::numeric_limits<int>::max(),
              "invalid metadata tensors for step5_dsa_update_prefill");

  int64_t const meta_rows = metadata.size(0);
  int64_t const ring_rows = ring_slots.size(0);
  if (meta_rows <= 0 && ring_rows <= 0) return;
  step5_dsa::check_int32(
      {mean.size(1), ring_capacity, (meta_rows + 31) / 32, (ring_rows + 127) / 128});

  c10::cuda::CUDAGuard guard(key.device());
  auto stream = get_current_cuda_stream(key.device().index());
  auto const* k_ptr = reinterpret_cast<const __ppu_bfloat16*>(key.data_ptr());
  auto const* z_ptr = reinterpret_cast<const __ppu_bfloat16*>(z.data_ptr());
  auto* r_ptr = reinterpret_cast<__ppu_bfloat16*>(ring.data_ptr());
  int const rpb = static_cast<int>(mean.size(1));

  if (meta_rows > 0) {
    if (positions.scalar_type() == torch::kInt64) {
      update_prefill_detail::dispatch_update_prefill<int64_t>(
          k_ptr, z_ptr, metadata.data_ptr<int64_t>(),
          positions.data_ptr<int64_t>(), ring_base.data_ptr<int64_t>(),
          mean.data_ptr<uint8_t>(), r_ptr, meta_rows, positions.stride(0),
          key.stride(0), z.stride(0), static_cast<int>(ring_capacity),
          mean.stride(0), rpb, stream);
    } else {
      update_prefill_detail::dispatch_update_prefill<int32_t>(
          k_ptr, z_ptr, metadata.data_ptr<int64_t>(),
          positions.data_ptr<int32_t>(), ring_base.data_ptr<int64_t>(),
          mean.data_ptr<uint8_t>(), r_ptr, meta_rows, positions.stride(0),
          key.stride(0), z.stride(0), static_cast<int>(ring_capacity),
          mean.stride(0), rpb, stream);
    }
  }
  if (ring_rows > 0) {
    int const grid_ring = static_cast<int>((ring_rows + 127) / 128);
    update_prefill_detail::step5_dsa_write_ring_kernel<<<grid_ring, 128, 0,
                                                         stream>>>(
        k_ptr, z_ptr, ring_slots.data_ptr<int64_t>(), r_ptr, ring_rows,
        key.stride(0), z.stride(0));
  }
  step5_runtime::check(hggcGetLastError());
}

}  // namespace step5_dsa_decode_fused
