// SPDX-License-Identifier: Apache-2.0
// Native HGGC FP8 E4M3 prefill score kernel for Step-5 DSA on Zhenwu M890.
// Replaces Triton _grouped_scores_sm89 on the unit-scale H4 D256 single-group
// prefill path, generalized to arbitrary regions, pages_per_req, rows, spans,
// next_n in {1, 2}, and aligned/unaligned query strides.
#pragma once

#include <c10/cuda/CUDAGuard.h>
#include <hggc_runtime.h>
#include <torch/all.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

#include "common.h"

namespace step5_dsa_decode_fused {
namespace prefill_score_native_detail {

struct MmaOperand4 {
  uint32_t x[4];
};

__device__ __forceinline__ void ldm_x4_u16(MmaOperand4 &out,
                                           const void *smem_ptr) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
  unsigned const addr =
      static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ppu.tc02.ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
               "{%0, %1, %2, %3}, [%4];\n\t"
               : "=r"(out.x[0]), "=r"(out.x[1]), "=r"(out.x[2]), "=r"(out.x[3])
               : "r"(addr));
#else
  (void)smem_ptr;
  out.x[0] = out.x[1] = out.x[2] = out.x[3] = 0;
#endif
}

__device__ __forceinline__ void
mma_e4m3_m16n16k32(float c[8], const uint32_t a[4], const uint32_t b[4]) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
  asm volatile("ppu.tc02.mma.sync.aligned.m16n16k32.row.col.f32.e4m3.e4m3.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, "
               "{%12,%13,%14,%15}, {%16,%17,%18,%19,%20,%21,%22,%23};\n\t"
               : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]), "=r"(c[4]),
                 "=r"(c[5]), "=r"(c[6]), "=r"(c[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]),
                 "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(c[0]), "r"(c[1]),
                 "r"(c[2]), "r"(c[3]), "r"(c[4]), "r"(c[5]), "r"(c[6]),
                 "r"(c[7]));
#else
  (void)c;
  (void)a;
  (void)b;
#endif
}

__device__ __forceinline__ int64_t packed_index(int64_t tile, int k, int lane) {
  return tile * 256 + (k / 2) * 64 + (lane / 8) * 16 + (k % 2) * 8 + lane % 8;
}

__device__ __forceinline__ void
copy_query_head(void *shared, const uint8_t *query, int rows, int stride) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
  unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(shared));
  asm volatile(
      "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl."
      "b16 "
      "[%0], [%1], {%2, %3, %4}, {%2, %5, %4}, {%6, %7}, {%8, %8, "
      "%8}, %8;" ::"r"(address),
      "l"(query), "r"(64), "r"(rows), "r"(2), "r"(8), "l"(int64_t(stride)),
      "l"(int64_t(128)), "r"(0)
      : "memory");
#else
  (void)shared;
  (void)query;
  (void)rows;
  (void)stride;
#endif
}

__global__ void pack_pages_h4(const uint8_t *__restrict__ kv,
                              uint4 *__restrict__ dst, int total_tiles) {
  // 4 warps per CTA, each warp packs 1 tile (16 regions = 4 KB).
  // Pad each 128-u16 row by 8 u16 (16 B) to eliminate ldmatrix bank conflicts.
  __shared__ __align__(128) uint16_t sm[4][16][136];
  int const warp = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;
  int const tile = blockIdx.x * 4 + warp;
  if (tile >= total_tiles)
    return;
  int const lu = lane >> 3;
  int const r = lane & 7;
  const uint4 *src4 = reinterpret_cast<const uint4 *>(
      kv + static_cast<int64_t>(tile >> 1) * 8320 + (tile & 1) * 4096);
  int const col4 = lane & 15;
  int const lane_hi = lane >> 4;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int const s_row = i * 2 + lane_hi;
    int const d_row = ((s_row & 2) << 2) | ((s_row >> 1) & 6) | (s_row & 1);
    reinterpret_cast<uint4 *>(sm[warp][d_row])[col4] =
        __ldg(src4 + i * 32 + lane);
  }
  __syncwarp();
  uint16_t *row_ptr = sm[warp][(lu >> 1) * 8 + r];
#pragma unroll
  for (int k = 0; k < 8; k++) {
    MmaOperand4 a;
    ldm_x4_u16(a, row_ptr + k * 16 + (lu & 1) * 8);
    dst[packed_index(tile, k, lane)] =
        make_uint4(a.x[0], a.x[1], a.x[2], a.x[3]);
  }
}

__device__ __forceinline__ void divmod_rpb(int reg, int rpb, int &blk,
                                           int &sub) {
  if ((rpb & (rpb - 1)) == 0) {
    int const shift = __ffs(rpb) - 1;
    blk = reg >> shift;
    sub = reg & (rpb - 1);
  } else if (rpb == 24) {
    int const q8 = reg >> 3;
    blk = static_cast<int>(
        (static_cast<uint64_t>(static_cast<uint32_t>(q8)) * 0xAAAAAAABull) >>
        33);
    sub = reg - blk * 24;
  } else {
    blk = reg / rpb;
    sub = reg - blk * rpb;
  }
}

// Single-pass fused summary packer: reads paged summary_cache.mean via
// block_table directly into the MMA packed_index layout consumed by
// prefill_h4_kernel, eliminating Triton _pack_summary_pages and pack_pages_h4.
__global__ void pack_summary_pages_h4_kernel(
    const uint8_t *__restrict__ mean, const int32_t *__restrict__ table,
    uint4 *__restrict__ dst, int tiles_per_req, int regions,
    int cache_blocks, int regions_per_block, int64_t mean_block_stride,
    int table_cols, int64_t table_stride) {
  __shared__ __align__(128) uint16_t sm[4][16][136];
  int const warp = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;
  int const tile_in_req = static_cast<int>(blockIdx.x) * 4 + warp;
  if (tile_in_req >= tiles_per_req)
    return;
  int const req = static_cast<int>(blockIdx.y);
  int const tile = req * tiles_per_req + tile_in_req;
  int const base_reg = tile_in_req * 16;
  const int32_t *req_tbl = table + static_cast<int64_t>(req) * table_stride;

  int const col4 = lane & 15;
  int const lane_hi = lane >> 4;
  if (regions_per_block >= 15 || regions_per_block == 8 ||
      regions_per_block == 12) {
    // A 16-region tile spans at most 2 physical blocks for rpb >= 15, 8, or 12
    // (rpb in {9, 10, 11, 13, 14} can span 3 blocks and uses the general path).
    int blk0, sub0;
    divmod_rpb(base_reg, regions_per_block, blk0, sub0);
    int const phys0 =
        (blk0 < table_cols) ? __ldg(req_tbl + blk0) : -1;
    int const phys1 =
        (sub0 + 16 > regions_per_block && blk0 + 1 < table_cols)
            ? __ldg(req_tbl + blk0 + 1)
            : -1;
    bool const valid0 =
        static_cast<unsigned>(phys0) < static_cast<unsigned>(cache_blocks);
    bool const valid1 =
        static_cast<unsigned>(phys1) < static_cast<unsigned>(cache_blocks);
    const uint8_t *base0 =
        valid0 ? (mean + static_cast<int64_t>(phys0) * mean_block_stride)
               : nullptr;
    const uint8_t *base1 =
        valid1 ? (mean + static_cast<int64_t>(phys1) * mean_block_stride)
               : nullptr;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      int const s_row = i * 2 + lane_hi;
      int const d_row = ((s_row & 2) << 2) | ((s_row >> 1) & 6) | (s_row & 1);
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (base_reg + s_row < regions) {
        int const off = sub0 + s_row;
        const uint8_t *bptr = (off < regions_per_block) ? base0 : base1;
        int const sub = (off < regions_per_block) ? off : (off - regions_per_block);
        if (bptr != nullptr) {
          val = __ldg(reinterpret_cast<const uint4 *>(
                          bptr + static_cast<int64_t>(sub) * 256) +
                      col4);
        }
      }
      reinterpret_cast<uint4 *>(sm[warp][d_row])[col4] = val;
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      int const s_row = i * 2 + lane_hi;
      int const d_row = ((s_row & 2) << 2) | ((s_row >> 1) & 6) | (s_row & 1);
      int const reg = base_reg + s_row;
      uint4 val = make_uint4(0u, 0u, 0u, 0u);
      if (reg < regions) {
        int blk, sub;
        divmod_rpb(reg, regions_per_block, blk, sub);
        if (blk < table_cols) {
          int const phys = __ldg(req_tbl + blk);
          if (static_cast<unsigned>(phys) < static_cast<unsigned>(cache_blocks)) {
            const uint4 *src4 = reinterpret_cast<const uint4 *>(
                mean + static_cast<int64_t>(phys) * mean_block_stride +
                static_cast<int64_t>(sub) * 256);
            val = __ldg(src4 + col4);
          }
        }
      }
      reinterpret_cast<uint4 *>(sm[warp][d_row])[col4] = val;
    }
  }
  __syncwarp();
  int const lu = lane >> 3;
  int const r = lane & 7;
  uint16_t *row_ptr = sm[warp][(lu >> 1) * 8 + r];
#pragma unroll
  for (int k = 0; k < 8; k++) {
    MmaOperand4 a;
    ldm_x4_u16(a, row_ptr + k * 16 + (lu & 1) * 8);
    dst[packed_index(tile, k, lane)] =
        make_uint4(a.x[0], a.x[1], a.x[2], a.x[3]);
  }
}

template <int kWarps, int kRegions, int kQueryRows, int kStripes, bool use_aiu,
          int kWorkers, bool kBucketed>
__global__ __launch_bounds__(kWarps * 32, 4) void prefill_h4_kernel(
    const uint8_t *__restrict__ q, const uint8_t *__restrict__ kv,
    const float *__restrict__ w, const int *__restrict__ lens,
    const int *__restrict__ spans, float *__restrict__ out, int query_stride,
    int weight_stride, int n, int pages, int next_n_shift, int row_begin) {
  static_assert(kQueryRows == 8);
  __shared__ __align__(128) uint16_t sm[use_aiu ? 2 : 1][2][2][8][64];
  int warp = __builtin_ppu_to_uniform_b32(threadIdx.x / 32),
      lane = threadIdx.x % 32;
  int bx =
      blockIdx.x / kStripes + blockIdx.x % kStripes * (gridDim.x / kStripes);
  int span = bx / (32 / kQueryRows);
  const int first = spans[span * 3], count = spans[span * 3 + 1],
            owner = spans[span * 3 + 2];
  int offset = (bx % (32 / kQueryRows)) * kQueryRows, row = first + offset;
  if (offset >= count)
    return;
  const int token = lane / 4;
  const int live =
      offset + token < count
          ? min(n, max(0, lens[(row + token) >> next_n_shift]))
          : 0;
  const int max_live = __reduce_max_sync(0xffffffffu, live);
  const bool aligned_out =
      ((reinterpret_cast<uintptr_t>(out) & 15) == 0) && ((n & 3) == 0);
  constexpr int stride = kWorkers * kRegions;
  const int slab = blockIdx.y * kRegions;
  if (slab >= max_live) {
    if constexpr (kBucketed) return;
    for (int base = slab; base < n; base += stride) {
      int end = min(n, base + kRegions);
      for (int i = base + warp * 128 + lane * 4; i < end; i += kWarps * 128) {
        for (int t = 0; t < kQueryRows; ++t) {
          if (offset + t < count) {
            float *dst = out + static_cast<int64_t>(row + t) * n + i;
            if (i + 4 <= end &&
                (aligned_out || (reinterpret_cast<uintptr_t>(dst) & 15) == 0)) {
              __stwt(reinterpret_cast<float4 *>(dst),
                     make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY));
            } else {
              for (int j = 0; j < 4 && i + j < end; ++j)
                dst[j] = -INFINITY;
            }
          }
        }
      }
    }
    return;
  }
  MmaOperand4 b[kQueryRows / 4][8];
  if constexpr (use_aiu) {
    int valid_rows = min(8, count - offset);
    for (int j = warp; j < 4; j += kWarps) {
      int fragment = j / 2, side = j % 2, head = fragment + 2 * side;
      copy_query_head(sm[fragment][side],
                      q + static_cast<int64_t>(row) * query_stride + head * 256,
                      valid_rows, query_stride);
    }
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    asm volatile("ppu.cp.async.commit_group;\n\tppu.cp.async.wait_group 0;" ::
                     : "memory");
#endif
    __syncthreads();
    int r = lane % 8, quadrant = lane / 8;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        int col = ((k % 4) * 16 + (quadrant / 2) * 8) ^ (r * 8);
        ldm_x4_u16(b[h][k], &sm[h][quadrant % 2][k / 4][r][col]);
      }
    }
  } else {
    auto &buf = sm[0];
    int lu = lane >> 3, r = lane & 7;
#pragma unroll
    for (int h = 0; h < kQueryRows / 4; h++) {
#pragma unroll
      for (int t = 0; t < 2; t++) {
        for (int j = threadIdx.x; j < 128; j += 32 * kWarps) {
          int m = t * 8 + j / 16;
          int tk = m % 8, head = h + 2 * t;
          reinterpret_cast<uint4 *>(buf[t])[j] =
              (offset + tk < count)
                  ? reinterpret_cast<const uint4 *>(
                        q + static_cast<int64_t>(row + tk) * query_stride +
                        head * 256)[j % 16]
                  : make_uint4(0, 0, 0, 0);
        }
      }
      __syncthreads();
#pragma unroll
      for (int k = 0; k < 8; k++) {
        int col = k * 16 + (lu >> 1) * 8;
        ldm_x4_u16(b[h][k],
                   reinterpret_cast<uint16_t *>(buf[lu & 1]) + 128 * r + col);
      }
      if (h + 1 < kQueryRows / 4)
        __syncthreads();
    }
  }
  const float4 weight =
      offset + token < count
          ? *reinterpret_cast<const float4 *>(
                w + static_cast<int64_t>(row + token) * weight_stride)
          : make_float4(0, 0, 0, 0);
  int start = warp, step = kWarps;
  int64_t const owner_tile_base = static_cast<int64_t>(owner) * pages * 2;
  for (int base = slab; base < (kBucketed ? max_live : n); base += stride) {
    int end = min(n, base + kRegions);
    int tiles = max(base / 16, (min(max_live, end) + 15) / 16);
    for (int tile = base / 16 + start; tile < tiles; tile += step) {
      float c[kQueryRows / 4][8] = {};
#pragma unroll
      for (int k = 0; k < 8; k++) {
        auto ptr = reinterpret_cast<const uint4 *>(kv) +
                   packed_index(owner_tile_base + tile, k, lane);
        uint4 vec = __ldg(ptr);
        MmaOperand4 a = {{vec.x, vec.y, vec.z, vec.w}};
#pragma unroll
        for (int h = 0; h < kQueryRows / 4; h++)
          mma_e4m3_m16n16k32(c[h], b[h][k].x, a.x);
      }
      int region = tile * 16 + (lane % 4) * 4;
      int rem = live - region;
      float4 result;
#pragma unroll
      for (int z = 0; z < 4; ++z) {
        int ix = (z / 2) * 4 + z % 2;
        const float *even = c[0] + ix;
        const float *odd = c[1] + ix;
        float acc = __fmul_rn(fmaxf(even[0], 0.f), weight.x);
        acc = fmaf(fmaxf(even[2], 0.f), weight.z, acc);
        acc = fmaf(fmaxf(odd[0], 0.f), weight.y, acc);
        acc = fmaf(fmaxf(odd[2], 0.f), weight.w, acc);
        reinterpret_cast<float *>(&result)[z] = z < rem ? acc : -INFINITY;
      }
      if (offset + token < count && (!kBucketed || region < live)) {
        float *dst = out + static_cast<int64_t>(row + token - row_begin) * n + region;
        if (region + 4 <= n &&
            (aligned_out || (reinterpret_cast<uintptr_t>(dst) & 15) == 0)) {
          __stwt(reinterpret_cast<float4 *>(dst), result);
        } else {
          for (int z = 0; z < 4 && region + z < n; ++z)
            dst[z] = reinterpret_cast<const float *>(&result)[z];
        }
      }
    }
    if constexpr (!kBucketed) {
      for (int i = tiles * 16 + start * 128 + lane * 4; i < end;
           i += step * 128) {
#pragma unroll
        for (int t = 0; t < kQueryRows; t++) {
          if (t + offset < count) {
            float *dst = out + static_cast<int64_t>(row + t) * n + i;
            if (i + 4 <= end &&
                (aligned_out || (reinterpret_cast<uintptr_t>(dst) & 15) == 0)) {
              __stwt(reinterpret_cast<float4 *>(dst),
                     make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY));
            } else {
              for (int j = 0; j < 4 && i + j < end; j++)
                dst[j] = -INFINITY;
            }
          }
        }
      }
    }
  }
}

}  // namespace prefill_score_native_detail

template <bool kBucketed>
void launch_step5_dsa_prefill_score_native(
    torch::Tensor const &query, torch::Tensor const &pages,
    torch::Tensor const &weights, torch::Tensor const &lengths,
    torch::Tensor const &spans, torch::Tensor &output, int64_t regions,
    int64_t pages_per_req, int64_t next_n, at::IntArrayRef buckets) {
  step5_dsa::check_devices(query, {pages, weights, lengths, spans, output});
  step5_dsa::check_output(output, {query, pages, weights, lengths, spans});
  TORCH_CHECK(query.dim() == 4 && query.size(1) == 1 && query.size(2) >= 4 &&
                  query.size(3) == 256,
              "query must have shape (rows, 1, >=4, 256)");
  TORCH_CHECK(query.element_size() == 1 && query.stride(3) == 1 &&
                  query.stride(2) == 256,
              "query must be FP8 with contiguous head dim 256");
  TORCH_CHECK(weights.dim() == 3 && weights.size(0) == query.size(0) &&
                  weights.size(1) == 1 && weights.size(2) >= 4 &&
                  weights.scalar_type() == torch::kFloat32 &&
                  weights.stride(2) == 1,
              "weights must be float32 (rows, 1, >=4)");
  bool const prepacked_h4 = (pages.stride(0) == 8192);
  TORCH_CHECK(pages.scalar_type() == torch::kUInt8 &&
                  (pages.stride(0) == 8320 || prepacked_h4) &&
                  pages.is_contiguous(),
              "pages must be contiguous uint8 with stride(0) == 8320 or 8192");
  TORCH_CHECK(lengths.dim() == 1 && lengths.scalar_type() == torch::kInt32 &&
                  lengths.stride(0) == 1,
              "lengths must be contiguous int32 1D");
  TORCH_CHECK(spans.dim() == 2 && spans.size(1) == 3 &&
                  spans.scalar_type() == torch::kInt32 && spans.is_contiguous(),
              "spans must be contiguous int32 (span_count, 3)");
  TORCH_CHECK(output.scalar_type() == torch::kFloat32 && output.is_contiguous(),
              "output must be contiguous float32");
  if constexpr (kBucketed) {
    TORCH_CHECK(output.dim() == 1 && !buckets.empty() && buckets.size() % 5 == 0,
                "expected flat score output and complete bucket geometry");
  } else {
    TORCH_CHECK(output.dim() == 2 && output.size(0) == query.size(0) &&
                    output.size(1) == regions,
                "output must have shape (rows, regions)");
  }
  TORCH_CHECK(next_n == 1 || next_n == 2, "next_n must be 1 or 2");
  int64_t const rows = query.size(0);
  int64_t const span_count = spans.size(0);
  int64_t const page_count = pages.size(0);
  int64_t const query_stride = query.stride(0);
  int64_t const weight_stride = weights.stride(0);
  TORCH_CHECK(rows > 0 && regions > 0 && pages_per_req > 0 && span_count > 0 &&
                  page_count >= pages_per_req && pages_per_req * 32 >= regions &&
                  query_stride >= 1024 && query_stride % 16 == 0 &&
                  weight_stride >= 4 && weight_stride % 4 == 0,
              "invalid prefill score native geometry");
  step5_dsa::check_int32(
      {rows, regions, pages_per_req, span_count, page_count, query_stride,
       weight_stride});

  if constexpr (kBucketed) {
    int64_t last_row = 0, last_span = 0, elements = 0;
    for (size_t i = 0; i < buckets.size(); i += 5) {
      auto const row_end = buckets[i + 1];
      auto const span_end = buckets[i + 3];
      auto const width = buckets[i + 4];
      TORCH_CHECK(buckets[i] == last_row && row_end > last_row &&
                      row_end <= rows && buckets[i + 2] == last_span &&
                      span_end > last_span && span_end <= span_count &&
                      width > 0 && width <= regions && width % 4 == 0,
                  "invalid prefill score bucket geometry");
      elements += (row_end - last_row) * width;
      last_row = row_end;
      last_span = span_end;
    }
    TORCH_CHECK(last_row == rows && last_span == span_count &&
                    elements == output.numel(),
                "prefill score buckets must cover rows, spans and output");
  }

  TORCH_CHECK((reinterpret_cast<uintptr_t>(pages.data_ptr()) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(query.data_ptr()) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(weights.data_ptr()) & 15) == 0,
              "pages, query and weights must be 16-byte aligned");
  c10::cuda::CUDAGuard guard(query.device());
  auto const *prop = get_device_prop();
  TORCH_CHECK(prop->major > 8 || (prop->major == 8 && prop->minor >= 9),
              "step5_dsa_prefill_score_native requires sm89+");

  auto stream = get_current_cuda_stream(query.get_device());
  torch::Tensor packed_buf;
  const uint8_t *kv_ptr = nullptr;
  if (prepacked_h4) {
    kv_ptr = pages.data_ptr<uint8_t>();
  } else {
    packed_buf =
        torch::empty({page_count, 8192}, pages.options().dtype(torch::kUInt8));
    int const total_tiles = static_cast<int>(page_count * 2);
    prefill_score_native_detail::pack_pages_h4<<<(total_tiles + 3) / 4, 128, 0,
                                                 stream>>>(
        pages.data_ptr<uint8_t>(),
        reinterpret_cast<uint4 *>(packed_buf.data_ptr<uint8_t>()), total_tiles);
    kv_ptr = packed_buf.data_ptr<uint8_t>();
  }

  const uint8_t *q_ptr = reinterpret_cast<const uint8_t *>(query.data_ptr());
  const float *w_ptr = weights.data_ptr<float>();
  const int *lens_ptr = lengths.data_ptr<int>();
  const int *spans_ptr = spans.data_ptr<int>();
  float *out_ptr = output.data_ptr<float>();
  int const n = static_cast<int>(regions);
  int const pages_i = static_cast<int>(pages_per_req);
  int const next_n_shift = (next_n == 2) ? 1 : 0;

  auto launch_bucket = [&](int row_begin, int span_begin, int count,
                           int pitch, float *dst) {
    auto launch = [&](auto width, auto stripes, auto workers, auto aligned) {
      constexpr int region_width = decltype(width)::value;
      constexpr int stripe_count = decltype(stripes)::value;
      constexpr int worker_count = decltype(workers)::value;
      int const active_workers =
          std::min(worker_count, (pitch + region_width - 1) / region_width);
      prefill_score_native_detail::prefill_h4_kernel<
          2, region_width, 8, stripe_count, decltype(aligned)::value,
          worker_count, kBucketed>
          <<<dim3(static_cast<unsigned>(count * 4),
                  static_cast<unsigned>(active_workers)),
             64, 0, stream>>>(q_ptr, kv_ptr, w_ptr, lens_ptr, spans_ptr + 3 * span_begin,
                              dst, static_cast<int>(query_stride),
                              static_cast<int>(weight_stride), pitch, pages_i,
                              next_n_shift, row_begin);
    };
    using Four = std::integral_constant<int, 4>;
    using Six = std::integral_constant<int, 6>;
    using Eight = std::integral_constant<int, 8>;
    bool const unaligned_q =
        ((reinterpret_cast<uintptr_t>(q_ptr) |
          static_cast<uintptr_t>(query_stride)) % 128) != 0;
    if (unaligned_q) {
      launch(std::integral_constant<int, 2560>{}, Four{}, Four{}, std::false_type{});
    } else {
      auto aligned_launch = [&](auto width, auto workers) {
        if (count % 2 == 0)
          launch(width, Eight{}, workers, std::true_type{});
        else
          launch(width, Four{}, workers, std::true_type{});
      };
      if (rows <= 12288)
        aligned_launch(std::integral_constant<int, 768>{}, Six{});
      else if (rows == 32768 && span_count == 1024)
        aligned_launch(std::integral_constant<int, 768>{}, Four{});
      else
        aligned_launch(std::integral_constant<int, 512>{}, Six{});
    }
  };

  if constexpr (kBucketed) {
    for (size_t i = 0; i < buckets.size(); i += 5) {
      launch_bucket(buckets[i], buckets[i + 2], buckets[i + 3] - buckets[i + 2],
                    buckets[i + 4], out_ptr);
      out_ptr += (buckets[i + 1] - buckets[i]) * buckets[i + 4];
    }
  } else {
    launch_bucket(0, 0, span_count, n, out_ptr);
  }
  step5_runtime::check(hggcGetLastError());
}

void step5_dsa_prefill_score_native(
    torch::Tensor const &query, torch::Tensor const &pages,
    torch::Tensor const &weights, torch::Tensor const &lengths,
    torch::Tensor const &spans, torch::Tensor &output, int64_t regions,
    int64_t pages_per_req, int64_t next_n) {
  launch_step5_dsa_prefill_score_native<false>(
      query, pages, weights, lengths, spans, output, regions, pages_per_req,
      next_n, {});
}

void step5_dsa_prefill_score_bucketed(
    torch::Tensor const &query, torch::Tensor const &pages,
    torch::Tensor const &weights, torch::Tensor const &lengths,
    torch::Tensor const &spans, torch::Tensor &output, int64_t regions,
    int64_t pages_per_req, int64_t next_n, at::IntArrayRef buckets) {
  launch_step5_dsa_prefill_score_native<true>(
      query, pages, weights, lengths, spans, output, regions, pages_per_req,
      next_n, buckets);
}

void step5_dsa_pack_summary_pages_h4(torch::Tensor const &mean,
                                     torch::Tensor const &block_table,
                                     torch::Tensor &output, int64_t regions,
                                     int64_t pages_per_req) {
  step5_dsa::check_devices(mean, {block_table, output});
  step5_dsa::check_output(output, {mean, block_table});
  TORCH_CHECK(mean.dim() == 3 && mean.scalar_type() == torch::kUInt8 &&
                  mean.size(1) > 0 && mean.size(2) == 256 &&
                  mean.stride(0) >= 0 && mean.stride(1) == 256 &&
                  mean.stride(2) == 1 && (mean.stride(0) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(mean.data_ptr()) & 15) == 0,
              "mean must be 16B-aligned [blocks, rpb, 256] uint8");
  TORCH_CHECK(block_table.dim() == 2 &&
                  block_table.scalar_type() == torch::kInt32 &&
                  block_table.stride(0) >= 0 && block_table.stride(1) == 1,
              "block_table must be int32 [batch, cols] with unit last stride");
  int64_t const batch = block_table.size(0);
  int64_t const page_count = batch * pages_per_req;
  TORCH_CHECK(output.dim() == 2 && output.scalar_type() == torch::kUInt8 &&
                  output.is_contiguous() && output.size(0) == page_count &&
                  output.size(1) == 8192 &&
                  (reinterpret_cast<uintptr_t>(output.data_ptr()) & 15) == 0,
              "output must be 16B-aligned contiguous [batch * pages, 8192] uint8");
  TORCH_CHECK(regions >= 0 && pages_per_req >= 0,
              "regions and pages_per_req must be non-negative");
  if (page_count == 0)
    return;
  step5_dsa::check_int32({batch, regions, pages_per_req, page_count * 2,
                          pages_per_req * 32, mean.size(0), mean.size(1),
                          block_table.size(1)});

  c10::cuda::CUDAGuard guard(mean.device());
  auto const *prop = get_device_prop();
  TORCH_CHECK(prop->major > 8 || (prop->major == 8 && prop->minor >= 9),
              "step5_dsa_pack_summary_pages_h4 requires sm89+");
  TORCH_CHECK(batch <= prop->maxGridSize[1],
              "step5_dsa_pack_summary_pages_h4 batch exceeds maxGridSize[1]");
  auto stream = get_current_cuda_stream(mean.device().index());
  int const tiles_per_req = static_cast<int>(pages_per_req * 2);
  dim3 const grid(static_cast<unsigned>((tiles_per_req + 3) / 4),
                  static_cast<unsigned>(batch));
  prefill_score_native_detail::pack_summary_pages_h4_kernel
      <<<grid, 128, 0, stream>>>(
          mean.data_ptr<uint8_t>(), block_table.data_ptr<int32_t>(),
          reinterpret_cast<uint4 *>(output.data_ptr<uint8_t>()),
          tiles_per_req, static_cast<int>(regions),
          static_cast<int>(mean.size(0)), static_cast<int>(mean.size(1)),
          mean.stride(0), static_cast<int>(block_table.size(1)),
          block_table.stride(0));
  step5_runtime::check(hggcGetLastError());
}

}  // namespace step5_dsa_decode_fused
