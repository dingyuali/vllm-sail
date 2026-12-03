// SPDX-License-Identifier: Apache-2.0
// Independent PPU 1.0 attention. Never issue tc02 or AIU tensor-copy instructions.
#pragma once
#include "step5_native_device.cuh"
#include "step5_runtime.h"
#include <c10/core/DeviceGuard.h>
#include <ATen/MemoryOverlap.h>
#include <cmath>
#include <optional>

namespace step5_native_attention_sm80 {
using namespace step5_dsa_native;
constexpr int SharedPitch = 200;
struct Context {
  PagedKV kv;
  const __ppu_bfloat16 *q, *gate;
  const int64_t *regions, *positions;
  const bool* active;
  __ppu_bfloat16* out;
  float *partial, *partial_lse;
  int rows, heads, slots, splits, groups, rows_per_request;
  int64_t qs, qh, os, oh, rs, gs, gh;
  bool clear_inactive;
  float scale;
  __device__ float gate_value(int row, int head) const {
    if (!gate) return 1.f;
    const int h = (row % groups) * heads + head;
    const float x = __bfloat162float(gate[int64_t(row / groups) * gs + h * gh]);
    return __bfloat162float(__float2bfloat16_rn(__fdiv_rn(1.f, 1.f + expf(-x))));
  }
  __device__ __ppu_bfloat162 output_pair(float a, float b, float sigmoid) const {
    if (gate) {
      a = __bfloat162float(__float2bfloat16_rn(a)) * sigmoid;
      b = __bfloat162float(__float2bfloat16_rn(b)) * sigmoid;
    }
    return __floats2bfloat162_rn(a, b);
  }
};
__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
  for (int d = 16; d; d >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, d));
  return x;
}
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffffu, x, d);
  return x;
}
struct Params {
  Context d;
  const int64_t* owners;
};
struct Operand { uint32_t x[4]; };
struct Accumulator { float x[8]; };

__device__ __forceinline__ void mma(Accumulator& c, const Operand& a,
                                      const Operand& b) {
#if __HGGC_ARCH__ == 100
  asm volatile("ppu.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32 "
    "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, "
    "{%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7};"
    : "+f"(c.x[0]), "+f"(c.x[1]), "+f"(c.x[2]), "+f"(c.x[3]),
      "+f"(c.x[4]), "+f"(c.x[5]), "+f"(c.x[6]), "+f"(c.x[7])
    : "r"(a.x[0]), "r"(a.x[1]), "r"(a.x[2]), "r"(a.x[3]),
      "r"(b.x[0]), "r"(b.x[1]), "r"(b.x[2]), "r"(b.x[3]));
#endif
}

// Basis-verified PPU 1.0 layout: A/B K=4*lane[1:0]+2*reg[0]+half.
// A rows=head+8*reg[1]; B columns=head+8*reg[1].
// C rows=head+8*i[2], columns=lane[1:0]+4*i[1:0].
__device__ __forceinline__ float consecutive(const Accumulator& x, int tau,
                                              int column) {
  const int lane = threadIdx.x & 31;
  const int source = (lane & ~3) + (column & 3);
  const float a = __shfl_sync(0xffffffffu, x.x[4 * tau], source);
  const float b = __shfl_sync(0xffffffffu, x.x[4 * tau + 1], source);
  const float c = __shfl_sync(0xffffffffu, x.x[4 * tau + 2], source);
  const float d = __shfl_sync(0xffffffffu, x.x[4 * tau + 3], source);
  return column < 4 ? a : column < 8 ? b : column < 12 ? c : d;
}

// Exchange lane/register bits within each four-lane head group.
// All shuffled operands use fixed registers before lane-dependent selection.
__device__ __forceinline__ Accumulator transpose_fragment(Accumulator x) {
  Accumulator next;
  const int lane = threadIdx.x & 3;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float peer = __shfl_xor_sync(0xffffffffu, x.x[i ^ 1], 1);
    next.x[i] = ((lane ^ i) & 1) ? peer : x.x[i];
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float peer = __shfl_xor_sync(0xffffffffu, next.x[i ^ 2], 2);
    x.x[i] = ((lane ^ i) & 2) ? peer : next.x[i];
  }
  return x;
}

template <int Heads, int QueryRows = 1>
__global__ __launch_bounds__(32 * QueryRows) void attention(Params p) {
#if __HGGC_ARCH__ == 100
  const auto& d = p.d;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = blockIdx.x * QueryRows + warp, split = blockIdx.y;
  const int head = lane >> 2, pair = 4 * (lane & 3);
  const bool valid_row = row < d.rows;
  const bool active = valid_row && (!d.active || d.active[row]);
  if constexpr (QueryRows == 1) {
    if (!active && !d.clear_inactive) return;
  }
  const int pos = valid_row ? checked_position(d.positions[row]) : -1;
  const int live = active && pos >= 0 ? min(d.slots, pos / 8 + 1) : 0;
  const int chunk = (live + d.splits - 1) / d.splits;
  const int begin = split * chunk, end = min(live, begin + chunk);
  const int64_t owner = valid_row && p.owners ? p.owners[row] : row / d.rows_per_request;
  const auto* cache = d.kv.data + int64_t(row % d.groups) * d.kv.group_stride;
  const auto* regions = d.regions + int64_t(row) * d.rs + d.slots - live;
  // ACU measured a 0.85 shared-load conflict ratio with a 192-element pitch.
  // Eight BF16 padding elements preserve 16-byte vector-store alignment.
  __shared__ __align__(128) __ppu_bfloat16 key[QueryRows][16][SharedPitch], value[QueryRows][16][SharedPitch];
  int loop_slots = end - begin;
  int peer_pos = -1, peer_begin = 0, peer_end = 0;
  int64_t peer_owner = 0;
  const int64_t* peer_regions = nullptr;
  if constexpr (QueryRows == 2) {
    const int peer = blockIdx.x * QueryRows + (warp ^ 1);
    peer_pos = peer < d.rows ? checked_position(d.positions[peer]) : -1;
    const int peer_live = peer_pos >= 0 ? min(d.slots, peer_pos / 8 + 1) : 0;
    const int peer_chunk = (peer_live + d.splits - 1) / d.splits;
    peer_begin = split * peer_chunk;
    peer_end = min(peer_live, peer_begin + peer_chunk);
    peer_owner = peer < d.rows ? (p.owners ? p.owners[peer] : peer / d.rows_per_request) : 0;
    peer_regions = peer < d.rows ? d.regions + int64_t(peer) * d.rs + d.slots - peer_live : d.regions;
    loop_slots = max(loop_slots, peer_end - peer_begin);
  }
  Operand query[12];
  Accumulator output[12]{};
#pragma unroll
  for (int k = 0; k < 12; ++k) {
    query[k] = {};
#pragma unroll
    for (int tau = 0; tau < Heads / 8; ++tau) {
      const auto* q = d.q + int64_t(row) * d.qs + (head + 8*tau) * d.qh + 16*k + pair;
      if (valid_row) {
        query[k].x[2*tau] = *reinterpret_cast<const uint32_t*>(q);
        query[k].x[2*tau + 1] = *reinterpret_cast<const uint32_t*>(q + 2);
      }
    }
  }
  float maximum[2] = {-INFINITY, -INFINITY}, denominator[2]{};
  constexpr float log2e = 1.4426950408889634f;
  const float scale2 = d.scale * log2e;
  for (int step = 0; step < loop_slots; step += 2) {
    const int base = begin + step;
    int physical[2], visible[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int64_t id = base + r < end ? regions[base + r] : -1;
      physical[r] = id >= 0 && id <= pos / 8 ? d.kv.physical_region(owner, id) : -1;
      visible[r] = physical[r] >= 0 ? int(min(int64_t(8), int64_t(pos) - id*8 + 1)) : 0;
    }
    bool shared_region[2] = {false, false};
    int staged_visible[2] = {visible[0], visible[1]};
    if constexpr (QueryRows == 1) {
      if (!visible[0] && !visible[1]) continue;
    } else {
      // Each warp independently reads its peer's selections; only KV staging
      // and consumption require CTA synchronization.
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int peer_slot = peer_begin + step + r;
        const int64_t id = peer_slot < peer_end ? peer_regions[peer_slot] : -1;
        const int peer_physical = id >= 0 && id <= peer_pos / 8
            ? d.kv.physical_region(peer_owner, id) : -1;
        const int peer_visible = peer_physical >= 0
            ? int(min(int64_t(8), int64_t(peer_pos) - id*8 + 1)) : 0;
        shared_region[r] = physical[r] == peer_physical;
        if (shared_region[r]) staged_visible[r] = max(visible[r], peer_visible);
      }
    }
    // Identical physical slots share staging without sorting or deduplicating selections.
    // ACU identified scalar staging as the dominant source-level hotspot.
    // Each participating lane stages eight consecutive BF16 values per load.
    if (lane < 24) {
      const int dim = lane * 8;
#pragma unroll 4
      for (int token = 0; token < 16; ++token) {
        const int region = token / 8;
        if (warp == 1 && shared_region[region]) continue;
        uint4 k{}, v{};
        if (token % 8 < staged_visible[region]) {
          const auto* src = cache + d.kv.offset(unsigned(physical[region])) +
                            int64_t(token % 8) * d.kv.token_stride + dim;
          k = *reinterpret_cast<const uint4*>(src);
          v = *reinterpret_cast<const uint4*>(src + 192);
        }
        *reinterpret_cast<uint4*>(&key[warp][token][dim]) = k;
        *reinterpret_cast<uint4*>(&value[warp][token][dim]) = v;
      }
    }
    if constexpr (QueryRows == 2) __syncthreads();
    else __syncwarp();
    Accumulator score{};
#pragma unroll
    for (int k = 0; k < 12; ++k) {
      Operand fragment;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int token = head + 8*half;
        const int source_warp = shared_region[token / 8] ? 0 : warp;
        fragment.x[2*half] = *reinterpret_cast<const uint32_t*>(&key[source_warp][token][16*k + pair]);
        fragment.x[2*half + 1] = *reinterpret_cast<const uint32_t*>(&key[source_warp][token][16*k + pair + 2]);
      }
      mma(score, query[k], fragment);
    }
    float peak[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int tau = i >> 2, token = (lane & 3) + 4*(i & 3);
      score.x[i] = tau < Heads / 8 && token % 8 < visible[token / 8]
                       ? score.x[i] * scale2 : -INFINITY;
      peak[tau] = fmaxf(peak[tau], score.x[i]);
    }
    float alpha[2];
#pragma unroll
    for (int tau = 0; tau < 2; ++tau) {
      const float next = fmaxf(maximum[tau], head_max(peak[tau]));
      const float pivot = next == -INFINITY ? 0.f : next;
      alpha[tau] = __exp2f(maximum[tau] - pivot);
      maximum[tau] = next;
      denominator[tau] *= alpha[tau];
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int tau = i >> 2;
      const float pivot = maximum[tau] == -INFINITY ? 0.f : maximum[tau];
      score.x[i] = __exp2f(score.x[i] - pivot);
      denominator[tau] += score.x[i];
    }
    Operand probabilities;
    const Accumulator ordered = transpose_fragment(score);
#pragma unroll
    for (int tau = 0; tau < 2; ++tau) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const float a = ordered.x[4*tau + 2*half];
        const float b = ordered.x[4*tau + 2*half + 1];
        *reinterpret_cast<__ppu_bfloat162*>(&probabilities.x[2*tau + half]) = __floats2bfloat162_rn(a, b);
      }
    }
#pragma unroll
    for (int k = 0; k < 12; ++k) {
      Operand fragment;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
          const int token = pair + 2*kh, dim = 16*k + head + 8*half;
          *reinterpret_cast<__ppu_bfloat162*>(&fragment.x[2*half + kh]) =
              __halves2bfloat162(value[shared_region[token / 8] ? 0 : warp][token][dim],
                                value[shared_region[token / 8] ? 0 : warp][token + 1][dim]);
        }
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) output[k].x[i] *= alpha[i >> 2];
      mma(output[k], probabilities, fragment);
    }
    if constexpr (QueryRows == 2) __syncthreads();
    else __syncwarp();
  }
  if (!valid_row || (!active && !d.clear_inactive)) return;
#pragma unroll
  for (int tau = 0; tau < Heads / 8; ++tau) {
    const int h = head + 8*tau;
    const int64_t scalar = (int64_t(row) * Heads + h) * d.splits + split;
    const float total = head_sum(denominator[tau]), inv = total > 0 ? 1.f / total : 0.f;
    if ((lane & 3) == 0 && d.splits > 1)
      d.partial_lse[scalar] = total > 0 ? maximum[tau] + __log2f(total) : -INFINITY;
    const float gate = d.splits == 1 ? d.gate_value(row, h) : 1.f;
#pragma unroll
    for (int k = 0; k < 12; ++k) {
      const Accumulator ordered = transpose_fragment(output[k]);
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const float a = ordered.x[4*tau + 2*half] * inv;
        const float b = ordered.x[4*tau + 2*half + 1] * inv;
        const int dim = 16*k + pair + 2*half;
        if (d.splits == 1)
          *reinterpret_cast<__ppu_bfloat162*>(d.out + int64_t(row)*d.os + h*d.oh + dim) = d.output_pair(a, b, gate);
        else
          *reinterpret_cast<float2*>(d.partial + scalar*192 + dim) = make_float2(a, b);
      }
    }
  }
#else
  __builtin_trap();
#endif
}

template <int Tile, int Vector, int Warps>
__global__ __launch_bounds__(32 * Warps) void merge(Params p) {
#if __HGGC_ARCH__ == 100
  const auto& d = p.d;
  const int row = blockIdx.x, head = blockIdx.y, tile = blockIdx.z;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  constexpr int Chains = (Tile + 32 * Vector - 1) / (32 * Vector);
  static_assert(192 % Tile == 0 && (Vector == 1 || Vector == 2 || Vector == 4));
  if (d.active && !d.active[row] && !d.clear_inactive) return;
  __shared__ float weights[128], normalization, sums[Warps][Tile];
  const int64_t base = (int64_t(row) * d.heads + head) * d.splits;
  if (warp == 0) {
    float peak = -INFINITY;
    for (int s = lane; s < d.splits; s += 32) peak = fmaxf(peak, d.partial_lse[base + s]);
    peak = warp_max(peak);
    float total = 0;
    for (int s = lane; s < d.splits; s += 32) {
      const float lse = d.partial_lse[base + s];
      weights[s] = lse > -INFINITY ? __exp2f(lse - peak) : 0.f;
      total += weights[s];
    }
    const float norm = warp_sum(total);
    if (lane == 0) normalization = norm > 0 ? 1.f / norm : 0.f;
  }
  __syncthreads();
  // Partition both output dimensions and split reductions; vectorize partial loads.
  float acc[Chains][Vector]{};
  for (int s = warp; s < d.splits; s += Warps) {
    const float weight = weights[s];
    if (weight > 0) {
#pragma unroll
      for (int k = 0; k < Chains; ++k) {
        const int dim = (lane + 32*k) * Vector;
        if (dim < Tile) {
          const float* src = d.partial + (base + s) * 192 + tile * Tile + dim;
          float values[Vector];
          if constexpr (Vector == 4) {
            const float4 v = *reinterpret_cast<const float4*>(src);
            values[0] = v.x; values[1] = v.y; values[2] = v.z; values[3] = v.w;
          } else if constexpr (Vector == 2) {
            const float2 v = *reinterpret_cast<const float2*>(src);
            values[0] = v.x; values[1] = v.y;
          } else values[0] = *src;
#pragma unroll
          for (int i = 0; i < Vector; ++i) acc[k][i] = fmaf(weight, values[i], acc[k][i]);
        }
      }
    }
  }
#pragma unroll
  for (int k = 0; k < Chains; ++k) {
    const int dim = (lane + 32*k) * Vector;
#pragma unroll
    for (int i = 0; i < Vector; ++i)
      if (dim + i < Tile) sums[warp][dim + i] = acc[k][i];
  }
  __syncthreads();
  if (warp == 0) {
    const float gate = d.gate_value(row, head);
#pragma unroll
    for (int k = 0; k < (Tile + 31) / 32; ++k) {
      const int dim = lane + 32*k;
      if (dim < Tile) {
        float total = (sums[0][dim] + sums[1][dim]) + (sums[2][dim] + sums[3][dim]);
        if constexpr (Warps == 8)
          total += (sums[4][dim] + sums[5][dim]) + (sums[6][dim] + sums[7][dim]);
        const float rounded = __bfloat162float(__float2bfloat16_rn(total * normalization));
        d.out[int64_t(row)*d.os + head*d.oh + tile * Tile + dim] = __float2bfloat16_rn(rounded * gate);
      }
    }
  }
#else
  __builtin_trap();
#endif
}

inline void check_tensor(const at::Tensor& t, const at::Tensor& q,
                         at::ScalarType dtype, int rank) {
  TORCH_CHECK(t.is_cuda() && t.device() == q.device() && t.layout() == at::kStrided &&
              t.scalar_type() == dtype && t.dim() == rank,
              "SM80 attention: unsupported tensor device/dtype/rank");
  int64_t span = 1;
  for (int axis = 0; axis < rank; ++axis) {
    const int64_t n = t.size(axis), stride = t.stride(axis);
    TORCH_CHECK(n <= INT_MAX && stride >= 0 && (n <= 1 || stride > 0),
                "SM80 attention: invalid geometry/stride");
    if (n > 1) {
      TORCH_CHECK(stride <= (INT64_MAX / 8 - span) / (n - 1),
                  "SM80 attention: address computation overflow");
      span += (n - 1) * stride;
    }
  }
}

inline void validate(const at::Tensor& q, const at::Tensor& cache,
    const at::Tensor& regions, const at::Tensor& table, const at::Tensor& positions,
    const std::optional<at::Tensor>& active, const at::Tensor& out,
    const std::optional<at::Tensor>& owners, const std::optional<at::Tensor>& gate,
    int64_t query_len, double scale, int64_t splits) {
  check_tensor(q, q, at::kBFloat16, 3); check_tensor(out, q, at::kBFloat16, 3);
  check_tensor(cache, q, at::kBFloat16, 4); check_tensor(regions, q, at::kLong, 2);
  check_tensor(table, q, at::kInt, 2); check_tensor(positions, q, at::kLong, 1);
  TORCH_CHECK(q.size(2) == 192 && (q.size(1) == 8 || q.size(1) == 16) && out.sizes() == q.sizes(),
              "SM80 attention: unsupported query/output shape");
  TORCH_CHECK(cache.size(0) > 0 && cache.size(1) > 0 && cache.size(3) == 384 &&
              (cache.size(2) == 16 || cache.size(2) == 32 || cache.size(2) == 64 || cache.size(2) == 128) &&
              cache.size(0) * cache.size(2) / 8 <= INT_MAX,
              "SM80 attention: unsupported cache geometry");
  TORCH_CHECK(regions.size(0) == q.size(0) && regions.size(1) > 0 && regions.size(1) <= 513 &&
              regions.stride(1) == 1 && positions.numel() == q.size(0) && positions.is_contiguous(),
              "SM80 attention: unsupported selection/position layout");
  TORCH_CHECK(table.size(0) > 0 && table.size(1) > 0 && table.stride(1) == 1 &&
              table.stride(0) >= table.size(1), "SM80 attention: unsupported block table");
  TORCH_CHECK(cache.stride(3) == 1 && reinterpret_cast<uintptr_t>(cache.data_ptr()) % 16 == 0,
              "SM80 attention: unsupported vector load alignment");
  for (int i = 0; i < 3; ++i)
    TORCH_CHECK(cache.stride(i) % 8 == 0, "SM80 attention: unsupported vector load stride");
  for (const auto& t : {q, out})
    TORCH_CHECK(t.stride(2) == 1 && t.stride(0) % 2 == 0 && t.stride(1) % 2 == 0 &&
                reinterpret_cast<uintptr_t>(t.data_ptr()) % 4 == 0,
                "SM80 attention: unsupported query/output alignment");
  at::assert_no_internal_overlap(out);
  for (const auto& t : {q, cache, regions, table, positions}) at::assert_no_overlap(out, t);
  const int64_t groups = cache.size(1), rows = q.size(0);
  TORCH_CHECK(query_len > 0 && query_len <= INT_MAX / groups && rows % groups == 0 &&
              splits >= 1 && splits <= 128 && rows * q.size(1) * splits <= INT_MAX &&
              std::isfinite(scale) && scale > 0 && std::isfinite(float(scale)) && float(scale) > 0,
              "SM80 attention: invalid launch geometry/scale");
  if (!owners)
    TORCH_CHECK(rows % (groups * query_len) == 0 && table.size(0) >= rows / (groups * query_len),
                "SM80 attention: unsupported implicit request layout");
  if (active) {
    check_tensor(*active, q, at::kBool, 1);
    TORCH_CHECK(active->numel() == rows && active->is_contiguous(), "SM80 attention: invalid active mask");
    at::assert_no_overlap(out, *active);
  }
  if (owners) {
    check_tensor(*owners, q, at::kLong, 1);
    TORCH_CHECK(owners->numel() == rows && owners->is_contiguous(), "SM80 attention: invalid owners");
    at::assert_no_overlap(out, *owners);
  }
  if (gate) {
    check_tensor(*gate, q, at::kBFloat16, 2);
    TORCH_CHECK(gate->size(0) == rows / groups && gate->size(1) == groups * q.size(1),
                "SM80 attention: invalid gate shape");
    at::assert_no_overlap(out, *gate);
  }
}

inline void run(const at::Tensor& q, const at::Tensor& cache,
    const at::Tensor& regions, const at::Tensor& table, const at::Tensor& positions,
    const std::optional<at::Tensor>& active, const at::Tensor& out,
    const std::optional<at::Tensor>& owners, const std::optional<at::Tensor>& gate,
    int64_t query_len, bool clear_inactive, double scale, int64_t splits,
    int query_rows = 1) {
  validate(q, cache, regions, table, positions, active, out, owners, gate, query_len, scale, splits);
  TORCH_CHECK(query_rows == 1 || (query_rows == 2 && cache.size(1) == 1 && !active && !gate),
              "SM80 attention: unsupported query reuse configuration");
  const c10::DeviceGuard guard(q.device());
  const auto* prop = get_device_prop();
  TORCH_CHECK(prop->major == 8 && prop->minor == 0,
              "SM80 attention: only PPU 1.0 is supported");
  const int rows = q.size(0), heads = q.size(1), groups = cache.size(1);
  if (!rows) return;
  const int64_t scratch_rows = splits > 1 ? int64_t(rows)*heads*splits : 1;
  auto partial = at::empty({scratch_rows, 192}, q.options().dtype(at::kFloat));
  auto lse = at::empty({scratch_rows}, q.options().dtype(at::kFloat));
  Params p{};
  auto& d = p.d;
  d.kv = paged_kv(cache, table);
  d.q = reinterpret_cast<const __ppu_bfloat16*>(q.data_ptr());
  d.out = reinterpret_cast<__ppu_bfloat16*>(out.data_ptr());
  d.regions = regions.data_ptr<int64_t>(); d.positions = positions.data_ptr<int64_t>();
  d.active = active ? active->data_ptr<bool>() : nullptr;
  d.gate = gate ? reinterpret_cast<const __ppu_bfloat16*>(gate->data_ptr()) : nullptr;
  d.partial = partial.data_ptr<float>(); d.partial_lse = lse.data_ptr<float>();
  d.rows = rows; d.heads = heads; d.slots = regions.size(1); d.splits = splits;
  d.groups = groups; d.rows_per_request = groups * query_len;
  d.qs = q.stride(0); d.qh = q.stride(1); d.os = out.stride(0); d.oh = out.stride(1);
  d.rs = regions.stride(0); d.gs = gate ? gate->stride(0) : 0; d.gh = gate ? gate->stride(1) : 0;
  d.clear_inactive = clear_inactive; d.scale = float(scale);
  p.owners = owners ? owners->data_ptr<int64_t>() : nullptr;
  const auto stream = get_current_cuda_stream(q.get_device());
  const dim3 grid((rows + query_rows - 1) / query_rows, splits);
  if (query_rows == 2) {
    if (heads == 8) attention<8, 2><<<grid, 64, 0, stream>>>(p);
    else attention<16, 2><<<grid, 64, 0, stream>>>(p);
  } else {
    if (heads == 8) attention<8><<<grid, 32, 0, stream>>>(p);
    else attention<16><<<grid, 32, 0, stream>>>(p);
  }
  if (splits > 1) {
    // Only the measured single-row H16 geometry benefits from the wider merge.
    if (rows == 1 && heads == 16 && groups == 1 && query_len == 1 &&
        d.slots == 513 && splits == 128)
      merge<64, 2, 8><<<dim3(rows, heads, 3), 256, 0, stream>>>(p);
    else
      merge<192, 1, 4><<<dim3(rows, heads), 128, 0, stream>>>(p);
  }
  step5_runtime::check(hggcGetLastError());
}
}  // namespace step5_native_attention_sm80
