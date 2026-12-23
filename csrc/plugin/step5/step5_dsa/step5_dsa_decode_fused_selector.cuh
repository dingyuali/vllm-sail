// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Single-CTA fused decode top-k=512 stable selector for wide score buffers
// (regions > 16384, e.g. 1M-context capacity=131072).
// - Adaptive CTA dispatch for 39-SM Zhenwu M890:
//     * rows <= 39 (e.g. bs=16, 128K): 1024 threads/CTA, holds all 17,408 keys
//       in registers (zero dynamic SMEM).
//     * rows > 39  (e.g. bs=32, 64K):  512 threads/CTA (2 CTAs/SM = 1 wave),
//       holds 9,216 keys in registers + up to 8,192 keys in 32 KB dynamic SMEM.
// - 3-round [12-bit, 10-bit, 10-bit] radix selection with fused float4 load +
//   12-bit Round-0 histogram and bitmask single-atomic-per-warp emit.
// - Tier 3 (current > 17408, up to 1M tokens): __forceinline__ 4-round 8-bit
//   streaming fallback, 100% CUDA Graph safe.
// - Optional kPrepare=true fuses prepare_decode_regions via a 1-pass 257-bin
//   pre-zeroed hash-bucket scatter + block_table lookup + int64 packing
//   (4 kernels -> 1).
#pragma once

#include <ATen/MemoryOverlap.h>
#include <hggc_runtime.h>
#include <torch/all.h>

#include <climits>
#include <cstdint>

#include "common.h"

namespace step5_dsa_decode_fused {

constexpr int kTopK = 512;
constexpr int kSlots = kTopK + 1;
constexpr int kMaxRegCached512 = 9216;
constexpr int kMaxSmemExtra512 = 8192;
constexpr int kMaxHybridCached = kMaxRegCached512 + kMaxSmemExtra512;  // 17408
constexpr int kBitmapWords = (kMaxHybridCached + 31) / 32;             // 544
constexpr int kR0Bits = 12;
constexpr int kR0Bins = 1 << kR0Bits;                                  // 4096
constexpr int kR0Shift = 32 - kR0Bits;                                 // 20
constexpr uint32_t kR0Mask = kR0Bins - 1;
constexpr int kR1Bits = 10;
constexpr int kR1Bins = 1 << kR1Bits;                                  // 1024
constexpr int kR1Shift = kR0Shift - kR1Bits;                           // 10
constexpr uint32_t kR1Mask = kR1Bins - 1;
constexpr int kR2Bits = 10;
constexpr int kR2Bins = 1 << kR2Bits;                                  // 1024
constexpr uint32_t kR2Mask = kR2Bins - 1;
constexpr int kRegionTokens = 8;
constexpr int kSmallGridThreshold = 39;
constexpr int kDirectRankMax = 64;

struct PrepareParams {
  const int32_t* table;
  const int64_t* positions;
  const bool* active;
  int64_t block_stride;
  int64_t token_stride;
  int64_t table_stride;
  int region_shift;
  unsigned regions_per_page;
  int page_count;
  int table_width;
  int requests;
  int rows_per_request;

  __device__ __forceinline__ int64_t encode(int row, int pos,
                                            int64_t id) const {
    if (id < 0 || id > pos / kRegionTokens) return 0;
    int64_t const request = row / rows_per_request;
    if (request < 0 || request >= requests || id > INT_MAX / 8) return 0;
    unsigned const region = static_cast<unsigned>(id);
    unsigned const logical_page = region_shift >= 0
        ? region >> region_shift : region / regions_per_page;
    if (logical_page >= static_cast<unsigned>(table_width)) return 0;
    int const page = table[request * table_stride + logical_page];
    if (unsigned(page) >= unsigned(page_count)) return 0;
    unsigned const within = region_shift >= 0
        ? region & (regions_per_page - 1)
        : region - logical_page * regions_per_page;
    int64_t const kv_off = int64_t(page) * block_stride +
                          int64_t(within) * kRegionTokens * token_stride;
    int64_t const visible =
        min(int64_t(kRegionTokens), int64_t(pos) - id * kRegionTokens + 1);
    return ((kv_off >> 6) << 4) | visible;
  }
};

__device__ __forceinline__ uint32_t fast_ordered_key(float score) {
  uint32_t raw = __float_as_uint(score);
  uint32_t const abs_raw = raw & 0x7fffffffu;
  if (abs_raw > 0x7f800000u) return 0u;  // NaN
  if (abs_raw == 0u) raw = 0u;           // canonicalize -0.0f -> +0.0f
  return raw ^ ((raw >> 31) != 0 ? 0xffffffffu : 0x80000000u);
}

__device__ __forceinline__ int warp_sum32(int v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  return v;
}

__device__ __forceinline__ int warp_excl_sum(int v, int lane, int& total) {
  int inc = v;
#pragma unroll
  for (int step = 1; step < 32; step *= 2) {
    int const t = __shfl_up_sync(0xffffffffu, inc, step);
    if (lane >= step) inc += t;
  }
  total = __shfl_sync(0xffffffffu, inc, 31);
  return inc - v;
}

struct SharedState {
  int hist[kR0Bins];     // 16 KB (reused for R0/R1/R2 hist, tie buf, bitmaps)
  int prep_hist[260];    // 1 KB, pre-zeroed at kernel start
  int warp_sum[32];      // 128 B
  int sel_ids[kSlots];   // 2 KB
  uint32_t prefix_value;
  uint32_t prefix_mask;
  int threshold_bin_count;
  int remain;
  int valid_total;
  int target_valid;
  int sel_cnt;
  int eq_cnt;
  int out_base;
  int eq_base;
};

// 1-pass 257-bin (bucket 0 = invalid, 1..256 = hash(id)) prepare epilogue.
// Expects sh.prep_hist[0..256] pre-zeroed before entry.
template <int kThreads>
__device__ __forceinline__ void emit_prepare_1pass(
    SharedState& sh, PrepareParams const& prep, int row, int tid, int lane,
    int warp, int64_t* out_row) {
  constexpr uint32_t kMultiplier = 2654435761u;

  int64_t const pos_in = prep.positions[row];
  int const pos = (pos_in >= 0 && pos_in <= INT_MAX - 8) ? int(pos_in) : -1;
  int const live =
      (prep.active[row] && pos >= 0) ? min(kSlots, pos / kRegionTokens + 1) : 0;

  if (live < 128) {
    if (tid < kTopK) {
      out_row[tid] =
          (tid >= kSlots - live) ? prep.encode(row, pos, sh.sel_ids[tid]) : 0;
    }
    if (tid == 0) {
      out_row[kTopK] = live ? prep.encode(row, pos, sh.sel_ids[kTopK]) : 0;
    }
    return;
  }

  int id = -1;
  int bucket = 0;
  int local_rank = 0;
  bool valid = false;
  if (tid < kTopK) {
    id = (tid >= kSlots - live) ? sh.sel_ids[tid] : -1;
    valid = (id >= 0 && id <= pos / kRegionTokens);
    bucket = valid ? (1 + int((uint32_t(id) * kMultiplier) >> 24)) : 0;
    local_rank = atomicAdd(&sh.prep_hist[bucket], 1);
  }
  __syncthreads();

  // 257 buckets span 9 full warps (tid < 288). Keep all lanes in warp 8 active
  // for warp_sum32 so __shfl_xor_sync never reads inactive lanes.
  int excl_val = 0;
  if (tid < 288) {
    int const c = (tid < 257) ? sh.prep_hist[tid] : 0;
    int inc = c;
#pragma unroll
    for (int step = 1; step < 32; step *= 2) {
      int const v = __shfl_up_sync(0xffffffffu, inc, step);
      if (lane >= step) inc += v;
    }
    if (lane == 31) sh.warp_sum[warp] = inc;
    excl_val = inc - c;
  }
  __syncthreads();

  if (tid < 288) {
    int const prev =
        warp_sum32((lane < warp && lane < 9) ? sh.warp_sum[lane] : 0);
    if (tid < 257) sh.prep_hist[tid] = excl_val + prev;
  }
  __syncthreads();

  if (tid < kTopK) {
    out_row[sh.prep_hist[bucket] + local_rank] =
        valid ? prep.encode(row, pos, id) : 0;
  }
  if (tid == 0) {
    out_row[kTopK] = prep.encode(row, pos, sh.sel_ids[kTopK]);
  }
}

// Emit up to `max_emit` set bits from a 544-word ascending bitmap stored in
// `bm` (covering positions 0..17407) to `dst[base_off + 0 ..]`.
template <int kThreads, typename OutT>
__device__ __forceinline__ void emit_bitmap_ascending(
    SharedState& sh, uint32_t const* bm, OutT* dst, int base_off, int max_emit,
    int bm_words, int tid, int lane, int warp) {
  // Up to 544 words = 17 warps. Process in a single pass for 1024t, or 1-2
  // passes (0..511 then optional 512..543 when bm_words > 512) for 512t.
  int emitted = 0;
  if constexpr (kThreads == 1024) {
    int wtot = 0;
    uint32_t const w = (tid < bm_words) ? bm[tid] : 0u;
    int const woff = warp_excl_sum(__popc(w), lane, wtot);
    if (lane == 0 && warp < 17) sh.warp_sum[warp] = wtot;
    __syncthreads();

    int const bm_warps = (bm_words + 31) >> 5;
    if (warp < bm_warps) {
      int const prev =
          warp_sum32((lane < warp && lane < 17) ? sh.warp_sum[lane] : 0);
      if (tid < bm_words) {
        int rank = prev + woff;
        uint32_t m = w;
        while (m && rank < max_emit) {
          int const bit = __ffs(m) - 1;
          m &= m - 1;
          dst[base_off + rank] = static_cast<OutT>(tid * 32 + bit);
          ++rank;
        }
      }
    }
    __syncthreads();
  } else {
    // Pass 1: words 0..min(512, bm_words)-1 (up to 16 warps)
    uint32_t const w0 = (tid < bm_words) ? bm[tid] : 0u;
    int wtot0 = 0;
    int const woff0 = warp_excl_sum(__popc(w0), lane, wtot0);
    if (lane == 0) sh.warp_sum[warp] = wtot0;
    __syncthreads();

    int const wv0 = (lane < 16) ? sh.warp_sum[lane] : 0;
    emitted = warp_sum32(wv0);
    int const prev0 = warp_sum32((lane < warp && lane < 16) ? wv0 : 0);
    if (w0) {
      int rank = prev0 + woff0;
      uint32_t m = w0;
      while (m && rank < max_emit) {
        int const bit = __ffs(m) - 1;
        m &= m - 1;
        dst[base_off + rank] = static_cast<OutT>(tid * 32 + bit);
        ++rank;
      }
    }
    // Pass 2: words 512..bm_words-1 (1 warp, tid < 32), skipped for current <= 16384.
    if (bm_words > 512 && tid < 32 && emitted < max_emit) {
      uint32_t const w1 = (512 + tid < bm_words) ? bm[512 + tid] : 0u;
      int wtot1 = 0;
      int const woff1 = warp_excl_sum(__popc(w1), lane, wtot1);
      int rank = emitted + woff1;
      uint32_t m = w1;
      while (m && rank < max_emit) {
        int const bit = __ffs(m) - 1;
        m &= m - 1;
        dst[base_off + rank] = static_cast<OutT>((512 + tid) * 32 + bit);
        ++rank;
      }
    }
    __syncthreads();
  }
}

// Tier 3 (current > 17408, up to 1M tokens) inlined under __launch_bounds__.
// Populates sh.sel_ids (when kPrepare) or out_row (when !kPrepare) and lets
// the caller run the single shared epilogue so PrepareParams / emit_prepare
// are never duplicated in the kernel.
template <int kThreads, bool kPrepare>
__device__ __forceinline__ void streaming_select_fallback(
    SharedState& sh, float const* __restrict__ score_row, int64_t* out_row,
    int current, int sort_length, int tid, int lane, int warp) {
  constexpr int kGroups = 4;

  auto write_id = [&](int idx, int val) {
    if constexpr (kPrepare) {
      sh.sel_ids[idx] = val;
    } else {
      out_row[idx] = val;
    }
  };

  if (tid == 0) {
    sh.prefix_value = 0u;
    sh.prefix_mask = 0u;
    sh.threshold_bin_count = current;
    sh.remain = kTopK;
    sh.valid_total = 0;
    sh.target_valid = 0;
    sh.out_base = 0;
    sh.eq_base = 0;
  }
  __syncthreads();

#pragma unroll
  for (int round = 0; round < 4; ++round) {
    int const shift = 24 - round * 8;
    bool const privatize = (round == 0) || (sh.threshold_bin_count > 512);
    int const prior_remain = sh.remain;

    if (privatize) {
      for (int b = tid; b < kGroups * 256; b += kThreads) sh.hist[b] = 0;
    } else if (tid < 256) {
      sh.hist[tid] = 0;
    }
    int* row_hist = privatize ? &sh.hist[(warp & (kGroups - 1)) * 256] : sh.hist;
    __syncthreads();

    uint32_t const pval = sh.prefix_value;
    uint32_t const pmask = sh.prefix_mask;
    for (int pos = tid; pos < current; pos += kThreads) {
      uint32_t const k = fast_ordered_key(score_row[pos]);
      if (k != 0u && (k & pmask) == pval) {
        atomicAdd(&row_hist[(k >> shift) & 255u], 1);
      }
    }
    __syncthreads();

    int bin_count = 0;
    if (tid < 256) {
      if (privatize) {
#pragma unroll
        for (int g = 0; g < kGroups; ++g) bin_count += sh.hist[g * 256 + tid];
      } else {
        bin_count = sh.hist[tid];
      }
    }
    int suffix = bin_count;
    if (tid < 256) {
#pragma unroll
      for (int step = 1; step < 32; step *= 2) {
        int const v = __shfl_down_sync(0xffffffffu, suffix, step);
        if (lane + step < 32) suffix += v;
      }
      if (lane == 0) sh.warp_sum[warp] = suffix;
    }
    __syncthreads();

    if (round == 0 && tid == 0) {
      int total_v = 0;
#pragma unroll
      for (int w = 0; w < 8; ++w) total_v += sh.warp_sum[w];
      int const nan_count = current - total_v;
      int const tv = max(0, min(kTopK, current) - nan_count);
      sh.valid_total = total_v;
      sh.target_valid = tv;
      sh.remain = tv;
    }
    if (round == 0) __syncthreads();

    if (sh.target_valid <= 0 || sh.target_valid >= sh.valid_total) break;

    if (tid < 256) {
      int const higher_warps =
          warp_sum32((lane > warp && lane < 8) ? sh.warp_sum[lane] : 0);
      int const inc_suffix = suffix + higher_warps;
      int const exc_suffix = inc_suffix - bin_count;
      // The winning bin publishes sh.remain for the next radix round.
      int const rem = round == 0 ? sh.target_valid : prior_remain;
      if (exc_suffix < rem && inc_suffix >= rem) {
        sh.prefix_value = pval | (uint32_t(tid) << shift);
        sh.prefix_mask = pmask | (0xffu << shift);
        sh.threshold_bin_count = bin_count;
        sh.remain = rem - exc_suffix;
      }
    }
    __syncthreads();
  }

  int const target_valid = sh.target_valid;
  int const valid_total = sh.valid_total;
  int const pad_total = kTopK - target_valid;

  if (tid < pad_total) write_id(tid, -1);

  if (target_valid > 0) {
    uint32_t const prefix = sh.prefix_value;
    int const need = sh.remain;
    bool const all_valid = (target_valid >= valid_total);
    bool const inclusive = all_valid || (need >= sh.threshold_bin_count);

    if (tid == 0) {
      sh.out_base = pad_total;
      sh.eq_base = 0;
    }
    __syncthreads();

    // Streaming ascending emit in 4096-element chunks using 128-word bitmaps
    // stored in sh.hist[0..255] (zero CUB dependency).
    constexpr int kChunk = 4096;
    constexpr int kChunkWords = kChunk / 32;  // 128
    uint32_t* above_bm = reinterpret_cast<uint32_t*>(sh.hist);
    uint32_t* eq_bm = reinterpret_cast<uint32_t*>(sh.hist + kChunkWords);

    for (int base = 0; base < current; base += kChunk) {
      int const chunk_len = min(kChunk, current - base);
      int const nwords = (chunk_len + 31) >> 5;
      for (int off = tid; off < chunk_len; off += kThreads) {
        uint32_t const k = fast_ordered_key(score_row[base + off]);
        unsigned const above = __ballot_sync(
            0xffffffffu,
            k != 0u && (all_valid || (inclusive ? (k >= prefix) : (k > prefix))));
        unsigned const eq = __ballot_sync(
            0xffffffffu, !inclusive && k != 0u && k == prefix);
        if (lane == 0) {
          above_bm[off >> 5] = above;
          eq_bm[off >> 5] = eq;
        }
      }
      __syncthreads();

      // Snapshot the chunk bases before the shared scan barrier. The final
      // thread updates the shared bases while other warps emit this chunk.
      int const out_base = sh.out_base;
      int const eq_base = sh.eq_base;
      // 4-warp exclusive sum over 128 words (tid < 128).
      if (tid < kChunkWords) {
        unsigned const above = (tid < nwords) ? above_bm[tid] : 0u;
        unsigned const equal = (tid < nwords) ? eq_bm[tid] : 0u;
        int const c_above = __popc(above);
        int const c_eq = __popc(equal);
        int const packed = (c_above << 16) | c_eq;
        int wtot = 0;
        int const woff = warp_excl_sum(packed, lane, wtot);
        if (lane == 0) sh.warp_sum[warp] = wtot;
        __syncwarp();
        // Wait for all 4 warps via barrier outside if(tid < 128).
        sh.hist[256 + tid] = woff;
      }
      __syncthreads();

      if (tid < kChunkWords) {
        unsigned const above = (tid < nwords) ? above_bm[tid] : 0u;
        unsigned const equal = (tid < nwords) ? eq_bm[tid] : 0u;
        int const c_above = __popc(above);
        int const c_eq = __popc(equal);
        int const prev_packed =
            warp_sum32((lane < warp && lane < 4) ? sh.warp_sum[lane] : 0);
        int const offset = prev_packed + sh.hist[256 + tid];
        int const eq_before = eq_base + (offset & 65535);
        int const eq_rem_before =
            max(0, min(eq_before, need) - min(eq_base, need));
        int out_pos = out_base + (offset >> 16) + eq_rem_before;

        unsigned take_eq = 0u;
        if (eq_before < need && equal != 0u) {
          int const can_take = min(c_eq, need - eq_before);
          if (can_take == c_eq) {
            take_eq = equal;
          } else {
            unsigned tmp = equal;
            for (int j = 0; j < can_take && tmp; ++j) {
              take_eq |= tmp & -tmp;
              tmp &= tmp - 1;
            }
          }
        }
        unsigned selected = above | take_eq;
        while (selected) {
          write_id(out_pos++, base + tid * 32 + __ffs(selected) - 1);
          selected &= selected - 1;
        }
        if (tid == kChunkWords - 1) {
          int const total_above = (offset >> 16) + c_above;
          int const eq_after = eq_before + c_eq;
          int const eq_taken = max(0, min(eq_after, need) - min(eq_base, need));
          sh.out_base = out_base + total_above + eq_taken;
          sh.eq_base = eq_after;
        }
      }
      __syncthreads();
    }
  }

  if (tid == 0) write_id(kTopK, sort_length);
  if constexpr (kPrepare) {
    __syncthreads();
  }
}

template <int kThreads, bool kPrepare>
__global__ __launch_bounds__(kThreads, kThreads == 512 ? 2 : 1)
void step5_dsa_decode_fused_select_kernel(
    float const* __restrict__ scores, int64_t const* __restrict__ query_current,
    int64_t* __restrict__ out_buf, int regions, PrepareParams prep) {
  // kThreads == 512:  16 vec4 = 8192 + 2 tail = 9216 in regs (+ 8192 smem_keys)
  // kThreads == 1024: 16 vec4 = 16384 + 1 tail = 17408 ALL in regs (0 smem)
  constexpr int kVec4Iters = 4;
  constexpr int kVec4Limit = kVec4Iters * kThreads * 4;
  constexpr int kTailScalars = (kThreads == 512) ? 2 : 1;
  constexpr int kRegCap = kVec4Limit + kTailScalars * kThreads;
  constexpr int kKeysPerThread = kVec4Iters * 4 + kTailScalars;
  constexpr int kWarpsPerBlock = kThreads / 32;
  constexpr int kR0BinsPerThread = kR0Bins / kThreads;  // 8 (512t) or 4 (1024t)

  __shared__ SharedState sh;
  extern __shared__ uint32_t smem_keys[];

  int const row = blockIdx.x;
  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const warp = tid >> 5;

  int64_t const current_in = query_current[row];
  int const current = static_cast<int>(
      current_in <= 0 ? 0 : min(current_in, int64_t(regions - 1)));
  int const sort_length = static_cast<int>(
      current_in <= 0 ? 0 : min(current_in, int64_t(regions)));

  float const* score_row = scores + int64_t(row) * regions;
  int64_t* out_row = out_buf + int64_t(row) * kSlots;

  if (current == 0) {
    if (tid < kTopK) out_row[tid] = kPrepare ? 0 : -1;
    if (tid == 0) {
      if constexpr (kPrepare) {
        int64_t const pos_in = prep.positions[row];
        int const pos =
            (pos_in >= 0 && pos_in <= INT_MAX - 8) ? int(pos_in) : -1;
        out_row[kTopK] =
            (prep.active[row] && pos >= 0) ? prep.encode(row, pos, 0) : 0;
      } else {
        out_row[kTopK] = 0;
      }
    }
    return;
  }

  // Fast path for short-history rows (current <= kTopK): bypass the 16 KB
  // radix histogram and emit valid ascending IDs in a single barrier.
  if constexpr (!kPrepare) {
    if (current <= kTopK) {
      bool const ok =
          (tid < current) && (fast_ordered_key(score_row[tid]) != 0u);
      unsigned const mask = __ballot_sync(0xffffffffu, ok);
      if (lane == 0 && warp < 16) sh.warp_sum[warp] = __popc(mask);
      __syncthreads();

      int const wv = (lane < 16) ? sh.warp_sum[lane] : 0;
      int const valid_total = warp_sum32(wv);
      int const prev = warp_sum32((lane < warp && lane < 16) ? wv : 0);
      int const pad_total = kTopK - valid_total;
      if (tid < pad_total) out_row[tid] = -1;
      if (ok) {
        int const rank = prev + __popc(mask & ((1u << lane) - 1u));
        out_row[pad_total + rank] = tid;
      }
      if (tid == 0) out_row[kTopK] = sort_length;
      return;
    }
  }

  // Pre-zero sh.prep_hist so epilogue needs 1 fewer __syncthreads() (used by
  // both Tier 1/2 and Tier 3).
  if constexpr (kPrepare) {
    if (tid < 260) sh.prep_hist[tid] = 0;
  }

  if (current > kMaxHybridCached) {
    streaming_select_fallback<kThreads, kPrepare>(
        sh, score_row, out_row, current, sort_length, tid, lane, warp);
    if constexpr (kPrepare) {
      emit_prepare_1pass<kThreads>(sh, prep, row, tid, lane, warp, out_row);
    }
    return;
  }

  // Vectorized int4 zeroing of sh.hist (4096 ints = 1024 int4s).
  int4* hist_v4 = reinterpret_cast<int4*>(sh.hist);
  constexpr int kR0V4 = kR0Bins / 4;
  int4 const z4 = make_int4(0, 0, 0, 0);
#pragma unroll
  for (int i = tid; i < kR0V4; i += kThreads) {
    hist_v4[i] = z4;
  }
  if (tid == 0) {
    sh.prefix_value = 0u;
    sh.prefix_mask = 0u;
    sh.threshold_bin_count = current;
    sh.remain = 0;
    sh.sel_cnt = 0;
    sh.eq_cnt = 0;
  }
  __syncthreads();

  bool const has_extra = (kThreads == 512) && (current > kRegCap);
  int const extra_len = has_extra ? (current - kRegCap) : 0;

  // PASS 0: float4 load + fast_ordered_key + 12-bit Round-0 histogram.
  uint32_t reg_keys[kKeysPerThread];
  int const vec4_full = min(current, kVec4Limit) >> 2;
  float4 const* score_v4 = reinterpret_cast<float4 const*>(score_row);
#pragma unroll
  for (int v = 0; v < kVec4Iters; ++v) {
    int const idx4 = tid + v * kThreads;
    if (idx4 < vec4_full) {
      float4 const fv = score_v4[idx4];
      uint32_t const k0 = fast_ordered_key(fv.x);
      uint32_t const k1 = fast_ordered_key(fv.y);
      uint32_t const k2 = fast_ordered_key(fv.z);
      uint32_t const k3 = fast_ordered_key(fv.w);
      reg_keys[v * 4 + 0] = k0;
      reg_keys[v * 4 + 1] = k1;
      reg_keys[v * 4 + 2] = k2;
      reg_keys[v * 4 + 3] = k3;
      if (k0) atomicAdd(&sh.hist[k0 >> kR0Shift], 1);
      if (k1) atomicAdd(&sh.hist[k1 >> kR0Shift], 1);
      if (k2) atomicAdd(&sh.hist[k2 >> kR0Shift], 1);
      if (k3) atomicAdd(&sh.hist[k3 >> kR0Shift], 1);
    } else {
      int const base = idx4 * 4;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        uint32_t const k =
            (base + c < current) ? fast_ordered_key(score_row[base + c]) : 0u;
        reg_keys[v * 4 + c] = k;
        if (k) atomicAdd(&sh.hist[k >> kR0Shift], 1);
      }
    }
  }
  if (current > kVec4Limit) {
#pragma unroll
    for (int t = 0; t < kTailScalars; ++t) {
      int const pos = kVec4Limit + t * kThreads + tid;
      uint32_t const k = (pos < current) ? fast_ordered_key(score_row[pos]) : 0u;
      reg_keys[kVec4Iters * 4 + t] = k;
      if (k) atomicAdd(&sh.hist[k >> kR0Shift], 1);
    }
  } else {
#pragma unroll
    for (int t = 0; t < kTailScalars; ++t) reg_keys[kVec4Iters * 4 + t] = 0u;
  }
  if constexpr (kThreads == 512) {
    if (has_extra) {
      float4 const* extra_v4 =
          reinterpret_cast<float4 const*>(score_row + kRegCap);
      uint4* smem_v4 = reinterpret_cast<uint4*>(smem_keys);
      int const extra_full = extra_len >> 2;
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        int const idx4 = tid + v * kThreads;
        if (idx4 < extra_full) {
          float4 const fv = extra_v4[idx4];
          uint32_t const k0 = fast_ordered_key(fv.x);
          uint32_t const k1 = fast_ordered_key(fv.y);
          uint32_t const k2 = fast_ordered_key(fv.z);
          uint32_t const k3 = fast_ordered_key(fv.w);
          smem_v4[idx4] = make_uint4(k0, k1, k2, k3);
          if (k0) atomicAdd(&sh.hist[k0 >> kR0Shift], 1);
          if (k1) atomicAdd(&sh.hist[k1 >> kR0Shift], 1);
          if (k2) atomicAdd(&sh.hist[k2 >> kR0Shift], 1);
          if (k3) atomicAdd(&sh.hist[k3 >> kR0Shift], 1);
        } else {
          int const base = idx4 * 4;
          uint32_t kv[4];
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            uint32_t const k =
                (base + c < extra_len)
                    ? fast_ordered_key(score_row[kRegCap + base + c])
                    : 0u;
            kv[c] = k;
            if (k) atomicAdd(&sh.hist[k >> kR0Shift], 1);
          }
          smem_v4[idx4] = make_uint4(kv[0], kv[1], kv[2], kv[3]);
        }
      }
    }
  }
  __syncthreads();

  // Round-0 suffix reduction (1 barrier, zero extra register arrays).
  int const my_bin_base = tid * kR0BinsPerThread;
  int tsum = 0;
#pragma unroll
  for (int i = 0; i < kR0BinsPerThread; ++i) {
    tsum += sh.hist[my_bin_base + i];
  }
  int wsuf = tsum;
#pragma unroll
  for (int step = 1; step < 32; step *= 2) {
    int const v = __shfl_down_sync(0xffffffffu, wsuf, step);
    if (lane + step < 32) wsuf += v;
  }
  if (lane == 0) sh.warp_sum[warp] = wsuf;
  __syncthreads();

  int const wv0 = (lane < kWarpsPerBlock) ? sh.warp_sum[lane] : 0;
  int const total_v = warp_sum32(wv0);
  int const higher_warps =
      warp_sum32((lane > warp && lane < kWarpsPerBlock) ? wv0 : 0);
  int const nan_count = current - total_v;
  int const tv = max(0, min(kTopK, current) - nan_count);
  int const t_suf_hi = wsuf + higher_warps;
  int const t_suf_lo = t_suf_hi - tsum;
  if (tid == 0) {
    sh.valid_total = total_v;
    sh.target_valid = tv;
    if (tv == 0 || tv >= total_v) sh.remain = tv;
  }
  if (tv > 0 && tv < total_v && t_suf_lo < tv && t_suf_hi >= tv) {
    int run = t_suf_lo;
    for (int i = kR0BinsPerThread - 1; i >= 0; --i) {
      int const c = sh.hist[my_bin_base + i];
      int const next_run = run + c;
      if (run < tv && next_run >= tv) {
        sh.prefix_value = uint32_t(my_bin_base + i) << kR0Shift;
        sh.prefix_mask = kR0Mask << kR0Shift;
        sh.threshold_bin_count = c;
        sh.remain = (tv - run == c) ? 0 : (tv - run);
        break;
      }
      run = next_run;
    }
  }
  __syncthreads();

  // ROUNDS 1 & 2 (10-bit each). Early-exit as soon as remain == 0 (exact bin
  // boundary) or threshold_bin_count <= kDirectRankMax (SMEM direct-rank).
  if (sh.target_valid > 0 && sh.target_valid < sh.valid_total) {
#pragma unroll
    for (int r = 1; r <= 2; ++r) {
      int const rem = sh.remain;
      if (rem == 0 || sh.threshold_bin_count <= kDirectRankMax) break;
      constexpr int kRBins = kR1Bins;  // 1024 for both R1 and R2
      int const shift = (r == 1) ? kR1Shift : 0;
      uint32_t const mask = (r == 1) ? kR1Mask : kR2Mask;

      for (int b = tid; b < kRBins; b += kThreads) sh.hist[b] = 0;
      __syncthreads();

      uint32_t const pval = sh.prefix_value;
      uint32_t const pmask = sh.prefix_mask;
#pragma unroll
      for (int i = 0; i < kKeysPerThread; ++i) {
        uint32_t const k = reg_keys[i];
        if (k && (k & pmask) == pval) {
          atomicAdd(&sh.hist[(k >> shift) & mask], 1);
        }
      }
      if constexpr (kThreads == 512) {
        if (has_extra) {
          uint4 const* smem_v4 = reinterpret_cast<uint4 const*>(smem_keys);
#pragma unroll
          for (int v = 0; v < 4; ++v) {
            uint4 const kv = smem_v4[tid + v * kThreads];
            if (kv.x && (kv.x & pmask) == pval)
              atomicAdd(&sh.hist[(kv.x >> shift) & mask], 1);
            if (kv.y && (kv.y & pmask) == pval)
              atomicAdd(&sh.hist[(kv.y >> shift) & mask], 1);
            if (kv.z && (kv.z & pmask) == pval)
              atomicAdd(&sh.hist[(kv.z >> shift) & mask], 1);
            if (kv.w && (kv.w & pmask) == pval)
              atomicAdd(&sh.hist[(kv.w >> shift) & mask], 1);
          }
        }
      }
      __syncthreads();

      constexpr int kRPerT = kRBins / kThreads;  // 2 (512t) or 1 (1024t)
      int const b0 = tid * kRPerT;
      int sum_b = 0;
#pragma unroll
      for (int i = 0; i < kRPerT; ++i) sum_b += sh.hist[b0 + i];
      int suf = sum_b;
#pragma unroll
      for (int step = 1; step < 32; step *= 2) {
        int const v = __shfl_down_sync(0xffffffffu, suf, step);
        if (lane + step < 32) suf += v;
      }
      if (lane == 0) sh.warp_sum[warp] = suf;
      __syncthreads();

      int const wv = (lane < kWarpsPerBlock) ? sh.warp_sum[lane] : 0;
      int const higher_w =
          warp_sum32((lane > warp && lane < kWarpsPerBlock) ? wv : 0);
      int const hi = suf + higher_w;
      int const lo = hi - sum_b;
      if (lo < rem && hi >= rem) {
        int run = lo;
        for (int i = kRPerT - 1; i >= 0; --i) {
          int const c = sh.hist[b0 + i];
          int const next_run = run + c;
          if (run < rem && next_run >= rem) {
            sh.prefix_value = pval | (uint32_t(b0 + i) << shift);
            sh.prefix_mask = pmask | (mask << shift);
            sh.threshold_bin_count = c;
            sh.remain = ((rem - run) == c) ? 0 : (rem - run);
            break;
          }
          run = next_run;
        }
      }
      __syncthreads();
    }
  }

  // EMIT: bitmask single-atomic-per-warp into sh.sel_ids + SMEM Direct-Rank
  // for <= kDirectRankMax candidates (skips R2 on 99.9%+ of real rows and
  // handles exact stable tie-breaking in 1 pass).
  int const target_valid = sh.target_valid;
  int const valid_total = sh.valid_total;
  int const selected_count = min(kTopK, current);
  int const pad_count = kTopK - selected_count;

  if (tid < pad_count) sh.sel_ids[tid] = -1;
  if (tid < selected_count - target_valid) {
    sh.sel_ids[pad_count + target_valid + tid] = -1;
  }

  if (target_valid > 0) {
    uint32_t const pval = sh.prefix_value;
    uint32_t const pmask = sh.prefix_mask;
    int const need = sh.remain;
    int const bin_cnt = sh.threshold_bin_count;
    bool const all_valid = (target_valid >= valid_total);
    bool const inclusive = all_valid || (need == 0);
    bool const direct_rank = !inclusive && (bin_cnt <= kDirectRankMax);

    uint32_t take_bits = 0u;
    uint32_t eq_bits = 0u;
#pragma unroll
    for (int i = 0; i < kKeysPerThread; ++i) {
      uint32_t const k = reg_keys[i];
      if (all_valid) {
        if (k) take_bits |= (1u << i);
      } else {
        uint32_t const km = k & pmask;
        if (inclusive) {
          if (k && km >= pval) take_bits |= (1u << i);
        } else {
          if (km > pval) take_bits |= (1u << i);
          else if (k && km == pval) eq_bits |= (1u << i);
        }
      }
    }

    int wtot = 0;
    int const woff = warp_excl_sum(__popc(take_bits), lane, wtot);
    if (wtot > 0) {
      int base = 0;
      if (lane == 0) base = atomicAdd(&sh.sel_cnt, wtot);
      base = __shfl_sync(0xffffffffu, base, 0);
      int slot = pad_count + base + woff;
      uint32_t m = take_bits;
      while (m) {
        int const idx = __ffs(m) - 1;
        m &= m - 1;
        int const pos =
            (idx < kVec4Iters * 4)
                ? ((tid + (idx >> 2) * kThreads) * 4 + (idx & 3))
                : (kVec4Limit + (idx - kVec4Iters * 4) * kThreads + tid);
        if (slot < kTopK) sh.sel_ids[slot++] = pos;
      }
    }

    uint32_t* cand_key = reinterpret_cast<uint32_t*>(sh.hist);
    int* cand_pos = sh.hist + kDirectRankMax;
    if (direct_rank) {
      int ewtot = 0;
      int const ewoff = warp_excl_sum(__popc(eq_bits), lane, ewtot);
      if (ewtot > 0) {
        int base = 0;
        if (lane == 0) base = atomicAdd(&sh.eq_cnt, ewtot);
        base = __shfl_sync(0xffffffffu, base, 0);
        int slot = base + ewoff;
        uint32_t m = eq_bits;
        while (m) {
          int const idx = __ffs(m) - 1;
          m &= m - 1;
          int const pos =
              (idx < kVec4Iters * 4)
                  ? ((tid + (idx >> 2) * kThreads) * 4 + (idx & 3))
                  : (kVec4Limit + (idx - kVec4Iters * 4) * kThreads + tid);
          if (slot < kDirectRankMax) {
            cand_key[slot] = fast_ordered_key(score_row[pos]);
            cand_pos[slot] = pos;
            ++slot;
          }
        }
      }
    }

    if constexpr (kThreads == 512) {
      if (has_extra) {
        uint4 const* smem_v4 = reinterpret_cast<uint4 const*>(smem_keys);
        uint32_t etake = 0u;
        uint32_t eeq = 0u;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          uint4 const kv = smem_v4[tid + v * kThreads];
          uint32_t const ks[4] = {kv.x, kv.y, kv.z, kv.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            int const bit = v * 4 + c;
            uint32_t const k = ks[c];
            if (all_valid) {
              if (k) etake |= (1u << bit);
            } else {
              uint32_t const km = k & pmask;
              if (inclusive) {
                if (k && km >= pval) etake |= (1u << bit);
              } else {
                if (km > pval) etake |= (1u << bit);
                else if (k && km == pval) eeq |= (1u << bit);
              }
            }
          }
        }
        int ewt = 0;
        int const ewo = warp_excl_sum(__popc(etake), lane, ewt);
        if (ewt > 0) {
          int base = 0;
          if (lane == 0) base = atomicAdd(&sh.sel_cnt, ewt);
          base = __shfl_sync(0xffffffffu, base, 0);
          int slot = pad_count + base + ewo;
          uint32_t m = etake;
          while (m) {
            int const idx = __ffs(m) - 1;
            m &= m - 1;
            int const pos =
                kRegCap + (tid + (idx >> 2) * kThreads) * 4 + (idx & 3);
            if (slot < kTopK) sh.sel_ids[slot++] = pos;
          }
        }
        if (direct_rank) {
          int ewtot = 0;
          int const ewoff = warp_excl_sum(__popc(eeq), lane, ewtot);
          if (ewtot > 0) {
            int base = 0;
            if (lane == 0) base = atomicAdd(&sh.eq_cnt, ewtot);
            base = __shfl_sync(0xffffffffu, base, 0);
            int slot = base + ewoff;
            uint32_t m = eeq;
            while (m) {
              int const idx = __ffs(m) - 1;
              m &= m - 1;
              int const pos =
                  kRegCap + (tid + (idx >> 2) * kThreads) * 4 + (idx & 3);
              if (slot < kDirectRankMax) {
                cand_key[slot] = fast_ordered_key(score_row[pos]);
                cand_pos[slot] = pos;
                ++slot;
              }
            }
          }
        }
      }
    }
    __syncthreads();

    if (!inclusive && need > 0) {
      if (direct_rank) {
        int const nc = sh.eq_cnt;
        if (tid < nc) {
          uint32_t const mk = cand_key[tid];
          int const mp = cand_pos[tid];
          int rank = 0;
          for (int j = 0; j < nc; ++j) {
            uint32_t const kj = cand_key[j];
            if (kj > mk || (kj == mk && cand_pos[j] < mp)) ++rank;
          }
          if (rank < need) {
            sh.sel_ids[pad_count + sh.sel_cnt + rank] = mp;
          }
        }
        __syncthreads();
      } else {
        // Exact O(1) ascending bitmap fallback for > kDirectRankMax identical
        // threshold scores (e.g. all_ties where need == 512).
        int const bm_words = (current + 31) >> 5;
        uint32_t* eq_bm = reinterpret_cast<uint32_t*>(sh.hist);
        for (int w = tid; w < bm_words; w += kThreads) eq_bm[w] = 0u;
        __syncthreads();

        uint32_t m = eq_bits;
        while (m) {
          int const idx = __ffs(m) - 1;
          m &= m - 1;
          int const pos =
              (idx < kVec4Iters * 4)
                  ? ((tid + (idx >> 2) * kThreads) * 4 + (idx & 3))
                  : (kVec4Limit + (idx - kVec4Iters * 4) * kThreads + tid);
          atomicOr(&eq_bm[pos >> 5], 1u << (pos & 31));
        }
        if constexpr (kThreads == 512) {
          if (has_extra) {
            uint4 const* smem_v4 = reinterpret_cast<uint4 const*>(smem_keys);
#pragma unroll
            for (int v = 0; v < 4; ++v) {
              uint4 const kv = smem_v4[tid + v * kThreads];
              int const base = kRegCap + (tid + v * kThreads) * 4;
              if (kv.x == pval)
                atomicOr(&eq_bm[(base + 0) >> 5], 1u << ((base + 0) & 31));
              if (kv.y == pval)
                atomicOr(&eq_bm[(base + 1) >> 5], 1u << ((base + 1) & 31));
              if (kv.z == pval)
                atomicOr(&eq_bm[(base + 2) >> 5], 1u << ((base + 2) & 31));
              if (kv.w == pval)
                atomicOr(&eq_bm[(base + 3) >> 5], 1u << ((base + 3) & 31));
            }
          }
        }
        __syncthreads();

        emit_bitmap_ascending<kThreads, int>(
            sh, eq_bm, sh.sel_ids, pad_count + sh.sel_cnt, need, bm_words, tid,
            lane, warp);
      }
    }
  }

  if (tid == 0) sh.sel_ids[kTopK] = sort_length;
  __syncthreads();

  if constexpr (kPrepare) {
    emit_prepare_1pass<kThreads>(sh, prep, row, tid, lane, warp, out_row);
  } else {
    // 3-in-1 path: output must be strictly ascending: [-1 pad] + valid IDs.
    int const pad_total = kTopK - target_valid;
    if (tid < pad_total) out_row[tid] = -1;
    if (target_valid > 0) {
      int const bm_words = (current + 31) >> 5;
      uint32_t* sel_bm = reinterpret_cast<uint32_t*>(sh.hist);
      for (int w = tid; w < bm_words; w += kThreads) sel_bm[w] = 0u;
      __syncthreads();

      if (tid < target_valid) {
        int const id = sh.sel_ids[pad_count + tid];
        if (id >= 0 && id < kMaxHybridCached) {
          atomicOr(&sel_bm[id >> 5], 1u << (id & 31));
        }
      }
      __syncthreads();

      emit_bitmap_ascending<kThreads, int64_t>(
          sh, sel_bm, out_row, pad_total, target_valid, bm_words, tid, lane,
          warp);
    }
    if (tid == 0) out_row[kTopK] = sort_length;
  }
}

template <bool kPrepare>
inline void launch_fused_select(float const* scores_ptr,
                                int64_t const* current_ptr, int64_t* out_ptr,
                                int rows, int regions,
                                PrepareParams const& prep,
                                hggcStream_t stream) {
  static bool smem_configured = false;
  if (!smem_configured) {
    hggcFuncSetAttribute(step5_dsa_decode_fused_select_kernel<512, false>,
                         hggcFuncAttributeMaxDynamicSharedMemorySize, 65536);
    hggcFuncSetAttribute(step5_dsa_decode_fused_select_kernel<512, true>,
                         hggcFuncAttributeMaxDynamicSharedMemorySize, 65536);
    smem_configured = true;
  }
  if (rows <= kSmallGridThreshold) {
    step5_dsa_decode_fused_select_kernel<1024, kPrepare>
        <<<rows, 1024, 0, stream>>>(scores_ptr, current_ptr, out_ptr, regions,
                                    prep);
  } else {
    size_t const dyn_smem = (regions > kMaxRegCached512)
                                ? size_t(kMaxSmemExtra512) * sizeof(uint32_t)
                                : 0;
    step5_dsa_decode_fused_select_kernel<512, kPrepare>
        <<<rows, 512, dyn_smem, stream>>>(scores_ptr, current_ptr, out_ptr,
                                          regions, prep);
  }
}

void step5_dsa_decode_fused_select(torch::Tensor const& scores,
                                   torch::Tensor const& query_current,
                                   torch::Tensor const& sorted_output) {
  TORCH_CHECK(scores.scalar_type() == torch::kFloat32 && scores.dim() == 3 &&
                  scores.size(1) == 1 && scores.is_contiguous(),
              "scores must be contiguous float32 [rows,1,regions]");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(scores.data_ptr<float>()) & 15) ==
                      0 &&
                  scores.size(2) > 0 && (scores.size(2) % 4) == 0,
              "scores must be 16-byte aligned with regions > 0 and divisible by 4");
  TORCH_CHECK(query_current.scalar_type() == torch::kInt64 &&
                  query_current.dim() == 1 &&
                  query_current.size(0) == scores.size(0) &&
                  query_current.is_contiguous(),
              "query_current must be contiguous int64 [rows]");
  auto expected = std::vector<int64_t>{scores.size(0), kSlots};
  TORCH_CHECK(sorted_output.scalar_type() == torch::kInt64 &&
                  sorted_output.sizes() == expected &&
                  sorted_output.is_contiguous() && sorted_output.is_cuda() &&
                  sorted_output.device() == scores.device(),
              "sorted_output must be contiguous int64 [rows,513]");
  at::assert_no_internal_overlap(sorted_output);
  at::assert_no_overlap(sorted_output, scores);
  at::assert_no_overlap(sorted_output, query_current);

  int const rows = static_cast<int>(scores.size(0));
  int const regions = static_cast<int>(scores.size(2));
  auto stream = get_current_cuda_stream(scores.device().index());
  PrepareParams empty_prep{};
  launch_fused_select<false>(scores.data_ptr<float>(),
                             query_current.data_ptr<int64_t>(),
                             sorted_output.data_ptr<int64_t>(), rows, regions,
                             empty_prep, stream);
  hggcError_t const error = hggcGetLastError();
  TORCH_CHECK(error == hggcSuccess,
              "Step5 DSA decode fused select launch failed: ",
              hggcGetErrorString(error));
}

void step5_dsa_decode_select_and_prepare(
    torch::Tensor const& scores, torch::Tensor const& query_current,
    torch::Tensor const& kv_cache, torch::Tensor const& block_table,
    torch::Tensor const& positions, torch::Tensor const& active,
    torch::Tensor& packed_output, int64_t query_len) {
  TORCH_CHECK(scores.is_cuda() && scores.scalar_type() == torch::kFloat32 &&
                  scores.dim() == 2 && scores.is_contiguous(),
              "scores must be contiguous float32 [rows,regions]");
  int64_t const rows = scores.size(0);
  int64_t const regions = scores.size(1);
  TORCH_CHECK((reinterpret_cast<uintptr_t>(scores.data_ptr<float>()) & 15) ==
                      0 &&
                  (regions % 4) == 0,
              "scores must be 16-byte aligned with regions divisible by 4");
  TORCH_CHECK(rows > 0 && regions > 0 &&
                  query_current.scalar_type() == torch::kInt64 &&
                  query_current.dim() == 1 && query_current.size(0) == rows &&
                  query_current.is_contiguous(),
              "query_current must be contiguous int64 [rows]");
  TORCH_CHECK(positions.scalar_type() == torch::kInt64 &&
                  positions.dim() == 1 && positions.size(0) == rows &&
                  positions.is_contiguous(),
              "positions must be contiguous int64 [rows]");
  TORCH_CHECK(active.scalar_type() == torch::kBool && active.dim() == 1 &&
                  active.size(0) == rows && active.is_contiguous(),
              "active must be contiguous bool [rows]");
  TORCH_CHECK(block_table.scalar_type() == torch::kInt32 &&
                  block_table.dim() == 2 && block_table.is_contiguous(),
              "block_table must be contiguous int32 [reqs,pages]");
  auto expected = std::vector<int64_t>{rows, kSlots};
  TORCH_CHECK(packed_output.scalar_type() == torch::kInt64 &&
                  packed_output.sizes() == expected &&
                  packed_output.is_contiguous() && packed_output.is_cuda() &&
                  packed_output.device() == scores.device(),
              "packed_output must be contiguous int64 [rows,513]");
  at::assert_no_internal_overlap(packed_output);
  at::assert_no_overlap(packed_output, scores);
  at::assert_no_overlap(packed_output, query_current);

  TORCH_CHECK(kv_cache.dim() == 4,
              "kv_cache must have shape [pages, groups, block, 384]");
  TORCH_CHECK(block_table.size(1) <= INT_MAX, "block table is too wide");
  int64_t const block = kv_cache.size(2);
  TORCH_CHECK(block == 16 || block == 32 ||
                  (block >= 64 && block <= INT_MAX && block % 64 == 0),
              "unsupported KV block size");
  unsigned const regions_per_page = block / kRegionTokens;
  int const shift = (regions_per_page & (regions_per_page - 1)) == 0
      ? __builtin_ctz(regions_per_page) : -1;
  PrepareParams prep{};
  prep.table = block_table.data_ptr<int32_t>();
  prep.positions = positions.data_ptr<int64_t>();
  prep.active = active.data_ptr<bool>();
  prep.block_stride = kv_cache.stride(0);
  prep.token_stride = kv_cache.stride(2);
  prep.table_stride = block_table.stride(0);
  prep.region_shift = shift;
  prep.regions_per_page = regions_per_page;
  prep.page_count = static_cast<int>(kv_cache.size(0));
  prep.table_width = static_cast<int>(block_table.size(1));
  prep.requests = static_cast<int>(block_table.size(0));
  prep.rows_per_request = static_cast<int>(kv_cache.size(1) * query_len);

  auto stream = get_current_cuda_stream(scores.device().index());
  launch_fused_select<true>(scores.data_ptr<float>(),
                            query_current.data_ptr<int64_t>(),
                            packed_output.data_ptr<int64_t>(),
                            static_cast<int>(rows), static_cast<int>(regions),
                            prep, stream);
  hggcError_t const error = hggcGetLastError();
  TORCH_CHECK(error == hggcSuccess,
              "Step5 DSA decode select_and_prepare launch failed: ",
              hggcGetErrorString(error));
}

}  // namespace step5_dsa_decode_fused
