// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Single-CTA fused Step-5 DSA Decode:
//   FP8 E4M3 score_native (query_len == 4, MTP=3 verify)
// + 3-round [12-bit, 10-bit, 10-bit] exact radix Top-512 selection
// + 1-pass 257-bin hash-bucket prepare_decode_regions int64 packing
//
// Eliminates:
//   1. [4*BS, capacity] FP32 scores HBM allocation, write, and read round-trip
//   2. Separate step5_dsa_decode_select_and_prepare kernel launch
//
// Architecture (Zhenwu M890, 39 SMs, 256 KB SMEM/SM):
//   - Grid = num_reqs (e.g. BS=32 <= 39 SMs -> 1 single wave!).
//   - 12 warps (384 threads/CTA).
//   - Dynamic SMEM = 96 KB stage (12 warps x 2 stages x 2 pages x 256B = 96 KB,
//     reused in Phase 2 for 4 parallel token histograms + sel_ids + prep_hist)
//     + 4 * eff_cap * 4B ordered uint32 keys (128 KB at 64K = 8192 regions,
//     144 KB at 72K = 9216 regions) -> 224-240 KB <= 256 KB.
//   - Phase 1: 12 independent warps, 2-stage warp-local AIU double-buffered
//     pipeline (ZERO __syncthreads() in loop), flipped FP8 E4M3 MMA
//     (A = Mean [16x256 FP8], B = Q [32x256 FP8], 4 verify tokens share every
//     Mean load), writing ordered uint32 keys directly into SMEM.
//   - Phase 2: All 4 tokens run in PARALLEL (3 warps = 96 threads per token):
//     exact 3-round [12, 10, 10]-bit radix Top-512 + lower-ID tie-breaking
//     + 1-pass 257-bin hash-bucket prepare_decode_regions scatter & int64 pack.
#pragma once

#include <ATen/MemoryOverlap.h>
#include <c10/cuda/CUDAGuard.h>
#include <hggc_runtime.h>
#include <torch/all.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <limits>

#include "common.h"

namespace step5_dsa_decode_fused {

namespace score_select_detail {

constexpr int kWarps = 24;
constexpr int kThreads = kWarps * 32;  // 768 threads
constexpr int kQueryLen = 4;
constexpr int kWarpsPerTok = kWarps / kQueryLen;      // 6 warps (192 threads) per token
constexpr int kThreadsPerTok = kWarpsPerTok * 32;     // 192 threads per token
constexpr int kHeads = 8;
constexpr int kRegionsPerPage = 8;
constexpr int kCubeWidthB16 = 64;
constexpr int kHeadCubes = 2;
constexpr int kMaxSmemCap = 8192;  // 65,536 tokens (4*8192*4B = 128 KB + 96 KB 1-stage = 224 KB <= 256 KB)

// Per-token Phase-2 workspace overlaid onto the 96 KB stage buffer (4 * 24 KB = 96 KB).
// Each token gets 24 KB (6144 uint32_t words):
//   [0 .. 4095]   : hist0 (4096 bins) / reused for prep_hist[260] after radix
//   [4096 .. 5119]: hist1 (1024 bins) / reused for sel_ids[513] after radix
//   [5120 .. 6143]: hist2 (1024 bins)
constexpr int kTokWorkU32 = 4096 + 1024 + 1024;  // 6144 uint32 = 24 KB; 4 * 24 KB = 96 KB

template <bool Wide, bool FastDivide = false, bool PowerOfTwo = false,
          bool EvenPages = false>
__global__ __launch_bounds__(kThreads, 1) void step5_dsa_decode_score_select_prepare_kernel(
    const uint8_t* __restrict__ q_ptr,
    const float* __restrict__ w_ptr,
    const uint8_t* __restrict__ mean_ptr,
    const int32_t* __restrict__ table_ptr,
    const int64_t* __restrict__ slots_ptr,
    const int32_t* __restrict__ seq_lens_ptr,
    bool* __restrict__ active_ptr,
    int64_t* __restrict__ positions_ptr,
    int64_t* __restrict__ current_ptr,
    int32_t* __restrict__ lengths_ptr,
    int32_t* __restrict__ topk_lengths_ptr,
    int64_t* __restrict__ packed_out_ptr,
    PrepareParams prep,
    int64_t q_token,
    int64_t w_token,
    int64_t table_cols,
    int64_t table_row,
    int64_t slot_stride,
    int64_t seq_stride,
    int64_t cache_pages,
    int64_t mean_block,
    int64_t capacity,
    int eff_cap,
    unsigned pages_per_block,
    int page_shift,
    unsigned page_multiplier) {
#if __HGGC_ARCH__ >= 150
  using namespace score_native_detail;
  constexpr size_t kStageBytes =
      static_cast<size_t>(kWarps) * 1 * 2 * kHeadCubes * kRegionsPerPage *
      kCubeWidthB16 * sizeof(uint16_t);  // 96 KB (24 warps x 1 stage x 4 KB)

  extern __shared__ __align__(128) uint8_t dyn_smem[];
  auto* staged = reinterpret_cast<
      uint16_t(*)[1][2][kHeadCubes][kRegionsPerPage][kCubeWidthB16]>(dyn_smem);
  uint32_t* s_keys_base = reinterpret_cast<uint32_t*>(dyn_smem + kStageBytes);

  __shared__ uint32_t tok_warp_sums[kQueryLen][kWarpsPerTok];
  __shared__ uint32_t tok_out_bin[kQueryLen];
  __shared__ uint32_t tok_out_rem[kQueryLen];
  __shared__ uint32_t tok_emit_cnt[kQueryLen];
  __shared__ int tok_prep_wsum[kQueryLen][9];

  int const tid = threadIdx.x;
  int const warp = __builtin_ppu_to_uniform_b32(tid >> 5);
  int const lane = tid & 31;
  int const req = blockIdx.x;

  int64_t const seq = static_cast<int64_t>(seq_lens_ptr[req * seq_stride]);
  int64_t const req_tok0 = static_cast<int64_t>(req) * kQueryLen;
  bool const act0 = slots_ptr[(req_tok0 + 0) * slot_stride] >= 0;
  bool const act1 = slots_ptr[(req_tok0 + 1) * slot_stride] >= 0;
  bool const act2 = slots_ptr[(req_tok0 + 2) * slot_stride] >= 0;
  bool const act3 = slots_ptr[(req_tok0 + 3) * slot_stride] >= 0;
  int const active_bits =
      (act0 ? 1 : 0) | (act1 ? 2 : 0) | (act2 ? 4 : 0) | (act3 ? 8 : 0);
  int const last_active = act3 ? 3 : (act2 ? 2 : (act1 ? 1 : (act0 ? 0 : -1)));

  int64_t max_pos = (last_active >= 0) ? (seq - kQueryLen + last_active) : 0;
  if (active_bits != 0xF && max_pos < 0) max_pos = 0;
  int64_t const last_length = (max_pos >> 3) + 1;
  int64_t const clamped_last =
      last_length <= 0 ? 0 : (last_length < capacity ? last_length : capacity);

  int64_t pos_arr[4], cur_arr[4], len_arr[4];
  compute_live_end(act0, seq, 0, capacity, pos_arr[0], cur_arr[0], len_arr[0]);
  compute_live_end(act1, seq, 1, capacity, pos_arr[1], cur_arr[1], len_arr[1]);
  compute_live_end(act2, seq, 2, capacity, pos_arr[2], cur_arr[2], len_arr[2]);
  compute_live_end(act3, seq, 3, capacity, pos_arr[3], cur_arr[3], len_arr[3]);

  if (tid < kQueryLen) {
    int const q = tid;
    int64_t const row = req_tok0 + q;
    bool const a = (q == 0) ? act0 : ((q == 1) ? act1 : ((q == 2) ? act2 : act3));
    active_ptr[row] = a;
    positions_ptr[row] = pos_arr[q];
    current_ptr[row] = cur_arr[q];
    lengths_ptr[row] = static_cast<int32_t>(len_arr[q]);
    topk_lengths_ptr[row] = static_cast<int32_t>(cur_arr[q]);
  }

  // Clamp per-token current to [0, eff_cap - 1] for selection (matching
  // step5_dsa_decode_fused_select) and [0, eff_cap] for the packed last slot.
  int cur_i[4];
  int cur_slot[4];
  int max_cur = 0;
  int const max_valid_cur = eff_cap > 0 ? (eff_cap - 1) : 0;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    int64_t c = cur_arr[q];
    if (c < 0) c = 0;
    int64_t c_slot = c > eff_cap ? eff_cap : c;
    if (c > max_valid_cur) c = max_valid_cur;
    cur_i[q] = static_cast<int>(c);
    cur_slot[q] = static_cast<int>(c_slot);
    if (cur_i[q] > max_cur) max_cur = cur_i[q];
  }

  // Fast path: if all 4 tokens have cur <= kTopK (<= 4096 tokens), no scoring is
  // needed (assumes finite mean summaries, as guaranteed for normal model weights).
  // Directly emit prepared packed_output for all 4 tokens.
  if (max_cur <= kTopK) {
    int const q_id = warp / kWarpsPerTok;       // 0..3
    int const lw = warp - q_id * kWarpsPerTok;  // 0..2
    int const ltid = lw * 32 + lane;            // 0..95
    int const row = static_cast<int>(req_tok0) + q_id;
    int64_t* out_row = packed_out_ptr + static_cast<int64_t>(row) * kSlots;
    bool const a = (q_id == 0) ? act0 : ((q_id == 1) ? act1 : ((q_id == 2) ? act2 : act3));
    int const pos = (pos_arr[q_id] >= 0 && pos_arr[q_id] <= INT_MAX - 8)
                        ? static_cast<int>(pos_arr[q_id]) : -1;
    int const live = (a && pos >= 0) ? min(kSlots, pos / kRegionTokens + 1) : 0;
    int const sort_len = cur_i[q_id];
    int const pad = kTopK - sort_len;

    int* prep_hist = reinterpret_cast<int*>(dyn_smem) + q_id * kTokWorkU32;
    int* tmp_bkt = prep_hist + 260;
    int* tmp_lrk = tmp_bkt + kTopK;

    if (live < 128) {
      for (int i = ltid; i < kTopK; i += kThreadsPerTok) {
        int const id = (i >= pad) ? (i - pad) : -1;
        out_row[i] = (i >= kSlots - live) ? prep.encode(row, pos, id) : 0;
      }
      if (ltid == 0) {
        out_row[kTopK] = live ? prep.encode(row, pos, cur_slot[q_id]) : 0;
      }
    } else {
      // 1-pass 257-bin hash-bucket prepare in parallel across all 4 tokens.
      for (int i = ltid; i < 260; i += kThreadsPerTok) prep_hist[i] = 0;
    }
    __syncthreads();

    constexpr uint32_t kMultiplier = 2654435761u;
    if (live >= 128) {
      // Record per-element (bucket, local_rank) in SMEM (512 ints = 2 KB after prep_hist).
      for (int i = ltid; i < kTopK; i += kThreadsPerTok) {
        int const id = (i >= pad) ? (i - pad) : -1;
        bool const valid = (i >= kSlots - live) && (id >= 0 && id <= pos / kRegionTokens);
        int const bucket = valid ? (1 + int((uint32_t(id) * kMultiplier) >> 24)) : 0;
        tmp_bkt[i] = bucket;
        tmp_lrk[i] = atomicAdd(&prep_hist[bucket], 1);
      }
    }
    __syncthreads();

    // Prefix sum over 257 buckets: warp 0 of each token scans 9 chunks of 32 buckets.
    if (live >= 128 && lw == 0) {
      int running = 0;
#pragma unroll
      for (int chunk = 0; chunk < 9; ++chunk) {
        int const b = chunk * 32 + lane;
        int const c = (b < 257) ? prep_hist[b] : 0;
        int wtot = 0;
        int const excl = warp_excl_sum(c, lane, wtot);
        if (b < 257) prep_hist[b] = running + excl;
        running += wtot;
      }
    }
    __syncthreads();

    if (live >= 128) {
      for (int i = ltid; i < kTopK; i += kThreadsPerTok) {
        int const id = (i >= pad) ? (i - pad) : -1;
        bool const valid = (i >= kSlots - live) && (id >= 0 && id <= pos / kRegionTokens);
        int const dst = prep_hist[tmp_bkt[i]] + tmp_lrk[i];
        out_row[dst] = valid ? prep.encode(row, pos, id) : 0;
      }
      if (ltid == 0) {
        out_row[kTopK] = prep.encode(row, pos, cur_slot[q_id]);
      }
    }
    return;
  }

  // =========================================================================
  // Phase 1: FP8 E4M3 scoring (12 independent warps, 2-stage AIU double buffer,
  //          ZERO __syncthreads() in main loop, 4 verify tokens share every Mean load)
  // =========================================================================
  int64_t const total_pairs = (max_cur + 15) >> 4;  // 16 regions per pair

  // 1. CTA-level Q load: warp 0 loads 4 tokens x 8 heads x 256 B = 8 KB into staged[0..1][0].
  if (warp == 0) {
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
      for (int pi = 0; pi < 2; ++pi) {
        const uint8_t* q_src = q_ptr + (req_tok0 + m * 2 + pi) * q_token;
        aiu_load_8x256_swzl(&staged[m][0][pi][0][0][0], q_src, kHeads, 0);
      }
    }
    aiu_commit();
    aiu_wait<0>();
  }
  __syncthreads();

  // 2. Load Q fragments into registers once.
  int const lu = lane >> 3;
  int const r_row = lane & 7;
  int const a_page = lu & 1;
  int const a_col_hi = (lu >> 1) << 3;
  int const b_tok_lo = lu >> 1;
  int const b_col_hi = (lu & 1) << 3;
  int const swz_row = r_row << 3;

  MmaOperand4 b0[8], b1[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    int const cube = k >> 2;
    int const k_in = (k & 3) << 4;
    int const b_col = (k_in | b_col_hi) ^ swz_row;
    ldm_x4_u16(b0[k], &staged[0][0][b_tok_lo][cube][r_row][b_col]);
    ldm_x4_u16(b1[k], &staged[1][0][b_tok_lo][cube][r_row][b_col]);
  }
  __syncthreads();

  // Load weights into scalar registers: lane t = lane & 3 handles heads (2*t, 2*t+1).
  int const t_lane = lane & 3;
  float const w0a = w_ptr[(req_tok0 + 0) * w_token + 2 * t_lane];
  float const w0b = w_ptr[(req_tok0 + 0) * w_token + 2 * t_lane + 1];
  float const w1a = w_ptr[(req_tok0 + 1) * w_token + 2 * t_lane];
  float const w1b = w_ptr[(req_tok0 + 1) * w_token + 2 * t_lane + 1];
  float const w2a = w_ptr[(req_tok0 + 2) * w_token + 2 * t_lane];
  float const w2b = w_ptr[(req_tok0 + 2) * w_token + 2 * t_lane + 1];
  float const w3a = w_ptr[(req_tok0 + 3) * w_token + 2 * t_lane];
  float const w3b = w_ptr[(req_tok0 + 3) * w_token + 2 * t_lane + 1];

  int const dst_reg = lane & 15;
  int const q_pair = lane >> 4;
  int const src_lane = (dst_reg & 7) * 4 + q_pair * 2 + (dst_reg >> 3);
  uint32_t* s_keys_a = s_keys_base + q_pair * eff_cap;
  uint32_t* s_keys_b = s_keys_base + (q_pair + 2) * eff_cap;
  int const cur_a = (q_pair == 0) ? cur_i[0] : cur_i[1];
  int const cur_b = (q_pair == 0) ? cur_i[2] : cur_i[3];

  const int32_t* table_row_ptr = table_ptr + static_cast<int64_t>(req) * table_row;

  auto issue_pair = [&](int64_t pair_idx, int stage) {
    unsigned const first_page = static_cast<unsigned>(pair_idx * 2);
    unsigned first_block = first_page;
    unsigned first_within = 0;
    if constexpr (PowerOfTwo) {
      first_block = first_page >> page_shift;
      first_within = first_page & (pages_per_block - 1);
    } else if constexpr (FastDivide) {
      first_block = (first_page * page_multiplier) >> page_shift;
      first_within = first_page - first_block * pages_per_block;
    }
    int first_phys = -1;
    if constexpr (FastDivide || PowerOfTwo) {
      if (first_block < table_cols && int64_t(first_page) * kRegionsPerPage < capacity) {
        first_phys = __builtin_ppu_to_uniform_b32(table_row_ptr[first_block]);
      }
    }
#pragma unroll
    for (int pi = 0; pi < 2; ++pi) {
      unsigned const page = first_page + pi;
      unsigned block = page;
      unsigned within = 0;
      bool crosses = false;
      if constexpr (FastDivide || PowerOfTwo) {
        crosses = !(PowerOfTwo || EvenPages) && pi && first_within + 1 == pages_per_block;
        block = first_block + crosses;
        within = crosses ? 0 : first_within + pi;
      } else if constexpr (Wide) {
        block = page_shift >= 0 ? page >> page_shift : page / pages_per_block;
        within = page - block * pages_per_block;
      }
      int64_t const reg_base = int64_t(page) * kRegionsPerPage;
      int phys = -1;
      if constexpr (FastDivide || PowerOfTwo) {
        if (reg_base < capacity) {
          phys = crosses ? (block < table_cols
              ? __builtin_ppu_to_uniform_b32(table_row_ptr[block]) : -1)
              : first_phys;
        }
      } else if (block < table_cols && reg_base < capacity) {
        phys = __builtin_ppu_to_uniform_b32(table_row_ptr[block]);
      }
      bool const valid = (phys >= 0 && static_cast<int64_t>(phys) < cache_pages);
      int64_t const rem = capacity - reg_base;
      int const valid_rows =
          valid ? (rem < kRegionsPerPage ? static_cast<int>(rem) : kRegionsPerPage)
                : 0;
      int const start_row = valid ? 0 : kRegionsPerPage;
      const uint8_t* src = mean_ptr + (valid ? static_cast<int64_t>(phys) * mean_block
                                                 + static_cast<int64_t>(within) * kRegionsPerPage * 256 : 0);
      aiu_load_8x256_swzl(&staged[warp][stage][pi][0][0][0], src, valid_rows, start_row);
    }
    aiu_commit();
  };

  if (warp < total_pairs) {
    for (int64_t pair = warp; pair < total_pairs; pair += kWarps) {
      issue_pair(pair, 0);
      aiu_wait<0>();

      float c0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float c1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

      MmaOperand4 a_cur, a_nxt;
      ldm_x4_u16(a_cur, &staged[warp][0][a_page][0][r_row][a_col_hi ^ swz_row]);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (k + 1 < 8) {
          int const nk = k + 1;
          int const cube = nk >> 2;
          int const k_in = (nk & 3) << 4;
          int const a_col = (k_in | a_col_hi) ^ swz_row;
          ldm_x4_u16(a_nxt, &staged[warp][0][a_page][cube][r_row][a_col]);
        }
        mma_e4m3_m16n16k32(c0, a_cur.x, b0[k].x);
        mma_e4m3_m16n16k32(c1, a_cur.x, b1[k].x);
        if (k + 1 < 8) a_cur = a_nxt;
      }

      float r0_q0 = fmaf(fmaxf(c0[0], 0.f), w0a, fmaxf(c0[1], 0.f) * w0b);
      float r1_q0 = fmaf(fmaxf(c0[2], 0.f), w0a, fmaxf(c0[3], 0.f) * w0b);
      float r0_q1 = fmaf(fmaxf(c0[4], 0.f), w1a, fmaxf(c0[5], 0.f) * w1b);
      float r1_q1 = fmaf(fmaxf(c0[6], 0.f), w1a, fmaxf(c0[7], 0.f) * w1b);
      float r0_q2 = fmaf(fmaxf(c1[0], 0.f), w2a, fmaxf(c1[1], 0.f) * w2b);
      float r1_q2 = fmaf(fmaxf(c1[2], 0.f), w2a, fmaxf(c1[3], 0.f) * w2b);
      float r0_q3 = fmaf(fmaxf(c1[4], 0.f), w3a, fmaxf(c1[5], 0.f) * w3b);
      float r1_q3 = fmaf(fmaxf(c1[6], 0.f), w3a, fmaxf(c1[7], 0.f) * w3b);

      r0_q0 += __shfl_xor_sync(0xffffffffu, r0_q0, 2);
      r1_q0 += __shfl_xor_sync(0xffffffffu, r1_q0, 2);
      r0_q1 += __shfl_xor_sync(0xffffffffu, r0_q1, 2);
      r1_q1 += __shfl_xor_sync(0xffffffffu, r1_q1, 2);
      r0_q2 += __shfl_xor_sync(0xffffffffu, r0_q2, 2);
      r1_q2 += __shfl_xor_sync(0xffffffffu, r1_q2, 2);
      r0_q3 += __shfl_xor_sync(0xffffffffu, r0_q3, 2);
      r1_q3 += __shfl_xor_sync(0xffffffffu, r1_q3, 2);

      r0_q0 += __shfl_xor_sync(0xffffffffu, r0_q0, 1);
      r1_q0 += __shfl_xor_sync(0xffffffffu, r1_q0, 1);
      r0_q1 += __shfl_xor_sync(0xffffffffu, r0_q1, 1);
      r1_q1 += __shfl_xor_sync(0xffffffffu, r1_q1, 1);
      r0_q2 += __shfl_xor_sync(0xffffffffu, r0_q2, 1);
      r1_q2 += __shfl_xor_sync(0xffffffffu, r1_q2, 1);
      r0_q3 += __shfl_xor_sync(0xffffffffu, r0_q3, 1);
      r1_q3 += __shfl_xor_sync(0xffffffffu, r1_q3, 1);

      float const pack_a = (t_lane == 0) ? r0_q0 : ((t_lane == 1) ? r1_q0 : ((t_lane == 2) ? r0_q1 : r1_q1));
      float const pack_b = (t_lane == 0) ? r0_q2 : ((t_lane == 1) ? r1_q2 : ((t_lane == 2) ? r0_q3 : r1_q3));
      float const val_a = __shfl_sync(0xffffffffu, pack_a, src_lane);
      float const val_b = __shfl_sync(0xffffffffu, pack_b, src_lane);

      int const reg = static_cast<int>(pair * 16 + dst_reg);
      if (reg < cur_a) {
        s_keys_a[reg] = fast_ordered_key(val_a);
      }
      if (reg < cur_b) {
        s_keys_b[reg] = fast_ordered_key(val_b);
      }
    }
  }
  __syncthreads();

  // =========================================================================
  // Phase 2: All 4 tokens run in PARALLEL (3 warps = 96 threads per token)!
  //   Stage SMEM (96 KB) is partitioned into 4 x 24 KB workspaces:
  //     s_hist0[4096] (16 KB) + s_hist1[1024] (4 KB) + s_hist2[1024] (4 KB).
  //   Then s_hist0 is reused for prep_hist[260] + tmp_bkt[512] + tmp_lrk[512]
  //   and s_hist1 is reused for sel_ids[513]!
  // =========================================================================
  int const q_id = warp / kWarpsPerTok;       // 0..3
  int const lw = warp - q_id * kWarpsPerTok;  // 0..2
  int const ltid = lw * 32 + lane;            // 0..95
  int const row = static_cast<int>(req_tok0) + q_id;
  int const cur = cur_i[q_id];
  uint32_t const* s_keys = s_keys_base + q_id * eff_cap;
  bool const need_radix = (cur > kTopK);

  uint32_t* work = reinterpret_cast<uint32_t*>(dyn_smem) + q_id * kTokWorkU32;
  uint32_t* s_hist0 = work;
  uint32_t* s_hist1 = work + kR0Bins;
  uint32_t* s_hist2 = s_hist1 + kR1Bins;
  // sel_ids[513] lives in s_hist1[0..512] AFTER Round 2 completes.
  int* sel_ids = reinterpret_cast<int*>(s_hist1);

  auto find_bin_3w = [&](const uint32_t* hist, int num_bins, uint32_t rem,
                         bool active_radix, uint32_t& out_bin,
                         uint32_t& out_rem) {
    // Partition num_bins across 3 warps (e.g. 4096 -> 1376, 1376, 1344; 1024 -> 352, 352, 320).
    // Rounded up to multiple of 32 so warp 0 parallel scan is clean.
    int const bpw = ((num_bins + kWarpsPerTok - 1) / kWarpsPerTok + 31) & ~31;
    if (active_radix) {
      int const w_hi = num_bins - 1 - lw * bpw;
      int const w_lo = max(0, w_hi - bpw + 1);
      uint32_t sum = 0;
      for (int b = w_lo + lane; b <= w_hi; b += 32) sum += hist[b];
#pragma unroll
      for (int delta = 16; delta > 0; delta >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, delta);
      }
      if (lane == 0) tok_warp_sums[q_id][lw] = sum;
    }
    __syncthreads();
    if (active_radix && lw == 0) {
      uint32_t total_sum = 0;
#pragma unroll
      for (int w = 0; w < kWarpsPerTok; ++w) total_sum += tok_warp_sums[q_id][w];
      if (rem == 0 || total_sum < rem) {
        if (lane == 0) {
          tok_out_bin[q_id] = 0u;
          tok_out_rem[q_id] = (rem > total_sum) ? (rem - total_sum) : 0u;
        }
      } else {
        uint32_t acc = 0;
        int tw = kWarpsPerTok - 1;
#pragma unroll
        for (int w = 0; w < kWarpsPerTok; ++w) {
          uint32_t const ws = tok_warp_sums[q_id][w];
          if (acc + ws >= rem) { tw = w; break; }
          if (w + 1 < kWarpsPerTok) acc += ws;
        }
        int const hi = num_bins - 1 - tw * bpw;
        int const lo = max(0, hi - bpw + 1);
        int const count_in_w = hi - lo + 1;
        int const bpl = (count_in_w + 31) >> 5;
        int const l_hi = hi - lane * bpl;
        uint32_t l_sum = 0;
        for (int k = 0; k < bpl; ++k) {
          int const b = l_hi - k;
          if (b >= lo) l_sum += hist[b];
        }
        uint32_t inc = l_sum;
#pragma unroll
        for (int step = 1; step < 32; step <<= 1) {
          uint32_t const t = __shfl_up_sync(0xffffffffu, inc, step);
          if (lane >= step) inc += t;
        }
        uint32_t const excl = inc - l_sum;
        uint32_t const need_in_w = rem - acc;
        uint32_t const hit_mask = __ballot_sync(0xffffffffu, inc >= need_in_w);
        int const target_lane = hit_mask ? (__ffs(hit_mask) - 1) : 31;
        if (lane == target_lane) {
          uint32_t cur_acc = excl;
          uint32_t fb = static_cast<uint32_t>(max(lo, l_hi - (bpl - 1)));
          for (int k = 0; k < bpl; ++k) {
            int const b = l_hi - k;
            if (b < lo) break;
            uint32_t const c = hist[b];
            if (cur_acc + c >= need_in_w) {
              fb = static_cast<uint32_t>(b);
              break;
            }
            cur_acc += c;
          }
          tok_out_bin[q_id] = fb;
          tok_out_rem[q_id] = need_in_w - cur_acc;
        }
      }
    }
    __syncthreads();
    out_bin = tok_out_bin[q_id];
    out_rem = tok_out_rem[q_id];
  };

  // Round 0: 12-bit histogram (4096 bins)
  if (need_radix) {
    for (int i = ltid; i < kR0Bins; i += kThreadsPerTok) s_hist0[i] = 0u;
  }
  __syncthreads();
  if (need_radix) {
    for (int i = ltid; i < cur; i += kThreadsPerTok) {
      uint32_t const k = s_keys[i];
      if (k) atomicAdd(&s_hist0[k >> 20], 1u);
    }
  }
  __syncthreads();

  uint32_t rb0 = 0, rem0 = 0;
  find_bin_3w(s_hist0, kR0Bins, kTopK, need_radix, rb0, rem0);
  uint32_t valid_total = 0;
  if (need_radix) {
#pragma unroll
    for (int w = 0; w < kWarpsPerTok; ++w) valid_total += tok_warp_sums[q_id][w];
  }
  bool const nan_fill = need_radix && (valid_total < kTopK);
  bool const run_r12 = need_radix && !nan_fill;

  // Round 1: 10-bit histogram (1024 bins)
  if (run_r12) {
    for (int i = ltid; i < kR1Bins; i += kThreadsPerTok) s_hist1[i] = 0u;
  }
  __syncthreads();
  if (run_r12) {
    for (int i = ltid; i < cur; i += kThreadsPerTok) {
      uint32_t const k = s_keys[i];
      if (k && (k >> 20) == rb0) atomicAdd(&s_hist1[(k >> 10) & 0x3FFu], 1u);
    }
  }
  __syncthreads();

  uint32_t rb1 = 0, rem1 = 0;
  find_bin_3w(s_hist1, kR1Bins, rem0, run_r12, rb1, rem1);

  // Round 2: 10-bit histogram (1024 bins)
  if (run_r12) {
    for (int i = ltid; i < kR2Bins; i += kThreadsPerTok) s_hist2[i] = 0u;
  }
  __syncthreads();
  uint32_t const prefix22 = (rb0 << 10) | rb1;
  if (run_r12) {
    for (int i = ltid; i < cur; i += kThreadsPerTok) {
      uint32_t const k = s_keys[i];
      if (k && (k >> 10) == prefix22) atomicAdd(&s_hist2[k & 0x3FFu], 1u);
    }
  }
  __syncthreads();

  uint32_t rb2 = 0, tie_rem = 0;
  find_bin_3w(s_hist2, kR2Bins, rem1, run_r12, rb2, tie_rem);
  uint32_t const thresh = nan_fill ? 0u : ((rb0 << 20) | (rb1 << 10) | rb2);
  if (nan_fill) tie_rem = kTopK - valid_total;

  if (ltid == 0) tok_emit_cnt[q_id] = 0u;
  __syncthreads();

  // Emit strictly-greater IDs into sel_ids[0..511] (now safe to overwrite s_hist1).
  if (need_radix) {
    for (int base = 0; base < cur; base += kThreadsPerTok) {
      int const idx = base + ltid;
      bool const gt = (idx < cur) && (s_keys[idx] > thresh);
      uint32_t const mask = __ballot_sync(0xffffffffu, gt);
      if (mask) {
        int const cnt = __popc(mask);
        uint32_t warp_base = 0;
        if (lane == 0) warp_base = atomicAdd(&tok_emit_cnt[q_id], static_cast<uint32_t>(cnt));
        warp_base = __shfl_sync(0xffffffffu, warp_base, 0);
        if (gt) {
          int const off = __popc(mask & ((1u << lane) - 1u));
          if (warp_base + off < kTopK) sel_ids[warp_base + off] = idx;
        }
      }
    }
  } else {
    int const pad = kTopK - cur;
    for (int i = ltid; i < kTopK; i += kThreadsPerTok) {
      sel_ids[i] = (i < pad) ? -1 : (i - pad);
    }
  }
  __syncthreads();

  // Exact lower-ID tie-breaking (lockstep loop bound = max_cur).
  uint32_t ties_left = need_radix ? tie_rem : 0u;
  uint32_t out_pos = tok_emit_cnt[q_id];
  for (int base = 0; base < max_cur; base += kThreadsPerTok) {
    bool const active_tie = (ties_left > 0) && need_radix;
    int const idx = base + ltid;
    bool const eq = active_tie && (idx < cur) && (s_keys[idx] == thresh);
    uint32_t const mask = __ballot_sync(0xffffffffu, eq);
    uint32_t const w_cnt = static_cast<uint32_t>(__popc(mask));
    if (lane == 0) tok_warp_sums[q_id][lw] = w_cnt;
    __syncthreads();
    if (active_tie) {
      uint32_t w_prefix = 0;
      uint32_t total_eq = 0;
#pragma unroll
      for (int w = 0; w < kWarpsPerTok; ++w) {
        uint32_t const wc = tok_warp_sums[q_id][w];
        if (w < lw) w_prefix += wc;
        total_eq += wc;
      }
      if (eq) {
        uint32_t const local_rank =
            w_prefix + static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
        if (local_rank < ties_left && (out_pos + local_rank) < kTopK) {
          sel_ids[out_pos + local_rank] = idx;
        }
      }
      uint32_t const emitted = total_eq < ties_left ? total_eq : ties_left;
      out_pos += emitted;
      ties_left -= emitted;
    }
    __syncthreads();
  }

  if (ltid == 0) sel_ids[kTopK] = cur_slot[q_id];
  __syncthreads();

  // =========================================================================
  // Phase 3: 1-pass 257-bin hash-bucket prepare_decode_regions & int64 pack
  //   Reuses s_hist0[0..259] as prep_hist, [260..771] as tmp_bkt, [772..1283] as tmp_lrk.
  // =========================================================================
  int64_t* out_row = packed_out_ptr + static_cast<int64_t>(row) * kSlots;
  bool const a = (q_id == 0) ? act0 : ((q_id == 1) ? act1 : ((q_id == 2) ? act2 : act3));
  int const pos = (pos_arr[q_id] >= 0 && pos_arr[q_id] <= INT_MAX - 8)
                      ? static_cast<int>(pos_arr[q_id]) : -1;
  int const live = (a && pos >= 0) ? min(kSlots, pos / kRegionTokens + 1) : 0;

  int* prep_hist = reinterpret_cast<int*>(s_hist0);
  int* tmp_bkt = prep_hist + 260;
  int* tmp_lrk = tmp_bkt + kTopK;

  if (live < 128) {
    for (int i = ltid; i < kTopK; i += kThreadsPerTok) {
      out_row[i] = (i >= kSlots - live) ? prep.encode(row, pos, sel_ids[i]) : 0;
    }
    if (ltid == 0) {
      out_row[kTopK] = live ? prep.encode(row, pos, sel_ids[kTopK]) : 0;
    }
  } else {
    for (int i = ltid; i < 260; i += kThreadsPerTok) prep_hist[i] = 0;
  }
  __syncthreads();

  constexpr uint32_t kMultiplier = 2654435761u;
  if (live >= 128) {
    for (int i = ltid; i < kTopK; i += kThreadsPerTok) {
      int const id = (i >= kSlots - live) ? sel_ids[i] : -1;
      bool const valid = (id >= 0 && id <= pos / kRegionTokens);
      int const bucket = valid ? (1 + int((uint32_t(id) * kMultiplier) >> 24)) : 0;
      tmp_bkt[i] = bucket;
      tmp_lrk[i] = atomicAdd(&prep_hist[bucket], 1);
    }
  }
  __syncthreads();

  if (live >= 128 && lw == 0) {
    int running = 0;
#pragma unroll
    for (int chunk = 0; chunk < 9; ++chunk) {
      int const b = chunk * 32 + lane;
      int const c = (b < 257) ? prep_hist[b] : 0;
      int wtot = 0;
      int const excl = warp_excl_sum(c, lane, wtot);
      if (b < 257) prep_hist[b] = running + excl;
      running += wtot;
    }
  }
  __syncthreads();

  if (live >= 128) {
    for (int i = ltid; i < kTopK; i += kThreadsPerTok) {
      int const id = (i >= kSlots - live) ? sel_ids[i] : -1;
      bool const valid = (id >= 0 && id <= pos / kRegionTokens);
      int const dst = prep_hist[tmp_bkt[i]] + tmp_lrk[i];
      out_row[dst] = valid ? prep.encode(row, pos, id) : 0;
    }
    if (ltid == 0) {
      out_row[kTopK] = prep.encode(row, pos, sel_ids[kTopK]);
    }
  }
#else
  (void)q_ptr; (void)w_ptr; (void)mean_ptr; (void)table_ptr; (void)slots_ptr;
  (void)seq_lens_ptr; (void)active_ptr; (void)positions_ptr; (void)current_ptr;
  (void)lengths_ptr; (void)topk_lengths_ptr; (void)packed_out_ptr; (void)prep;
  (void)q_token; (void)w_token; (void)table_cols; (void)table_row;
  (void)slot_stride; (void)seq_stride; (void)cache_pages; (void)mean_block;
  (void)capacity; (void)eff_cap; (void)pages_per_block; (void)page_shift;
  (void)page_multiplier;
  __builtin_trap();
#endif
}

}  // namespace score_select_detail

void step5_dsa_decode_score_select_prepare(
    torch::Tensor const& q,
    torch::Tensor const& w,
    torch::Tensor const& mean,
    torch::Tensor const& table,
    torch::Tensor const& slots,
    torch::Tensor const& seq_lens,
    torch::Tensor const& kv_cache,
    torch::Tensor& active,
    torch::Tensor& positions,
    torch::Tensor& current,
    torch::Tensor& lengths,
    torch::Tensor& topk_lengths,
    torch::Tensor& packed_output,
    int64_t q_token,
    int64_t w_token,
    int64_t table_cols,
    int64_t table_row,
    int64_t slot_stride,
    int64_t seq_stride,
    int64_t cache_pages,
    int64_t mean_block,
    int64_t capacity,
    int64_t query_len) {
  step5_dsa::check_devices(
      q, {w, mean, table, slots, seq_lens, kv_cache, active, positions, current,
          lengths, topk_lengths, packed_output});
  auto const* prop = get_device_prop();
  TORCH_CHECK(prop->major > 8 || (prop->major == 8 && prop->minor >= 9),
              "step5_dsa_decode_score_select_prepare requires cc >= 8.9");
  TORCH_CHECK(query_len == score_select_detail::kQueryLen,
              "step5_dsa_decode_score_select_prepare requires query_len == 4");
  TORCH_CHECK(q.scalar_type() == torch::kUInt8 ||
                  q.scalar_type() == torch::kFloat8_e4m3fn,
              "q must be uint8 or float8_e4m3fn");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(q.data_ptr()) & 15) == 0 &&
                  (q_token & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(mean.data_ptr()) & 15) == 0 &&
                  (mean_block & 15) == 0,
              "q and mean must be 16-byte aligned with 16-byte strides");
  TORCH_CHECK(w.scalar_type() == torch::kFloat32 &&
                  mean.scalar_type() == torch::kUInt8 &&
                  table.scalar_type() == torch::kInt32 &&
                  slots.scalar_type() == torch::kInt64 &&
                  seq_lens.scalar_type() == torch::kInt32,
              "invalid input dtypes");
  TORCH_CHECK(q.dim() == 4 && q.size(0) > 0 && q.size(0) % query_len == 0 &&
                  q.size(1) == 1 && q.size(2) == score_select_detail::kHeads &&
                  q.size(3) == 256 && q.stride(2) == 256 && q.stride(3) == 1 &&
                  q_token == q.stride(0) &&
                  q_token >= score_select_detail::kHeads * 256,
              "q must be [rows, 1, 8, 256] with matching q_token stride");
  int64_t const rows = q.size(0);
  int64_t const num_reqs_64 = rows / query_len;
  TORCH_CHECK(w.dim() == 3 && w.size(0) == rows && w.size(1) == 1 &&
                  w.size(2) == score_select_detail::kHeads &&
                  w.stride(2) == 1 && w_token == w.stride(0) &&
                  w_token >= score_select_detail::kHeads,
              "w must be [rows, 1, 8] float32 with matching w_token stride");
  TORCH_CHECK(table.dim() == 2 && table.size(0) >= num_reqs_64 &&
                  table_cols > 0 && table.size(1) == table_cols &&
                  table.stride(1) == 1 && table.stride(0) == table_row &&
                  table_row >= table_cols,
              "table must be [>=reqs, table_cols] int32 with matching strides");
  TORCH_CHECK(slots.dim() == 1 && slots.size(0) >= rows &&
                  slots.stride(0) == slot_stride && slot_stride >= 0,
              "slots must be 1D int64 [>=rows] with matching slot_stride");
  TORCH_CHECK(seq_lens.dim() == 1 && seq_lens.size(0) >= num_reqs_64 &&
                  seq_lens.stride(0) == seq_stride && seq_stride >= 0,
              "seq_lens must be 1D int32 [>=reqs] with matching seq_stride");
  TORCH_CHECK(active.dim() == 1 && active.size(0) == rows &&
                  active.scalar_type() == torch::kBool &&
                  active.is_contiguous() && positions.dim() == 1 &&
                  positions.size(0) == rows &&
                  positions.scalar_type() == torch::kInt64 &&
                  positions.is_contiguous() && current.dim() == 1 &&
                  current.size(0) == rows &&
                  current.scalar_type() == torch::kInt64 &&
                  current.is_contiguous() && lengths.dim() == 1 &&
                  lengths.size(0) == rows &&
                  lengths.scalar_type() == torch::kInt32 &&
                  lengths.is_contiguous() && topk_lengths.dim() == 1 &&
                  topk_lengths.size(0) == rows &&
                  topk_lengths.scalar_type() == torch::kInt32 &&
                  topk_lengths.is_contiguous() &&
                  packed_output.scalar_type() == torch::kInt64,
              "invalid output shapes, dtypes, or contiguity");
  TORCH_CHECK(capacity > 0 && capacity <= score_select_detail::kMaxSmemCap,
              "capacity must be in (0, 8192] for on-chip SMEM score+select+prepare");
  TORCH_CHECK(kv_cache.dim() == 4 && kv_cache.size(0) > 0 &&
                  kv_cache.size(1) == 1 && kv_cache.size(3) == 384 &&
                  kv_cache.stride(2) == 384 && (kv_cache.stride(0) % 64) == 0 &&
                  mean.dim() == 3 && mean.size(0) == cache_pages &&
                  cache_pages > 0 && mean.size(1) >= 8 &&
                  (mean.size(1) % 8) == 0 && mean.size(2) == 256 &&
                  mean.stride(0) == mean_block &&
                  mean_block >= mean.size(1) * 256 && mean.stride(1) == 256 &&
                  mean.stride(2) == 1 && kv_cache.size(2) == mean.size(1) * 8,
              "kv_cache/mean shape or stride mismatch");
  TORCH_CHECK(packed_output.dim() == 2 && packed_output.size(0) == rows &&
                  packed_output.size(1) == kSlots &&
                  packed_output.is_contiguous(),
              "packed_output must be contiguous int64 [rows, 513]");
  auto const inputs = std::initializer_list<torch::Tensor>{
      q, w, mean, table, slots, seq_lens, kv_cache};
  step5_dsa::check_output(active, inputs);
  step5_dsa::check_output(positions, inputs);
  step5_dsa::check_output(current, inputs);
  step5_dsa::check_output(lengths, inputs);
  step5_dsa::check_output(topk_lengths, inputs);
  step5_dsa::check_output(packed_output, inputs);
  at::assert_no_overlap(active, positions);
  at::assert_no_overlap(active, current);
  at::assert_no_overlap(active, lengths);
  at::assert_no_overlap(active, topk_lengths);
  at::assert_no_overlap(active, packed_output);
  at::assert_no_overlap(positions, current);
  at::assert_no_overlap(positions, lengths);
  at::assert_no_overlap(positions, topk_lengths);
  at::assert_no_overlap(positions, packed_output);
  at::assert_no_overlap(current, lengths);
  at::assert_no_overlap(current, topk_lengths);
  at::assert_no_overlap(current, packed_output);
  at::assert_no_overlap(lengths, topk_lengths);
  at::assert_no_overlap(lengths, packed_output);
  at::assert_no_overlap(topk_lengths, packed_output);

  int64_t const block = kv_cache.size(2);
  TORCH_CHECK(block >= 64 && block % 64 == 0,
              "unsupported KV block size (requires >= 64 and multiple of 64)");
  unsigned const regions_per_page = static_cast<unsigned>(block / kRegionTokens);
  int const rshift = (regions_per_page & (regions_per_page - 1)) == 0
                         ? __builtin_ctz(regions_per_page) : -1;

  PrepareParams prep{};
  prep.table = table.data_ptr<int32_t>();
  prep.positions = positions.data_ptr<int64_t>();
  prep.active = active.data_ptr<bool>();
  prep.block_stride = kv_cache.stride(0);
  prep.token_stride = kv_cache.stride(2);
  prep.table_stride = table.stride(0);
  prep.region_shift = rshift;
  prep.regions_per_page = regions_per_page;
  prep.page_count = static_cast<int>(kv_cache.size(0));
  prep.table_width = static_cast<int>(table.size(1));
  prep.requests = static_cast<int>(table.size(0));
  prep.rows_per_request = static_cast<int>(query_len);

  int const num_reqs = static_cast<int>(q.size(0) / query_len);
  int const eff_cap = static_cast<int>(capacity);
  constexpr size_t kStageBytes =
      static_cast<size_t>(score_select_detail::kWarps) * 1 * 2 *
      score_select_detail::kHeadCubes * score_select_detail::kRegionsPerPage *
      score_select_detail::kCubeWidthB16 * sizeof(uint16_t);  // 96 KB
  size_t const dyn_bytes =
      kStageBytes + static_cast<size_t>(4 * eff_cap) * sizeof(uint32_t);

  unsigned const pages_per_block =
      static_cast<unsigned>(mean.size(1) / score_select_detail::kRegionsPerPage);
  int page_shift = (pages_per_block & (pages_per_block - 1)) == 0
                       ? __builtin_ctz(pages_per_block) : -1;
  unsigned page_multiplier = 1;
  if (page_shift < 0 && capacity <= 16384 && pages_per_block <= 16) {
    page_shift = 15;
    page_multiplier =
        ((1u << page_shift) + pages_per_block - 1) / pages_per_block;
  }

  auto kernel =
      pages_per_block == 1
          ? score_select_detail::step5_dsa_decode_score_select_prepare_kernel<false>
      : page_multiplier != 1
          ? (pages_per_block % 2 == 0
                 ? score_select_detail::step5_dsa_decode_score_select_prepare_kernel<
                       true, true, false, true>
                 : score_select_detail::step5_dsa_decode_score_select_prepare_kernel<
                       true, true>)
      : page_shift < 0
          ? score_select_detail::step5_dsa_decode_score_select_prepare_kernel<true>
          : score_select_detail::step5_dsa_decode_score_select_prepare_kernel<
                true, false, true>;

  c10::cuda::CUDAGuard guard(q.device());
  auto stream = get_current_cuda_stream(q.get_device());
  step5_runtime::check(hggcFuncSetAttribute(
      kernel, hggcFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(dyn_bytes)));

  kernel<<<dim3(static_cast<unsigned>(num_reqs)),
           dim3(score_select_detail::kThreads), dyn_bytes, stream>>>(
      static_cast<const uint8_t*>(q.data_ptr()),
      w.data_ptr<float>(),
      mean.data_ptr<uint8_t>(),
      table.data_ptr<int32_t>(),
      slots.data_ptr<int64_t>(),
      seq_lens.data_ptr<int32_t>(),
      active.data_ptr<bool>(),
      positions.data_ptr<int64_t>(),
      current.data_ptr<int64_t>(),
      lengths.data_ptr<int32_t>(),
      topk_lengths.data_ptr<int32_t>(),
      packed_output.data_ptr<int64_t>(),
      prep,
      q_token,
      w_token,
      table_cols,
      table_row,
      slot_stride,
      seq_stride,
      cache_pages,
      mean_block,
      capacity,
      eff_cap,
      pages_per_block,
      page_shift,
      page_multiplier);
  step5_runtime::check(hggcGetLastError());
}

}  // namespace step5_dsa_decode_fused
