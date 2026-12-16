// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Native HGGC FP8 E4M3 decode scorer for Step-5 MTP verify (query_len == 4).
// Replaces Triton _direct_scores_resident (GUARD_MTP=True) on Zhenwu M890:
// - Flipped GEMM layout: A = Mean [16 regions x 256 FP8], B = Q [32 cols x 256 FP8]
//   so 4 verify tokens x 8 heads share every paged Mean load.
// - CTA-level AIU 2D bulk tensor load for Q into staged[0][0..1], loaded once
//   into registers b0[8], b1[8], then staged[warp][2][2] (16 KB total SMEM,
//   occ=16/SM) is reused as a zero-__syncthreads() warp-local double-buffered
//   AIU pipeline for paged Mean (2 pages = 16 regions = 4 KB/stage).
// - Hardware tc02 m16n16k32 FP8 E4M3 MMA with ldm_x4 software pipelining.
// - 2-round warp shuffle epilogue + 2-shuffle coalesced FP32 Scores store.
#pragma once

#include <ATen/MemoryOverlap.h>
#include <c10/cuda/CUDAGuard.h>
#include <hggc_runtime.h>
#include <torch/all.h>

#include <algorithm>
#include <cstdint>
#include <limits>

#include "common.h"

namespace step5_dsa_decode_fused {

namespace score_native_detail {

constexpr int kWarps = 2;
constexpr int kThreads = kWarps * 32;
constexpr int kQueryLen = 4;
constexpr int kHeads = 8;
constexpr int kRegionsPerPage = 8;
constexpr int kCubeWidthB16 = 64;  // 64 b16 = 128 bytes
constexpr int kHeadCubes = 2;      // 2 * 128 bytes = 256 bytes

struct MmaOperand4 {
  uint32_t x[4];
};

__device__ __forceinline__ void aiu_load_8x256_swzl(void* dst_smem,
                                                    const void* src_global,
                                                    int valid_rows,
                                                    int start_row) {
#if __HGGC_ARCH__ >= 150
  unsigned const dst = static_cast<unsigned>(__cvta_generic_to_shared(dst_smem));
  asm volatile(
      "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl.b16 "
      "[%0], [%1], {%2, %3, %4}, {%2, %5, %4}, {%6, %7}, {%8, %9, %8}, %8;\n\t"
      :: "r"(dst), "l"(src_global),
         "r"(kCubeWidthB16), "r"(valid_rows + start_row), "r"(kHeadCubes),
         "r"(kRegionsPerPage),
         "l"(int64_t(256)), "l"(int64_t(128)),
         "r"(0), "r"(start_row)
      : "memory");
#else
  (void)dst_smem;
  (void)src_global;
  (void)valid_rows;
  (void)start_row;
#endif
}

__device__ __forceinline__ void aiu_commit() {
#if __HGGC_ARCH__ >= 150
  asm volatile("ppu.cp.async.commit_group;\n\t" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void aiu_wait() {
#if __HGGC_ARCH__ >= 150
  asm volatile("ppu.cp.async.wait_group %0;\n\t" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void ldm_x4_u16(MmaOperand4& out, const void* smem_ptr) {
#if __HGGC_ARCH__ >= 150
  unsigned const addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ppu.tc02.ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
      "{%0, %1, %2, %3}, [%4];\n\t"
      : "=r"(out.x[0]), "=r"(out.x[1]), "=r"(out.x[2]), "=r"(out.x[3])
      : "r"(addr));
#else
  (void)smem_ptr;
  out.x[0] = out.x[1] = out.x[2] = out.x[3] = 0;
#endif
}

__device__ __forceinline__ void mma_e4m3_m16n16k32(float c[8],
                                                   const uint32_t a[4],
                                                   const uint32_t b[4]) {
#if __HGGC_ARCH__ >= 150
  asm volatile(
      "ppu.tc02.mma.sync.aligned.m16n16k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, "
      "{%12,%13,%14,%15}, {%16,%17,%18,%19,%20,%21,%22,%23};\n\t"
      : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]),
        "=r"(c[4]), "=r"(c[5]), "=r"(c[6]), "=r"(c[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]),
        "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]),
        "r"(c[4]), "r"(c[5]), "r"(c[6]), "r"(c[7]));
#else
  (void)c;
  (void)a;
  (void)b;
#endif
}

__device__ __forceinline__ int64_t compute_live_end(bool act, int64_t seq, int q,
                                                    int64_t capacity,
                                                    int64_t& pos_out,
                                                    int64_t& cur_out,
                                                    int64_t& len_out) {
  int64_t const pos = act ? (seq - kQueryLen + q) : 0;
  int64_t const cur = pos >> 3;
  int64_t const len = cur + 1;
  pos_out = pos;
  cur_out = cur;
  len_out = len;
  int64_t const clamped = len <= 0 ? 0 : (len < capacity ? len : capacity);
  int64_t const live_tiles128 = (clamped + 127) >> 7;
  int64_t const end_reg = live_tiles128 * 128;
  return end_reg < capacity ? end_reg : capacity;
}

template <bool Wide, bool FastDivide = false, bool PowerOfTwo = false,
          bool EvenPages = false>
__global__ __launch_bounds__(kThreads) void step5_dsa_decode_score_native_kernel(
    const uint8_t* __restrict__ q_ptr,
    const float* __restrict__ w_ptr,
    const uint8_t* __restrict__ mean_ptr,
    const int32_t* __restrict__ table_ptr,
    const int64_t* __restrict__ slots_ptr,
    const int32_t* __restrict__ seq_lens_ptr,
    float* __restrict__ scores_ptr,
    bool* __restrict__ active_ptr,
    int64_t* __restrict__ positions_ptr,
    int64_t* __restrict__ current_ptr,
    int32_t* __restrict__ lengths_ptr,
    int32_t* __restrict__ topk_lengths_ptr,
    int64_t q_token,
    int64_t w_token,
    int64_t table_cols,
    int64_t table_row,
    int64_t slot_stride,
    int64_t seq_stride,
    int64_t cache_pages,
    int64_t mean_block,
    int64_t capacity,
    int64_t score_row,
    int num_reqs,
    unsigned pages_per_block,
    int page_shift,
    unsigned page_multiplier) {
#if __HGGC_ARCH__ >= 150
  // 16 KB SMEM (occ = 16 CTAs/SM): [kWarps][2 stages][2 pages][2 cubes][8 rows][64 b16].
  // Staged[0][0..1] temporarily holds 8 KB Q at startup before Q is loaded into registers.
  __shared__ __align__(128) uint16_t staged[kWarps][2][2][kHeadCubes][kRegionsPerPage][kCubeWidthB16];

  int const warp = __builtin_ppu_to_uniform_b32(threadIdx.x >> 5);
  int const lane = threadIdx.x & 31;
  int const req = blockIdx.x % num_reqs;
  int const worker = blockIdx.x / num_reqs;
  int const workers_for_req = (gridDim.x - req + num_reqs - 1) / num_reqs;
  int const w_id = worker * kWarps + warp;
  int const w_stride = workers_for_req * kWarps;

  // Compute exact per-request metadata matching Triton _direct_scores_mtp
  // (ORIGINAL_GRID=True, 128-region written prefix boundary).
  int64_t const seq = static_cast<int64_t>(seq_lens_ptr[req * seq_stride]);
  int64_t const req_tok0 = static_cast<int64_t>(req) * kQueryLen;
  bool const act0 = slots_ptr[(req_tok0 + 0) * slot_stride] >= 0;
  bool const act1 = slots_ptr[(req_tok0 + 1) * slot_stride] >= 0;
  bool const act2 = slots_ptr[(req_tok0 + 2) * slot_stride] >= 0;
  bool const act3 = slots_ptr[(req_tok0 + 3) * slot_stride] >= 0;
  int const active_bits = (act0 ? 1 : 0) | (act1 ? 2 : 0) | (act2 ? 4 : 0) | (act3 ? 8 : 0);
  int const last_active = act3 ? 3 : (act2 ? 2 : (act1 ? 1 : (act0 ? 0 : -1)));

  int64_t max_pos = (last_active >= 0) ? (seq - kQueryLen + last_active) : 0;
  if (active_bits != 0xF && max_pos < 0) {
    max_pos = 0;
  }
  int64_t const last_length = (max_pos >> 3) + 1;
  int64_t const clamped_last =
      last_length <= 0 ? 0 : (last_length < capacity ? last_length : capacity);
  int64_t const end_tiles128 = (clamped_last + 127) >> 7;
  int64_t const total_pairs = end_tiles128 * 8;

  int64_t pos0, cur0, len0, pos1, cur1, len1, pos2, cur2, len2, pos3, cur3, len3;
  int64_t const live0 = compute_live_end(act0, seq, 0, capacity, pos0, cur0, len0);
  int64_t const live1 = compute_live_end(act1, seq, 1, capacity, pos1, cur1, len1);
  int64_t const live2 = compute_live_end(act2, seq, 2, capacity, pos2, cur2, len2);
  int64_t const live3 = compute_live_end(act3, seq, 3, capacity, pos3, cur3, len3);

  if (worker == 0 && threadIdx.x < kQueryLen) {
    int const q = threadIdx.x;
    int64_t const row = req_tok0 + q;
    bool const a = (q == 0) ? act0 : ((q == 1) ? act1 : ((q == 2) ? act2 : act3));
    int64_t const p = (q == 0) ? pos0 : ((q == 1) ? pos1 : ((q == 2) ? pos2 : pos3));
    int64_t const c = (q == 0) ? cur0 : ((q == 1) ? cur1 : ((q == 2) ? cur2 : cur3));
    int64_t const l = (q == 0) ? len0 : ((q == 1) ? len1 : ((q == 2) ? len2 : len3));
    active_ptr[row] = a;
    positions_ptr[row] = p;
    current_ptr[row] = c;
    lengths_ptr[row] = static_cast<int32_t>(l);
    topk_lengths_ptr[row] = static_cast<int32_t>(c);
  }

  if (total_pairs <= 0) return;

  // 1. CTA-level Q load: warp 0 loads 4 tokens x 8 heads x 256 B = 8 KB into staged[0][0..1].
  if (warp == 0) {
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
      for (int pi = 0; pi < 2; ++pi) {
        const uint8_t* q_src = q_ptr + (req_tok0 + m * 2 + pi) * q_token;
        aiu_load_8x256_swzl(&staged[0][m][pi][0][0][0], q_src, kHeads, 0);
      }
    }
    aiu_commit();
    aiu_wait<0>();
  }
  __syncthreads();

  // 2. Load Q fragments into registers once (zero SMEM Q reads in the main loop).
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
    ldm_x4_u16(b1[k], &staged[0][1][b_tok_lo][cube][r_row][b_col]);
  }
  __syncthreads();

  if (w_id >= total_pairs) return;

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

  // Precompute coalesced store transpose indices (2 shuffles total).
  int const dst_reg = lane & 15;
  int const q_pair = lane >> 4;
  int const src_lane = (dst_reg & 7) * 4 + q_pair * 2 + (dst_reg >> 3);
  int64_t const score_row_a = (req_tok0 + q_pair) * score_row;
  int64_t const score_row_b = (req_tok0 + q_pair + 2) * score_row;
  int64_t const live_a = (q_pair == 0) ? live0 : live1;
  int64_t const live_b = (q_pair == 0) ? live2 : live3;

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

  // 3. Double-buffered warp-local AIU pipeline (zero __syncthreads() in loop).
  issue_pair(w_id, 0);
  if (w_id + w_stride < total_pairs) {
    issue_pair(w_id + w_stride, 1);
  }

  int st = 0;
  for (int64_t pair = w_id; pair < total_pairs; pair += w_stride) {
    if (pair + w_stride < total_pairs) {
      aiu_wait<1>();
    } else {
      aiu_wait<0>();
    }

    float c0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float c1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    MmaOperand4 a_cur, a_nxt;
    ldm_x4_u16(a_cur, &staged[warp][st][a_page][0][r_row][a_col_hi ^ swz_row]);

#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (k + 1 < 8) {
        int const nk = k + 1;
        int const cube = nk >> 2;
        int const k_in = (nk & 3) << 4;
        int const a_col = (k_in | a_col_hi) ^ swz_row;
        ldm_x4_u16(a_nxt, &staged[warp][st][a_page][cube][r_row][a_col]);
      }
      mma_e4m3_m16n16k32(c0, a_cur.x, b0[k].x);
      mma_e4m3_m16n16k32(c1, a_cur.x, b1[k].x);
      if (k + 1 < 8) {
        a_cur = a_nxt;
      }
    }

    if (pair + 2 * w_stride < total_pairs) {
      issue_pair(pair + 2 * w_stride, st);
    }
    st ^= 1;

    // ReLU + weighted sum across 8 heads (2-round butterfly reduction).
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

    int64_t const reg = pair * 16 + dst_reg;
    if (reg < live_a) {
      scores_ptr[score_row_a + reg] = val_a;
    }
    if (reg < live_b) {
      scores_ptr[score_row_b + reg] = val_b;
    }
  }
#else
  (void)q_ptr; (void)w_ptr; (void)mean_ptr; (void)table_ptr; (void)slots_ptr;
  (void)seq_lens_ptr; (void)scores_ptr; (void)active_ptr; (void)positions_ptr;
  (void)current_ptr; (void)lengths_ptr; (void)topk_lengths_ptr; (void)q_token;
  (void)w_token; (void)table_cols; (void)table_row; (void)slot_stride;
  (void)seq_stride; (void)cache_pages; (void)mean_block; (void)capacity;
  (void)score_row; (void)num_reqs; (void)pages_per_block; (void)page_shift;
  (void)page_multiplier;
  __builtin_trap();
#endif
}

}  // namespace score_native_detail

void step5_dsa_decode_score_native(
    torch::Tensor const& q,
    torch::Tensor const& w,
    torch::Tensor const& mean,
    torch::Tensor const& table,
    torch::Tensor const& slots,
    torch::Tensor const& seq_lens,
    torch::Tensor& scores,
    torch::Tensor& active,
    torch::Tensor& positions,
    torch::Tensor& current,
    torch::Tensor& lengths,
    torch::Tensor& topk_lengths,
    int64_t q_token,
    int64_t w_token,
    int64_t table_cols,
    int64_t table_row,
    int64_t slot_stride,
    int64_t seq_stride,
    int64_t cache_pages,
    int64_t mean_block,
    int64_t capacity,
    int64_t score_row,
    int64_t query_len) {
  TORCH_CHECK(q.is_cuda(), "q must be on PPU/CUDA");
  for (auto const& t : {w, mean, table, slots, seq_lens, scores, active,
                        positions, current, lengths, topk_lengths}) {
    TORCH_CHECK(t.is_cuda() && t.device() == q.device(),
                "step5_dsa_decode_score_native tensors must share a device");
  }
  auto const* prop = get_device_prop();
  TORCH_CHECK(prop->major > 8 || (prop->major == 8 && prop->minor >= 9),
              "step5_dsa_decode_score_native requires compute capability >= 8.9");
  TORCH_CHECK(query_len == score_native_detail::kQueryLen,
              "step5_dsa_decode_score_native requires query_len == 4");
  TORCH_CHECK(q.scalar_type() == torch::kUInt8 ||
                  q.scalar_type() == torch::kFloat8_e4m3fn,
              "q must be uint8 or float8_e4m3fn");
  TORCH_CHECK(w.scalar_type() == torch::kFloat32, "w must be float32");
  TORCH_CHECK(mean.scalar_type() == torch::kUInt8, "mean must be uint8");
  TORCH_CHECK(table.scalar_type() == torch::kInt32, "table must be int32");
  TORCH_CHECK(slots.scalar_type() == torch::kInt64, "slots must be int64");
  TORCH_CHECK(seq_lens.scalar_type() == torch::kInt32, "seq_lens must be int32");
  TORCH_CHECK(scores.scalar_type() == torch::kFloat32, "scores must be float32");
  TORCH_CHECK(active.scalar_type() == torch::kBool, "active must be bool");
  TORCH_CHECK(positions.scalar_type() == torch::kInt64, "positions must be int64");
  TORCH_CHECK(current.scalar_type() == torch::kInt64, "current must be int64");
  TORCH_CHECK(lengths.scalar_type() == torch::kInt32, "lengths must be int32");
  TORCH_CHECK(topk_lengths.scalar_type() == torch::kInt32,
              "topk_lengths must be int32");

  TORCH_CHECK(q.dim() == 4 && q.size(1) == 1 && q.size(2) == 8 && q.size(3) == 256,
              "q must have shape [M, 1, 8, 256]");
  TORCH_CHECK(q.stride(2) == 256 && q.stride(3) == 1,
              "q inner strides must be (256, 1)");
  TORCH_CHECK(w.dim() == 3 && w.size(0) == q.size(0) && w.size(1) == 1 &&
                  w.size(2) == 8 && w.stride(2) == 1,
              "w must have shape [M, 1, 8] with stride(2) == 1");
  TORCH_CHECK(mean.dim() == 3 && mean.size(1) >= 8 && mean.size(1) % 8 == 0 &&
                  mean.size(1) <= std::numeric_limits<int>::max() &&
                  mean.size(2) == 256 &&
                  mean.stride(1) == 256 && mean.stride(2) == 1,
              "mean must have shape [blocks, multiple_of_8, 256] with inner strides (256, 1)");
  TORCH_CHECK(scores.dim() == 2 && scores.size(0) >= q.size(0) &&
                  scores.stride(1) == 1,
              "scores must be 2D with stride(1) == 1");
  TORCH_CHECK(active.is_contiguous() && positions.is_contiguous() &&
                  current.is_contiguous() && lengths.is_contiguous() &&
                  topk_lengths.is_contiguous(),
              "metadata output tensors must be contiguous");
  TORCH_CHECK(q.size(0) > 0 && q.size(0) % query_len == 0,
              "M must be positive and divisible by query_len");
  TORCH_CHECK(capacity > 0 && capacity <= std::numeric_limits<int32_t>::max(),
              "capacity must be a positive int32");

  auto const* q_ptr = static_cast<const uint8_t*>(q.data_ptr());
  auto const* mean_ptr = mean.data_ptr<uint8_t>();
  TORCH_CHECK(reinterpret_cast<uintptr_t>(q_ptr) % 16 == 0 &&
                  (q_token % 16) == 0,
              "q base and q_token must be 16-byte aligned for AIU");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(mean_ptr) % 16 == 0 &&
                  (mean_block % 16) == 0,
              "mean base and mean_block must be 16-byte aligned for AIU");

  int64_t const num_reqs = q.size(0) / query_len;
  // Dense wide pages at 32 requests benefit from a full 16-CTA wave on M890.
  // Other layouts use the original 10-CTA wave.
  bool const dense_wide = num_reqs == 32 && prop->multiProcessorCount == 39 &&
      capacity >= 8192 && capacity <= 131072 && mean.size(1) > 8 && mean.size(1) <= 128 &&
      mean_block <= mean.size(1) * 512;
  int64_t const grid_cap = dense_wide ? 624 : 390;
  int64_t const max_ctas_cap =
      num_reqs * std::max<int64_t>(1, (capacity + 31) / 32);
  int64_t const grid_x =
      std::max<int64_t>(num_reqs, std::min(grid_cap, max_ctas_cap));
  TORCH_CHECK(grid_x <= std::numeric_limits<int>::max() &&
                  num_reqs <= std::numeric_limits<int>::max(),
              "grid exceeds int32");

  c10::cuda::CUDAGuard guard(q.device());
  auto stream = get_current_cuda_stream(q.get_device());
  unsigned const pages_per_block = mean.size(1) / score_native_detail::kRegionsPerPage;
  int page_shift = (pages_per_block & (pages_per_block - 1)) == 0
      ? __builtin_ctz(pages_per_block) : -1;
  unsigned page_multiplier = 1;
  // The rounded write prefix has at most 16384 logical AIU pages. For d <= 16,
  // page * (multiplier * d - scale) < scale for the selected shift, so the
  // reciprocal produces the exact quotient. The product fits in uint32.
  if (page_shift < 0 && capacity <= 131072 && pages_per_block <= 16) {
    page_shift = capacity <= 16384 ? 15 : 18;
    page_multiplier = ((1u << page_shift) + pages_per_block - 1) / pages_per_block;
  }
  auto kernel = pages_per_block == 1
      ? score_native_detail::step5_dsa_decode_score_native_kernel<false>
      : page_multiplier != 1
      ? (pages_per_block % 2 == 0
           ? score_native_detail::step5_dsa_decode_score_native_kernel<true, true, false, true>
           : score_native_detail::step5_dsa_decode_score_native_kernel<true, true>)
      : page_shift < 0
      ? score_native_detail::step5_dsa_decode_score_native_kernel<true>
      : score_native_detail::step5_dsa_decode_score_native_kernel<true, false, true>;
  kernel<<<
      dim3(static_cast<unsigned>(grid_x)),
      dim3(score_native_detail::kThreads), 0, stream>>>(
      q_ptr,
      w.data_ptr<float>(),
      mean_ptr,
      table.data_ptr<int32_t>(),
      slots.data_ptr<int64_t>(),
      seq_lens.data_ptr<int32_t>(),
      scores.data_ptr<float>(),
      active.data_ptr<bool>(),
      positions.data_ptr<int64_t>(),
      current.data_ptr<int64_t>(),
      lengths.data_ptr<int32_t>(),
      topk_lengths.data_ptr<int32_t>(),
      q_token,
      w_token,
      table_cols,
      table_row,
      slot_stride,
      seq_stride,
      cache_pages,
      mean_block,
      capacity,
      score_row,
      static_cast<int>(num_reqs),
      pages_per_block,
      page_shift,
      page_multiplier);
  step5_runtime::check(hggcGetLastError());
}

}  // namespace step5_dsa_decode_fused
