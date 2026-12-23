// SPDX-License-Identifier: Apache-2.0
// Native HGGC FP8xFP8 TC02 MMA (m16n16k32) SWA decode kernels for Step-5 on M890.
// Included inside namespace step5_swa_native after Args and sync_split.
#pragma once

__device__ __forceinline__ void copy_page64_fp8(
    uint16_t* shared, const uint8_t* global, int64_t row_bytes) {
#if __HGGC_ARCH__ >= 150
  const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(shared));
  asm volatile(
      "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.cs.padz.swzl.b8 "
      "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n\t"
      :
      : "r"(addr), "l"(global), "r"(64), "r"(64), "r"(3), "r"(64), "r"(64),
        "r"(3), "l"(row_bytes), "l"(64ll), "r"(0), "r"(0), "r"(0), "r"(1)
      : "memory");
#else
  (void)shared;
  (void)global;
  (void)row_bytes;
#endif
}

// Shared FP8xFP8 helpers (load_and_quant_query_fp8, pack_v_fp8_pair) live in step5_fp8_mma.cuh.

template <int Pack>
__global__ __launch_bounds__(Pack * 32) void swa_aiu_direct_fp8_kernel(Args p) {
#if __HGGC_ARCH__ >= 150
  constexpr float kLog2e = 1.4426950408889634f;
  constexpr float kProbScale = 448.f;
  const int warp = __builtin_ppu_to_uniform_b32(threadIdx.x >> 5);
  const int first_token = blockIdx.x * Pack;
  const int row = first_token + warp;
  const int request = first_token / p.query_len;
  const int lane = threadIdx.x & 31;
  const int t0 = lane & 3, lr = lane & 7, lu = lane >> 3, head = lane >> 2;
  const int a_col = 8 * (lu >> 1), b_col = 8 * (lu & 1);
  const int swz = (lr >> 1) & 3;

  const int seq_len = p.lengths[int64_t(request) * p.length_stride];
  const int end_base = seq_len - (p.query_len - 1) + (first_token % p.query_len);
  const int pos = end_base - 1 + warp;
  const int lo = max(0, pos - 511);

  const int cta_lo = max(0, (end_base - 1) - 511);
  const int cta_hi = (end_base - 1) + (Pack - 1);
  const int p_start = cta_lo >> 6;
  const int p_end = (cta_hi >= 0) ? (cta_hi >> 6) : -1;

  __shared__ __align__(128) uint16_t sk[2][3][64][32];
  __shared__ __align__(128) uint16_t sv[2][3][64][32];

  const auto* k_u8 = reinterpret_cast<const uint8_t*>(p.k);
  const auto* v_u8 = reinterpret_cast<const uint8_t*>(p.v);
  const int32_t* tbl = p.table + int64_t(request) * p.table_stride;

  if (p_start <= p_end && warp == 0) {
    int phys0, tok0;
    resolve_page64(tbl, p_start, p.table_width, p.num_pages,
                   p.sub_pages_per_block, phys0, tok0);
    copy_page64_fp8(&sk[0][0][0][0],
                    k_u8 + int64_t(phys0) * p.kp + int64_t(tok0) * p.kt, p.kt);
    asm volatile("ppu.cp.async.commit_group;\n\t" ::: "memory");
    copy_page64_fp8(&sv[0][0][0][0],
                    v_u8 + int64_t(phys0) * p.vp + int64_t(tok0) * p.vt, p.vt);
    asm volatile("ppu.cp.async.commit_group;\n\t" ::: "memory");
    if (p_start + 1 <= p_end) {
      int phys1, tok1;
      resolve_page64(tbl, p_start + 1, p.table_width, p.num_pages,
                     p.sub_pages_per_block, phys1, tok1);
      copy_page64_fp8(&sk[1][0][0][0],
                      k_u8 + int64_t(phys1) * p.kp + int64_t(tok1) * p.kt,
                      p.kt);
      asm volatile("ppu.cp.async.commit_group;\n\t" ::: "memory");
    }
  }

  MmaOperand qfrag[6];
  MmaAccumulator output[kHeadMmaTiles];
#pragma unroll
  for (int d = 0; d < kHeadMmaTiles; ++d) clear_fragment(output[d]);
  float q_scale[2];
  load_and_quant_query_fp8<2>(p.q + int64_t(row) * p.qs, p.qh, head, t0, qfrag,
                              q_scale);

  float maximum[2] = {-INFINITY, -INFINITY};
  float denom[2] = {0.f, 0.f};
  const float k_scale = p.k_scale_ptr ? *p.k_scale_ptr : 1.f;
  const float v_scale = p.v_scale_ptr ? *p.v_scale_ptr : 1.f;
  const float scale2[2] = {p.scale * q_scale[0] * k_scale * kLog2e,
                           p.scale * q_scale[1] * k_scale * kLog2e};

  for (int pg = p_start, step = 0; pg <= p_end; ++pg, ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    const bool has_next = (pg + 1 <= p_end);

    if (warp == 0) {
      if (has_next) {
        asm volatile("ppu.cp.async.wait_group 2;\n\t" ::: "memory");
      } else {
        asm volatile("ppu.cp.async.wait_group 1;\n\t" ::: "memory");
      }
    }
    if constexpr (Pack > 1) {
      __syncthreads();
    } else {
      __syncwarp();
    }

    MmaAccumulator scores[kNT];
#pragma unroll
    for (int t = 0; t < kNT; ++t) clear_fragment(scores[t]);
#pragma unroll
    for (int pair = 0; pair < 6; ++pair) {
      const int cube = pair >> 1;
      const int base = (pair & 1) * 16;
      const int chunk = ((base + b_col) >> 3) ^ swz;
      MmaOperand key[kNT];
#pragma unroll
      for (int t = 0; t < kNT; ++t) {
        ldm_x4_u16(key[t],
                   &sk[cur][cube][(2 * t + (lu >> 1)) * 8 + lr][chunk * 8]);
      }
#pragma unroll
      for (int t = 0; t < kNT; ++t) {
        mma_fp8(scores[t], qfrag[pair], key[t], scores[t]);
      }
    }

    if (warp == 0 && has_next) {
      int phys_n, tok_n;
      resolve_page64(tbl, pg + 1, p.table_width, p.num_pages,
                     p.sub_pages_per_block, phys_n, tok_n);
      copy_page64_fp8(&sv[nxt][0][0][0],
                      v_u8 + int64_t(phys_n) * p.vp + int64_t(tok_n) * p.vt,
                      p.vt);
      asm volatile("ppu.cp.async.commit_group;\n\t" ::: "memory");
    }

    const int begin = pg << 6;
    const bool valid_page = is_valid_page64(tbl, pg, p.table_width, p.num_pages,
                                            p.sub_pages_per_block);
    float peak[2] = {-INFINITY, -INFINITY};
    if (valid_page && begin >= lo && begin + 63 <= pos) {
#pragma unroll
      for (int t = 0; t < kNT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int tau = (i >> 1) & 1;
          peak[tau] = fmaxf(peak[tau], scores[t].x[i]);
        }
      }
    } else {
#pragma unroll
      for (int t = 0; t < kNT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int col = begin + (2 * t + (i >> 2)) * 8 + 2 * t0 + (i & 1);
          const int tau = (i >> 1) & 1;
          const float x = (valid_page && col >= lo && col <= pos)
                              ? scores[t].x[i]
                              : -INFINITY;
          scores[t].x[i] = x;
          peak[tau] = fmaxf(peak[tau], x);
        }
      }
    }

    if (step == 0) {
#pragma unroll
      for (int tau = 0; tau < 2; ++tau) {
        maximum[tau] = head_max(peak[tau]) * scale2[tau];
      }
    } else {
      float rescale[2];
#pragma unroll
      for (int tau = 0; tau < 2; ++tau) {
        const float tile_peak = head_max(peak[tau]) * scale2[tau];
        const float next = fmaxf(maximum[tau], tile_peak);
        rescale[tau] = (next > -INFINITY) ? __exp2f(maximum[tau] - next) : 1.f;
        denom[tau] *= rescale[tau];
        maximum[tau] = next;
      }
#pragma unroll
      for (int d = 0; d < kHeadMmaTiles; ++d) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          output[d].x[i] *= rescale[(i >> 1) & 1];
        }
      }
    }

    MmaOperand prob[2];
#pragma unroll
    for (int t32 = 0; t32 < 2; ++t32) {
      const auto& s0 = scores[2 * t32];
      const auto& s1 = scores[2 * t32 + 1];
#pragma unroll
      for (int tau = 0; tau < 2; ++tau) {
        const int i0 = 2 * tau;
        float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
        float p4 = 0.f, p5 = 0.f, p6 = 0.f, p7 = 0.f;
        if (maximum[tau] > -INFINITY) {
          p0 = __exp2f(fmaf(s0.x[i0 + 0], scale2[tau], -maximum[tau]));
          p1 = __exp2f(fmaf(s0.x[i0 + 1], scale2[tau], -maximum[tau]));
          p2 = __exp2f(fmaf(s0.x[i0 + 4], scale2[tau], -maximum[tau]));
          p3 = __exp2f(fmaf(s0.x[i0 + 5], scale2[tau], -maximum[tau]));
          p4 = __exp2f(fmaf(s1.x[i0 + 0], scale2[tau], -maximum[tau]));
          p5 = __exp2f(fmaf(s1.x[i0 + 1], scale2[tau], -maximum[tau]));
          p6 = __exp2f(fmaf(s1.x[i0 + 4], scale2[tau], -maximum[tau]));
          p7 = __exp2f(fmaf(s1.x[i0 + 5], scale2[tau], -maximum[tau]));
          denom[tau] += (p0 + p1) + (p2 + p3) + (p4 + p5) + (p6 + p7);
        }
        prob[t32].x[tau] = f32x4_to_e4m3x4(
            p0 * kProbScale, p1 * kProbScale, p2 * kProbScale, p3 * kProbScale);
        prob[t32].x[tau + 2] = f32x4_to_e4m3x4(
            p4 * kProbScale, p5 * kProbScale, p6 * kProbScale, p7 * kProbScale);
      }
    }

    if (warp == 0) {
      if (has_next) {
        asm volatile("ppu.cp.async.wait_group 2;\n\t" ::: "memory");
      } else {
        asm volatile("ppu.cp.async.wait_group 0;\n\t" ::: "memory");
      }
    }
    if constexpr (Pack > 1) {
      __syncthreads();
    } else {
      __syncwarp();
    }

    if (warp == 0 && (pg + 2 <= p_end)) {
      int phys_n2, tok_n2;
      resolve_page64(tbl, pg + 2, p.table_width, p.num_pages,
                     p.sub_pages_per_block, phys_n2, tok_n2);
      copy_page64_fp8(&sk[cur][0][0][0],
                      k_u8 + int64_t(phys_n2) * p.kp + int64_t(tok_n2) * p.kt,
                      p.kt);
      asm volatile("ppu.cp.async.commit_group;\n\t" ::: "memory");
    }

#pragma unroll
    for (int t32 = 0; t32 < 2; ++t32) {
      const int tok0 = (4 * t32 + (lu & 1)) * 8 + lr;
      const int tok1 = (4 * t32 + 2 + (lu & 1)) * 8 + lr;
#pragma unroll
      for (int pair = 0; pair < 6; ++pair) {
        const int cube = pair >> 1;
        const int base = (pair & 1) * 16;
        const int chunk = ((base + a_col) >> 3) ^ swz;
        MmaOperand r0, r1, v_even, v_odd;
        ldm_x4_trans_u16(r0, &sv[cur][cube][tok0][chunk * 8]);
        ldm_x4_trans_u16(r1, &sv[cur][cube][tok1][chunk * 8]);
        pack_v_fp8_pair(r0, r1, v_even, v_odd);
        mma_fp8(output[2 * pair], prob[t32], v_even, output[2 * pair]);
        mma_fp8(output[2 * pair + 1], prob[t32], v_odd, output[2 * pair + 1]);
      }
    }
  }

  const float out_v_scale = v_scale * (1.f / kProbScale);
#pragma unroll
  for (int pair = 0; pair < 6; ++pair) {
    reorder_fp8_output_pair<2>(output[2 * pair], output[2 * pair + 1], lane,
                               out_v_scale);
  }

#pragma unroll
  for (int tau = 0; tau < 2; ++tau) {
    const int h = head + tau * 8;
    const float sum = head_sum(denom[tau]);
    const float inv = (sum > 0.f) ? (1.f / sum) : 0.f;
    const float gx = __bfloat162float(p.gate[int64_t(row) * p.gs + h * p.gh]);
    const float g = __bfloat162float(
        __float2bfloat16_rn(__fdiv_rn(1.f, 1.f + __exp2f(-gx * kLog2e))));
    __ppu_bfloat16* out_row = p.out + int64_t(row) * p.os + h * p.oh;
#pragma unroll
    for (int d = 0; d < kHeadMmaTiles; ++d) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int dim = d * 16 + 2 * t0 + half * 8;
        const int i = 2 * tau + 4 * half;
        const float a =
            __bfloat162float(__float2bfloat16_rn(output[d].x[i] * inv)) * g;
        const float b =
            __bfloat162float(__float2bfloat16_rn(output[d].x[i + 1] * inv)) * g;
        *reinterpret_cast<__ppu_bfloat162*>(out_row + dim) =
            __floats2bfloat162_rn(a, b);
      }
    }
  }
#else
  (void)p;
#endif
}

template <int Pack, int Split>
__global__ __launch_bounds__(Pack * Split * 32) void swa_aiu_split_fp8_kernel(
    Args p) {
#if __HGGC_ARCH__ >= 150
  constexpr float kLog2e = 1.4426950408889634f;
  constexpr float kProbScale = 448.f;
  const int warp = __builtin_ppu_to_uniform_b32(threadIdx.x >> 5);
  const int split_id = warp / Pack;
  const int tok_id = warp % Pack;
  const int first_token = blockIdx.x * Pack;
  const int row = first_token + tok_id;
  const int request = first_token / p.query_len;
  const int lane = threadIdx.x & 31;
  const int t0 = lane & 3, lr = lane & 7, lu = lane >> 3, head = lane >> 2;
  const int a_col = 8 * (lu >> 1), b_col = 8 * (lu & 1);
  const int swz = (lr >> 1) & 3;

  const int seq_len = p.lengths[int64_t(request) * p.length_stride];
  const int end_base = seq_len - (p.query_len - 1) + (first_token % p.query_len);
  const int pos = end_base - 1 + tok_id;
  const int lo = max(0, pos - 511);

  const int cta_lo = max(0, (end_base - 1) - 511);
  const int cta_hi = (end_base - 1) + (Pack - 1);
  const int p_start_all = cta_lo >> 6;
  const int p_end_all = (cta_hi >= 0) ? (cta_hi >> 6) : -1;

  const int my_p0 = p_start_all + split_id;
  const bool has_work = (my_p0 <= p_end_all);

  __shared__ __align__(128) union {
    struct {
      uint16_t kv_buf[Split][2][3][64][32];
    } kv;
    struct {
      float all[Pack][Split][16][kHeadDimPad];
    } red;
  } smem;

  __shared__ float s_peaks[Pack][Split][16];
  __shared__ float s_norms[Pack][Split][16];
  __shared__ float s_weights[Pack][Split][16];
  __shared__ float s_gates[Pack][16];

  const auto* k_u8 = reinterpret_cast<const uint8_t*>(p.k);
  const auto* v_u8 = reinterpret_cast<const uint8_t*>(p.v);
  const int32_t* tbl = p.table + int64_t(request) * p.table_stride;

  if (has_work && tok_id == 0) {
    int phys0, tok0;
    resolve_page64(tbl, my_p0, p.table_width, p.num_pages,
                   p.sub_pages_per_block, phys0, tok0);
    copy_page64_fp8(&smem.kv.kv_buf[split_id][0][0][0][0],
                    k_u8 + int64_t(phys0) * p.kp + int64_t(tok0) * p.kt, p.kt);
    asm volatile("ppu.cp.async.commit_group;\n\t" ::: "memory");
    copy_page64_fp8(&smem.kv.kv_buf[split_id][1][0][0][0],
                    v_u8 + int64_t(phys0) * p.vp + int64_t(tok0) * p.vt, p.vt);
    asm volatile("ppu.cp.async.commit_group;\n\t" ::: "memory");
  }

  MmaOperand qfrag[6];
  MmaAccumulator output[kHeadMmaTiles];
#pragma unroll
  for (int d = 0; d < kHeadMmaTiles; ++d) clear_fragment(output[d]);
  float q_scale[2];
  load_and_quant_query_fp8<2>(p.q + int64_t(row) * p.qs, p.qh, head, t0, qfrag,
                              q_scale);

  float maximum[2] = {-INFINITY, -INFINITY};
  float denom[2] = {0.f, 0.f};
  const float k_scale = p.k_scale_ptr ? *p.k_scale_ptr : 1.f;
  const float v_scale = p.v_scale_ptr ? *p.v_scale_ptr : 1.f;
  const float scale2[2] = {p.scale * q_scale[0] * k_scale * kLog2e,
                           p.scale * q_scale[1] * k_scale * kLog2e};

  for (int pg = my_p0, it = 0; pg <= p_end_all; pg += Split, ++it) {
    const int next_pg = pg + Split;
    const bool has_next = (next_pg <= p_end_all);

    if (tok_id == 0) {
      asm volatile("ppu.cp.async.wait_group 1;\n\t" ::: "memory");
    }
    sync_split<Pack>(split_id);

    MmaAccumulator scores[kNT];
#pragma unroll
    for (int t = 0; t < kNT; ++t) clear_fragment(scores[t]);
#pragma unroll
    for (int pair = 0; pair < 6; ++pair) {
      const int cube = pair >> 1;
      const int base = (pair & 1) * 16;
      const int chunk = ((base + b_col) >> 3) ^ swz;
      MmaOperand key[kNT];
#pragma unroll
      for (int t = 0; t < kNT; ++t) {
        ldm_x4_u16(
            key[t],
            &smem.kv.kv_buf[split_id][0][cube][(2 * t + (lu >> 1)) * 8 + lr]
                           [chunk * 8]);
      }
#pragma unroll
      for (int t = 0; t < kNT; ++t) {
        mma_fp8(scores[t], qfrag[pair], key[t], scores[t]);
      }
    }

    if (has_next) {
      sync_split<Pack>(split_id);
      if (tok_id == 0) {
        int phys_n, tok_n;
        resolve_page64(tbl, next_pg, p.table_width, p.num_pages,
                       p.sub_pages_per_block, phys_n, tok_n);
        copy_page64_fp8(&smem.kv.kv_buf[split_id][0][0][0][0],
                        k_u8 + int64_t(phys_n) * p.kp + int64_t(tok_n) * p.kt,
                        p.kt);
        asm volatile("ppu.cp.async.commit_group;\n\t" ::: "memory");
      }
    }

    const int begin = pg << 6;
    const bool valid_page = is_valid_page64(tbl, pg, p.table_width, p.num_pages,
                                            p.sub_pages_per_block);
    float peak[2] = {-INFINITY, -INFINITY};
    if (valid_page && begin >= lo && begin + 63 <= pos) {
#pragma unroll
      for (int t = 0; t < kNT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int tau = (i >> 1) & 1;
          peak[tau] = fmaxf(peak[tau], scores[t].x[i]);
        }
      }
    } else {
#pragma unroll
      for (int t = 0; t < kNT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int col = begin + (2 * t + (i >> 2)) * 8 + 2 * t0 + (i & 1);
          const int tau = (i >> 1) & 1;
          const float x = (valid_page && col >= lo && col <= pos)
                              ? scores[t].x[i]
                              : -INFINITY;
          scores[t].x[i] = x;
          peak[tau] = fmaxf(peak[tau], x);
        }
      }
    }

    if (it == 0) {
#pragma unroll
      for (int tau = 0; tau < 2; ++tau) {
        maximum[tau] = head_max(peak[tau]) * scale2[tau];
      }
    } else {
      float rescale[2];
#pragma unroll
      for (int tau = 0; tau < 2; ++tau) {
        const float tile_peak = head_max(peak[tau]) * scale2[tau];
        const float next = fmaxf(maximum[tau], tile_peak);
        rescale[tau] = (next > -INFINITY) ? __exp2f(maximum[tau] - next) : 1.f;
        denom[tau] *= rescale[tau];
        maximum[tau] = next;
      }
#pragma unroll
      for (int d = 0; d < kHeadMmaTiles; ++d) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          output[d].x[i] *= rescale[(i >> 1) & 1];
        }
      }
    }

    MmaOperand prob[2];
#pragma unroll
    for (int t32 = 0; t32 < 2; ++t32) {
      const auto& s0 = scores[2 * t32];
      const auto& s1 = scores[2 * t32 + 1];
#pragma unroll
      for (int tau = 0; tau < 2; ++tau) {
        const int i0 = 2 * tau;
        float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
        float p4 = 0.f, p5 = 0.f, p6 = 0.f, p7 = 0.f;
        if (maximum[tau] > -INFINITY) {
          p0 = __exp2f(fmaf(s0.x[i0 + 0], scale2[tau], -maximum[tau]));
          p1 = __exp2f(fmaf(s0.x[i0 + 1], scale2[tau], -maximum[tau]));
          p2 = __exp2f(fmaf(s0.x[i0 + 4], scale2[tau], -maximum[tau]));
          p3 = __exp2f(fmaf(s0.x[i0 + 5], scale2[tau], -maximum[tau]));
          p4 = __exp2f(fmaf(s1.x[i0 + 0], scale2[tau], -maximum[tau]));
          p5 = __exp2f(fmaf(s1.x[i0 + 1], scale2[tau], -maximum[tau]));
          p6 = __exp2f(fmaf(s1.x[i0 + 4], scale2[tau], -maximum[tau]));
          p7 = __exp2f(fmaf(s1.x[i0 + 5], scale2[tau], -maximum[tau]));
          denom[tau] += (p0 + p1) + (p2 + p3) + (p4 + p5) + (p6 + p7);
        }
        prob[t32].x[tau] = f32x4_to_e4m3x4(
            p0 * kProbScale, p1 * kProbScale, p2 * kProbScale, p3 * kProbScale);
        prob[t32].x[tau + 2] = f32x4_to_e4m3x4(
            p4 * kProbScale, p5 * kProbScale, p6 * kProbScale, p7 * kProbScale);
      }
    }

    if (tok_id == 0) {
      if (has_next) {
        asm volatile("ppu.cp.async.wait_group 1;\n\t" ::: "memory");
      } else {
        asm volatile("ppu.cp.async.wait_group 0;\n\t" ::: "memory");
      }
    }
    sync_split<Pack>(split_id);

#pragma unroll
    for (int t32 = 0; t32 < 2; ++t32) {
      const int tok0 = (4 * t32 + (lu & 1)) * 8 + lr;
      const int tok1 = (4 * t32 + 2 + (lu & 1)) * 8 + lr;
#pragma unroll
      for (int pair = 0; pair < 6; ++pair) {
        const int cube = pair >> 1;
        const int base = (pair & 1) * 16;
        const int chunk = ((base + a_col) >> 3) ^ swz;
        MmaOperand r0, r1, v_even, v_odd;
        ldm_x4_trans_u16(r0,
                         &smem.kv.kv_buf[split_id][1][cube][tok0][chunk * 8]);
        ldm_x4_trans_u16(r1,
                         &smem.kv.kv_buf[split_id][1][cube][tok1][chunk * 8]);
        pack_v_fp8_pair(r0, r1, v_even, v_odd);
        mma_fp8(output[2 * pair], prob[t32], v_even, output[2 * pair]);
        mma_fp8(output[2 * pair + 1], prob[t32], v_odd, output[2 * pair + 1]);
      }
    }

    if (has_next) {
      sync_split<Pack>(split_id);
      if (tok_id == 0) {
        int phys_n, tok_n;
        resolve_page64(tbl, next_pg, p.table_width, p.num_pages,
                       p.sub_pages_per_block, phys_n, tok_n);
        copy_page64_fp8(&smem.kv.kv_buf[split_id][1][0][0][0],
                        v_u8 + int64_t(phys_n) * p.vp + int64_t(tok_n) * p.vt,
                        p.vt);
        asm volatile("ppu.cp.async.commit_group;\n\t" ::: "memory");
      }
    }
  }

  const float out_v_scale = v_scale * (1.f / kProbScale);
#pragma unroll
  for (int pair = 0; pair < 6; ++pair) {
    reorder_fp8_output_pair<2>(output[2 * pair], output[2 * pair + 1], lane,
                               out_v_scale);
  }

  __syncthreads();
#pragma unroll
  for (int tau = 0; tau < 2; ++tau) {
    const int h = head + tau * 8;
    const float sum = head_sum(denom[tau]);
    if (t0 == 0) {
      s_peaks[tok_id][split_id][h] = maximum[tau];
      s_norms[tok_id][split_id][h] = sum;
    }
#pragma unroll
    for (int d = 0; d < kHeadMmaTiles; ++d) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int dim = d * 16 + 2 * t0 + half * 8;
        const int i = 2 * tau + 4 * half;
        *reinterpret_cast<float2*>(&smem.red.all[tok_id][split_id][h][dim]) =
            make_float2(output[d].x[i], output[d].x[i + 1]);
      }
    }
  }
  __syncthreads();

  if (threadIdx.x < Pack * 16) {
    const int tk = threadIdx.x >> 4;
    const int h = threadIdx.x & 15;
    float peak = -INFINITY;
#pragma unroll
    for (int s = 0; s < Split; ++s) peak = fmaxf(peak, s_peaks[tk][s][h]);
    float sum = 0.f, ws[Split];
#pragma unroll
    for (int s = 0; s < Split; ++s) {
      ws[s] = (peak > -INFINITY) ? __exp2f(s_peaks[tk][s][h] - peak) : 0.f;
      sum += s_norms[tk][s][h] * ws[s];
    }
    const float inv = (sum > 0.f) ? (1.f / sum) : 0.f;
#pragma unroll
    for (int s = 0; s < Split; ++s) s_weights[tk][s][h] = ws[s] * inv;
    const float gx =
        __bfloat162float(p.gate[int64_t(first_token + tk) * p.gs + h * p.gh]);
    s_gates[tk][h] = __bfloat162float(
        __float2bfloat16_rn(__fdiv_rn(1.f, 1.f + __exp2f(-gx * kLog2e))));
  }
  __syncthreads();

  constexpr int kHeadsPerSplit = 16 / Split;
  const int h_base = split_id * kHeadsPerSplit;
  __ppu_bfloat16* out_tok = p.out + int64_t(first_token + tok_id) * p.os;
#pragma unroll
  for (int hi = 0; hi < kHeadsPerSplit; ++hi) {
    const int h = h_base + hi;
    const float g = s_gates[tok_id][h];
    float ws[Split];
#pragma unroll
    for (int s = 0; s < Split; ++s) ws[s] = s_weights[tok_id][s][h];
    __ppu_bfloat16* out_h = out_tok + h * p.oh;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const int d = (c * 32 + lane) * 2;
      float a = 0.f, b = 0.f;
#pragma unroll
      for (int s = 0; s < Split; ++s) {
        const float2 v =
            *reinterpret_cast<const float2*>(&smem.red.all[tok_id][s][h][d]);
        a = fmaf(v.x, ws[s], a);
        b = fmaf(v.y, ws[s], b);
      }
      *reinterpret_cast<__ppu_bfloat162*>(out_h + d) = __floats2bfloat162_rn(
          __bfloat162float(__float2bfloat16_rn(a)) * g,
          __bfloat162float(__float2bfloat16_rn(b)) * g);
    }
  }
#else
  (void)p;
#endif
}

// High-precision FP16 MMA fallback kernels (VLLM_SAIL_STEP5_FP8_KV_ATTN_DECODE_USE_FP8_MMA=0).
template <int Pack>
__global__ __launch_bounds__(Pack * 32) void swa_aiu_direct_fp8_f16_kernel(Args p) {
#if __HGGC_ARCH__ >= 150
  constexpr float kLog2e = 1.4426950408889634f;
  const int warp = __builtin_ppu_to_uniform_b32(threadIdx.x >> 5);
  const int first_token = blockIdx.x * Pack;
  const int row = first_token + warp;
  const int request = first_token / p.query_len;
  const int lane = threadIdx.x & 31;
  const int t0 = lane & 3, lr = lane & 7, lu = lane >> 3, head = lane >> 2;
  const int a_col = 8 * (lu >> 1), b_col = 8 * (lu & 1);
  const int swz = (lr >> 1) & 3;

  const int seq_len = p.lengths[int64_t(request) * p.length_stride];
  const int end_base = seq_len - (p.query_len - 1) + (first_token % p.query_len);
  const int pos = end_base - 1 + warp;
  const int lo = max(0, pos - 511);

  const int cta_lo = max(0, (end_base - 1) - 511);
  const int cta_hi = (end_base - 1) + (Pack - 1);
  const int p_start = cta_lo >> 6;
  const int p_end = (cta_hi >= 0) ? (cta_hi >> 6) : -1;

  __shared__ __align__(128) uint16_t sk[2][3][64][32];
  __shared__ __align__(128) uint16_t sv[2][3][64][32];

  const auto* k_u8 = reinterpret_cast<const uint8_t*>(p.k);
  const auto* v_u8 = reinterpret_cast<const uint8_t*>(p.v);
  const int32_t* tbl = p.table + int64_t(request) * p.table_stride;

  if (p_start <= p_end && warp == 0) {
    int phys0, tok0;
    resolve_page64(tbl, p_start, p.table_width, p.num_pages,
                   p.sub_pages_per_block, phys0, tok0);
    copy_page64_fp8(&sk[0][0][0][0],
                    k_u8 + int64_t(phys0) * p.kp + int64_t(tok0) * p.kt, p.kt);
    asm volatile("ppu.cp.async.commit_group;\n\t" ::: "memory");
    copy_page64_fp8(&sv[0][0][0][0],
                    v_u8 + int64_t(phys0) * p.vp + int64_t(tok0) * p.vt, p.vt);
    asm volatile("ppu.cp.async.commit_group;\n\t" ::: "memory");
    if (p_start + 1 <= p_end) {
      int phys1, tok1;
      resolve_page64(tbl, p_start + 1, p.table_width, p.num_pages,
                     p.sub_pages_per_block, phys1, tok1);
      copy_page64_fp8(&sk[1][0][0][0],
                      k_u8 + int64_t(phys1) * p.kp + int64_t(tok1) * p.kt,
                      p.kt);
      asm volatile("ppu.cp.async.commit_group;\n\t" ::: "memory");
    }
  }

  MmaOperand qfrag[kHeadMmaTiles];
  MmaAccumulator output[kHeadMmaTiles];
#pragma unroll
  for (int pair = 0; pair < 6; ++pair) {
    const int d0 = 2 * pair, d1 = 2 * pair + 1;
    clear_fragment(output[d0]);
    clear_fragment(output[d1]);
#pragma unroll
    for (int tau = 0; tau < 2; ++tau) {
      const auto* src =
          p.q + int64_t(row) * p.qs + (head + tau * 8) * p.qh + 32 * pair;
      qfrag[d0].x[tau] =
          bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(src + 4 * t0));
      qfrag[d0].x[tau + 2] =
          bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(src + 4 * t0 + 2));
      qfrag[d1].x[tau] = bf16x2_to_f16x2(
          *reinterpret_cast<const uint32_t*>(src + 16 + 4 * t0));
      qfrag[d1].x[tau + 2] = bf16x2_to_f16x2(
          *reinterpret_cast<const uint32_t*>(src + 16 + 4 * t0 + 2));
    }
  }

  float maximum[2] = {-INFINITY, -INFINITY};
  float denom[2] = {0.f, 0.f};
  const float k_scale = p.k_scale_ptr ? *p.k_scale_ptr : 1.f;
  const float v_scale = p.v_scale_ptr ? *p.v_scale_ptr : 1.f;
  const float scale2 = p.scale * k_scale * kLog2e;

  for (int pg = p_start, step = 0; pg <= p_end; ++pg, ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    const bool has_next = (pg + 1 <= p_end);

    if (warp == 0) {
      if (has_next) {
        asm volatile("ppu.cp.async.wait_group 2;\n\t" ::: "memory");
      } else {
        asm volatile("ppu.cp.async.wait_group 1;\n\t" ::: "memory");
      }
    }
    if constexpr (Pack > 1) {
      __syncthreads();
    } else {
      __syncwarp();
    }

    MmaAccumulator scores[kNT];
#pragma unroll
    for (int t = 0; t < kNT; ++t) clear_fragment(scores[t]);
#pragma unroll
    for (int pair = 0; pair < 6; ++pair) {
      const int cube = pair >> 1;
      const int base = (pair & 1) * 16;
      const int chunk = ((base + b_col) >> 3) ^ swz;
#pragma unroll
      for (int t = 0; t < kNT; ++t) {
        MmaOperand raw, k_lo, k_hi;
        ldm_x4_u16(raw,
                   &sk[cur][cube][(2 * t + (lu >> 1)) * 8 + lr][chunk * 8]);
        dequant_k_pair(raw, k_lo, k_hi);
        mma_f16(scores[t], qfrag[2 * pair], k_lo, scores[t]);
        mma_f16(scores[t], qfrag[2 * pair + 1], k_hi, scores[t]);
      }
    }

    if (warp == 0 && has_next) {
      int phys_n, tok_n;
      resolve_page64(tbl, pg + 1, p.table_width, p.num_pages,
                     p.sub_pages_per_block, phys_n, tok_n);
      copy_page64_fp8(&sv[nxt][0][0][0],
                      v_u8 + int64_t(phys_n) * p.vp + int64_t(tok_n) * p.vt,
                      p.vt);
      asm volatile("ppu.cp.async.commit_group;\n\t" ::: "memory");
    }

    const int begin = pg << 6;
    const bool valid_page = is_valid_page64(tbl, pg, p.table_width, p.num_pages,
                                            p.sub_pages_per_block);
    float peak[2] = {-INFINITY, -INFINITY};
    if (valid_page && begin >= lo && begin + 63 <= pos) {
#pragma unroll
      for (int t = 0; t < kNT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int tau = (i >> 1) & 1;
          peak[tau] = fmaxf(peak[tau], scores[t].x[i]);
        }
      }
    } else {
#pragma unroll
      for (int t = 0; t < kNT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int col = begin + (2 * t + (i >> 2)) * 8 + 2 * t0 + (i & 1);
          const int tau = (i >> 1) & 1;
          const float x = (valid_page && col >= lo && col <= pos)
                              ? scores[t].x[i]
                              : -INFINITY;
          scores[t].x[i] = x;
          peak[tau] = fmaxf(peak[tau], x);
        }
      }
    }

    if (step == 0) {
#pragma unroll
      for (int tau = 0; tau < 2; ++tau) {
        maximum[tau] = head_max(peak[tau]) * scale2;
      }
    } else {
      float rescale[2];
#pragma unroll
      for (int tau = 0; tau < 2; ++tau) {
        const float tile_peak = head_max(peak[tau]) * scale2;
        const float next = fmaxf(maximum[tau], tile_peak);
        rescale[tau] = (next > -INFINITY) ? __exp2f(maximum[tau] - next) : 1.f;
        denom[tau] *= rescale[tau];
        maximum[tau] = next;
      }
#pragma unroll
      for (int d = 0; d < kHeadMmaTiles; ++d) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          output[d].x[i] *= rescale[(i >> 1) & 1];
        }
      }
    }

    MmaOperand prob[kNT];
#pragma unroll
    for (int t = 0; t < kNT; ++t) {
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const int tau = (i >> 1) & 1;
        float a = 0.f, b = 0.f;
        if (maximum[tau] > -INFINITY) {
          a = __exp2f(fmaf(scores[t].x[i], scale2, -maximum[tau]));
          b = __exp2f(fmaf(scores[t].x[i + 1], scale2, -maximum[tau]));
          denom[tau] += a + b;
        }
        *reinterpret_cast<__half2*>(&prob[t].x[i >> 1]) =
            __floats2half2_rn(a, b);
      }
    }

    if (warp == 0) {
      if (has_next) {
        asm volatile("ppu.cp.async.wait_group 2;\n\t" ::: "memory");
      } else {
        asm volatile("ppu.cp.async.wait_group 0;\n\t" ::: "memory");
      }
    }
    if constexpr (Pack > 1) {
      __syncthreads();
    } else {
      __syncwarp();
    }

    if (warp == 0 && (pg + 2 <= p_end)) {
      int phys_n2, tok_n2;
      resolve_page64(tbl, pg + 2, p.table_width, p.num_pages,
                     p.sub_pages_per_block, phys_n2, tok_n2);
      copy_page64_fp8(&sk[cur][0][0][0],
                      k_u8 + int64_t(phys_n2) * p.kp + int64_t(tok_n2) * p.kt,
                      p.kt);
      asm volatile("ppu.cp.async.commit_group;\n\t" ::: "memory");
    }

#pragma unroll
    for (int t = 0; t < kNT; ++t) {
#pragma unroll
      for (int pair = 0; pair < 6; ++pair) {
        const int cube = pair >> 1;
        const int base = (pair & 1) * 16;
        const int chunk = ((base + a_col) >> 3) ^ swz;
        MmaOperand raw, v_even, v_odd;
        ldm_x4_trans_u16(
            raw, &sv[cur][cube][(2 * t + (lu & 1)) * 8 + lr][chunk * 8]);
        dequant_v_pair(raw, v_even, v_odd);
        mma_f16(output[2 * pair], prob[t], v_even, output[2 * pair]);
        mma_f16(output[2 * pair + 1], prob[t], v_odd, output[2 * pair + 1]);
      }
    }
  }

#pragma unroll
  for (int pair = 0; pair < 6; ++pair) {
    reorder_fp8_output_pair<2>(output[2 * pair], output[2 * pair + 1], lane,
                               v_scale);
  }

#pragma unroll
  for (int tau = 0; tau < 2; ++tau) {
    const int h = head + tau * 8;
    const float sum = head_sum(denom[tau]);
    const float inv = (sum > 0.f) ? (1.f / sum) : 0.f;
    const float gx = __bfloat162float(p.gate[int64_t(row) * p.gs + h * p.gh]);
    const float g = __bfloat162float(
        __float2bfloat16_rn(__fdiv_rn(1.f, 1.f + __exp2f(-gx * kLog2e))));
    __ppu_bfloat16* out_row = p.out + int64_t(row) * p.os + h * p.oh;
#pragma unroll
    for (int d = 0; d < kHeadMmaTiles; ++d) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int dim = d * 16 + 2 * t0 + half * 8;
        const int i = 2 * tau + 4 * half;
        const float a =
            __bfloat162float(__float2bfloat16_rn(output[d].x[i] * inv)) * g;
        const float b =
            __bfloat162float(__float2bfloat16_rn(output[d].x[i + 1] * inv)) * g;
        *reinterpret_cast<__ppu_bfloat162*>(out_row + dim) =
            __floats2bfloat162_rn(a, b);
      }
    }
  }
#else
  (void)p;
#endif
}

template <int Pack, int Split>
__global__ __launch_bounds__(Pack * Split * 32) void swa_aiu_split_fp8_f16_kernel(
    Args p) {
#if __HGGC_ARCH__ >= 150
  constexpr float kLog2e = 1.4426950408889634f;
  const int warp = __builtin_ppu_to_uniform_b32(threadIdx.x >> 5);
  const int split_id = warp / Pack;
  const int tok_id = warp % Pack;
  const int first_token = blockIdx.x * Pack;
  const int row = first_token + tok_id;
  const int request = first_token / p.query_len;
  const int lane = threadIdx.x & 31;
  const int t0 = lane & 3, lr = lane & 7, lu = lane >> 3, head = lane >> 2;
  const int a_col = 8 * (lu >> 1), b_col = 8 * (lu & 1);
  const int swz = (lr >> 1) & 3;

  const int seq_len = p.lengths[int64_t(request) * p.length_stride];
  const int end_base = seq_len - (p.query_len - 1) + (first_token % p.query_len);
  const int pos = end_base - 1 + tok_id;
  const int lo = max(0, pos - 511);

  const int cta_lo = max(0, (end_base - 1) - 511);
  const int cta_hi = (end_base - 1) + (Pack - 1);
  const int p_start_all = cta_lo >> 6;
  const int p_end_all = (cta_hi >= 0) ? (cta_hi >> 6) : -1;

  const int my_p0 = p_start_all + split_id;
  const bool has_work = (my_p0 <= p_end_all);

  __shared__ __align__(128) union {
    struct {
      uint16_t kv_buf[Split][2][3][64][32];
    } kv;
    struct {
      float all[Pack][Split][16][kHeadDimPad];
    } red;
  } smem;

  __shared__ float s_peaks[Pack][Split][16];
  __shared__ float s_norms[Pack][Split][16];
  __shared__ float s_weights[Pack][Split][16];
  __shared__ float s_gates[Pack][16];

  const auto* k_u8 = reinterpret_cast<const uint8_t*>(p.k);
  const auto* v_u8 = reinterpret_cast<const uint8_t*>(p.v);
  const int32_t* tbl = p.table + int64_t(request) * p.table_stride;

  if (has_work && tok_id == 0) {
    int phys0, tok0;
    resolve_page64(tbl, my_p0, p.table_width, p.num_pages,
                   p.sub_pages_per_block, phys0, tok0);
    copy_page64_fp8(&smem.kv.kv_buf[split_id][0][0][0][0],
                    k_u8 + int64_t(phys0) * p.kp + int64_t(tok0) * p.kt, p.kt);
    asm volatile("ppu.cp.async.commit_group;\n\t" ::: "memory");
    copy_page64_fp8(&smem.kv.kv_buf[split_id][1][0][0][0],
                    v_u8 + int64_t(phys0) * p.vp + int64_t(tok0) * p.vt, p.vt);
    asm volatile("ppu.cp.async.commit_group;\n\t" ::: "memory");
  }

  MmaOperand qfrag[kHeadMmaTiles];
  MmaAccumulator output[kHeadMmaTiles];
#pragma unroll
  for (int pair = 0; pair < 6; ++pair) {
    const int d0 = 2 * pair, d1 = 2 * pair + 1;
    clear_fragment(output[d0]);
    clear_fragment(output[d1]);
#pragma unroll
    for (int tau = 0; tau < 2; ++tau) {
      const auto* src =
          p.q + int64_t(row) * p.qs + (head + tau * 8) * p.qh + 32 * pair;
      qfrag[d0].x[tau] =
          bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(src + 4 * t0));
      qfrag[d0].x[tau + 2] =
          bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(src + 4 * t0 + 2));
      qfrag[d1].x[tau] = bf16x2_to_f16x2(
          *reinterpret_cast<const uint32_t*>(src + 16 + 4 * t0));
      qfrag[d1].x[tau + 2] = bf16x2_to_f16x2(
          *reinterpret_cast<const uint32_t*>(src + 16 + 4 * t0 + 2));
    }
  }

  float maximum[2] = {-INFINITY, -INFINITY};
  float denom[2] = {0.f, 0.f};
  const float k_scale = p.k_scale_ptr ? *p.k_scale_ptr : 1.f;
  const float v_scale = p.v_scale_ptr ? *p.v_scale_ptr : 1.f;
  const float scale2 = p.scale * k_scale * kLog2e;

  for (int pg = my_p0, it = 0; pg <= p_end_all; pg += Split, ++it) {
    const int next_pg = pg + Split;
    const bool has_next = (next_pg <= p_end_all);

    if (tok_id == 0) {
      asm volatile("ppu.cp.async.wait_group 1;\n\t" ::: "memory");
    }
    sync_split<Pack>(split_id);

    MmaAccumulator scores[kNT];
#pragma unroll
    for (int t = 0; t < kNT; ++t) clear_fragment(scores[t]);
#pragma unroll
    for (int pair = 0; pair < 6; ++pair) {
      const int cube = pair >> 1;
      const int base = (pair & 1) * 16;
      const int chunk = ((base + b_col) >> 3) ^ swz;
#pragma unroll
      for (int t = 0; t < kNT; ++t) {
        MmaOperand raw, k_lo, k_hi;
        ldm_x4_u16(
            raw, &smem.kv.kv_buf[split_id][0][cube][(2 * t + (lu >> 1)) * 8 + lr]
                                [chunk * 8]);
        dequant_k_pair(raw, k_lo, k_hi);
        mma_f16(scores[t], qfrag[2 * pair], k_lo, scores[t]);
        mma_f16(scores[t], qfrag[2 * pair + 1], k_hi, scores[t]);
      }
    }

    if (has_next) {
      sync_split<Pack>(split_id);
      if (tok_id == 0) {
        int phys_n, tok_n;
        resolve_page64(tbl, next_pg, p.table_width, p.num_pages,
                       p.sub_pages_per_block, phys_n, tok_n);
        copy_page64_fp8(&smem.kv.kv_buf[split_id][0][0][0][0],
                        k_u8 + int64_t(phys_n) * p.kp + int64_t(tok_n) * p.kt,
                        p.kt);
        asm volatile("ppu.cp.async.commit_group;\n\t" ::: "memory");
      }
    }

    const int begin = pg << 6;
    const bool valid_page = is_valid_page64(tbl, pg, p.table_width, p.num_pages,
                                            p.sub_pages_per_block);
    float peak[2] = {-INFINITY, -INFINITY};
    if (valid_page && begin >= lo && begin + 63 <= pos) {
#pragma unroll
      for (int t = 0; t < kNT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int tau = (i >> 1) & 1;
          peak[tau] = fmaxf(peak[tau], scores[t].x[i]);
        }
      }
    } else {
#pragma unroll
      for (int t = 0; t < kNT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int col = begin + (2 * t + (i >> 2)) * 8 + 2 * t0 + (i & 1);
          const int tau = (i >> 1) & 1;
          const float x = (valid_page && col >= lo && col <= pos)
                              ? scores[t].x[i]
                              : -INFINITY;
          scores[t].x[i] = x;
          peak[tau] = fmaxf(peak[tau], x);
        }
      }
    }

    if (it == 0) {
#pragma unroll
      for (int tau = 0; tau < 2; ++tau) {
        maximum[tau] = head_max(peak[tau]) * scale2;
      }
    } else {
      float rescale[2];
#pragma unroll
      for (int tau = 0; tau < 2; ++tau) {
        const float tile_peak = head_max(peak[tau]) * scale2;
        const float next = fmaxf(maximum[tau], tile_peak);
        rescale[tau] = (next > -INFINITY) ? __exp2f(maximum[tau] - next) : 1.f;
        denom[tau] *= rescale[tau];
        maximum[tau] = next;
      }
#pragma unroll
      for (int d = 0; d < kHeadMmaTiles; ++d) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          output[d].x[i] *= rescale[(i >> 1) & 1];
        }
      }
    }

    MmaOperand prob[kNT];
#pragma unroll
    for (int t = 0; t < kNT; ++t) {
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const int tau = (i >> 1) & 1;
        float a = 0.f, b = 0.f;
        if (maximum[tau] > -INFINITY) {
          a = __exp2f(fmaf(scores[t].x[i], scale2, -maximum[tau]));
          b = __exp2f(fmaf(scores[t].x[i + 1], scale2, -maximum[tau]));
          denom[tau] += a + b;
        }
        *reinterpret_cast<__half2*>(&prob[t].x[i >> 1]) =
            __floats2half2_rn(a, b);
      }
    }

    if (tok_id == 0) {
      if (has_next) {
        asm volatile("ppu.cp.async.wait_group 1;\n\t" ::: "memory");
      } else {
        asm volatile("ppu.cp.async.wait_group 0;\n\t" ::: "memory");
      }
    }
    sync_split<Pack>(split_id);

#pragma unroll
    for (int t = 0; t < kNT; ++t) {
#pragma unroll
      for (int pair = 0; pair < 6; ++pair) {
        const int cube = pair >> 1;
        const int base = (pair & 1) * 16;
        const int chunk = ((base + a_col) >> 3) ^ swz;
        MmaOperand raw, v_even, v_odd;
        ldm_x4_trans_u16(
            raw, &smem.kv.kv_buf[split_id][1][cube][(2 * t + (lu & 1)) * 8 + lr]
                                [chunk * 8]);
        dequant_v_pair(raw, v_even, v_odd);
        mma_f16(output[2 * pair], prob[t], v_even, output[2 * pair]);
        mma_f16(output[2 * pair + 1], prob[t], v_odd, output[2 * pair + 1]);
      }
    }

    if (has_next) {
      sync_split<Pack>(split_id);
      if (tok_id == 0) {
        int phys_n, tok_n;
        resolve_page64(tbl, next_pg, p.table_width, p.num_pages,
                       p.sub_pages_per_block, phys_n, tok_n);
        copy_page64_fp8(&smem.kv.kv_buf[split_id][1][0][0][0],
                        v_u8 + int64_t(phys_n) * p.vp + int64_t(tok_n) * p.vt,
                        p.vt);
        asm volatile("ppu.cp.async.commit_group;\n\t" ::: "memory");
      }
    }
  }

#pragma unroll
  for (int pair = 0; pair < 6; ++pair) {
    reorder_fp8_output_pair<2>(output[2 * pair], output[2 * pair + 1], lane,
                               v_scale);
  }

  __syncthreads();
#pragma unroll
  for (int tau = 0; tau < 2; ++tau) {
    const int h = head + tau * 8;
    const float sum = head_sum(denom[tau]);
    if (t0 == 0) {
      s_peaks[tok_id][split_id][h] = maximum[tau];
      s_norms[tok_id][split_id][h] = sum;
    }
#pragma unroll
    for (int d = 0; d < kHeadMmaTiles; ++d) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int dim = d * 16 + 2 * t0 + half * 8;
        const int i = 2 * tau + 4 * half;
        *reinterpret_cast<float2*>(&smem.red.all[tok_id][split_id][h][dim]) =
            make_float2(output[d].x[i], output[d].x[i + 1]);
      }
    }
  }
  __syncthreads();

  if (threadIdx.x < Pack * 16) {
    const int tk = threadIdx.x >> 4;
    const int h = threadIdx.x & 15;
    float peak = -INFINITY;
#pragma unroll
    for (int s = 0; s < Split; ++s) peak = fmaxf(peak, s_peaks[tk][s][h]);
    float sum = 0.f, ws[Split];
#pragma unroll
    for (int s = 0; s < Split; ++s) {
      ws[s] = (peak > -INFINITY) ? __exp2f(s_peaks[tk][s][h] - peak) : 0.f;
      sum += s_norms[tk][s][h] * ws[s];
    }
    const float inv = (sum > 0.f) ? (1.f / sum) : 0.f;
#pragma unroll
    for (int s = 0; s < Split; ++s) s_weights[tk][s][h] = ws[s] * inv;
    const float gx =
        __bfloat162float(p.gate[int64_t(first_token + tk) * p.gs + h * p.gh]);
    s_gates[tk][h] = __bfloat162float(
        __float2bfloat16_rn(__fdiv_rn(1.f, 1.f + __exp2f(-gx * kLog2e))));
  }
  __syncthreads();

  constexpr int kHeadsPerSplit = 16 / Split;
  const int h_base = split_id * kHeadsPerSplit;
  __ppu_bfloat16* out_tok = p.out + int64_t(first_token + tok_id) * p.os;
#pragma unroll
  for (int hi = 0; hi < kHeadsPerSplit; ++hi) {
    const int h = h_base + hi;
    const float g = s_gates[tok_id][h];
    float ws[Split];
#pragma unroll
    for (int s = 0; s < Split; ++s) ws[s] = s_weights[tok_id][s][h];
    __ppu_bfloat16* out_h = out_tok + h * p.oh;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const int d = (c * 32 + lane) * 2;
      float a = 0.f, b = 0.f;
#pragma unroll
      for (int s = 0; s < Split; ++s) {
        const float2 v =
            *reinterpret_cast<const float2*>(&smem.red.all[tok_id][s][h][d]);
        a = fmaf(v.x, ws[s], a);
        b = fmaf(v.y, ws[s], b);
      }
      *reinterpret_cast<__ppu_bfloat162*>(out_h + d) = __floats2bfloat162_rn(
          __bfloat162float(__float2bfloat16_rn(a)) * g,
          __bfloat162float(__float2bfloat16_rn(b)) * g);
    }
  }
#else
  (void)p;
#endif
}
