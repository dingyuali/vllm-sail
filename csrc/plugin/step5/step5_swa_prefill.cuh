// SPDX-License-Identifier: Apache-2.0
// Native HGGC SWA prefill kernels with fused headwise_sigmoid_gate for Step-5
// on Zhenwu M890 (PPU 1.5).
// Included inside namespace step5_swa_native after Args, resolve_page64,
// copy_page64, and copy_page64_fp8.
#pragma once

struct PrefillArgs {
  const void* q;  // BF16 or FP8 E4M3 [tokens, 16, 192]
  const void* k;  // BF16 or FP8 E4M3 [num_pages, block_size, 1, 192]
  const void* v;  // BF16 or FP8 E4M3 [num_pages, block_size, 1, 192]
  const __ppu_bfloat16* gate;
  const int32_t* table;
  const int32_t* query_start_loc;
  const int32_t* seq_lens;
  __ppu_bfloat16* out;
  int64_t kp, kt, vp, vt;
  int64_t table_stride;
  int64_t qs, qh, gs, gh, os, oh;
  float scale;
  int table_width;
  int num_pages;
  int sub_pages_per_block;
  const float* q_scale_ptr;
  const float* k_scale_ptr;
  const float* v_scale_ptr;
};

struct HalfAccum {
  uint32_t x[4];
};

__device__ __forceinline__ void clear_half_accum(HalfAccum& a) {
  a.x[0] = a.x[1] = a.x[2] = a.x[3] = 0u;
}

__device__ __forceinline__ void mma_fp8_f16(HalfAccum& d, const MmaOperand& a,
                                            const MmaOperand& b,
                                            const HalfAccum& c) {
#if __HGGC_ARCH__ >= 150
  asm volatile(
      "ppu.tc02.mma.sync.aligned.m16n16k32.row.col.f16.e4m3.e4m3.f16 "
      "{ %0, %1, %2, %3 }, "
      "{ %4, %5, %6, %7 }, "
      "{ %8, %9, %10, %11 }, "
      "{ %12, %13, %14, %15 };\n\t"
      : "=r"(d.x[0]), "=r"(d.x[1]), "=r"(d.x[2]), "=r"(d.x[3])
      : "r"(a.x[0]), "r"(a.x[1]), "r"(a.x[2]), "r"(a.x[3]), "r"(b.x[0]),
        "r"(b.x[1]), "r"(b.x[2]), "r"(b.x[3]), "r"(c.x[0]), "r"(c.x[1]),
        "r"(c.x[2]), "r"(c.x[3]));
#else
  (void)d;
  (void)a;
  (void)b;
  (void)c;
#endif
}

__device__ __forceinline__ void scale_half_accum(HalfAccum& a, __half2 r0,
                                                 __half2 r1) {
  *reinterpret_cast<__half2*>(&a.x[0]) =
      __hmul2(*reinterpret_cast<const __half2*>(&a.x[0]), r0);
  *reinterpret_cast<__half2*>(&a.x[1]) =
      __hmul2(*reinterpret_cast<const __half2*>(&a.x[1]), r1);
  *reinterpret_cast<__half2*>(&a.x[2]) =
      __hmul2(*reinterpret_cast<const __half2*>(&a.x[2]), r0);
  *reinterpret_cast<__half2*>(&a.x[3]) =
      __hmul2(*reinterpret_cast<const __half2*>(&a.x[3]), r1);
}

__device__ __forceinline__ MmaAccumulator half_to_f32_accum(const HalfAccum& h) {
  MmaAccumulator f{};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h.x[i]));
    f.x[2 * i] = f2.x;
    f.x[2 * i + 1] = f2.y;
  }
  return f;
}

// Low-register 2-pass BF16 -> FP8 per-head dynamic query quantizer.
__device__ __forceinline__ void load_and_quant_query_fp8_lowreg(
    const __ppu_bfloat16* q_row, int64_t qh, int head, int t0,
    MmaOperand qfrag[6], float q_scale[2]) {
#pragma unroll
  for (int tau = 0; tau < 2; ++tau) {
    float absmax = 0.f;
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
      absmax = fmaxf(absmax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
      absmax = fmaxf(absmax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
      absmax = fmaxf(absmax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
      absmax = fmaxf(absmax, fmaxf(fabsf(f3.x), fabsf(f3.y)));
    }
    const float hmax = head_max(absmax);
    const float sc = fmaxf(hmax * (1.f / 448.f), 1e-12f);
    const float inv = __frcp_rn(sc);
    q_scale[tau] = sc;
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
      qfrag[pair].x[tau] =
          f32x4_to_e4m3x4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
      qfrag[pair].x[tau + 2] =
          f32x4_to_e4m3x4(f2.x * inv, f2.y * inv, f3.x * inv, f3.y * inv);
    }
  }
}

__device__ __forceinline__ void store_gated_epilogue(
    const PrefillArgs& p, int row, int head, int t0,
    const MmaAccumulator output[kHeadMmaTiles], const float denom[2]) {
#pragma unroll
  for (int tau = 0; tau < 2; ++tau) {
    const int h = head + tau * 8;
    const float sum = head_sum(denom[tau]);
    const float inv = (sum > 0.f) ? __frcp_rn(sum) : 0.f;
    const float g =
        (p.gate != nullptr)
            ? __bfloat162float(__float2bfloat16_rn(__frcp_rn(
                  1.f + expf(-__bfloat162float(
                            p.gate[int64_t(row) * p.gs + h * p.gh])))))
            : 1.f;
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
}

// Native BF16xBF16 TC02 MMA SWA prefill with 1-sync bundled K+V double
// buffering and fused headwise_sigmoid_gate.
template <int Pack>
__global__ __launch_bounds__(Pack * 32) void swa_aiu_prefill_bf16_kernel(
    PrefillArgs p) {
#if __HGGC_ARCH__ >= 150
  constexpr float kLog2e = 1.4426950408889634f;
  const int req = static_cast<int>(blockIdx.y);
  const int q_start = p.query_start_loc[req];
  const int q_end = p.query_start_loc[req + 1];
  const int q_len = q_end - q_start;
  const int tok_off = static_cast<int>(blockIdx.x) * Pack;
  if (tok_off >= q_len) return;

  const int warp = __builtin_ppu_to_uniform_b32(threadIdx.x >> 5);
  const int valid_cnt = min(Pack, q_len - tok_off);
  const bool active = (warp < valid_cnt);
  const int row = q_start + tok_off + warp;
  const int lane = threadIdx.x & 31;
  const int t0 = lane & 3, lr = lane & 7, lu = lane >> 3, head = lane >> 2;
  const int a_col = 8 * (lu >> 1), b_col = 8 * (lu & 1);

  const int seq_len = p.seq_lens[req];
  const int hist_base = seq_len - q_len;
  const int pos = active ? (hist_base + tok_off + warp) : -1;
  const int lo = max(0, pos - 511);

  const int cta_lo = max(0, hist_base + tok_off - 511);
  const int cta_hi = hist_base + tok_off + valid_cnt - 1;
  const int p_start = cta_lo >> 6;
  const int p_end = (cta_hi >= 0) ? (cta_hi >> 6) : -1;

  __shared__ __align__(128) __ppu_bfloat16 sk[2][3][64][64];
  __shared__ __align__(128) __ppu_bfloat16 sv[2][3][64][64];

  const auto* q_bf16 = reinterpret_cast<const __ppu_bfloat16*>(p.q);
  const auto* k_bf16 = reinterpret_cast<const __ppu_bfloat16*>(p.k);
  const auto* v_bf16 = reinterpret_cast<const __ppu_bfloat16*>(p.v);
  const int32_t* tbl = p.table + int64_t(req) * p.table_stride;

  if (p_start <= p_end && warp == 0) {
    int phys0, tok0;
    resolve_page64(tbl, p_start, p.table_width, p.num_pages,
                   p.sub_pages_per_block, phys0, tok0);
    copy_page64(&sk[0][0][0][0],
                k_bf16 + int64_t(phys0) * p.kp + int64_t(tok0) * p.kt,
                p.kt * 2);
    copy_page64(&sv[0][0][0][0],
                v_bf16 + int64_t(phys0) * p.vp + int64_t(tok0) * p.vt,
                p.vt * 2);
    asm volatile("ppu.cp.async.commit_group;\n\t" ::: "memory");
  }

  MmaOperand qfrag[kHeadMmaTiles];
  MmaAccumulator output[kHeadMmaTiles];
#pragma unroll
  for (int d = 0; d < kHeadMmaTiles; ++d) {
    clear_fragment(output[d]);
    clear_fragment(qfrag[d]);
  }
  if (active) {
    const auto* q_src0 = q_bf16 + int64_t(row) * p.qs + head * p.qh + 2 * t0;
    const auto* q_src1 =
        q_bf16 + int64_t(row) * p.qs + (head + 8) * p.qh + 2 * t0;
#pragma unroll
    for (int d = 0; d < kHeadMmaTiles; ++d) {
      qfrag[d].x[0] = *reinterpret_cast<const uint32_t*>(q_src0 + 16 * d);
      qfrag[d].x[2] = *reinterpret_cast<const uint32_t*>(q_src0 + 16 * d + 8);
      qfrag[d].x[1] = *reinterpret_cast<const uint32_t*>(q_src1 + 16 * d);
      qfrag[d].x[3] = *reinterpret_cast<const uint32_t*>(q_src1 + 16 * d + 8);
    }
  }

  float maximum[2] = {-INFINITY, -INFINITY};
  float denom[2] = {0.f, 0.f};
  const float scale2 = p.scale * kLog2e;

  for (int pg = p_start, step = 0; pg <= p_end; ++pg, ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    const bool has_next = (pg + 1 <= p_end);

    if (warp == 0) {
      asm volatile("ppu.cp.async.wait_group 0;\n\t" ::: "memory");
    }
    __syncthreads();

    if (warp == 0 && has_next) {
      int phys_n, tok_n;
      resolve_page64(tbl, pg + 1, p.table_width, p.num_pages,
                     p.sub_pages_per_block, phys_n, tok_n);
      copy_page64(&sk[nxt][0][0][0],
                  k_bf16 + int64_t(phys_n) * p.kp + int64_t(tok_n) * p.kt,
                  p.kt * 2);
      copy_page64(&sv[nxt][0][0][0],
                  v_bf16 + int64_t(phys_n) * p.vp + int64_t(tok_n) * p.vt,
                  p.vt * 2);
      asm volatile("ppu.cp.async.commit_group;\n\t" ::: "memory");
    }

    MmaAccumulator scores[kNT];
#pragma unroll
    for (int t = 0; t < kNT; ++t) clear_fragment(scores[t]);
#pragma unroll
    for (int d = 0; d < kHeadMmaTiles; ++d) {
      const int chunk = (((d & 3) * 16 + b_col) >> 3) ^ lr;
      MmaOperand key[kNT];
#pragma unroll
      for (int t = 0; t < kNT; ++t) {
        ldm_x4(key[t],
               &sk[cur][d >> 2][(2 * t + (lu >> 1)) * 8 + lr][chunk * 8]);
      }
#pragma unroll
      for (int t = 0; t < kNT; ++t) {
        mma_bf16(scores[t], qfrag[d], key[t], scores[t]);
      }
    }

    const int begin = pg << 6;
    const bool valid_page = is_valid_page64(tbl, pg, p.table_width, p.num_pages,
                                            p.sub_pages_per_block);
    float peak[2] = {-INFINITY, -INFINITY};
    if (active && valid_page && begin >= lo && begin + 63 <= pos) {
#pragma unroll
      for (int t = 0; t < kNT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          peak[(i >> 1) & 1] = fmaxf(peak[(i >> 1) & 1], scores[t].x[i]);
        }
      }
    } else {
#pragma unroll
      for (int t = 0; t < kNT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int col = begin + (2 * t + (i >> 2)) * 8 + 2 * t0 + (i & 1);
          const int tau = (i >> 1) & 1;
          const float x = (active && valid_page && col >= lo && col <= pos)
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
        rescale[tau] =
            (maximum[tau] > -INFINITY) ? __exp2f(maximum[tau] - next) : 0.f;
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

#pragma unroll
    for (int t = 0; t < kNT; ++t) {
      MmaOperand prob;
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const int tau = (i >> 1) & 1;
        float a = 0.f, b = 0.f;
        if (maximum[tau] > -INFINITY) {
          a = __exp2f(fmaf(scores[t].x[i], scale2, -maximum[tau]));
          b = __exp2f(fmaf(scores[t].x[i + 1], scale2, -maximum[tau]));
          denom[tau] += a + b;
        }
        *reinterpret_cast<__ppu_bfloat162*>(&prob.x[i >> 1]) =
            __floats2bfloat162_rn(a, b);
      }
      const int vrow = (2 * t + (lu & 1)) * 8 + lr;
#pragma unroll
      for (int d = 0; d < kHeadMmaTiles; d += 2) {
        MmaOperand v0, v1;
        const int c0 = (((d & 3) * 16 + a_col) >> 3) ^ lr;
        const int c1 = ((((d + 1) & 3) * 16 + a_col) >> 3) ^ lr;
        ldm_x4_trans(v0, &sv[cur][d >> 2][vrow][c0 * 8]);
        ldm_x4_trans(v1, &sv[cur][(d + 1) >> 2][vrow][c1 * 8]);
        mma_bf16(output[d], prob, v0, output[d]);
        mma_bf16(output[d + 1], prob, v1, output[d + 1]);
      }
    }
  }

  if (!active) return;
  store_gated_epilogue(p, row, head, t0, output, denom);
#else
  (void)p;
#endif
}

// High-occupancy overflow-proof FP8xFP8 TC02 MMA SWA prefill using FP16 PV
// accumulators (m16n16k32.f16.e4m3.e4m3.f16) with zero-overhead log2_p_scale
// bias halving and 1-sync bundled K+V double buffering.
//
// Overflow proof:
//   log2_p_scale[tau] starts at 0.f (weight scale = 1.0, so any 64-token page
//   contributes at most 64 * 1.0 = 64 to total weight sum).
//   Before each subsequent page (step >= 1), if head_sum(denom[tau]) * rescale
//   exceeds 64.f, we multiply rescale and denom by 0.5f and decrement
//   log2_p_scale[tau] by 1.f. By induction:
//     sum_before_page <= 64.f, page_contribution <= 64.f * 2^log2_p_scale <= 64
//     => sum_after_page <= 128.f
//     => |O_half| <= 128 * max(|V_e4m3|) <= 128 * 448 = 57,344 < 65,504 ALWAYS.
//   The scale shift folds into `bias = log2_p_scale[tau] - maximum[tau]` with
//   ZERO extra multiplies, ZERO divisions, and exact O_half / head_sum(denom).
template <int Pack, bool kFp8Q>
__global__ __launch_bounds__(Pack * 32) void
swa_aiu_prefill_fp8_f16acc_safe_kernel(PrefillArgs p) {
#if __HGGC_ARCH__ >= 150
  constexpr float kLog2e = 1.4426950408889634f;
  const int req = static_cast<int>(blockIdx.y);
  const int q_start = p.query_start_loc[req];
  const int q_end = p.query_start_loc[req + 1];
  const int q_len = q_end - q_start;
  const int tok_off = static_cast<int>(blockIdx.x) * Pack;
  if (tok_off >= q_len) return;

  const int warp = __builtin_ppu_to_uniform_b32(threadIdx.x >> 5);
  const int valid_cnt = min(Pack, q_len - tok_off);
  const bool active = (warp < valid_cnt);
  const int row = q_start + tok_off + warp;
  const int lane = threadIdx.x & 31;
  const int t0 = lane & 3, lr = lane & 7, lu = lane >> 3, head = lane >> 2;
  const int a_col = 8 * (lu >> 1), b_col = 8 * (lu & 1);
  const int swz = (lr >> 1) & 3;

  const int seq_len = p.seq_lens[req];
  const int hist_base = seq_len - q_len;
  const int pos = active ? (hist_base + tok_off + warp) : -1;
  const int lo = max(0, pos - 511);

  const int cta_lo = max(0, hist_base + tok_off - 511);
  const int cta_hi = hist_base + tok_off + valid_cnt - 1;
  const int p_start = cta_lo >> 6;
  const int p_end = (cta_hi >= 0) ? (cta_hi >> 6) : -1;

  __shared__ __align__(128) uint16_t sk[2][3][64][32];
  __shared__ __align__(128) uint16_t sv[2][3][64][32];

  const auto* k_u8 = reinterpret_cast<const uint8_t*>(p.k);
  const auto* v_u8 = reinterpret_cast<const uint8_t*>(p.v);
  const int32_t* tbl = p.table + int64_t(req) * p.table_stride;

  if (p_start <= p_end && warp == 0) {
    int phys0, tok0;
    resolve_page64(tbl, p_start, p.table_width, p.num_pages,
                   p.sub_pages_per_block, phys0, tok0);
    copy_page64_fp8(&sk[0][0][0][0],
                    k_u8 + int64_t(phys0) * p.kp + int64_t(tok0) * p.kt, p.kt);
    copy_page64_fp8(&sv[0][0][0][0],
                    v_u8 + int64_t(phys0) * p.vp + int64_t(tok0) * p.vt, p.vt);
    asm volatile("ppu.cp.async.commit_group;\n\t" ::: "memory");
  }

  MmaOperand qfrag[6];
  HalfAccum output[kHeadMmaTiles];
#pragma unroll
  for (int d = 0; d < kHeadMmaTiles; ++d) clear_half_accum(output[d]);
#pragma unroll
  for (int pair = 0; pair < 6; ++pair) clear_fragment(qfrag[pair]);

  float q_scale[2] = {1.f, 1.f};
  if (active) {
    if constexpr (kFp8Q) {
      const float qs_val = p.q_scale_ptr ? *p.q_scale_ptr : 1.f;
      q_scale[0] = qs_val;
      q_scale[1] = qs_val;
      const auto* q_u8 = reinterpret_cast<const uint8_t*>(p.q);
#pragma unroll
      for (int tau = 0; tau < 2; ++tau) {
        const uint8_t* base =
            q_u8 + int64_t(row) * p.qs + (head + tau * 8) * p.qh;
#pragma unroll
        for (int pair = 0; pair < 6; ++pair) {
          const uint8_t* src = base + 32 * pair;
          qfrag[pair].x[tau] = *reinterpret_cast<const uint32_t*>(src + 4 * t0);
          qfrag[pair].x[tau + 2] =
              *reinterpret_cast<const uint32_t*>(src + 16 + 4 * t0);
        }
      }
    } else {
      const auto* q_bf16 = reinterpret_cast<const __ppu_bfloat16*>(p.q);
      load_and_quant_query_fp8_lowreg(q_bf16 + int64_t(row) * p.qs, p.qh, head,
                                      t0, qfrag, q_scale);
    }
  }

  float maximum[2] = {-INFINITY, -INFINITY};
  float denom[2] = {0.f, 0.f};
  float log2_p_scale[2] = {0.f, 0.f};
  const float k_scale = p.k_scale_ptr ? *p.k_scale_ptr : 1.f;
  const float v_scale = p.v_scale_ptr ? *p.v_scale_ptr : 1.f;
  const float scale2[2] = {p.scale * q_scale[0] * k_scale * kLog2e,
                           p.scale * q_scale[1] * k_scale * kLog2e};

  for (int pg = p_start, step = 0; pg <= p_end; ++pg, ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    const bool has_next = (pg + 1 <= p_end);

    if (warp == 0) {
      asm volatile("ppu.cp.async.wait_group 0;\n\t" ::: "memory");
    }
    __syncthreads();

    if (warp == 0 && has_next) {
      int phys_n, tok_n;
      resolve_page64(tbl, pg + 1, p.table_width, p.num_pages,
                     p.sub_pages_per_block, phys_n, tok_n);
      copy_page64_fp8(&sk[nxt][0][0][0],
                      k_u8 + int64_t(phys_n) * p.kp + int64_t(tok_n) * p.kt,
                      p.kt);
      copy_page64_fp8(&sv[nxt][0][0][0],
                      v_u8 + int64_t(phys_n) * p.vp + int64_t(tok_n) * p.vt,
                      p.vt);
      asm volatile("ppu.cp.async.commit_group;\n\t" ::: "memory");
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

    const int begin = pg << 6;
    const bool valid_page = is_valid_page64(tbl, pg, p.table_width, p.num_pages,
                                            p.sub_pages_per_block);
    float peak[2] = {-INFINITY, -INFINITY};
    if (active && valid_page && begin >= lo && begin + 63 <= pos) {
#pragma unroll
      for (int t = 0; t < kNT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          peak[(i >> 1) & 1] = fmaxf(peak[(i >> 1) & 1], scores[t].x[i]);
        }
      }
    } else {
#pragma unroll
      for (int t = 0; t < kNT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int col = begin + (2 * t + (i >> 2)) * 8 + 2 * t0 + (i & 1);
          const int tau = (i >> 1) & 1;
          const float x = (active && valid_page && col >= lo && col <= pos)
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
        float r = (maximum[tau] > -INFINITY) ? __exp2f(maximum[tau] - next) : 0.f;
        float d_scaled = denom[tau] * r;
        if (head_sum(d_scaled) > 64.f) {
          r *= 0.5f;
          d_scaled *= 0.5f;
          log2_p_scale[tau] -= 1.f;
        }
        rescale[tau] = r;
        denom[tau] = d_scaled;
        maximum[tau] = next;
      }
      const __half2 r0 = __float2half2_rn(rescale[0]);
      const __half2 r1 = __float2half2_rn(rescale[1]);
#pragma unroll
      for (int d = 0; d < kHeadMmaTiles; ++d) {
        scale_half_accum(output[d], r0, r1);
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
          const float bias = log2_p_scale[tau] - maximum[tau];
          p0 = __exp2f(fmaf(s0.x[i0 + 0], scale2[tau], bias));
          p1 = __exp2f(fmaf(s0.x[i0 + 1], scale2[tau], bias));
          p2 = __exp2f(fmaf(s0.x[i0 + 4], scale2[tau], bias));
          p3 = __exp2f(fmaf(s0.x[i0 + 5], scale2[tau], bias));
          p4 = __exp2f(fmaf(s1.x[i0 + 0], scale2[tau], bias));
          p5 = __exp2f(fmaf(s1.x[i0 + 1], scale2[tau], bias));
          p6 = __exp2f(fmaf(s1.x[i0 + 4], scale2[tau], bias));
          p7 = __exp2f(fmaf(s1.x[i0 + 5], scale2[tau], bias));
          denom[tau] += (p0 + p1) + (p2 + p3) + (p4 + p5) + (p6 + p7);
        }
        prob[t32].x[tau] = f32x4_to_e4m3x4(p0, p1, p2, p3);
        prob[t32].x[tau + 2] = f32x4_to_e4m3x4(p4, p5, p6, p7);
      }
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
        mma_fp8_f16(output[2 * pair], prob[t32], v_even, output[2 * pair]);
        mma_fp8_f16(output[2 * pair + 1], prob[t32], v_odd,
                    output[2 * pair + 1]);
      }
    }
  }

  if (!active) return;

  MmaAccumulator out_f32[kHeadMmaTiles];
#pragma unroll
  for (int pair = 0; pair < 6; ++pair) {
    out_f32[2 * pair] = half_to_f32_accum(output[2 * pair]);
    out_f32[2 * pair + 1] = half_to_f32_accum(output[2 * pair + 1]);
    reorder_fp8_output_pair<2>(out_f32[2 * pair], out_f32[2 * pair + 1], lane,
                               v_scale);
  }
  store_gated_epilogue(p, row, head, t0, out_f32, denom);
#else
  (void)p;
#endif
}

void run_prefill(const at::Tensor& query, const at::Tensor& key_cache,
                 const at::Tensor& value_cache, const at::Tensor& block_table,
                 const at::Tensor& query_start_loc, const at::Tensor& seq_lens,
                 const std::optional<at::Tensor>& gate,
                 const at::Tensor& output, double scale, int64_t max_query_len,
                 int64_t pack = 8,
                 const std::optional<at::Tensor>& q_scale = std::nullopt,
                 const std::optional<at::Tensor>& k_scale = std::nullopt,
                 const std::optional<at::Tensor>& v_scale = std::nullopt) {
  TORCH_CHECK(query.is_cuda() && key_cache.is_cuda() && value_cache.is_cuda() &&
                  block_table.is_cuda() && query_start_loc.is_cuda() &&
                  seq_lens.is_cuda() && output.is_cuda(),
              "step5_swa_native_prefill expects CUDA/PPU tensors");
  const bool fp8_kv =
      (key_cache.scalar_type() == at::kByte ||
       key_cache.scalar_type() == at::kFloat8_e4m3fn) &&
      (value_cache.scalar_type() == at::kByte ||
       value_cache.scalar_type() == at::kFloat8_e4m3fn);
  const bool fp8_q = (query.scalar_type() == at::kFloat8_e4m3fn ||
                      query.scalar_type() == at::kByte);
  TORCH_CHECK(output.scalar_type() == at::kBFloat16 &&
                  ((!fp8_kv && !fp8_q && query.scalar_type() == at::kBFloat16 &&
                    key_cache.scalar_type() == at::kBFloat16 &&
                    value_cache.scalar_type() == at::kBFloat16) ||
                   (fp8_kv && (fp8_q || query.scalar_type() == at::kBFloat16))),
              "step5_swa_native_prefill expects BF16 KV with BF16 Q, or FP8 KV with BF16/FP8 Q");
  if (fp8_kv) {
    TORCH_CHECK(k_scale.has_value() && v_scale.has_value() &&
                    k_scale->is_cuda() && k_scale->device() == query.device() &&
                    k_scale->scalar_type() == at::kFloat &&
                    k_scale->numel() == 1 && v_scale->is_cuda() &&
                    v_scale->device() == query.device() &&
                    v_scale->scalar_type() == at::kFloat &&
                    v_scale->numel() == 1,
                "step5_swa_native_prefill FP8 KV requires 1-element float32 CUDA k_scale/v_scale");
    if (fp8_q && q_scale.has_value()) {
      TORCH_CHECK(q_scale->is_cuda() && q_scale->device() == query.device() &&
                      q_scale->scalar_type() == at::kFloat &&
                      q_scale->numel() == 1,
                  "step5_swa_native_prefill q_scale must be 1-element float32 CUDA");
    }
  }
  if (gate.has_value()) {
    TORCH_CHECK(gate->is_cuda() && gate->device() == query.device() &&
                    gate->scalar_type() == at::kBFloat16 && gate->dim() == 2 &&
                    gate->size(0) == query.size(0) && gate->size(1) == 16,
                "step5_swa_native_prefill gate must be BF16 [tokens, 16]");
  }
  TORCH_CHECK(block_table.scalar_type() == at::kInt &&
                  query_start_loc.scalar_type() == at::kInt &&
                  seq_lens.scalar_type() == at::kInt &&
                  query_start_loc.is_contiguous() && seq_lens.is_contiguous() &&
                  query_start_loc.dim() == 1 && seq_lens.dim() == 1 &&
                  query_start_loc.size(0) == seq_lens.size(0) + 1 &&
                  block_table.dim() == 2 &&
                  block_table.size(0) >= seq_lens.size(0),
              "step5_swa_native_prefill invalid metadata tensors");
  TORCH_CHECK(query.dim() == 3 && query.size(1) == 16 &&
                  query.size(2) == kHeadDim && output.sizes() == query.sizes(),
              "step5_swa_native_prefill expects query/output [tokens, 16, 192]");
  TORCH_CHECK(key_cache.dim() == 4 && key_cache.size(0) > 0 &&
                  key_cache.size(1) >= 64 && (key_cache.size(1) % 64) == 0 &&
                  key_cache.size(2) == 1 && key_cache.size(3) == kHeadDim &&
                  value_cache.dim() == 4 && value_cache.size(0) > 0 &&
                  value_cache.size(1) == key_cache.size(1) &&
                  value_cache.size(2) == 1 && value_cache.size(3) == kHeadDim,
              "step5_swa_native_prefill expects KV shape [pages, 64*k, 1, 192]");
  TORCH_CHECK(query.stride(2) == 1 && key_cache.stride(3) == 1 &&
                  value_cache.stride(3) == 1 && output.stride(2) == 1 &&
                  block_table.stride(1) == 1,
              "step5_swa_native_prefill expects unit last-dim strides");
  const int64_t q_stride_align = fp8_q ? 3 : 1;
  const int64_t kv_stride_align = fp8_kv ? 15 : 7;
  TORCH_CHECK((reinterpret_cast<uintptr_t>(query.data_ptr()) & 3) == 0 &&
                  (reinterpret_cast<uintptr_t>(output.data_ptr()) & 3) == 0 &&
                  (query.stride(0) & q_stride_align) == 0 &&
                  (query.stride(1) & q_stride_align) == 0 &&
                  (output.stride(0) & 1) == 0 && (output.stride(1) & 1) == 0 &&
                  (reinterpret_cast<uintptr_t>(key_cache.data_ptr()) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(value_cache.data_ptr()) & 15) == 0 &&
                  (key_cache.stride(0) & kv_stride_align) == 0 &&
                  (key_cache.stride(1) & kv_stride_align) == 0 &&
                  (value_cache.stride(0) & kv_stride_align) == 0 &&
                  (value_cache.stride(1) & kv_stride_align) == 0,
              "step5_swa_native_prefill expects aligned query/output/KV strides");
  TORCH_CHECK(pack == 8, "step5_swa_native_prefill supports pack=8");
  const int64_t num_reqs = seq_lens.size(0);
  if (query.size(0) == 0 || num_reqs == 0 || max_query_len <= 0) return;

  PrefillArgs p{};
  p.q = query.data_ptr();
  p.k = key_cache.data_ptr();
  p.v = value_cache.data_ptr();
  p.gate = gate.has_value()
               ? reinterpret_cast<const __ppu_bfloat16*>(gate->data_ptr())
               : nullptr;
  p.table = block_table.data_ptr<int32_t>();
  p.query_start_loc = query_start_loc.data_ptr<int32_t>();
  p.seq_lens = seq_lens.data_ptr<int32_t>();
  p.out = reinterpret_cast<__ppu_bfloat16*>(output.data_ptr());
  p.kp = key_cache.stride(0);
  p.kt = key_cache.stride(1);
  p.vp = value_cache.stride(0);
  p.vt = value_cache.stride(1);
  p.table_stride = block_table.stride(0);
  p.qs = query.stride(0);
  p.qh = query.stride(1);
  p.gs = gate.has_value() ? gate->stride(0) : 0;
  p.gh = gate.has_value() ? gate->stride(1) : 0;
  p.os = output.stride(0);
  p.oh = output.stride(1);
  p.scale = static_cast<float>(scale);
  p.table_width = static_cast<int>(block_table.size(1));
  p.num_pages =
      static_cast<int>(std::min(key_cache.size(0), value_cache.size(0)));
  p.sub_pages_per_block = static_cast<int>(key_cache.size(1) / 64);
  p.q_scale_ptr = (fp8_kv && fp8_q && q_scale.has_value())
                      ? q_scale->data_ptr<float>()
                      : nullptr;
  p.k_scale_ptr =
      (fp8_kv && k_scale.has_value()) ? k_scale->data_ptr<float>() : nullptr;
  p.v_scale_ptr =
      (fp8_kv && v_scale.has_value()) ? v_scale->data_ptr<float>() : nullptr;

  const auto stream = get_current_cuda_stream(query.get_device());
  const dim3 grid(static_cast<unsigned>((max_query_len + 7) / 8),
                  static_cast<unsigned>(num_reqs));
  if (fp8_kv) {
    if (fp8_q) {
      swa_aiu_prefill_fp8_f16acc_safe_kernel<8, true>
          <<<grid, 256, 0, stream>>>(p);
    } else {
      swa_aiu_prefill_fp8_f16acc_safe_kernel<8, false>
          <<<grid, 256, 0, stream>>>(p);
    }
  } else {
    swa_aiu_prefill_bf16_kernel<8><<<grid, 256, 0, stream>>>(p);
  }
  step5_runtime::check(hggcGetLastError());
}
