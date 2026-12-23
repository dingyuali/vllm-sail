// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Included in step5_native_decode after Decode and merge kernels are defined.
#pragma once

template <RegionLayout Layout>
__global__ __launch_bounds__(128) void stream_attention_fp8(Decode p) {
#if __HGGC_ARCH__ >= 150
  constexpr int Heads = 16, Halves = 2, Warps = 4, TG = 2, NT = 1;
  const int warp = __builtin_ppu_to_uniform_b32(threadIdx.x / 32);
  const int work = blockIdx.x * Warps + warp;
  const int rows = Layout == RegionLayout::Prepared ? p.rows : 64;
  const int row = work % rows, split = work / rows;
  const int pos = checked_position(p.positions[row]);
  const int live = p.active[row] && pos >= 0 ? min(p.slots, pos / 8 + 1) : 0;
  const int tiles = (live + TG - 1) / TG;
  const int begin = (split * tiles / kStreamSplits) * TG;
  const int end = min(live, ((split + 1) * tiles / kStreamSplits) * TG);
  const int width = end - begin;
  const int lane = threadIdx.x & 31, t0 = lane & 3, lr = lane & 7, lu = lane >> 3;
  const int head = lane >> 2, a_col = 8 * (lu >> 1), b_col = 8 * (lu & 1);
  const int64_t* regions = p.regions + int64_t(row) * p.rs + p.slots - live;
  const uint8_t* kv = reinterpret_cast<const uint8_t*>(p.kv.data);
  // 3-stage triple-buffered SMEM holding BOTH K (192B) and V (192B) = 3 cubes x 128B per region (72 KB total).
  __shared__ __align__(128) uint16_t staged_kv[Warps][3][TG][3][8][64];
  MmaOperand qfrag[kHeadMmaTiles];
  MmaAccumulator output[kHeadMmaTiles];
  auto load_query = [&]<int PairBegin, int PairEnd>() {
#pragma unroll
    for (int pair = PairBegin; pair < PairEnd; ++pair) {
      const int d0 = 2 * pair, d1 = 2 * pair + 1;
      clear_fragment(qfrag[d0]);
      clear_fragment(qfrag[d1]);
      clear_fragment(output[d0]);
      clear_fragment(output[d1]);
#pragma unroll
      for (int tau = 0; tau < Halves; ++tau) {
        const auto* src = p.q + int64_t(row) * p.qs + (head + tau * 8) * p.qh + 32 * pair;
        qfrag[d0].x[tau] = bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(src + 4 * t0));
        qfrag[d0].x[tau + 2] = bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(src + 4 * t0 + 2));
        qfrag[d1].x[tau] = bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(src + 16 + 4 * t0));
        qfrag[d1].x[tau + 2] =
            bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(src + 16 + 4 * t0 + 2));
      }
    }
  };
  float maximum[Halves], denom[Halves];
#pragma unroll
  for (int tau = 0; tau < Halves; ++tau) {
    maximum[tau] = -FLT_MAX;
    denom[tau] = 0.f;
  }
  const float k_scale = p.k_scale_ptr ? *p.k_scale_ptr : 1.f;
  const float v_scale = p.v_scale_ptr ? *p.v_scale_ptr : 1.f;
  const float scale2 = p.scale * k_scale * 1.4426950408889634f;
  const int64_t row_bytes = p.kv.token_stride;
  uint32_t region = 0;
  int visible = 0;
  int tokens[3][TG], physical[3][TG];
  auto resolve = [&](int off, int st) {
    if ((off & 31) == 0) {
      const int index = begin + off + lane;
      if constexpr (Layout == RegionLayout::Prepared) {
        const uint64_t entry = off + lane < width ? regions[index] : 0;
        region = uint32_t(entry >> 4);
        visible = int(entry & 15);
      } else {
        const int64_t id = off + lane < width ? regions[index] : -1;
        const int phys = pos >= 0 && id >= 0 && id <= pos / kRegionTokens
                             ? p.kv.physical_region(row / p.rows_per_request, id)
                             : -1;
        region = uint32_t(max(phys, 0));
        if constexpr (Layout == RegionLayout::Compact) region *= kRegionTokens * 2 * kHeadDim / 64;
        visible = phys < 0 ? 0 : min(int64_t(kRegionTokens), int64_t(pos) - id * 8 + 1);
      }
    }
#pragma unroll
    for (int r = 0; r < TG; ++r) {
      const int source = (off & 31) + r;
      tokens[st][r] = __builtin_ppu_to_uniform_b32(__shfl_sync(0xffffffffu, visible, source));
      physical[st][r] = __builtin_ppu_to_uniform_b32(__shfl_sync(0xffffffffu, region, source));
    }
  };
  auto copy_kv = [&](int st) {
#pragma unroll
    for (int r = 0; r < TG; ++r) {
      const int n = tokens[st][r], start = n ? 0 : kRegionTokens;
      const unsigned address = physical[st][r];
      const int64_t offset =
          Layout == RegionLayout::Paged ? p.kv.offset(address) : int64_t(address) * 64;
      const uint8_t* src = kv + offset;
      const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(staged_kv[warp][st][r]));
      // Single AIU 2D bulk copy loads BOTH K (192B) and V (192B) = 3 cubes x 64 b16 (3 KB).
      if constexpr (Layout == RegionLayout::Prepared) {
        asm volatile(
            "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B."
            "padz.swzl.b16 [%0], [%1], {%2,%3,%4}, {%2,%5,%4}, "
            "{%6,%7}, {%8,%9,%8}, %8;" ::"r"(dst),
            "l"(src), "r"(64), "r"(n + start), "r"(3), "r"(8), "l"(row_bytes), "l"(int64_t(128)),
            "r"(0), "r"(start)
            : "memory");
      } else {
        asm volatile(
            "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::256B."
            "padz.swzl.b16 [%0], [%1], {%2,%3,%4}, {%2,%5,%4}, "
            "{%6,%7}, {%8,%9,%8}, %8;" ::"r"(dst),
            "l"(src), "r"(64), "r"(n + start), "r"(3), "r"(8), "l"(row_bytes), "l"(int64_t(128)),
            "r"(0), "r"(start)
            : "memory");
      }
    }
    asm volatile("ppu.cp.async.commit_group;" ::: "memory");
  };

  load_query.template operator()<0, 1>();
  if (width > 0) {
    resolve(0, 0);
    copy_kv(0);
  }
  load_query.template operator()<1, 3>();
  if (width > TG) {
    resolve(TG, 1);
    copy_kv(1);
  }
  load_query.template operator()<3, 6>();

  for (int base = 0; base < width; base += TG) {
    int counts[TG];
    bool full = true;
    const int stage = (base / TG) % 3;
    const bool has_next2 = base + 2 * TG < width;
    if (has_next2) {
      const int next_stage = stage == 0 ? 2 : stage - 1;
      resolve(base + 2 * TG, next_stage);
      copy_kv(next_stage);
      asm volatile("ppu.cp.async.wait_group 2;" ::: "memory");
    } else if (base + TG < width) {
      asm volatile("ppu.cp.async.wait_group 1;" ::: "memory");
    } else {
      asm volatile("ppu.cp.async.wait_group 0;" ::: "memory");
    }
    __syncwarp();
#pragma unroll
    for (int r = 0; r < TG; ++r) {
      counts[r] = tokens[stage][r];
      full &= counts[r] == kRegionTokens;
    }
    MmaAccumulator scores[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) clear_fragment(scores[t]);
#pragma unroll
    for (int pair = 0; pair < 6; ++pair) {
      const int k_cube = pair >> 2;
      const int k_base = (pair & 3) * 16;
      const int chunk = ((k_base + b_col) >> 3) ^ lr;
      MmaOperand raw, k_lo, k_hi;
      ldm_x4_u16(raw, &staged_kv[warp][stage][lu >> 1][k_cube][lr][chunk * 8]);
      dequant_k_pair(raw, k_lo, k_hi);
      mma_f16(scores[0], qfrag[2 * pair], k_lo, scores[0]);
      mma_f16(scores[0], qfrag[2 * pair + 1], k_hi, scores[0]);
    }
    float peak[Halves];
#pragma unroll
    for (int tau = 0; tau < Halves; ++tau) peak[tau] = -INFINITY;
    if (full) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int tau = (i >> 1) & 1;
        peak[tau] = fmaxf(peak[tau], scores[0].x[i]);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int tau = (i >> 1) & 1;
        const bool valid = 2 * t0 + (i & 1) < counts[i >> 2];
        scores[0].x[i] = valid ? scores[0].x[i] : -INFINITY;
        peak[tau] = fmaxf(peak[tau], scores[0].x[i]);
      }
    }
    bool increase = false;
#pragma unroll
    for (int tau = 0; tau < Halves; ++tau) increase |= peak[tau] * scale2 > maximum[tau];
    if (__any_sync(0xffffffffu, increase)) {
      float rescale[Halves];
#pragma unroll
      for (int tau = 0; tau < Halves; ++tau) {
        const float local = head_max(peak[tau]) * scale2;
        const float bound = maximum[tau] == -FLT_MAX ? local : ceilf(local * 0.125f) * 8.f;
        const float next_max = local > maximum[tau] ? bound : maximum[tau];
        rescale[tau] = __exp2f(maximum[tau] - next_max);
        denom[tau] *= rescale[tau];
        maximum[tau] = next_max;
      }
#pragma unroll
      for (int d = 0; d < kHeadMmaTiles; ++d) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int tau = (i >> 1) & 1;
          output[d].x[i] *= rescale[tau];
        }
      }
    }
    MmaOperand prob;
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      const int tau = (i >> 1) & 1;
      const float a = __exp2f(fmaf(scores[0].x[i], scale2, -maximum[tau]));
      const float b = __exp2f(fmaf(scores[0].x[i + 1], scale2, -maximum[tau]));
      denom[tau] += a + b;
      *reinterpret_cast<__half2*>(&prob.x[i / 2]) = __floats2half2_rn(a, b);
    }
#pragma unroll
    for (int pair = 0; pair < 6; ++pair) {
      const int v_cube = 1 + ((pair + 2) >> 2);
      const int v_base = ((pair + 2) & 3) * 16;
      const int chunk = ((v_base + a_col) >> 3) ^ lr;
      MmaOperand raw, v_even, v_odd;
      ldm_x4_trans_u16(raw, &staged_kv[warp][stage][lu & 1][v_cube][lr][chunk * 8]);
      dequant_v_pair(raw, v_even, v_odd);
      mma_f16(output[2 * pair], prob, v_even, output[2 * pair]);
      mma_f16(output[2 * pair + 1], prob, v_odd, output[2 * pair + 1]);
    }
    __syncwarp();
  }

  const int row_split = row * kStreamSplits + split;
#pragma unroll
  for (int part = 0; part < Halves; ++part) {
    const float norm = head_sum(denom[part]);
    if (t0 == 0) {
      auto* stats = reinterpret_cast<float2*>(p.partial_lse);
      stats[row_split * Heads + 8 * part + head] =
          make_float2(norm > 0.f ? maximum[part] : -INFINITY, norm);
    }
  }
#pragma unroll
  for (int pair = 0; pair < 6; ++pair) {
    reorder_fp8_output_pair<Halves>(output[2 * pair], output[2 * pair + 1], lane, v_scale);
  }
#pragma unroll
  for (int d = 0; d < kHeadMmaTiles; ++d) {
    const int tile = (row * kHeadMmaTiles + d) * kStreamSplits + split;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const float* v = &output[d].x[half * 4];
      reinterpret_cast<float4*>(p.partial)[(tile * 2 + half) * 32 + lane] =
          make_float4(v[0], v[1], v[2], v[3]);
    }
  }
#else
  (void)p;
#endif
}

template <int Heads, int TG, int Warps, bool Direct, bool SingleRow = false>
__global__ __launch_bounds__(32 * Warps, Warps == 1 ? 4 : 1) void packed_attention_fp8(Decode p) {
#if __HGGC_ARCH__ >= 150
  constexpr bool Fast = Warps > 1 || SingleRow;
  static_assert(!SingleRow || (TG == kSingleRowTile && Warps == 1 && !Direct));
  constexpr int NT = TG / 2, Halves = Heads / 8;
  constexpr float kLog2e = 1.4426950408889634f, kLn2 = 0.6931471805599453f;
  const int warp = Warps == 1 ? 0 : __builtin_ppu_to_uniform_b32(threadIdx.x / 32);
  const int block = blockIdx.x * Warps + warp;
  if constexpr (Warps > 1) {
    if (block >= (Direct ? p.rows : p.rows * p.splits)) return;
  }
  const int row = SingleRow ? 0 : Direct ? block : Warps == 1 ? block / p.splits : block % p.rows;
  const int split = SingleRow ? block : Direct ? 0 : Warps == 1 ? block % p.splits : block / p.rows;
  const int lane = threadIdx.x & 31, t0 = lane & 3, lr = lane & 7, lu = lane >> 3, head = lane >> 2;
  const int a_col = 8 * (lu >> 1), b_col = 8 * (lu & 1);
  const int pos = checked_position(p.positions[row]);
  const bool active = p.active[row];
  if (!active && !p.clear_inactive && (Direct || p.splits == 1)) return;
  const int head_base = SingleRow ? blockIdx.y * Heads : 0, group = SingleRow ? 0 : row % p.groups;
  const int request = SingleRow ? 0 : row / p.rows_per_request;
  const int live = active && pos >= 0 ? min(p.slots, pos / 8 + 1) : 0, tiles = (live + TG - 1) / TG;
  const int stride = (live + p.splits - 1) / p.splits;
  const int begin = SingleRow ? split * TG
                              : Direct ? 0
                                       : Warps == 1 ? split * stride
                                                    : (split * tiles / p.splits) * TG;
  const int end = SingleRow ? min(live, begin + TG)
                            : Direct ? live
                                     : Warps == 1 ? min(live, begin + stride)
                                                  : min(live, ((split + 1) * tiles / p.splits) * TG);
  const int width = end - begin;
  const bool write_output = Direct || p.splits == 1 || (SingleRow && live <= TG);
  if constexpr (SingleRow) {
    if (p.splits > 1 && width <= 0) return;
  }
  const auto* regions = p.regions + int64_t(row) * p.rs + p.slots - live;
  const uint8_t* kv = reinterpret_cast<const uint8_t*>(p.kv.data) + group * p.kv.group_stride;
  __shared__ __align__(128) uint16_t kv_stage[Warps][TG][3][8][64];
  auto& skv = kv_stage[warp];
  MmaOperand qfrag[kHeadMmaTiles];
  MmaAccumulator output[kHeadMmaTiles];
#pragma unroll
  for (int pair = 0; pair < 6; ++pair) {
    const int d0 = 2 * pair, d1 = 2 * pair + 1;
    clear_fragment(qfrag[d0]);
    clear_fragment(qfrag[d1]);
    clear_fragment(output[d0]);
    clear_fragment(output[d1]);
#pragma unroll
    for (int tau = 0; tau < Halves; ++tau) {
      const auto* src =
          p.q + int64_t(row) * p.qs + (head_base + head + tau * 8) * p.qh + 32 * pair;
      qfrag[d0].x[tau] = bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(src + 4 * t0));
      qfrag[d0].x[tau + 2] = bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(src + 4 * t0 + 2));
      qfrag[d1].x[tau] = bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(src + 16 + 4 * t0));
      qfrag[d1].x[tau + 2] =
          bf16x2_to_f16x2(*reinterpret_cast<const uint32_t*>(src + 16 + 4 * t0 + 2));
    }
  }
  float maximum[Halves], denom[Halves];
#pragma unroll
  for (int tau = 0; tau < Halves; ++tau) {
    maximum[tau] = Fast ? -FLT_MAX : -INFINITY;
    denom[tau] = 0.f;
  }
  const float k_scale = p.k_scale_ptr ? *p.k_scale_ptr : 1.f;
  const float v_scale = p.v_scale_ptr ? *p.v_scale_ptr : 1.f;
  const float scale2 = p.scale * k_scale * kLog2e;
  const int64_t row_bytes = p.kv.token_stride;
  uint32_t region = 0;
  int visible = 0;
  for (int base = 0; base < width; base += TG) {
    if ((base & 31) == 0) {
      const int64_t id = base + lane < width ? regions[begin + base + lane] : -1;
      const int phys = id >= 0 && id <= pos / 8 && pos >= 0 ? p.kv.physical_region(request, id) : -1;
      visible = phys < 0 ? 0 : int(min(int64_t(kRegionTokens), int64_t(pos) - id * 8 + 1));
      region = uint32_t(max(phys, 0));
      if constexpr (Direct) {
        if (!__any_sync(0xffffffffu, visible != 0)) {
          base += 32 - TG;
          continue;
        }
      }
    }
    int ids[TG], counts[TG];
    bool nonempty = false, full = true;
#pragma unroll
    for (int r = 0; r < TG; ++r) {
      ids[r] = __builtin_ppu_to_uniform_b32(__shfl_sync(0xffffffffu, region, (base & 31) + r));
      counts[r] = __builtin_ppu_to_uniform_b32(__shfl_sync(0xffffffffu, visible, (base & 31) + r));
      nonempty |= counts[r] != 0;
      full &= counts[r] == kRegionTokens;
    }
    if (!nonempty) continue;
#pragma unroll
    for (int r = 0; r < TG; ++r) {
      const int start = counts[r] == 0 ? kRegionTokens : 0;
      const int64_t offset = p.kv.offset(uint32_t(ids[r]));
      const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(&skv[r][0][0][0]));
      asm volatile(
          "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.cs.padz.swzl.b16 "
          "[%0], [%1], {%2,%3,%4}, {%2,%5,%4}, {%6,%7}, {%8,%9,%8}, %8;\n\t" ::"r"(dst),
          "l"(kv + offset), "r"(64), "r"(counts[r] + start), "r"(3), "r"(8), "l"(row_bytes),
          "l"(int64_t(128)), "r"(0), "r"(start)
          : "memory");
    }
    asm volatile("ppu.cp.async.commit_group;" ::: "memory");
    asm volatile("ppu.cp.async.wait_group 0;" ::: "memory");
    __syncwarp();
    MmaAccumulator scores[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) clear_fragment(scores[t]);
#pragma unroll
    for (int pair = 0; pair < 6; ++pair) {
      const int k_cube = pair >> 2;
      const int k_base = (pair & 3) * 16;
      const int chunk = ((k_base + b_col) >> 3) ^ lr;
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        MmaOperand raw, k_lo, k_hi;
        ldm_x4_u16(raw, &skv[2 * t + (lu >> 1)][k_cube][lr][chunk * 8]);
        dequant_k_pair(raw, k_lo, k_hi);
        mma_f16(scores[t], qfrag[2 * pair], k_lo, scores[t]);
        mma_f16(scores[t], qfrag[2 * pair + 1], k_hi, scores[t]);
      }
    }
    float peak[Halves];
#pragma unroll
    for (int tau = 0; tau < Halves; ++tau) peak[tau] = -INFINITY;
    if (Fast && full) {
#pragma unroll
      for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int tau = (i >> 1) & 1;
          if (tau < Halves) peak[tau] = fmaxf(peak[tau], scores[t].x[i]);
        }
      }
    } else {
#pragma unroll
      for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int tau = (i >> 1) & 1;
          const bool valid = tau < Halves && 2 * t0 + (i & 1) < counts[2 * t + (i >> 2)];
          scores[t].x[i] = valid ? scores[t].x[i] : -INFINITY;
          if (tau < Halves) peak[tau] = fmaxf(peak[tau], scores[t].x[i]);
        }
      }
    }
    if constexpr (SingleRow) {
#pragma unroll
      for (int tau = 0; tau < Halves; ++tau) maximum[tau] = head_max(peak[tau]) * scale2;
    } else if constexpr (!Fast) {
      float rescale[Halves];
#pragma unroll
      for (int tau = 0; tau < Halves; ++tau) {
        const float tile_peak = head_max(peak[tau]) * scale2, next = fmaxf(maximum[tau], tile_peak);
        rescale[tau] = next > -INFINITY ? __exp2f(maximum[tau] - next) : 1.f;
        denom[tau] *= rescale[tau];
        maximum[tau] = next;
      }
#pragma unroll
      for (int d = 0; d < kHeadMmaTiles; ++d) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int tau = (i >> 1) & 1;
          if (tau < Halves) output[d].x[i] *= rescale[tau];
        }
      }
    } else {
      bool increase = false;
#pragma unroll
      for (int tau = 0; tau < Halves; ++tau) increase |= peak[tau] * scale2 > maximum[tau];
      if (__any_sync(0xffffffffu, increase)) {
        float rescale[Halves];
#pragma unroll
        for (int tau = 0; tau < Halves; ++tau) {
          const float local = head_max(peak[tau]) * scale2;
          const float bound = maximum[tau] == -FLT_MAX ? local : ceilf(local * 0.125f) * 8.f;
          const float next = local > maximum[tau] ? bound : maximum[tau];
          rescale[tau] = __exp2f(maximum[tau] - next);
          denom[tau] *= rescale[tau];
          maximum[tau] = next;
        }
#pragma unroll
        for (int d = 0; d < kHeadMmaTiles; ++d) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int tau = (i >> 1) & 1;
            if (tau < Halves) output[d].x[i] *= rescale[tau];
          }
        }
      }
    }
    MmaOperand prob[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const int tau = (i >> 1) & 1;
        float a = 0.f, b = 0.f;
        if (tau < Halves && ((Fast && !SingleRow) || maximum[tau] > -INFINITY)) {
          a = __exp2f(fmaf(scores[t].x[i], scale2, -maximum[tau]));
          b = __exp2f(fmaf(scores[t].x[i + 1], scale2, -maximum[tau]));
          denom[tau] += a + b;
        }
        *reinterpret_cast<__half2*>(&prob[t].x[i / 2]) = __floats2half2_rn(a, b);
      }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
      for (int pair = 0; pair < 6; ++pair) {
        const int v_cube = 1 + ((pair + 2) >> 2);
        const int v_base = ((pair + 2) & 3) * 16;
        const int chunk = ((v_base + a_col) >> 3) ^ lr;
        MmaOperand raw, v_even, v_odd;
        ldm_x4_trans_u16(raw, &skv[2 * t + (lu & 1)][v_cube][lr][chunk * 8]);
        dequant_v_pair(raw, v_even, v_odd);
        mma_f16(output[2 * pair], prob[t], v_even, output[2 * pair]);
        mma_f16(output[2 * pair + 1], prob[t], v_odd, output[2 * pair + 1]);
      }
    }
    __syncwarp();
    if constexpr (SingleRow) break;
  }
#pragma unroll
  for (int pair = 0; pair < 6; ++pair) {
    reorder_fp8_output_pair<Halves>(output[2 * pair], output[2 * pair + 1], lane, v_scale);
  }
#pragma unroll
  for (int tau = 0; tau < Halves; ++tau) {
    const int head_index = head_base + head + tau * 8;
    const int64_t h = int64_t(row) * Heads + head_index, scalar = h * p.splits + split;
    const float norm = head_sum(denom[tau]);
    const float inv = SingleRow && !write_output ? 1.f : (norm > 0 ? 1.f / norm : 0.f);
    const float lse = norm > 0 ? maximum[tau] * kLn2 + __logf(norm) : -INFINITY;
    if (t0 == 0 && !write_output) {
      if constexpr (SingleRow) {
        p.partial_lse[scalar] = norm > 0.f ? maximum[tau] : -INFINITY;
        p.partial_lse[scalar + p.heads * p.splits] = norm;
      } else {
        p.partial_lse[scalar] = lse;
      }
    }
    const float sigmoid = write_output ? p.gate_value(row, head_index) : 1.f;
    if constexpr (!Direct && Fast) {
      if (!write_output && norm == 0.f) continue;
    }
#pragma unroll
    for (int d = 0; d < kHeadMmaTiles; ++d) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int dim = d * 16 + 2 * t0 + half * 8, i = 2 * tau + 4 * half;
        const float a = output[d].x[i] * inv, b = output[d].x[i + 1] * inv;
        if (write_output)
          *reinterpret_cast<__ppu_bfloat162*>(p.out + int64_t(row) * p.os + head_index * p.oh +
                                              dim) = p.output_pair(a, b, sigmoid);
        else
          *reinterpret_cast<float2*>(p.partial + scalar * kHeadDim + dim) = make_float2(a, b);
      }
    }
  }
#else
  (void)p;
#endif
}

template <RegionLayout Layout, int Splits = 6, int Warps = 2>
__global__ __launch_bounds__(32 * Warps, Warps == 2 ? 5 : 2) void stream_attention_fp8_tc(
    Decode p) {
#if __HGGC_ARCH__ >= 150
  constexpr int Heads = 16, Halves = 2, TG = 4, NT = 2;
  constexpr float kProbScale = 448.f;
  const int warp = __builtin_ppu_to_uniform_b32(threadIdx.x / 32);
  const int work = blockIdx.x * Warps + warp;
  const int rows = Layout == RegionLayout::Prepared ? p.rows : 64;
  if (work >= rows * Splits) return;
  const int row = work % rows, split = work / rows;
  if constexpr (Splits == 1) {
    if (!p.active[row] && !p.clear_inactive) return;
  }
  const int pos = checked_position(p.positions[row]);
  const int live = p.active[row] && pos >= 0 ? min(p.slots, pos / 8 + 1) : 0;
  const int tiles = (live + TG - 1) / TG;
  const int begin = (split * tiles / Splits) * TG;
  const int end = min(live, ((split + 1) * tiles / Splits) * TG);
  const int width = end - begin;
  const int lane = threadIdx.x & 31, t0 = lane & 3, lr = lane & 7, lu = lane >> 3;
  const int head = lane >> 2, a_col = 8 * (lu >> 1), b_col = 8 * (lu & 1);
  const int64_t* regions = p.regions + int64_t(row) * p.rs + p.slots - live;
  const uint8_t* kv = reinterpret_cast<const uint8_t*>(p.kv.data);
  // 2-stage double-buffered SMEM holding 4 regions (32 tokens) of K+V per stage (96 KB total).
  __shared__ __align__(128) uint16_t staged_kv[Warps][2][TG][3][8][64];

  const int64_t row_bytes = p.kv.token_stride;
  uint32_t region = 0;
  int visible = 0;
  int tokens[2][TG], physical[2][TG];
  auto resolve = [&](int off, int st) {
    if ((off & 31) == 0) {
      const int index = begin + off + lane;
      if constexpr (Layout == RegionLayout::Prepared) {
        const uint64_t entry = off + lane < width ? regions[index] : 0;
        region = uint32_t(entry >> 4);
        visible = int(entry & 15);
      } else {
        const int64_t id = off + lane < width ? regions[index] : -1;
        const int phys = pos >= 0 && id >= 0 && id <= pos / kRegionTokens
                             ? p.kv.physical_region(row / p.rows_per_request, id)
                             : -1;
        region = uint32_t(max(phys, 0));
        if constexpr (Layout == RegionLayout::Compact) region *= kRegionTokens * 2 * kHeadDim / 64;
        visible = phys < 0 ? 0 : min(int64_t(kRegionTokens), int64_t(pos) - id * 8 + 1);
      }
    }
#pragma unroll
    for (int r = 0; r < TG; ++r) {
      const int source = (off & 31) + r;
      tokens[st][r] = __builtin_ppu_to_uniform_b32(__shfl_sync(0xffffffffu, visible, source));
      physical[st][r] = __builtin_ppu_to_uniform_b32(__shfl_sync(0xffffffffu, region, source));
    }
  };
  auto copy_kv = [&](int st) {
#pragma unroll
    for (int r = 0; r < TG; ++r) {
      const int n = tokens[st][r], start = n ? 0 : kRegionTokens;
      const unsigned address = physical[st][r];
      const int64_t offset =
          Layout == RegionLayout::Paged ? p.kv.offset(address) : int64_t(address) * 64;
      const uint8_t* src = kv + offset;
      const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(staged_kv[warp][st][r]));
      if constexpr (Layout == RegionLayout::Prepared) {
        asm volatile(
            "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B."
            "padz.swzl.b16 [%0], [%1], {%2,%3,%4}, {%2,%5,%4}, "
            "{%6,%7}, {%8,%9,%8}, %8;" ::"r"(dst),
            "l"(src), "r"(64), "r"(n + start), "r"(3), "r"(8), "l"(row_bytes), "l"(int64_t(128)),
            "r"(0), "r"(start)
            : "memory");
      } else {
        asm volatile(
            "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::256B."
            "padz.swzl.b16 [%0], [%1], {%2,%3,%4}, {%2,%5,%4}, "
            "{%6,%7}, {%8,%9,%8}, %8;" ::"r"(dst),
            "l"(src), "r"(64), "r"(n + start), "r"(3), "r"(8), "l"(row_bytes), "l"(int64_t(128)),
            "r"(0), "r"(start)
            : "memory");
      }
    }
    asm volatile("ppu.cp.async.commit_group;" ::: "memory");
  };

  if (width > 0) {
    resolve(0, 0);
    copy_kv(0);
  }

  MmaOperand qfrag[6];
  MmaAccumulator output[kHeadMmaTiles];
#pragma unroll
  for (int d = 0; d < kHeadMmaTiles; ++d) clear_fragment(output[d]);
  float q_scale[Halves];
  load_and_quant_query_fp8<Halves>(p.q + int64_t(row) * p.qs, p.qh, head, t0, qfrag, q_scale);

  float maximum[Halves], denom[Halves];
#pragma unroll
  for (int tau = 0; tau < Halves; ++tau) {
    maximum[tau] = -FLT_MAX;
    denom[tau] = 0.f;
  }
  const float k_scale = p.k_scale_ptr ? *p.k_scale_ptr : 1.f;
  const float v_scale = p.v_scale_ptr ? *p.v_scale_ptr : 1.f;
  const float scale2[Halves] = {p.scale * q_scale[0] * k_scale * 1.4426950408889634f,
                                p.scale * q_scale[1] * k_scale * 1.4426950408889634f};

  for (int base = 0; base < width; base += TG) {
    int counts[TG];
    bool full = true;
    const int stage = (base / TG) & 1;
    if (base + TG < width) {
      resolve(base + TG, stage ^ 1);
      copy_kv(stage ^ 1);
      asm volatile("ppu.cp.async.wait_group 1;" ::: "memory");
    } else {
      asm volatile("ppu.cp.async.wait_group 0;" ::: "memory");
    }
    __syncwarp();
#pragma unroll
    for (int r = 0; r < TG; ++r) {
      counts[r] = tokens[stage][r];
      full &= counts[r] == kRegionTokens;
    }
    MmaAccumulator scores[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) clear_fragment(scores[t]);
#pragma unroll
    for (int pair = 0; pair < 6; ++pair) {
      const int k_cube = pair >> 2;
      const int k_base = (pair & 3) * 16;
      const int chunk = ((k_base + b_col) >> 3) ^ lr;
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        MmaOperand key;
        ldm_x4_u16(key, &staged_kv[warp][stage][2 * t + (lu >> 1)][k_cube][lr][chunk * 8]);
        mma_fp8(scores[t], qfrag[pair], key, scores[t]);
      }
    }
    float peak[Halves];
#pragma unroll
    for (int tau = 0; tau < Halves; ++tau) peak[tau] = -INFINITY;
    if (full) {
#pragma unroll
      for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int tau = (i >> 1) & 1;
          peak[tau] = fmaxf(peak[tau], scores[t].x[i]);
        }
      }
    } else {
#pragma unroll
      for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int tau = (i >> 1) & 1;
          const bool valid = 2 * t0 + (i & 1) < counts[2 * t + (i >> 2)];
          scores[t].x[i] = valid ? scores[t].x[i] : -INFINITY;
          peak[tau] = fmaxf(peak[tau], scores[t].x[i]);
        }
      }
    }
    bool increase = false;
#pragma unroll
    for (int tau = 0; tau < Halves; ++tau) increase |= peak[tau] * scale2[tau] > maximum[tau];
    if (__any_sync(0xffffffffu, increase)) {
      float rescale[Halves];
#pragma unroll
      for (int tau = 0; tau < Halves; ++tau) {
        const float local = head_max(peak[tau]) * scale2[tau];
        const float bound = maximum[tau] == -FLT_MAX ? local : ceilf(local * 0.125f) * 8.f;
        const float next_max = local > maximum[tau] ? bound : maximum[tau];
        rescale[tau] = __exp2f(maximum[tau] - next_max);
        denom[tau] *= rescale[tau];
        maximum[tau] = next_max;
      }
#pragma unroll
      for (int d = 0; d < kHeadMmaTiles; ++d) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int tau = (i >> 1) & 1;
          output[d].x[i] *= rescale[tau];
        }
      }
    }
    MmaOperand prob;
#pragma unroll
    for (int tau = 0; tau < Halves; ++tau) {
      const int i0 = 2 * tau;
      const float p0 = __exp2f(fmaf(scores[0].x[i0 + 0], scale2[tau], -maximum[tau]));
      const float p1 = __exp2f(fmaf(scores[0].x[i0 + 1], scale2[tau], -maximum[tau]));
      const float p2 = __exp2f(fmaf(scores[0].x[i0 + 4], scale2[tau], -maximum[tau]));
      const float p3 = __exp2f(fmaf(scores[0].x[i0 + 5], scale2[tau], -maximum[tau]));
      const float p4 = __exp2f(fmaf(scores[1].x[i0 + 0], scale2[tau], -maximum[tau]));
      const float p5 = __exp2f(fmaf(scores[1].x[i0 + 1], scale2[tau], -maximum[tau]));
      const float p6 = __exp2f(fmaf(scores[1].x[i0 + 4], scale2[tau], -maximum[tau]));
      const float p7 = __exp2f(fmaf(scores[1].x[i0 + 5], scale2[tau], -maximum[tau]));
      denom[tau] += (p0 + p1) + (p2 + p3) + (p4 + p5) + (p6 + p7);
      prob.x[tau] =
          f32x4_to_e4m3x4(p0 * kProbScale, p1 * kProbScale, p2 * kProbScale, p3 * kProbScale);
      prob.x[tau + 2] =
          f32x4_to_e4m3x4(p4 * kProbScale, p5 * kProbScale, p6 * kProbScale, p7 * kProbScale);
    }
#pragma unroll
    for (int pair = 0; pair < 6; ++pair) {
      const int v_cube = 1 + ((pair + 2) >> 2);
      const int v_base = ((pair + 2) & 3) * 16;
      const int chunk = ((v_base + a_col) >> 3) ^ lr;
      MmaOperand r0, r1, v_even, v_odd;
      ldm_x4_trans_u16(r0, &staged_kv[warp][stage][lu & 1][v_cube][lr][chunk * 8]);
      ldm_x4_trans_u16(r1, &staged_kv[warp][stage][2 + (lu & 1)][v_cube][lr][chunk * 8]);
      pack_v_fp8_pair(r0, r1, v_even, v_odd);
      mma_fp8(output[2 * pair], prob, v_even, output[2 * pair]);
      mma_fp8(output[2 * pair + 1], prob, v_odd, output[2 * pair + 1]);
    }
    __syncwarp();
  }

  const float v_scale_eff = v_scale * (1.f / kProbScale);
#pragma unroll
  for (int pair = 0; pair < 6; ++pair) {
    reorder_fp8_output_pair<Halves>(output[2 * pair], output[2 * pair + 1], lane, v_scale_eff);
  }
  if constexpr (Splits == 1) {
#pragma unroll
    for (int tau = 0; tau < Halves; ++tau) {
      const int head_index = head + tau * 8;
      const float norm = head_sum(denom[tau]);
      const float inv = norm > 0.f ? 1.f / norm : 0.f;
      const float sigmoid = p.gate_value(row, head_index);
#pragma unroll
      for (int d = 0; d < kHeadMmaTiles; ++d) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int dim = d * 16 + 2 * t0 + half * 8, i = 2 * tau + 4 * half;
          const float a = output[d].x[i] * inv, b = output[d].x[i + 1] * inv;
          *reinterpret_cast<__ppu_bfloat162*>(p.out + int64_t(row) * p.os + head_index * p.oh +
                                              dim) = p.output_pair(a, b, sigmoid);
        }
      }
    }
    return;
  }
  const int row_split = row * Splits + split;
#pragma unroll
  for (int part = 0; part < Halves; ++part) {
    const float norm = head_sum(denom[part]);
    if (t0 == 0) {
      auto* stats = reinterpret_cast<float2*>(p.partial_lse);
      stats[row_split * Heads + 8 * part + head] =
          make_float2(norm > 0.f ? maximum[part] : -INFINITY, norm);
    }
  }
#pragma unroll
  for (int d = 0; d < kHeadMmaTiles; ++d) {
    const int tile = (row * kHeadMmaTiles + d) * Splits + split;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const float* v = &output[d].x[half * 4];
      reinterpret_cast<float4*>(p.partial)[(tile * 2 + half) * 32 + lane] =
          make_float4(v[0], v[1], v[2], v[3]);
    }
  }
#else
  (void)p;
#endif
}

template <int Heads, int TG, int Warps, bool Direct, bool SingleRow = false>
__global__ __launch_bounds__(32 * Warps, Warps == 1 ? 4 : 1) void packed_attention_fp8_tc(
    Decode p) {
#if __HGGC_ARCH__ >= 150
  static_assert(TG % 4 == 0, "FP8xFP8 MMA requires TG to be a multiple of 4 regions (32 tokens)");
  constexpr bool Fast = Warps > 1 || SingleRow;
  static_assert(!SingleRow || (TG == kSingleRowTile && Warps == 1 && !Direct));
  constexpr int NT = TG / 2, NT32 = TG / 4, Halves = Heads / 8;
  constexpr float kLog2e = 1.4426950408889634f, kLn2 = 0.6931471805599453f, kProbScale = 448.f;
  const int warp = Warps == 1 ? 0 : __builtin_ppu_to_uniform_b32(threadIdx.x / 32);
  const int block = blockIdx.x * Warps + warp;
  if constexpr (Warps > 1) {
    if (block >= (Direct ? p.rows : p.rows * p.splits)) return;
  }
  const int row = SingleRow ? 0 : Direct ? block : Warps == 1 ? block / p.splits : block % p.rows;
  const int split = SingleRow ? block : Direct ? 0 : Warps == 1 ? block % p.splits : block / p.rows;
  const int lane = threadIdx.x & 31, t0 = lane & 3, lr = lane & 7, lu = lane >> 3, head = lane >> 2;
  const int a_col = 8 * (lu >> 1), b_col = 8 * (lu & 1);
  const int pos = checked_position(p.positions[row]);
  const bool active = p.active[row];
  if (!active && !p.clear_inactive && (Direct || p.splits == 1)) return;
  const int head_base = SingleRow ? blockIdx.y * Heads : 0, group = SingleRow ? 0 : row % p.groups;
  const int request = SingleRow ? 0 : row / p.rows_per_request;
  const int live = active && pos >= 0 ? min(p.slots, pos / 8 + 1) : 0, tiles = (live + TG - 1) / TG;
  const int stride = (live + p.splits - 1) / p.splits;
  const int begin = SingleRow ? split * TG
                              : Direct ? 0
                                       : Warps == 1 ? split * stride
                                                    : (split * tiles / p.splits) * TG;
  const int end = SingleRow ? min(live, begin + TG)
                            : Direct ? live
                                     : Warps == 1 ? min(live, begin + stride)
                                                  : min(live, ((split + 1) * tiles / p.splits) * TG);
  const int width = end - begin;
  const bool write_output = Direct || p.splits == 1 || (SingleRow && live <= TG);
  if constexpr (SingleRow) {
    if (p.splits > 1 && width <= 0) return;
  }
  const auto* regions = p.regions + int64_t(row) * p.rs + p.slots - live;
  const uint8_t* kv = reinterpret_cast<const uint8_t*>(p.kv.data) + group * p.kv.group_stride;
  __shared__ __align__(128) uint16_t kv_stage[Warps][TG][3][8][64];
  auto& skv = kv_stage[warp];
  MmaOperand qfrag[6];
  MmaAccumulator output[kHeadMmaTiles];
#pragma unroll
  for (int d = 0; d < kHeadMmaTiles; ++d) clear_fragment(output[d]);
  float q_scale[Halves];
  load_and_quant_query_fp8<Halves>(p.q + int64_t(row) * p.qs + head_base * p.qh, p.qh, head, t0,
                                   qfrag, q_scale);

  float maximum[Halves], denom[Halves], scale2[Halves];
  const float k_scale = p.k_scale_ptr ? *p.k_scale_ptr : 1.f;
  const float v_scale = p.v_scale_ptr ? *p.v_scale_ptr : 1.f;
#pragma unroll
  for (int tau = 0; tau < Halves; ++tau) {
    maximum[tau] = Fast ? -FLT_MAX : -INFINITY;
    denom[tau] = 0.f;
    scale2[tau] = p.scale * q_scale[tau] * k_scale * kLog2e;
  }
  const int64_t row_bytes = p.kv.token_stride;
  uint32_t region = 0;
  int visible = 0;
  for (int base = 0; base < width; base += TG) {
    if ((base & 31) == 0) {
      const int64_t id = base + lane < width ? regions[begin + base + lane] : -1;
      const int phys = id >= 0 && id <= pos / 8 && pos >= 0 ? p.kv.physical_region(request, id) : -1;
      visible = phys < 0 ? 0 : int(min(int64_t(kRegionTokens), int64_t(pos) - id * 8 + 1));
      region = uint32_t(max(phys, 0));
      if constexpr (Direct) {
        if (!__any_sync(0xffffffffu, visible != 0)) {
          base += 32 - TG;
          continue;
        }
      }
    }
    int ids[TG], counts[TG];
    bool nonempty = false, full = true;
#pragma unroll
    for (int r = 0; r < TG; ++r) {
      ids[r] = __builtin_ppu_to_uniform_b32(__shfl_sync(0xffffffffu, region, (base & 31) + r));
      counts[r] = __builtin_ppu_to_uniform_b32(__shfl_sync(0xffffffffu, visible, (base & 31) + r));
      nonempty |= counts[r] != 0;
      full &= counts[r] == kRegionTokens;
    }
    if (!nonempty) continue;
#pragma unroll
    for (int r = 0; r < TG; ++r) {
      const int start = counts[r] == 0 ? kRegionTokens : 0;
      const int64_t offset = p.kv.offset(uint32_t(ids[r]));
      const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(&skv[r][0][0][0]));
      asm volatile(
          "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.cs.padz.swzl.b16 "
          "[%0], [%1], {%2,%3,%4}, {%2,%5,%4}, {%6,%7}, {%8,%9,%8}, %8;\n\t" ::"r"(dst),
          "l"(kv + offset), "r"(64), "r"(counts[r] + start), "r"(3), "r"(8), "l"(row_bytes),
          "l"(int64_t(128)), "r"(0), "r"(start)
          : "memory");
    }
    asm volatile("ppu.cp.async.commit_group;" ::: "memory");
    asm volatile("ppu.cp.async.wait_group 0;" ::: "memory");
    __syncwarp();
    MmaAccumulator scores[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) clear_fragment(scores[t]);
#pragma unroll
    for (int pair = 0; pair < 6; ++pair) {
      const int k_cube = pair >> 2;
      const int k_base = (pair & 3) * 16;
      const int chunk = ((k_base + b_col) >> 3) ^ lr;
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        MmaOperand key;
        ldm_x4_u16(key, &skv[2 * t + (lu >> 1)][k_cube][lr][chunk * 8]);
        mma_fp8(scores[t], qfrag[pair], key, scores[t]);
      }
    }
    float peak[Halves];
#pragma unroll
    for (int tau = 0; tau < Halves; ++tau) peak[tau] = -INFINITY;
    if (Fast && full) {
#pragma unroll
      for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int tau = (i >> 1) & 1;
          if (tau < Halves) peak[tau] = fmaxf(peak[tau], scores[t].x[i]);
        }
      }
    } else {
#pragma unroll
      for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int tau = (i >> 1) & 1;
          const bool valid = tau < Halves && 2 * t0 + (i & 1) < counts[2 * t + (i >> 2)];
          scores[t].x[i] = valid ? scores[t].x[i] : -INFINITY;
          if (tau < Halves) peak[tau] = fmaxf(peak[tau], scores[t].x[i]);
        }
      }
    }
    if constexpr (SingleRow) {
#pragma unroll
      for (int tau = 0; tau < Halves; ++tau) maximum[tau] = head_max(peak[tau]) * scale2[tau];
    } else if constexpr (!Fast) {
      float rescale[Halves];
#pragma unroll
      for (int tau = 0; tau < Halves; ++tau) {
        const float tile_peak = head_max(peak[tau]) * scale2[tau],
                    next = fmaxf(maximum[tau], tile_peak);
        rescale[tau] = next > -INFINITY ? __exp2f(maximum[tau] - next) : 1.f;
        denom[tau] *= rescale[tau];
        maximum[tau] = next;
      }
#pragma unroll
      for (int d = 0; d < kHeadMmaTiles; ++d) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int tau = (i >> 1) & 1;
          if (tau < Halves) output[d].x[i] *= rescale[tau];
        }
      }
    } else {
      bool increase = false;
#pragma unroll
      for (int tau = 0; tau < Halves; ++tau) increase |= peak[tau] * scale2[tau] > maximum[tau];
      if (__any_sync(0xffffffffu, increase)) {
        float rescale[Halves];
#pragma unroll
        for (int tau = 0; tau < Halves; ++tau) {
          const float local = head_max(peak[tau]) * scale2[tau];
          const float bound = maximum[tau] == -FLT_MAX ? local : ceilf(local * 0.125f) * 8.f;
          const float next = local > maximum[tau] ? bound : maximum[tau];
          rescale[tau] = __exp2f(maximum[tau] - next);
          denom[tau] *= rescale[tau];
          maximum[tau] = next;
        }
#pragma unroll
        for (int d = 0; d < kHeadMmaTiles; ++d) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int tau = (i >> 1) & 1;
            if (tau < Halves) output[d].x[i] *= rescale[tau];
          }
        }
      }
    }
    MmaOperand prob[NT32];
#pragma unroll
    for (int t32 = 0; t32 < NT32; ++t32) {
      clear_fragment(prob[t32]);
      const auto& s0 = scores[2 * t32];
      const auto& s1 = scores[2 * t32 + 1];
#pragma unroll
      for (int tau = 0; tau < Halves; ++tau) {
        const int i0 = 2 * tau;
        float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
        float p4 = 0.f, p5 = 0.f, p6 = 0.f, p7 = 0.f;
        if ((Fast && !SingleRow) || maximum[tau] > -INFINITY) {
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
        prob[t32].x[tau] =
            f32x4_to_e4m3x4(p0 * kProbScale, p1 * kProbScale, p2 * kProbScale, p3 * kProbScale);
        prob[t32].x[tau + 2] =
            f32x4_to_e4m3x4(p4 * kProbScale, p5 * kProbScale, p6 * kProbScale, p7 * kProbScale);
      }
    }
#pragma unroll
    for (int t32 = 0; t32 < NT32; ++t32) {
#pragma unroll
      for (int pair = 0; pair < 6; ++pair) {
        const int v_cube = 1 + ((pair + 2) >> 2);
        const int v_base = ((pair + 2) & 3) * 16;
        const int chunk = ((v_base + a_col) >> 3) ^ lr;
        MmaOperand r0, r1, v_even, v_odd;
        ldm_x4_trans_u16(r0, &skv[4 * t32 + (lu & 1)][v_cube][lr][chunk * 8]);
        ldm_x4_trans_u16(r1, &skv[4 * t32 + 2 + (lu & 1)][v_cube][lr][chunk * 8]);
        pack_v_fp8_pair(r0, r1, v_even, v_odd);
        mma_fp8(output[2 * pair], prob[t32], v_even, output[2 * pair]);
        mma_fp8(output[2 * pair + 1], prob[t32], v_odd, output[2 * pair + 1]);
      }
    }
    __syncwarp();
    if constexpr (SingleRow) break;
  }
  const float v_scale_eff = v_scale * (1.f / kProbScale);
#pragma unroll
  for (int pair = 0; pair < 6; ++pair) {
    reorder_fp8_output_pair<Halves>(output[2 * pair], output[2 * pair + 1], lane, v_scale_eff);
  }
#pragma unroll
  for (int tau = 0; tau < Halves; ++tau) {
    const int head_index = head_base + head + tau * 8;
    const int64_t h = int64_t(row) * Heads + head_index, scalar = h * p.splits + split;
    const float norm = head_sum(denom[tau]);
    const float inv = SingleRow && !write_output ? 1.f : (norm > 0 ? 1.f / norm : 0.f);
    const float lse = norm > 0 ? maximum[tau] * kLn2 + __logf(norm) : -INFINITY;
    if (t0 == 0 && !write_output) {
      if constexpr (SingleRow) {
        p.partial_lse[scalar] = norm > 0.f ? maximum[tau] : -INFINITY;
        p.partial_lse[scalar + p.heads * p.splits] = norm;
      } else {
        p.partial_lse[scalar] = lse;
      }
    }
    const float sigmoid = write_output ? p.gate_value(row, head_index) : 1.f;
    if constexpr (!Direct && Fast) {
      if (!write_output && norm == 0.f) continue;
    }
#pragma unroll
    for (int d = 0; d < kHeadMmaTiles; ++d) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int dim = d * 16 + 2 * t0 + half * 8, i = 2 * tau + 4 * half;
        const float a = output[d].x[i] * inv, b = output[d].x[i + 1] * inv;
        if (write_output)
          *reinterpret_cast<__ppu_bfloat162*>(p.out + int64_t(row) * p.os + head_index * p.oh +
                                              dim) = p.output_pair(a, b, sigmoid);
        else
          *reinterpret_cast<float2*>(p.partial + scalar * kHeadDim + dim) = make_float2(a, b);
      }
    }
  }
#else
  (void)p;
#endif
}

template <RegionLayout Layout>
inline void launch_stream_fp8(Decode p, const at::TensorOptions& options, hggcStream_t stream,
                              bool preprepared = false, bool fp8_mma = true) {
  const int splits = !fp8_mma
                         ? kStreamSplits
                         : (Layout != RegionLayout::Prepared
                                ? 6
                                : (p.rows <= 32    ? 12
                                   : p.rows <= 64  ? 6
                                   : p.rows <= 130 ? 3
                                   : p.rows <= 195 ? 2
                                   : p.rows <= 390 ? 1
                                                   : 3));
  at::Tensor partial, stats;
  if (splits > 1) {
    const int partial_rows = p.rows * p.heads * splits;
    partial = at::empty({partial_rows, kHeadDim}, options);
    stats = at::empty({partial_rows, 2}, options);
    p.partial = partial.data_ptr<float>();
    p.partial_lse = stats.data_ptr<float>();
  } else {
    p.partial = nullptr;
    p.partial_lse = nullptr;
  }
  p.splits = splits;
  at::Tensor plan;
  if constexpr (Layout == RegionLayout::Prepared) {
    if (!preprepared) {
      plan = at::empty({p.rows, p.slots}, options.dtype(at::kLong));
      auto* entries = plan.data_ptr<int64_t>();
      prepare_decode_regions<<<p.rows, 256, 0, stream>>>(p, entries);
      p.regions = entries;
      p.rs = p.slots;
    }
  }
  if (fp8_mma) {
    const int grid = (p.rows * splits + 1) / 2;
    const int merge_grid = p.rows * (kHeadMmaTiles / kMergeWarps);
    if constexpr (Layout == RegionLayout::Prepared) {
      switch (splits) {
        case 1:
          stream_attention_fp8_tc<Layout, 1, 2><<<grid, 64, 0, stream>>>(p);
          break;
        case 2:
          stream_attention_fp8_tc<Layout, 2, 2><<<grid, 64, 0, stream>>>(p);
          merge_attention_fragments<2><<<merge_grid, 32 * kMergeWarps, 0, stream>>>(p);
          break;
        case 3:
          stream_attention_fp8_tc<Layout, 3, 2><<<grid, 64, 0, stream>>>(p);
          merge_attention_fragments<3><<<merge_grid, 32 * kMergeWarps, 0, stream>>>(p);
          break;
        case 6:
          stream_attention_fp8_tc<Layout, 6, 2><<<grid, 64, 0, stream>>>(p);
          merge_attention_fragments<6><<<merge_grid, 32 * kMergeWarps, 0, stream>>>(p);
          break;
        case 12:
        default:
          stream_attention_fp8_tc<Layout, 12, 2><<<grid, 64, 0, stream>>>(p);
          merge_attention_fragments<12><<<merge_grid, 32 * kMergeWarps, 0, stream>>>(p);
          break;
      }
    } else {
      stream_attention_fp8_tc<Layout, 6, 2><<<grid, 64, 0, stream>>>(p);
      merge_attention_fragments<6><<<merge_grid, 32 * kMergeWarps, 0, stream>>>(p);
    }
  } else {
    stream_attention_fp8<Layout><<<p.rows * kStreamSplits / 4, 128, 0, stream>>>(p);
    merge_attention_fragments<<<p.rows * (kHeadMmaTiles / kMergeWarps), 32 * kMergeWarps, 0, stream>>>(
        p);
  }
}

inline void launch_single_row_fp8(Decode p, hggcStream_t stream, bool fp8_mma = true) {
  const dim3 blocks(p.splits, p.heads / 8);
  if (fp8_mma) {
    packed_attention_fp8_tc<8, kSingleRowTile, 1, false, true><<<blocks, 32, 0, stream>>>(p);
  } else {
    packed_attention_fp8<8, kSingleRowTile, 1, false, true><<<blocks, 32, 0, stream>>>(p);
  }
  if (p.splits > 1) {
    constexpr int tiles = kHeadDim / kSingleRowMergeWidth;
    merge_single_row<kSingleRowMergeThreads>
        <<<p.heads * tiles, kSingleRowMergeThreads, 0, stream>>>(p);
  }
}

template <int Warps, bool Direct = false>
inline void launch_fp8(Decode p, hggcStream_t stream, bool fp8_mma = true) {
  constexpr int TG_F16 = Warps == 1 ? 4 : 2;
  const int work = Direct ? p.rows : p.rows * p.splits, blocks = (work + Warps - 1) / Warps;
  if (fp8_mma) {
    if (p.heads == 16)
      packed_attention_fp8_tc<16, 4, Warps, Direct><<<blocks, 32 * Warps, 0, stream>>>(p);
    else
      packed_attention_fp8_tc<8, 4, Warps, Direct><<<blocks, 32 * Warps, 0, stream>>>(p);
  } else {
    if (p.heads == 16)
      packed_attention_fp8<16, TG_F16, Warps, Direct><<<blocks, 32 * Warps, 0, stream>>>(p);
    else
      packed_attention_fp8<8, TG_F16, Warps, Direct><<<blocks, 32 * Warps, 0, stream>>>(p);
  }
  if (!Direct && p.splits > 1) {
    const int output_heads = p.rows * p.heads;
    if constexpr (Warps > 1)
      merge_attention_warp<32 * kMergeWarps>
          <<<output_heads / kMergeWarps, 32 * kMergeWarps, 0, stream>>>(p);
    else
      merge_attention<64><<<output_heads, 64, 0, stream>>>(p);
  }
}
