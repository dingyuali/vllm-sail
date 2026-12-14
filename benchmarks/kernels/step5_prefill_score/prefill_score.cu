#include <cuda_runtime.h>
#include <stdint.h>

#include <type_traits>

#if defined(__CUDA_ARCH__) && (!defined(__HGGC_ARCH__) || __HGGC_ARCH__ < 150)
#error "Step-5 prefill score requires native Zhenwu M890 instructions"
#endif

namespace {
struct MmaOperand4 {
  uint32_t x[4];
};

__device__ __forceinline__ void ldm_x4_u16(MmaOperand4 &out,
                                           const void *smem_ptr) {
#if __HGGC_ARCH__ >= 150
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
#if __HGGC_ARCH__ >= 150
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

// Keep the two adjacent depth fragments of each eight-lane group together.
__device__ __forceinline__ int packed_index(int tile, int k, int lane) {
  return tile * 256 + (k / 2) * 64 + (lane / 8) * 16 + (k % 2) * 8 + lane % 8;
}

__device__ __forceinline__ void
copy_query_head(void *shared, const uint8_t *query, int rows, int stride) {
#if __HGGC_ARCH__ >= 150
  unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(shared));
  asm volatile(
      "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl."
      "b16 "
      "[%0], [%1], {%2, %3, %4}, {%2, %5, %4}, {%6, %7}, {%8, %8, "
      "%8}, %8;" ::"r"(address),
      "l"(query), "r"(64), "r"(rows), "r"(2), "r"(8), "l"(int64_t(stride)),
      "l"(int64_t(128)), "r"(0)
      : "memory");
#endif
}

__global__ void pack(const uint8_t *__restrict__ kv, uint4 *__restrict__ dst) {
  // 4 warps per CTA, each warp packs 1 tile (16 regions = 4 KB).
  // Pad each 128-u16 row by 8 u16 (16 B) to eliminate ldmatrix bank conflicts.
  __shared__ __align__(128) uint16_t sm[4][16][136];
  int const warp = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;
  int const tile = blockIdx.x * 4 + warp;
  int const lu = lane >> 3;
  int const r = lane & 7;
  const uint4 *src4 = reinterpret_cast<const uint4 *>(
      kv + (tile >> 1) * 8320 + (tile & 1) * 4096);
  int const col4 = lane & 15;
  int const lane_hi = lane >> 4;
  // Sequential __ldg from global memory with on-the-fly row permutation so
  // the two MMA column halves form four consecutive output regions.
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
// H4 unit-scale packed summaries. Each warp holds eight query tokens in
// registers.
template <int kWarps, int kRegions, int kQueryRows, int kStripes, bool use_aiu,
          int kWorkers>
__global__ __launch_bounds__(kWarps * 32, 4) void prefill(
    const uint8_t *__restrict__ q, const uint8_t *__restrict__ kv,
    const float *__restrict__ w, const int *__restrict__ lens,
    const int *__restrict__ spans, float *__restrict__ out, int query_stride,
    int weight_stride) {
  static_assert(kQueryRows == 8);
  constexpr int n = 8192, pages = 256;
  __shared__ __align__(128) uint16_t sm[use_aiu ? 2 : 1][2][2][8][64];
  int warp = __builtin_ppu_to_uniform_b32(threadIdx.x / 32),
      lane = threadIdx.x % 32;
  // Interleave distant query blocks to mix scoring and suffix-only CTAs.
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
      offset + token < count ? min(n, max(0, lens[row + token])) : 0;
  const int max_live = __reduce_max_sync(0xffffffffu, live);
  // Each worker revisits its region stripe after the other workers' chunks.
  constexpr int stride = kWorkers * kRegions;
  const int slab = blockIdx.y * kRegions;
  if (slab >= max_live) {
    for (int base = slab; base < n; base += stride) {
      int end = min(n, base + kRegions);
      for (int i = base + warp * 128 + lane * 4; i < end; i += kWarps * 128) {
        for (int t = 0; t < kQueryRows; ++t)
          if (offset + t < count)
            __stwt(reinterpret_cast<float4 *>(out + (int64_t)(row + t) * n + i),
                   make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY));
      }
    }
    return;
  }
  // Both MMA fragments map a lane to the same query and output regions.
  // Fragment 0 carries heads 0 and 2, fragment 1 carries heads 1 and 3.
  MmaOperand4 b[kQueryRows / 4][8];
  if constexpr (use_aiu) {
    int valid_rows = min(8, count - offset);
    for (int j = warp; j < 4; j += kWarps) {
      int fragment = j / 2, side = j % 2, head = fragment + 2 * side;
      copy_query_head(sm[fragment][side],
                      q + (int64_t)row * query_stride + head * 256, valid_rows,
                      query_stride);
    }
#if __HGGC_ARCH__ >= 150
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
          int token = m % 8, head = h + 2 * t;
          reinterpret_cast<uint4 *>(buf[t])[j] =
              (offset + token < count)
                  ? reinterpret_cast<const uint4 *>(
                        q + (int64_t)(row + token) * query_stride +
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
  const float4 weight = offset + token < count
                            ? *reinterpret_cast<const float4 *>(
                                  w + (int64_t)(row + token) * weight_stride)
                            : make_float4(0, 0, 0, 0);
  int start = warp, step = kWarps;
  for (int base = slab; base < n; base += stride) {
    int end = min(n, base + kRegions);
    int tiles = max(base / 16, (min(max_live, end) + 15) / 16);
    for (int tile = base / 16 + start; tile < tiles; tile += step) {
      float c[kQueryRows / 4][8] = {};
#pragma unroll
      for (int k = 0; k < 8; k++) {
        auto ptr = reinterpret_cast<const uint4 *>(kv) +
                   packed_index(owner * pages * 2 + tile, k, lane);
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
      if (offset + token < count)
        __stwt(reinterpret_cast<float4 *>(out + (int64_t)(row + token) * n +
                                          region),
               result);
    }
    for (int i = tiles * 16 + start * 128 + lane * 4; i < end;
         i += step * 128) {
#pragma unroll
      for (int t = 0; t < kQueryRows; t++)
        if (t + offset < count) {
          float *dst = out + (int64_t)(row + t) * n + i;
          if (n % 4 == 0)
            __stwt(reinterpret_cast<float4 *>(dst),
                   make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY));
          else
            for (int j = 0; j < 4 && i + j < n; j++)
              dst[j] = -INFINITY;
        }
    }
  }
}
} // namespace

// H4, D256, one local group, unit scales. Each request owns 256 padded
// pages of 32 regions. The caller provides 8192 scratch bytes per page.
extern "C" int prefill_score(const uint8_t *query, const uint8_t *pages,
                             const float *weights, const int *lengths,
                             const int *spans, float *output, uint4 *packed,
                             int span_count, int page_count, int rows,
                             int query_stride, int weight_stride,
                             void *stream_ptr) {
  if (page_count <= 0 || page_count % 256 || span_count <= 0 || rows <= 0 ||
      query_stride < 1024 || query_stride % 16 || weight_stride < 4 ||
      weight_stride % 4)
    return cudaErrorInvalidValue;
  auto stream = static_cast<cudaStream_t>(stream_ptr);
  pack<<<(page_count * 2) / 4, 128, 0, stream>>>(pages, packed);
  auto error = cudaGetLastError();
  if (error != cudaSuccess)
    return error;
  auto launch = [&](auto width, auto stripes, auto workers, auto aligned) {
    constexpr int region_width = decltype(width)::value;
    constexpr int stripe_count = decltype(stripes)::value;
    constexpr int worker_count = decltype(workers)::value;
    prefill<2, region_width, 8, stripe_count, decltype(aligned)::value,
            worker_count>
        <<<dim3(span_count * 4, worker_count), 64, 0, stream>>>(
            query, reinterpret_cast<const uint8_t *>(packed), weights, lengths,
            spans, output, query_stride, weight_stride);
  };
  using Four = std::integral_constant<int, 4>;
  using Six = std::integral_constant<int, 6>;
  using Eight = std::integral_constant<int, 8>;
  if ((reinterpret_cast<uintptr_t>(query) |
       static_cast<uintptr_t>(query_stride)) %
      128) {
    launch(std::integral_constant<int, 2560>{}, Four{}, Four{},
           std::false_type{});
  } else {
    auto aligned_launch = [&](auto width, auto workers) {
      // Four query blocks per span. Eight-way interleaving requires even spans.
      if (span_count % 2 == 0)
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
  return cudaGetLastError();
}
