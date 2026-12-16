// SPDX-License-Identifier: Apache-2.0
// Private op registration and pre-launch safety checks; the standalone
// experimental SO is not loaded.
#include <ATen/MemoryOverlap.h>
#include "libtorch_stable/torch_utils.h"
#include "step5_dsa_selector_v2_policy.h"
#include <c10/cuda/CUDAGuard.h>
#include <torch/all.h>
#include <torch/library.h>
#include <limits>
#include <string>

#define DECLARE_SELECTOR(NS) \
namespace NS { \
void step4_dsa_radix_select( \
    torch::Tensor const&, torch::Tensor const&, torch::Tensor const&, \
    torch::Tensor&, torch::Tensor&, torch::Tensor&, \
    int64_t, int64_t, int64_t, bool, torch::Tensor const&); \
}
DECLARE_SELECTOR(step4_dsa_w256)
DECLARE_SELECTOR(step4_dsa_w1024)
DECLARE_SELECTOR(step5_dsa_sm80_w256)
DECLARE_SELECTOR(step5_dsa_sm80_w1024)
#undef DECLARE_SELECTOR

namespace step5_dsa_decode_fused {
void step5_dsa_decode_fused_select(torch::Tensor const&, torch::Tensor const&,
                                   torch::Tensor const&);
void step5_dsa_decode_select_and_prepare(
    torch::Tensor const&, torch::Tensor const&, torch::Tensor const&,
    torch::Tensor const&, torch::Tensor const&, torch::Tensor const&,
    torch::Tensor&, int64_t);
void step5_dsa_update_verify(
    torch::Tensor const&, torch::Tensor const&, torch::Tensor const&,
    torch::Tensor const&, torch::Tensor const&, torch::Tensor const&,
    torch::Tensor&, torch::Tensor&, int64_t);
void step5_dsa_decode_score_native(
    torch::Tensor const&, torch::Tensor const&, torch::Tensor const&,
    torch::Tensor const&, torch::Tensor const&, torch::Tensor const&,
    torch::Tensor&, torch::Tensor&, torch::Tensor&, torch::Tensor&,
    torch::Tensor&, torch::Tensor&, int64_t, int64_t, int64_t, int64_t,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
void step5_dsa_prefill_score_native(
    torch::Tensor const&, torch::Tensor const&, torch::Tensor const&,
    torch::Tensor const&, torch::Tensor const&, torch::Tensor&,
    int64_t, int64_t, int64_t);
void step5_dsa_prefill_score_bucketed(
    torch::Tensor const&, torch::Tensor const&, torch::Tensor const&,
    torch::Tensor const&, torch::Tensor const&, torch::Tensor&,
    int64_t, int64_t, int64_t, at::IntArrayRef);
}

namespace {
void step5_selector_v2_dispatch(torch::Tensor const& scores, torch::Tensor const& current,
            torch::Tensor const& table, torch::Tensor& workspace,
            torch::Tensor& regions, torch::Tensor& starts,
            int64_t region_block, int64_t page_size, int64_t topk,
            bool packed, int64_t threads, c10::optional<torch::Tensor> sorted) {
  TORCH_CHECK(scores.is_cuda(), "scores must be on PPU/CUDA");
  torch::Tensor sorted_t =
      sorted.has_value() ? *sorted : torch::empty({0}, scores.options());
  for (auto const& tensor : {current, table, workspace, regions, starts, sorted_t}) {
    TORCH_CHECK(tensor.is_cuda() && tensor.device() == scores.device(),
                "selector tensors must share a device");
  }
  TORCH_CHECK(scores.dim() == 3, "scores must have rank 3");
  constexpr int64_t max_int = std::numeric_limits<int>::max();
  TORCH_CHECK(scores.numel() <= max_int && workspace.numel() <= max_int &&
                  regions.numel() <= max_int && starts.numel() <= max_int &&
                  table.numel() <= max_int && region_block > 0 &&
                  region_block <= max_int && page_size > 0 && page_size <= max_int &&
                  scores.size(2) <= max_int / region_block &&
                  scores.size(2) <= max_int - 16384,
              "selector geometry exceeds int32 indexing");
  for (auto const& output : {workspace, regions, starts}) {
    at::assert_no_internal_overlap(output);
    for (auto const& input : {scores, current, table}) {
      at::assert_no_overlap(output, input);
    }
  }
  at::assert_no_overlap(workspace, regions);
  at::assert_no_overlap(workspace, starts);
  at::assert_no_overlap(regions, starts);
  TORCH_CHECK(threads == 0 || threads == 256 || threads == 1024,
              "threads must be 0, 256 or 1024");
  c10::cuda::CUDAGuard guard(scores.device());
  // An empty batch still validates every tensor shape but never launches a
  // zero-sized grid.
  TORCH_CHECK(scores.size(0) > 0 && scores.size(1) > 0,
              "use the Python wrapper for empty rows");
  if (!packed && sorted_t.numel() > 0 && scores.size(1) == 1 &&
      scores.size(2) > 16384 && topk == 512) {
    auto const* prop = get_device_prop();
    if (prop->major > 8 || (prop->major == 8 && prop->minor >= 9)) {
      step5_dsa_decode_fused::step5_dsa_decode_fused_select(scores, current,
                                                            sorted_t);
      return;
    }
  }
  if (!packed && scores.size(2) >= 4096 && scores.size(2) <= 16384 &&
      topk >= 512 && topk <= 1024) {
    auto const* prop = get_device_prop();
    if (step5_selector::sm80_eligible(prop->major, prop->minor,
                                     scores.size(2), topk, packed)) {
      bool const use256 = step5_selector::sm80_use256(
          scores.size(0) * scores.size(1), scores.size(2), threads,
          sorted_t.numel() > 0);
      auto launch = use256 ? step5_dsa_sm80_w256::step4_dsa_radix_select
                          : step5_dsa_sm80_w1024::step4_dsa_radix_select;
      launch(scores, current, table, workspace, regions, starts,
             region_block, page_size, topk, packed, sorted_t);
      return;
    }
  }
  bool use256 = threads == 256 ||
      (threads == 0 && scores.size(0) * scores.size(1) >= 1000 && scores.size(2) <= 16384);
  auto launch = use256 ? step4_dsa_w256::step4_dsa_radix_select
                       : step4_dsa_w1024::step4_dsa_radix_select;
  launch(scores, current, table, workspace, regions, starts,
         region_block, page_size, topk, packed, sorted_t);
}
}

TORCH_LIBRARY_FRAGMENT(_ppu_C, m) {
  m.def("step5_dsa_selector_v2(Tensor scores, Tensor current, Tensor table, "
        "Tensor(a!) workspace, Tensor(b!) regions, Tensor(c!) starts, "
        "int region_block, int page_size, int topk, bool packed, int threads=0, "
        "Tensor(d!)? sorted=None) -> ()");
  constexpr const char* select_prepare_args =
        "(Tensor scores, Tensor current, "
        "Tensor kv_cache, Tensor block_table, Tensor positions, Tensor active, "
        "Tensor(a!) packed_output, int query_len) -> ()";
  m.def((std::string("step5_dsa_decode_select_and_prepare") + select_prepare_args).c_str());
  m.def((std::string("step5_dsa_decode_select_and_prepare.wide") + select_prepare_args).c_str());
  m.def("step5_dsa_update_verify(Tensor key, Tensor z, Tensor slots, "
        "Tensor query_start_loc, Tensor seq_lens, Tensor ring_base, "
        "Tensor(a!) mean, Tensor(b!) ring, int ring_capacity) -> ()");
  constexpr const char* score_native_args =
        "(Tensor q, Tensor w, Tensor mean, "
        "Tensor table, Tensor slots, Tensor seq_lens, "
        "Tensor(a!) scores, Tensor(b!) active, Tensor(c!) positions, "
        "Tensor(d!) current, Tensor(e!) lengths, Tensor(f!) topk_lengths, "
        "int q_token, int w_token, int table_cols, int table_row, "
        "int slot_stride, int seq_stride, int cache_pages, int mean_block, "
        "int capacity, int score_row, int query_len) -> ()";
  m.def((std::string("step5_dsa_decode_score_native") + score_native_args).c_str());
  m.def((std::string("step5_dsa_decode_score_native.wide") + score_native_args).c_str());
  m.def("step5_dsa_prefill_score_native(Tensor query, Tensor pages, "
        "Tensor weights, Tensor lengths, Tensor spans, Tensor(a!) output, "
        "int regions, int pages_per_req, int next_n) -> ()");
  m.def("step5_dsa_prefill_score_bucketed(Tensor query, Tensor pages, "
        "Tensor weights, Tensor lengths, Tensor spans, Tensor(a!) output, "
        "int regions, int pages_per_req, int next_n, int[] buckets) -> ()");
}
TORCH_LIBRARY_IMPL(_ppu_C, CUDA, m) {
  m.impl("step5_dsa_selector_v2", &step5_selector_v2_dispatch);
  m.impl("step5_dsa_decode_select_and_prepare",
         &step5_dsa_decode_fused::step5_dsa_decode_select_and_prepare);
  m.impl("step5_dsa_decode_select_and_prepare.wide",
         &step5_dsa_decode_fused::step5_dsa_decode_select_and_prepare);
  m.impl("step5_dsa_update_verify",
         &step5_dsa_decode_fused::step5_dsa_update_verify);
  m.impl("step5_dsa_decode_score_native",
         &step5_dsa_decode_fused::step5_dsa_decode_score_native);
  m.impl("step5_dsa_decode_score_native.wide",
         &step5_dsa_decode_fused::step5_dsa_decode_score_native);
  m.impl("step5_dsa_prefill_score_native",
         &step5_dsa_decode_fused::step5_dsa_prefill_score_native);
  m.impl("step5_dsa_prefill_score_bucketed",
         &step5_dsa_decode_fused::step5_dsa_prefill_score_bucketed);
}
