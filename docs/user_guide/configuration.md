# Configuration

Set environment variables before starting vLLM so the server and worker processes
inherit the same configuration. Runtime defaults are defined in
[`vllm_sail/envs.py`](../../vllm_sail/envs.py).

Every `VLLM_SAIL_*` runtime variable accepts the corresponding `VLLM_PPU_*`
name for compatibility. The SAIL name takes precedence whenever it is set,
including `0` or an empty string. An empty boolean is false; an empty backend
selection uses its default. Boolean truthy values are `true`, `1`, `yes` and
`on`, case-insensitively. `is_set()` recognizes either name, and `snapshot()`
reports effective values under SAIL names. `VLLM_DEEPEPLL_RECV_HOOK` keeps its
shared upstream name.

## Plugin discovery

vLLM discovers the installed plugin through package entry points. If you use
vLLM's plugin allowlist, include `ppu`:

```bash
export VLLM_PLUGINS=ppu
```

The same name enables platform discovery and the general hook that installs
registrations and model integrations. Include any other plugins needed by your
application in the allowlist.

## Backend selection

| Variable | Default | Values / behavior |
| --- | --- | --- |
| `VLLM_SAIL_MOE_BACKEND` | Automatic | `deepgemm`, `acext`, `triton` |
| `VLLM_SAIL_DENSE_BACKEND` | Automatic | `deepgemm`, `acext`, `triton` |
| `VLLM_SAIL_DENSE_BF16_DEEPGEMM` | `0` | Opt into the PPU 1.5 BF16 dense DeepGEMM path |
| `VLLM_SAIL_DEEPGEMM_MOE_TP_FUSED` | `0` | Enable the supported fused tensor-parallel MoE path |
| `VLLM_SAIL_DEEPGEMM_MOE_FUSED_ACT_QUANT` | `0` | Fuse the activation and the second MoE GEMM's input quantization into DeepGEMM's SiLU/SiTU kernel for the FP8 and MXFP4 experts; the BF16 (w4a16 or unquantized) experts use its values-only kernel, which also replaces the standalone `vllm::silu_and_mul` / `vllm::situ_and_mul` that unquantized BF16 dense MLPs and shared experts run on |
| `VLLM_SAIL_USE_PLA` | `1` | Allow PLA linear-attention paths where available |
| `VLLM_GDN_DECODE_KERNEL` | `auto` on PPU | `auto`, `cuda`, `pla`, `triton`; selects GDN decode independently of prefill and KDA |
| `VLLM_SAIL_FUSED_RMSNORM_QUANT` | `0` | Enable supported fused RMSNorm and quantization paths |
| `VLLM_SAIL_USE_OPT_TOKEN_GROUP_QUANT` | `0` | Enable the optimized token-group quantization path |
| `VLLM_SAIL_USE_TRITON_INT8_QUANT` | `1` | Use Triton dynamic per-token INT8 quantization |
| `VLLM_DEEPEPLL_RECV_HOOK` | `1` | Use the deferred receive hook; `0` selects the event-based fallback |
| `VLLM_SAIL_DEEPEP_LL_MAX_TOKENS` | `0` | Cap per-rank DeepEP LL buffers/workspaces and chunk larger batches; `0` uses `max_num_batched_tokens` |

For example, to request the MoE DeepGEMM backend:

```bash
VLLM_SAIL_MOE_BACKEND=deepgemm vllm serve /path/to/model
```

Leave backend variables unset for normal capability-based selection.
An explicit choice still requires the corresponding library, device support and
compatible tensor layout. Avoid setting overlapping backend controls while
diagnosing a selection issue.

INT8 dense `deepgemm` is used for BF16 output without bias. Layers with bias
use ACEXT when selected and available, otherwise Triton fuses bias in its GEMM.
Symmetric INT8 dense layers fall back to Triton when neither DeepGEMM nor ACEXT
is selected; `VLLM_SAIL_DENSE_BACKEND=triton` selects that path directly. Triton
input quantization is controlled separately by `VLLM_SAIL_USE_TRITON_INT8_QUANT`.
Asymmetric INT8 activation quantization still requires the unsupported CUTLASS
zero-point path.

On PPU, GDN decode `auto` prefers PLA when the legacy `VLLM_SAIL_USE_PLA`
switch permits it and the model uses supported head dimensions and FP32 SSM
state. Otherwise it tries the registered native fused kernel, then Triton.
An explicit `pla`, `cuda` or `triton` choice overrides that legacy switch for
GDN decode only. Prefill and KDA retain their existing selection.

PLA decode requires `--mamba-ssm-cache-dtype float32` and K=V=128; the resolver
does not change an existing cache dtype. Missing dependencies or unsupported
static configurations fail early for explicit choices. Native `cuda` requires
a real CUDA dispatch implementation, not just an operation schema or an
unsupported-op stub. Its fused MTP kernel applies only to eligible batches;
other batches use the existing Triton path. The new HGGC port still requires
native build and device correctness verification before deployment.

## Step5 dynamic EPLB

Step5 MXFP4 MegaMoE uses upstream EPLB configuration.
The following example runs EP8 with async NIXL:

```bash
export VLLM_MOE_SKIP_PADDING=1
export VLLM_SAIL_MEGA_MOE_MMA_TYPE=mxf4xmxf4
export VLLM_SAIL_STEP5_STATIC_REDUNDANT_EXPERTS=0
export VLLM_SAIL_MEGA_MOE_ULTRA_EP=0
export VLLM_SAIL_STEP5_MEGA_MOE_OVERLAP=0
vllm serve /path/to/step5-mxfp4 --tensor-parallel-size 4 \
  --data-parallel-size 2 --data-parallel-size-local 2 --pipeline-parallel-size 1 \
  --enable-expert-parallel --moe-backend deep_gemm_mega_moe \
  --all2all-backend deepep_low_latency --enable-eplb \
  --eplb-config '{"num_redundant_experts":32,"window_size":128,"step_interval":512,"use_async":true,"communicator":"nixl"}'
```

Async EPLB requires compatible PPU NIXL and thread-safe UCX. Host staging
is not a fallback.

Expert capacity is fixed at startup: `(352 + num_redundant_experts)` must
divide evenly across EP ranks, with at most 128 physical experts per rank and
`step_interval >= window_size`. EP64 requires async NIXL; synchronous
`pynccl`/`torch_nccl` is diagnostic-only for EP8/EP32.

## Simulated MoE routing

Set `VLLM_MOE_ROUTING_SIMULATION_STRATEGY=fused_uniform_random` for PPU
benchmarks: it generates Top8 distinct IDs for 352 experts with FP32 unit
weights, requiring modular experts and native `_ppu_C.step5_uniform_random`.
Other supported shapes use reference routing. Compare against `uniform_random`
with the same modular backend. Disable microbatching (`--enable-dbo` off,
`--ubatch-size 1`); direct graphs in `vllm bench forward` are unsupported.
For distributed Step5 TP/EP runs, use `--moe-backend deep_gemm_mega_moe`
to synchronize replicated BF16 tail routing.
These strategies are only for profiling/benchmarks, not balanced assignments
or valid inference outputs. Validate on hardware before reporting performance.

## Step5 configuration lifetime

All `VLLM_SAIL_STEP5_*` settings and `VLLM_STEP5_INDEXER_FP8_AS_FP16` use the
same lazy access as other model settings: each `envs` attribute read resolves
and parses the current process environment, including aliases. The general
plugin startup hook does not freeze these values. `is_set()` checks the current
environment, and `snapshot()` parses the current values on each call.

Set configuration before starting vLLM to keep workers consistent. Updating
`os.environ` affects subsequent reads in that process, not other processes,
already-created model/cache state or captured CUDA graphs. Restart the server
and workers when changing configuration that affects those objects.

## Step5 MegaMoE INT8

Zhenwu 810E (`PPU-ZW810E`, SM80) can select the Step5 INT8 W8A8 MegaMoE
source implementation:

```bash
vllm serve /path/to/step5-int8 --tensor-parallel-size 4 \
  --enable-expert-parallel --moe-backend deep_gemm_mega_moe
```

The checkpoint must use the `compressed-tensors` `int-quantized` format:
expert weights use static symmetric 8-bit INT quantization with `channel` scales,
and inputs use dynamic symmetric 8-bit INT quantization with the `token` strategy.
The expert layer validates both the gate/up and down banks; it does not
implicitly convert FP8 or MXFP4 weights to INT8. This configuration automatically
selects `int8xint8`. You may explicitly set
`VLLM_SAIL_MEGA_MOE_MMA_TYPE=int8xint8`, but this value is not valid for other
checkpoints. The existing MXFP4 default remains `fp8xmxfp4`, and the M890 path is
unchanged.

Install a [DeepGEMM-for-sail](https://github.com/t-head/DeepGEMM-for-sail) build
exposing `int8_int8_mega_moe`, `transform_weights_for_mega_moe`,
`mega_moe_pre_dispatch` and `get_symm_buffer_for_mega_moe`.
INT8 dispatch uses `group_size=0` and the kernel recipe `(1, 1, 0)`;
`VLLM_SAIL_USE_TRITON_INT8_QUANT` does not control activation quantization inside
MegaMoE. Actual expert dimensions require hidden ≥ 2048 and divisible by 512,
a positive intermediate dimension divisible by 256, top-k of 1–16, and at most
128 experts per EP rank. Step5's SiLU and `swiglustep` (clamp=7.0) are supported,
with BF16 inputs and outputs.

EP is required, and the expert count must be divisible by the number of EP ranks.
The example above uses TP4/EP4; adjust deployment parallelism for the model's
expert count, the limit of 128 experts per rank, and available devices. Disable
EPLB, redundant experts, DBO and concurrent microbatches (`--ubatch-size 1`).
INT8 does not enable UltraEP or static expert replicas. Tail layers explicitly
ignored by the checkpoint remain BF16. Before dispatch, padded routing IDs are
set to `-1` and weights to `0`. Weights are transformed only once after loading;
online reloading is unsupported. Complete warmup for the first workspace
allocation before CUDA graph capture. This source integration does not establish
full-model or multi-device correctness or performance acceptance. Follow the
[verification guide](verification_guide.md) for device and model validation
before deployment.

## Step5 Prefill Attention

`VLLM_SAIL_STEP5_DSA_PREFILL_BACKEND` defaults to `flashinfer`. Selecting
`native` enables the PPU native path for supported inputs. If the backend
variable is unset, the compatibility switch
`VLLM_SAIL_STEP5_DSA_PREFILL_PPU=1` also selects `native`.

`VLLM_SAIL_STEP5_DSA_PREFILL_BATCH_ATTENTION` defaults to `1` (`True`) and
only affects native prefill: indexer selection still consumes chunks, while attention
runs once after all chunks have supplied their selections. Set it to `0` to
run attention per chunk. It does not select the native backend, affect decode,
or change FlashInfer or non-PPU execution. Unsupported native inputs still
fall back to FlashInfer before launch.

Zhenwu 810E (`PPU-ZW810E`, SM80) provides a separate BF16 native prefill and
decode implementation. Prefill supports the existing batch/chunk lifecycle and
selection transfer across 4096-query chunks; decode reads the selected paged
KV directly instead of the Triton split decode. Both require a rebuilt
extension containing the `step5_dsa_attention_sm80` and `step5_dsa_regions_sm80`
launchers; older extensions fall back before launch instead of invoking the
M890 kernels. Supported inputs require BF16 cache, one KV group for prefill,
8/16 query heads, head dimension 192, BF16 packed K/V dimension 384, block
size 16/32/64/128, and at most 513 selected regions including the current
region. Decode applies the headwise gate and clears inactive rows when
`clear_inactive` or a gate is given, as the Triton path does.

On SM80, `VLLM_SAIL_STEP5_DSA_PREFILL_QUERY_TILE` is the query tile handed to
the native prefill launcher: `0` (default) uses one-query tiles for at most 32
rows, four-query tiles otherwise and eight-query tiles for 8 heads with at
least 256 rows; `1`, `2`, `4` and `8` request that many queries per tile.
Each query keeps its selection order, duplicates and causal boundaries;
selections are neither sorted nor deduplicated. Explicit tiles are experimental
and are not guaranteed to outperform the automatic choice.
FP8 native prefill remains M890-only; SM89 tuning and the default `flashinfer`
backend are unchanged. `VLLM_SAIL_STEP5_DSA_SCORES` selects the scorer independently
and does not select the attention backend. Validation of these kernels and the
real attention entry point does not establish model, serving or multi-device
performance acceptance.

## Step5 joint preparation

`VLLM_SAIL_STEP5_JOINT_PREPARE=1` enables an experimental lane-streaming main
norm kernel and cache-dtype/token-aware launch tuning for joint preparation.
The norm streams each lane's FMA inputs before loading the full norm/RoPE tile,
reducing its live register footprint. Sequential FMA, ascending XOR reduction,
activation rounding and RoPE arithmetic remain unchanged.
It defaults to `1` (enabled); the `VLLM_PPU_STEP5_JOINT_PREPARE` alias remains supported,
with the SAIL name taking precedence. The switch is read lazily when selecting
the launch configuration; set it before startup and CUDA graph capture.
Changing it does not alter an already-captured graph.

Only PPU SM89, 8–1024 tokens, TP4 local main QH16/KH1 with dimension 192 and
RoPE64, indexer H4 padded to H8 with dimension 256 and RoPE32, BF16 activations,
FP32 main norm weights, E4M3 indexer query storage, BF16 or E4M3 main KV cache
storage and no fused CSA update qualify. Both main K/V caches must match the
launch's cache mode; tuning does not cast them or change their scale semantics.
Within that contract, E4M3 main KV caches select eight warps. BF16 main KV caches
select eight warps for 8–13, 23–25 or 63–65 tokens and four warps otherwise.
These small BF16 intervals are measured tuning regions, not a general rule for
nearby unmeasured token counts. In particular, BF16 at 192 or 1024 tokens keeps
four warps. Both cache dtypes remain eligible; choosing four warps for BF16 is
not an unsupported-contract fallback.
Other shapes, dtypes, layouts or launch options retain the original kernel and
configuration. Set the switch to `0` to restore the original four-warps kernel.
This does not change the direct scorer switches, output allocation, cache layout
or indexer helper. The original helper remains separate from the tuned body.

The main KV cache setting defaults to `--kv-cache-dtype auto`, which normally
follows the model's activation dtype: BF16 Step5 models use BF16 main KV caches
unless the user or checkpoint KV quantization configuration selects FP8.
`VLLM_STEP5_INDEXER_FP8_AS_FP16` controls separate indexer query/summary storage,
not the main KV cache dtype. FP16 indexer storage retains the four-warps launch.

The kernel name remains `_joint_prepare` in both configurations. When enabled,
`JointPrepareLaunch` logs each distinct grid/reason/warps/main-cache-dtype selection
once, up to 64 records per wrapper. Check `route=tuned`, `reason=eligible`,
`implementation=lane_streaming`, `main_cache` and matching
`selected_num_warps`/`compiled_num_warps` to confirm selection. Eligible BF16 launches can correctly report four warps.
`route=baseline` includes the first unsupported contract reason. Disabled launches
are silent. Logs describe eager launches or capture, not subsequent graph replays.
The installed worker must include this wrapper and its general-plugin patch;
setting an environment variable alone cannot update an older installation.
An explicit SAIL value of `0` or an empty string overrides a PPU alias of `1`.

The measured benefit is a single-launch warm-cache graph-event diagnostic on
configuration-derived shapes, not captured serving inputs. Correctness is checked
byte-for-byte against the original PPU kernel, including offset views and cache
writes; this is not a model accuracy oracle. ACU counters are separate profiler
evidence and are not inferred from event timing. Cold-cache performance,
whole-model accuracy and HTTP throughput remain unverified. The switch defaults
to enabled within the contract above; set it to `0` to disable tuning.

## Step5 QK Norm, RoPE and KV Cache

Set `VLLM_SAIL_STEP5_QKNORM_ROPE_CACHEKV=1` to enable the Triton cache-write
fusion on Step5 M890 BF16 inputs with head dimension 192 and rotary dimension
64 or 192. The default is on. It also enables joint DSA query preparation
on M890 with one KV head, BF16 or FP32 indexer weights, and FP8 or FP16
indexer query storage. It supports BF16 main KV, and E4M3 main KV with
main RoPE 64 and FP32 K/V scales. Supported layouts use 16 local attention
heads and four indexer query heads, or eight local attention heads and
eight indexer query heads.

Eligible decode and verification batches use the joint launch up to 128
local query rows. CSA decode batches with BF16 indexer weights below 16
local rows use the original joint launch. Eligible prefill batches start
at 129 local query rows and extend to 16,384 rows. The eight-indexer-head
layout assigns four Q heads to each of two indexer CTAs per token in the
large-prefill path. The four-indexer-head layout supports main RoPE 64 or
192 and uses the paired main kernel body for RoPE 192 from 512 rows.
Starting at 1,024 rows,
joint preparation also requires `VLLM_SAIL_STEP5_INDEXER_PER_TOKEN=1`.

The large-prefill layout changes the order of the FP32 indexer Q
reduction, so values at quantization boundaries can round to adjacent
E4M3 values. Other layouts and cache dtypes retain their existing
dispatch. Use separate compilation cache directories when comparing
the setting on and off.

Zhenwu 810E (PPU SM80) reuses `VLLM_SAIL_STEP5_QKNORM_ROPE_CACHEKV` to select a
separate SM80 token-tiled QK norm/RoPE/KV-write implementation for BF16 inputs,
head dimension 192, rotary dimension 64/192, 1–11264 tokens, and local
`(Q heads, KV heads)` of `(16, 1)`, `(16, 2)` or `(8, 2)`. Other contracts and
switch value `0` retain the original native path.
SM80 decode split preparation selects a separate static-fragment main kernel
and slot-first indexer only for 1–128 tokens, 4 indexer heads, indexer rotary
dimension 32, local main attention `(Q heads, KV heads, rotary)` of
`(16, 1, 64)`, BF16 activations/RoPE, FP32 main norm weights, main epsilon `1e-5`,
zero-centered bias `1`, non-FP8 KV caches and matching K/V cache strides.
It supports CSA and E4M3 byte or quantized FP16 storage. Unsupported contracts
or switch value `0` retain the joint path. The existing M890 implementation,
launch configuration and dispatch are unchanged. Device kernel correctness and
warm-cache microbenchmarks do not establish whole-model accuracy, cold-cache
performance or serving throughput acceptance.

## Step5 Score

`VLLM_SAIL_STEP5_DSA_SCORES` selects the **prefill** scorer:

| Mode | Behavior |
| --- | --- |
| `v0` (default) | Keep the upstream call chain. |
| `v1` | Resident-block scoring; attempt one launch per eligible layer forward. |
| `v2` | Prefer whole-layer compact FP8 scoring, otherwise whole-layer resident; ordinary H4 chunks keep their existing path. |
| `v3` | Force group/chunk scoring with compact FP8 and grouped ordinary H4 enabled; never consolidate whole-layer scores. |

Step5 variables are read lazily and retain their `VLLM_PPU_*` aliases;
SAIL takes precedence. Prefill and decode modes are independent.

One launch covers all actual queries and all local KV groups on one device,
not one launch per group or chunk. Original chunk metadata, selection, causal
lengths, paired-head mapping, and attention prepare/finish remain unchanged.
Summary K is packed once after the original summary update and shared between
all groups within that forward. Q, packed K, and scores are never cached across
forwards or layers; only validated step-local metadata may be reused.

`VLLM_SAIL_STEP5_DSA_SCORE_MAX_BYTES` is a lazily read nonnegative integer, default
`1073741824` (1 GiB), with `VLLM_PPU_STEP5_DSA_SCORE_MAX_BYTES` as its alias.
The exact FP32 score-output demand is `actual_tokens * local_groups * regions * 4`;
equality with the budget is allowed. This limits scores only, not total temporary
or peak memory. It applies to `v1/v2`; set `0` for same-scorer chunked A/B.
`v3` always uses chunks regardless of this budget, so no extra variable is needed.
Exceeding the budget rejects consolidation before new score metadata/output
allocation or launch; all groups retain the original 128 MiB chunk behavior,
with a deduplicated fallback log.

Set `VLLM_SAIL_STEP5_DSA_PREFILL_BUCKETS=1` to use request-bucketed FP32 score
output on the native M890 H4 prefill path with `VLLM_SAIL_STEP5_DSA_SCORES=v2`
and DeepSelect. The option defaults to `0`. Unsupported batches use the
existing scoring path. DeepSelect uses its existing rectangular input API.

`VLLM_SAIL_STEP5_FP8_KV_ATTN_DECODE_USE_FP8_MMA` defaults to `1` (alias `VLLM_PPU_STEP5_FP8_KV_ATTN_DECODE_USE_FP8_MMA`)
and enables native FP8xFP8 TC02 MMA (`m16n16k32` with per-head dynamic Q
quantization) in both Step-5 SWA and DSA FP8 KV decode kernels on Zhenwu M890.
Set it to `0` to fall back to the higher-precision FP16 MMA path with in-loop
K/V dequantization.

`v3` replaces the former `v2 + SCORE_MAX_BYTES=0 + SCORE_GROUPED=1`
combination. Ordinary H4 prefill chunks reuse the grouped scorer with up to
16 queries per group. H8, paired H4 and H16 retain their existing chunk
contracts and fallbacks; selector, attention backend and tolerances are unchanged.

For isolated A/B, compare `v2 + SCORE_MAX_BYTES=0` against `v3`. The grouped
candidate still requires SM89, FP8 queries, FP32 weights, dimension 256,
regions > 512, at least 256 chunk queries and a full request-local group.
Unsupported contracts fall back before launch.

On Zhenwu 810E (SM80), `v2/v3` use a separate grouped scorer accepting E4M3
bytes or E4M3-quantized FP16 query/summary storage selected by
`VLLM_STEP5_INDEXER_FP8_AS_FP16=1`, with FP32 weights, dimension 256 and 4/8/16
indexer heads. Query groups form only within a request, never across requests,
and scores from different KV groups are not merged.
`v2` prefers whole-layer compact scoring and uses chunked compact scoring when
the budget is insufficient; `v3` always runs per group/chunk without consolidating
whole-layer scores. `v1` retains whole-layer call consolidation and software
scoring; `v0` retains the original call chain, but the SM80 packed Python launcher
supports both storage formats. The SM80 grouped scorer defaults to 4 query rows
and grid cap 8. E4M3 bytes use tile 32 (4 warps for H4/H8, 8 warps for H16);
quantized FP16 uses tile 64 and 4 warps. Explicit offline configurations take
precedence. Small byte-storage H16 shapes have not been shown to outperform the
software baseline; gains from other shapes must not be generalized to this
contract. SM80 does not use SM89's hardware FP8 resident/grouped kernel.
The SM89 grouped admission and tuning described above remain unchanged.

```bash
.venv/bin/python tools/step5_score_harness.py --mode layer-diagnostic-bench \
  --grouped-ab --large --layer-case 1 --layer-case 5 \
  --attention-backend flashinfer --groups 6 --iterations 8
```

`--grouped-ab` is diagnostic only. It adds a `v3-grouped` arm to the original
five arms, sharing the input and chunk behavior of `v2-chunked`. Historical
`v2-grouped` reports remain readable. Fixed FP32 oracle failures are retained;
these reports are not production accuracy acceptance.

Whole-layer resident scoring retains the existing PPU hardware E4M3 eligibility
(device capability >= 8.9), with FP8 queries, uint8 shared packed K, FP32 weights,
dimension 256, valid H4/H8/H16 views and complete runtime contracts. Compact is
restricted to SM89 and further requires effective H4/H8, regions > 512 and at least
256 queries containing a full request-local query group. H16 does not enable
compact and uses whole-layer resident when eligible. Tails stay in the selected
whole-layer scorer, with original masking and paired lengths, instead of
silently launching another scorer.

`VLLM_SAIL_STEP5_DSA_SCORE_DECODE` selects only decode/MTP score computation,
with alias `VLLM_PPU_STEP5_DSA_SCORE_DECODE`:

| Mode | Former configuration | Behavior |
| --- | --- | --- |
| `v0` (default) | `SCORE_DIRECT=0` | Original direct call chain. |
| `v1` | `SCORE_DIRECT=1`, `SCORE_DIRECT_MTP=0` | Experimental query/weights-resident scorer. |
| `v2` | `SCORE_DIRECT=1`, `SCORE_DIRECT_MTP=1` | Experimental guarded MTP scorer. |

On SM89, both candidates retain the four FP32 FMA chains and addition order.
Admission requires PPU SM89, H8, FP8 queries, uint8 summaries, FP32 weights, dimension 256
and the original 128-region tile. FP16 indexers and unsupported contracts fall
back before launch. Decode mode does not change prefill, selector, attention,
output allocation or metadata, and is independent of prefill's score budget.

`v1` includes the measured  launch configuration (`workers=3`, `num_warps=4`,
`num_stages=1`, `HOIST=True`, `SPLIT=True`) only for the recorded 64-token,
query_len=4, groups=1 layout and its exact shape/stride/capacity contract.
Other admitted layouts retain the existing resident launch parameters.

`v2` does not apply that launch tuning. It additionally requires query_len=4,
groups=1, a positive multiple of four query tokens and positive score capacity.
There is no request-count whitelist or long-context window restriction. Within
the guarded kernel, K is shared when actual sequence length is at least four
tokens and all four slots of the request are active. Other requests use original
direct score computation, not the `v1` resident candidate. Device-side fallback
still has branch overhead. Sequence length is in tokens; score capacity is in
summary regions. Input 128K plus output 4K spans decode lengths 131072–135168;
query_len=4 is one MTP step, not the total output length. Synthetic device UTs
cover 48 requests in this window, but do not establish full-model accuracy or
HTTP throughput. Fixed FP32 oracle failures remain acceptance failures.

Zhenwu 810E (PPU SM80) uses a separate direct scorer under the same `v1` mode:
H8/D256, FP32 weights, E4M3 byte or quantized FP16 storage, 1–128 tokens,
1–3 row groups, query_len 1–4, and summary capacity 1–131072. Actual shapes,
strides, devices and metadata must match the original call contract.
It uses `workers=16`, `num_warps=4` and internal 64-region staging.
Quantized FP16 storage uses `num_stages=1`; E4M3 byte storage uses `num_stages=2`.
It retains the four FP32 FMA chains, left-associative addition and the original
write boundary rounded up to 128 regions; unspecified tails are not written.
Unsupported contracts, `v0` and SM80's `v2` fall back to the original direct
implementation. SM89 resident/MTP implementations and tuning are unchanged,
and the default remains `v0`. Synthetic device-operator acceptance does not
establish model accuracy or serving throughput.

`VLLM_SAIL_STEP5_DSA_COMPACT_SUMMARY=1` places each Step-5 DSA layer's K
summaries consecutively by block ID for a local BLNHC KV cache. The main
attention pages remain block-interleaved. The default is off. KV connectors,
offload, and nonzero or dense prefix-cache retention use the original placement
even when this option is enabled. Compact placement with KV connectors and
offload is future work.
The original placement is also used if compacting would increase the bytes per
block or if overlaid main KV views at the same address have different logical
page sizes, preserving cache capacity and copy-on-write correctness.
On supported PPU decode shapes, this option also enables the compact-layout
4-worker B64 direct score launch and BF16 SWA tuning (5-way split, scaled
offsets, and small-Q2 dispatch). Single-query FP8/BF16 DSA prepared decode is
enabled automatically when supported by the compiled PPU kernels.

```bash
export VLLM_SAIL_STEP5_DSA_SCORES=v3       # chunked prefill with grouped H4
export VLLM_SAIL_STEP5_DSA_SCORE_DECODE=v1 # resident decode; v2 selects guarded MTP
```

The old `SCORE_GROUPED`, `SCORE_DIRECT` and `SCORE_DIRECT_MTP` variables, including
their `VLLM_PPU_*` spellings, are removed and no longer select a path. Migrate
existing launch scripts to the mode variables. Configure modes before process
startup and graph capture. Subsequent environment changes affect later `envs`
reads in that process, but do not change already-captured graphs.

Matching the old implementation does not establish FP32 oracle acceptance.
The candidates share known failures at `atol=rtol=1e-4`; they remain explicit
experiments, without accepted whole-model accuracy or HTTP throughput results.

Contexts that need no scoring still launch zero score kernels. Inputs eligible for resident continue to use resident. Increasing
the budget does not override kernel contracts: consolidation falls back if the
retained resident kernel cannot represent the whole-layer output row offset.
Compact uses int64 group/row offsets and is not subject to that resident limit.
Real JIT or device errors propagate directly instead of silently recomputing.
The selector and attention backends are selected independently; explicit
DeepSelect still requires the FP32-capable SAIL DeepSelect library. The grouped
scorer is an experimental optimization that is off by default; device
correctness and performance must be accepted separately, and neither implies
whole-model accuracy or HTTP throughput has passed.

Standalone device acceptance uses the existing `tools/step5_score_harness.py`:
it compares `reference/resident/compact` by default, `--route` selects a route
explicitly, and the legacy `mqa2/4/8` run only when requested explicitly.
`--selector per_row|deep_select` exercises the real selector; a missing
explicit dependency is reported as blocked rather than faking a fallback pass.
`--mode kernel` covers low-level scales, tail groups, K updates, and graph
replay; `--mode tune` performs an offline configuration sweep and never
autotunes in the production hot path. `--large` includes the 64K context;
`--mode ab` reports score-only, the pack/select/metadata pipeline, and the full
DSA forward separately, with the original resident as the primary baseline.
`--mode layer-numerical` validates real `Step5DSAAttentionImpl.forward` with
shared summary K, all group/chunk slices, unchanged `atol=rtol=1e-4` score
oracles, TopK, attention outputs, and summary/ring state. `--mode layer-ab`
compares budget `0` versus 1 GiB within each production scorer in A/B and B/A
orders, separately timing preallocated score-only kernels, pack/normalize/select with and
without new score metadata, and the full DSA forward. Independent profiling
checks each actual forward's device kernel hits, host submissions and slice
consumptions; two forwards must each recompute, including after changing K.
`--large` extends this matrix to multiple groups, H16 and paired boundaries.
If the fixed CPU oracle fails, `--mode diagnostic --case layer_forward` runs
only real outer-forward launch diagnostics with numerical failure markers;
it never enables formal A/B timing or reports production acceptance.
These single-layer results do not establish whole-model accuracy or HTTP throughput.
Acceptance is refused while other compute processes occupy the device; user
services are never stopped. Run Python commands inside the prepared SAIL
container.

`--group-rows/--tile/--grid-cap/--warps` override the default configuration in
the low-level numerical mode and bound the sweep in tuning mode; A/B rejects
custom configurations and must measure the actual production defaults. In the
formal numerical and A/B modes, both the CPU FP32 oracle and the resident
comparison must pass the fixed `atol=rtol=1e-4`; failures never proceed to
performance timing or recommended dispatch. Every measured attention backend
in the full forward must satisfy the fallback gate, and candidate routes must
have real submissions.

`--mode diagnostic-bench --large --groups 6 --iterations 32` is a separate FP8
kernel performance investigation: it first checks equivalence with resident
and repeat determinism, then runs A/B and B/A warm-cache graph replays on
preallocated outputs. Each side sweeps configurations offline, and both default
and per-side tuned results are reported. Inputs are fixed-seed synthetic data;
the 64K context is measured in 4096-query chunks, and each side's FP32 output
stays within 128 MiB. This mode excludes packing, selector, metadata, and
attention, and does not represent cold-cache HBM performance. Fixed CPU oracle
metrics are retained even when failing; `numerical_valid` and
`performance_valid` stay false, and no production dispatch recommendation is
produced.

To restore both original score paths:

```bash
export VLLM_SAIL_STEP5_DSA_SCORES=v0
export VLLM_SAIL_STEP5_DSA_SCORE_DECODE=v0
```


## Step5 Native DSA Selector

`VLLM_SAIL_STEP5_DSA_SELECTOR_PPU=1` continues to select native `selector_v2`;
the default remains `0`, independently of the external `deep_select` library.
Zhenwu 810E (PPU SM80) uses a separate SM80 implementation for non-packed FP32
scores with width 4096–16384 and TopK 512–1024: contiguous lane accesses,
four-way score prefetching and warp-local register compare-and-swap operations.
Other devices, smaller TopK values, packed page mappings and longer score rows
retain the original launcher. Zhenwu M890 (PPU SM89) kernels and thread-selection
rules are unchanged; no environment variable is added.

`VLLM_SAIL_STEP5_DSA_SELECTOR_FUSED_SORT` still defaults to `1`. SM80 native
fused sort automatically selects 256 threads for width at most 8192 and at least
192 total rows. Other native calls retain the original threshold of at least
1000 rows for selecting 256 threads; explicit `threads=256/1024` takes precedence.
Prefill with 3072–4096 rows, TopK 512 and width at most 8192 still uses the existing
Triton stabilization specialization. Switch value `0` retains separate
stabilization. The output contract is unchanged: ascending region IDs, smallest
IDs for cutoff ties, left-side `-1` padding and the current region last.

After modifying native sources, rebuild and install the extension in a SAIL SDK /
SAIL PyTorch environment; setting environment variables alone cannot update an
existing `_C.so`. Synthetic kernel correctness and warm-cache microbenchmarks
for this optimization do not establish real-model accuracy, serving throughput,
cold-cache performance, multi-rank validation or SM89 performance acceptance.

## DeepSeek V4.1

The main integration retains upstream V4.1 target/DSpark execution, shared KV
and index metadata, and adds PPU attention, delayed mHC, channelwise dense/Engram
quantization and checkpoint-name mappings. These source adaptations still need
device, model-load and inference verification; see the
[verification guide](verification_guide.md).

### MegaMoE

On Zhenwu M890, select MegaMoE with expert parallelism:

```bash
vllm serve /path/to/deepseek-v41 \
  --enable-expert-parallel --moe-backend deep_gemm_mega_moe
```

The mode selects the activation precision for MXFP4 routed expert weights.
All three modes return BF16 outputs. Install a
[DeepGEMM-for-sail](https://github.com/t-head/DeepGEMM-for-sail) build exposing
the selected kernel and its weight transform, where applicable.

| Mode | `VLLM_SAIL_MEGA_MOE_MMA_TYPE` | Activation | Expert dimensions |
| --- | --- | --- | --- |
| W4A4 | `mxf4xmxf4` | SwiGLU, SiTU | Hidden ≥ 2048 and divisible by 512. Intermediate divisible by 64. |
| W4A8 (default) | `fp8xmxfp4` | SwiGLU, SiTU | Hidden divisible by 256. Intermediate divisible by 128. |
| W4A16 | `bf16xmxfp4` | SiTU | Hidden divisible by 256. Intermediate divisible by 128. |

DeepSeek V4/V4.1 uses SwiGLU and can select W4A4 or W4A8. Kimi K3's native
latent MoE uses SiTU and requires an eligible MXFP4 checkpoint. The platform
gate checks hardware and DeepGEMM APIs without a model-name allow-list;
expert construction checks the actual geometry and activation. Models without
`moe_intermediate_size` defer the shape check to expert construction. EPLB is
accepted; transformed weight banks are refreshed each step when EPLB is active.
Restart the server to replace checkpoint weights
with W4A8 or W4A16, whose transformed banks are bound by CUDA graphs. Shared
experts run as a separate MLP.

Upstream DeepSeek uses GateLinear with fused top-k for small local batches.
Larger local batches require a DeepGEMM build exposing `bf16_mega_gate`.

`VLLM_SAIL_MOE_BACKEND=deepgemm` continues to select the ordinary PPU DeepGEMM
expert backend. Use the CLI selection above for MegaMoE.

Indexer precision is independent of the expert mode. On M890, DeepSeek V4
and V4.1 default to MXFP4 indexer Q/K with BF16 scoring weights. GLM-5 and
GLM-5-Next retain their FP8 indexers with FP32 scoring weights; GLM-5-Next
uses the legacy FP8 DeepGEMM API and pads its query heads to at least 32.
On Zhenwu 810E, the GLM indexer uses INT8. Selecting MXFP4 indexer cache
explicitly is supported only for DeepSeek V4/V4.1 on M890. These format
rules do not enable MegaMoE for GLM's ordinary FusedMoE path.

The v0.33 integration retains upstream's `SparseAttnIndexer` for dense
scoring, including candidate masking. V4/V4.1 query producers use the selected
operator's `weights_dtype` contract. The separate candidate-only
`SparseMQAIndexer` path can be enabled for DeepSeek V4.1 on M890 with
`--attention-config '{"indexer_sparse_logits":true,"indexer_kv_dtype":"mxfp4"}'`.
It requires the SAIL DeepGEMM sparse APIs, the `deep_select==1.0.0` wheel,
`VLLM_SAIL_USE_DEEPSELECT=1` (default), and top-k backend `auto` or
`deep_select`. The candidate-source layer still uses dense scoring; later
indexers score only its candidate blocks and return request-local token indices.

This path requires 32 indexer heads, head dimension 128, candidate blocks of
8/16/32 positions, and a power-of-two candidate count yielding 4–4096 sparse
blocks divisible by four. Top-k must fit the candidate width and be at most
4096; upstream DeepSelect row-alignment constraints still apply. Context
parallelism and non-MXFP4 indexer caches are rejected. Missing or disabled
dependencies fail at startup instead of silently selecting dense scoring.
Keep the option disabled to use the dense indexer. PPU inference correctness
and performance for the candidate-only path still require device validation.

The SAIL DeepSelect entry accepts BF16 and FP32 scores and passes them to the
external `deep_select` library in their original dtype, never downcasting FP32
to BF16. When the entry conditions are met, Step5 selects the library for both
`auto` and `deep_select`. FP32 execution requires upgrading to the FP32-capable
PPU DeepSelect library; the current BF16-only `deep_select==1.0.0` raises a
dtype error directly and no longer falls back automatically on FP32 input. Use
`--sparse-indexer-topk-backend per_row` until the library is upgraded.

Prefill chunking retains upstream's chunker and BF16 budget conversion for the
sparse backend. The PPU sparse builder includes SAIL's physical row padding in
that budget; the dense path keeps the conservative upstream FP32 budget.

## Compatibility controls

For FP8/BF16 conversion and recipe selection, see [Online quantization](online_quantization.md).
`VLLM_SAIL_FP8_LOAD_POLICY=native|bf16|int8` applies only when no explicit
quantization argument was supplied. Leaving it unset preserves native behavior;
the guide describes legacy opt-in variable precedence and source-format limits.

| Variable | Default | Behavior |
| --- | --- | --- |
| `VLLM_SAIL_DISABLE_MOE_WNA16_CUDA` | `0` | Disable the native WNA16 MoE path; takes precedence over `VLLM_SAIL_FORCE_MOE_WNA16_CUDA` |
| `VLLM_SAIL_FORCE_MOE_WNA16_CUDA` | `0` | Request the native WNA16 path; raises if the kernel is unavailable |
| `VLLM_SAIL_ENABLE_MOE_MARLIN` | `0` | Legacy selection gate; does not enable excluded native Marlin kernels |
| `VLLM_SAIL_FUSED_GDN_DECODE` | `1` | Legacy getter; dispatch now uses `VLLM_SAIL_USE_PLA` |

## Profiling

| Variable | Default | Behavior |
| --- | --- | --- |
| `VLLM_SAIL_NVTX_PROFILE` | `0` | Enable optional NVTX instrumentation |
| `VLLM_SAIL_NVTX_DUMP_TOPK` | `0` | Include top-k details in NVTX labels |
| `VLLM_SAIL_NVTX_DUMP_TOPK_DIR` | Empty string | Save complete input CPU snapshots as `.pt` and record their filenames in TopK/Attention NVTX; empty means print only |
| `VLLM_SAIL_NVTX_VFA_DUMP_SEQLEN` | `0` | Include sequence lengths in FlashAttention NVTX labels |

`SAIL_NVTX_PROFILE` is also accepted, after `VLLM_PPU_NVTX_PROFILE` in precedence.
The profiling integration requires the optional `nvtx` package; install it with
`python -m pip install --no-build-isolation -e '.[profiling]'` from the repository
root. The SAIL SDK's optional `model_prof` package adds iteration hooks.


The same opt-in switch adds versioned `[FW_SPARSE] op:score|topk|attention`
ranges in the plugin's common dispatch and actual launch wrappers. Existing
whole-forward labels remain available. No new runtime switch is required.
An `op` range includes the operator's device preparation; a nested `kernel`
range identifies an observed launch. `backend:dispatch` is not execution
proof: use the actual leaf backend, not `requested_backend:auto/native`.
Tensor fields contain shape, dtype, stride and storage offset only; optional
inputs are `None`. With tensor dumping disabled, no tensor values or pointers
are read. `capture:1` records host graph capture, not the number of subsequent
graph replays.

### Selector and Attention input dump

```bash
export VLLM_SAIL_NVTX_PROFILE=1
export VLLM_SAIL_NVTX_DUMP_TOPK=1
export VLLM_SAIL_NVTX_DUMP_TOPK_DIR=/path/to/topk-dumps # Optional; unset means print only
```

Tensor preview and saving require both switches above and a successful import of
`prof_is_in_profiling` from `model_prof`. Its live state is queried before each
dump: only `prof_is_in_profiling()` returning true permits reading input values.
If the import fails, `DUMP_TENSOR` is false. An inactive profiler or a failed
state query skips copying, previews and saving, including print-only mode.
Ordinary NVTX ranges remain enabled with `topk_tensor:` empty; `model_prof` is
not required for these metadata-only ranges.

This switch covers instrumented Step5 selectors (`per_row`, `selector_v2`,
`select_all`) and SAIL's public DeepSelect entry point. `[SAIL_TOPK_DUMP]` logs
include implementation, backend, phase, original shape/dtype/stride/offset,
scalar parameters and the first 32 flattened input values (`truncated` marks
longer tensors). Only inputs are copied, before the selector runs. Outputs and
workspace carry metadata only; their contents are never read or saved. Nested
operator and raw kernel records have different `impl`/`scope` contracts;
`backend:dispatch` is not proof of the actual backend.

The same switches also cover instrumented DSA Attention prefill/decode entries,
including native op/kernel submissions, upstream decode split/combine, paged
prefill and FlashInfer `run`. `[SAIL_ATTENTION_DUMP]` uses the same input preview
format. Attention's final `indices` is an input and is saved, unlike selector
output indices. Decode split's `partial`/`lse` are output buffers (metadata only);
combine reads them as initialized inputs and saves their values. Prepared plan
page indices/indptr and ragged `prefill_chunks` are captured at execution, not
while allocating uninitialized buffers. Structured chunks live in `parameters`,
with independent CPU tensors and their original metadata. Full KV-cache inputs
can be large; budget host memory and disk space accordingly.

With a directory set, each input record is saved to a unique `topk-*.pt` or
`attention-*.pt` before NVTX range push. Both labels reuse `topk_tensor:<filename>`
only after a successful save. Dump disabled, print-only, capture or save failure leaves
`topk_tensor:` empty. The file contains `schema`, `op`, `id`, `impl`, `backend`, `scope`,
`pd_type`, `metadata`, `scalars` and `inputs`; there is no `outputs` field. Tensor
names are normalized like the NVTX metadata (`logits` becomes `scores`, `end`
becomes `topk_lengths`). DeepSelect's optional `indices_dtype` is recorded as
`output_index_dtype`, without reading an output buffer. Full logical values are
independent CPU snapshots;
original device layout lives in `metadata`, not necessarily the CPU strides.
Read only trusted files with `torch.load(path, map_location="cpu", weights_only=True)`.
The directory also accepts `VLLM_PPU_NVTX_DUMP_TOPK_DIR`, with SAIL taking
precedence even for an explicitly empty value.

CUDA graph capture or an unavailable capture-state query skips copying/saving;
graph replay does not execute Python dump again. Selector exceptions propagate
unchanged and may leave their already-saved input record for diagnosis. Dump/save
failures only warn. Dump synchronizes devices and adds host memory and I/O, so it
must be disabled for performance validation. Files/logs may contain sensitive
model data: restrict directory access and turn dumping off after diagnosis.

Export one complete label per TXT line (an arbitrary text prefix is accepted):

```text
[FW_SPARSE] op:topk,v:1,fw:vllm,model:step5,pd_type:decode,scope:op,impl:select_regions,backend:dispatch,capture:0,topk_tensor:,scores:(2, 64),scores_dtype:torch.float32,scores_stride:(64, 1),scores_offset:0,current:(2,),current_dtype:torch.int64,current_stride:(1,),current_offset:0,topk:4,sort:1
```

The standalone UT does not start a model/server and is not part of the default
`tests/ut` performance gate. Extraction and dry-run require only the standard
library; malformed candidate labels report the source file and line. Sources,
SHA256, line numbers and observation counts survive deduplication. Old forward
labels cannot reconstruct these operator contracts.

For replayable TopK and Attention entries, a nonempty `topk_tensor` automatically loads the recorded input rather
than generating scores or applying synthetic workload overrides. Both entry
points accept `--topk-tensor-dir /path/to/topk-dumps`; without it, the file must
exist beside the source TXT. Copy the `.pt` files together with the trace when
moving between hosts. A missing file emits a warning and continues with synthetic
input, using the configured workload or geometry-derived capacity-causal defaults.
This applies to both dry-run and execution, including files removed before loading.
Reports mark this fallback as `synthetic:true` and record `topk_tensor_fallback`
with the original filename and reason; the original case ID is unchanged.
Ambiguous, corrupt or mismatched files still fail explicitly. Empty or absent
`topk_tensor` keeps the previous synthetic behavior. Different dump filenames remain distinct
cases. Reports mark recorded input as `synthetic:false` and include the dump path
and SHA256 in the normalized workload. Dry-run checks filenames and metadata
without importing torch; content validation happens before device execution.
Replay restores input values into recorded device strides/offsets, including
lengths and paged-prefill metadata. Replay a dump at its recorded scope; raw
`selector_v2` requires `--scope kernel --backends selector_v2`, while a direct
DeepSelect dump requires the `deep_select` backend. Unsupported contracts fail
admission without substituting a different backend.

Attention replay restores standard fixed-selection inputs (query, KV cache,
indices, block table, positions, owners/active, gate and quantization scales).
Native prefill also restores recorded tiles, `max_seq_len` and `query_tile`.
Raw split/combine and FlashInfer prepared key/value/page boundaries are saved but
are not supported by this standalone fixed-selection replay. Structured ragged
`prefill_chunks` likewise remain diagnostic snapshots, not replayable plans;
these contracts report unsupported rather than substituting synthetic inputs or
another backend. A missing file alone still uses the warning/synthetic fallback.

```bash
python tests/nvtx_based_ut/step5/benchmark_step5_sparse_nvtx.py extract \
  --nvtx trace-a.txt trace-b.txt --output cases.json
python tests/nvtx_based_ut/step5/benchmark_step5_sparse_nvtx.py compare \
  --nvtx trace-a.txt --op topk --workload-config workload.json \
  --dry-run --output-dir sparse-dry-run
VLLM_SAIL_NVTX_PROFILE=0 VLLM_PPU_NVTX_PROFILE=0 SAIL_NVTX_PROFILE=0 \
python tests/nvtx_based_ut/step5/benchmark_step5_sparse_nvtx.py compare \
  --nvtx trace-a.txt --op topk --backends per_row deep_select selector_v2 \
  --workload-config workload.json --scope prepared-op \
  --timer graph-events --output-dir sparse-comparison
```

For per-case GPU UTs, copy `tests/nvtx_based_ut/step5/` to an environment with
matching vLLM 0.33.x and vLLM SAIL, preserving the relative path used below,
then run its self-contained entry point:

```bash
python tests/nvtx_based_ut/step5/run_step5_dsa_nvtx_ut.py \
  --nvtx trace-a.txt trace-b.txt --op topk --backends deep_select
```

This entry point requires `--op` and `--backends`, discovers installed native
extensions automatically, and checks vLLM's 0.33 series. `--output` defaults to
`./output`; an existing root is preserved and each run uses one start-time
subdirectory with flat per-case files. Only GPU ops are executed and timed;
CPU references only validate correctness outside timing. `--dry-only` performs
metadata preflight. See [Verification](verification_guide.md#step5-sparse-operator-replay)
for portability requirements.

The lower-level `compare` output directory must be new or empty unless a unique
`--output-prefix` is provided. Choose case IDs with repeatable `--case-id`;
choose operators separately or with `--op all`. A minimal explicit choice of
synthetic strategy is:

```json
{"default": {"policy": "capacity-causal", "scale": 0.1}, "cases": {}}
```

Shape does not encode content. `capacity-causal` explicitly chooses capacity-
bounded lengths, page mappings, positions, active rows and fixed selected
regions; these values are saved as synthetic workload data. For `policy:explicit`,
provide the content-dependent fields reported by dry-run in each case mapping:
`current` for topk; `seq_lens`, `slots`, `block_table` for direct score;
`lengths`, `block_table` for packed score; `lengths`, `owners`, `spans` for grouped
score; `seq_lens`, `positions`, `active`, `block_table`, `indices` and prefill
`owners` for attention. Quantized KV also needs explicit positive `k_scale` and
`v_scale`. Packed score uses explicit `summary_scale` (default synthetic 1.0).
For empty `topk_tensor` and other operators, tensor contents are not recovered
from trace metadata. Named comparison arms
and their actual leaf backend are recorded separately: the original paged
baseline on PPU may execute the existing `software_paged` compatibility kernel.
This is reported explicitly, not presented as an upstream CUDA kernel launch.
Unsafe/unsupported layouts are rejected instead of silently made contiguous. Some raw kernel labels
lack the complete public contract and are therefore not replayable on their own.

Defaults are seed 0, 5 warmups, 12 alternating-order samples, 20 graph iterations
and a conservative 2048 MiB budget. CUDA defaults to FlashInfer CUPTI with graph
and cold L2; unavailable timing fails. PPU uses graph replay/device events with
**warm cache**, not CUPTI/cold-cache acceptance. Disable NVTX and other profiling
in a fresh timing process. Host planning, compilation, allocation, oracle, capture
and H2D are outside timing; necessary device staging remains in `prepared-op`.
`--scope kernel` rejects arms without identical raw input/output boundaries.
Score's independent FP32 tolerance is fixed at `atol=rtol=1e-4`; attention uses
`0.025` on the same fixed selections. Topk checks exact complete stable semantics
or the explicitly reported raw cutoff-tie contract. Eager and graph correctness
are checked before timing, with another check afterward. Numerical failures still
report device timing but retain `correctness_failed` and a failed exit code;
`timing.valid_for_comparison` is false and no throughput or speedup is reported.
Execution/timer failures do not fabricate timing. Failed/unsupported arms never
substitute another backend.
Raw JSON samples and CSV are retained; range/median above 5% is unstable and does
not yield a stable speedup. Comparisons describe existing configurations, not
tuned backend optima, online workload frequency or end-to-end serving latency.

## Version metadata

Commit-pinned installations must report the full source SHA recorded in the
packaged kernel manifest. Leave `VLLM_VERSION` and `VLLM_VERSION_OVERRIDE` unset
so the plugin can verify that identity.

For release-tag metadata, `VLLM_VERSION` can state the actual release base when a
source build reports an ambiguous version. Use `VLLM_VERSION=0.33.0` only for a
checkout verified against that release. Commit-pinned installations still
require their full source SHA.

## Inspect the active environment

```bash
python -c "from vllm_sail import collect_env; collect_env()"
```

The report includes versions, device information, SDK package availability and
the PPU environment-variable snapshot. Package presence is a discovery check;
successful loading and execution require the
[verification steps](verification_guide.md).

`PPU_SDK` is also read at runtime and defaults to `/usr/local/PPU_SDK`. When
importing ACEXT fails on an unresolved cuBLAS symbol, the plugin preloads
`CUDA_SDK/lib64/libcublas.so` from that root and retries.

Build-time settings such as `PPU_SDK`, `HGCC`, `CMAKE_HGCC_DIR` and
`PYTORCH_SAIL_ARCH` are documented in [HGGC kernels](../developer_guide/kernels.md#build-settings).

## Step5 optimization switches

| Variable | Default | Effect |
| --- | --- | --- |
| `VLLM_SAIL_STEP5_FUSED_ROUTER` | `1` | Fuse split-K router reduction and TopK on supported M890 MegaMoE inputs; Zhenwu 810E enables only standalone small-M sigmoid Top8, not MegaMoE/GEMM fusion. |
| `VLLM_SAIL_STEP5_FUSED_SWA_DECODE` | `1` | Run the upstream Triton gated SWA decode kernel on M890 instead of FlashAttention plus a separate gate. Prefill and non-uniform batches still fall back per batch; the fallback gate writes in place so no extra output copy is paid. |
| `VLLM_SAIL_STEP5_INDEXER_PER_TOKEN` | `1` | Use per-token norm/RoPE for supported large-batch indexers. M890 retains its original path. Zhenwu 810E's standalone BF16 indexer uses the SM80 static-fragment path for 1024–11264 tokens, 4/8 heads, rotary dimension 32/64, zero-centered weight offset 1 and no CSA update, supporting E4M3 bytes or E4M3-quantized FP16 storage. The 8-head byte path retains the baseline below 2048 tokens to avoid measured small-batch regressions. Other contracts fall back. |
| `VLLM_SAIL_STEP5_MEGA_MOE_OVERLAP` | `1` | Overlap shared and routed experts for eligible sequence-parallel batches. |
| `VLLM_SAIL_STEP5_DSA_SELECTOR_PPU` | `0` | Opt in to the native PPU DSA region selector. |
| `VLLM_SAIL_STEP5_DSA_SELECTOR_FUSED_SORT` | `1` | With the native DSA selector, emit the stable ascending region selection from the fused epilogue instead of a separate Triton stabilization launch on decode-shaped rows; prefill keeps the Triton specialization. |
| `VLLM_SAIL_STEP5_DSA_PREFILL_FP8` | `0` | Opt in to FP8 sparse attention and its KV preparation on supported native prefill inputs. |
| `VLLM_SAIL_STEP5_DSA_PREFILL_QUERY_TILE` | `0` | Use automatic query tiling for native BF16 prefill. Set `1`, `2`, `4`, or `8` to override it. |
| `VLLM_SAIL_STEP5_FUSE_DP_COORDINATION` | `0` | Opt in to sharing target metadata with the first Step5 MTP pass in one CPU all_reduce. The proposer consumes the reduced result locally (no second rendezvous); a prediction mismatch falls back on every rank because the draft count derivation is rank-invariant. |
| `VLLM_SAIL_MEGA_MOE_ULTRA_EP` | `0` | Enable optional expert replicas for eligible MXFP4 prefill. Missing UltraEP or incompatible graph settings leave regular MegaMoE active. |
| `VLLM_SAIL_MEGA_MOE_ULTRA_EP_MIN_TOKENS` | `256` | Minimum local tokens for UltraEP. It must exceed the largest local captured CUDA graph size when CUDA graphs are enabled. |
| `VLLM_SAIL_MEGA_MOE_ULTRA_EP_REDUNDANT_EXPERTS` | `2` | Number of replica experts per EP rank. |

Zhenwu 810E's standalone Top8 is restricted to 1–512 tokens, 352 experts and
contiguous FP32 logits/bias. Outputs are FP32 weights, INT32/INT64 expert IDs and
INT32 source rows; contiguous views with storage offsets are supported.
Switch value `0`, batch-invariant mode and unsupported contracts select the
original native implementation. Padding rows match the native 352-expert path:
expert IDs are `-1`, weights are preserved and source rows remain unchanged.
M890 standalone Top8 installation and tuning remain unchanged, including the
existing behavior of installing it even when the switch is `0`.

For disaggregated Step5 DSA, use a supported connector such as
`MooncakeStoreConnector` or `NixlConnector` with CUDA buffers.
Ordinary `MooncakeConnector` is rejected by Step5's cache compatibility check.
Use the same indexer summary storage dtype on the prefill and decode workers.
