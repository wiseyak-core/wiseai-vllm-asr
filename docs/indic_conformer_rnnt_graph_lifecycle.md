# RNN-T CUDA-graph lifecycle: root cause of the engine crash, and the fix

> **SUPERSEDED (2026-09-01).** The conditional-node graph this document
> investigates has been replaced by a plain per-step `torch.cuda.CUDAGraph`
> replayed from a host loop. Every failure mode analysed below is a consequence
> of building a loop body behind torch's back through the driver API; an
> ordinary capture puts those allocations in the graph's own pool, owned by
> torch, so the bug class no longer exists. `_body_pool`, the body capture
> stream and `vllm/utils/cuda_graph_conditional.py` are all gone.
>
> This document is kept, not deleted: its measurements are the evidence that
> made the replacement defensible, and §4's `empty_cache()` caveat still applies
> to any future graph work here. See
> `docs/design/indic_conformer_rnnt_cuda_graph.md` for the current design.

**Status: fixed. Updated 2026-09-01: `_claim_body_blocks` has been replaced by a
per-graph `MemPool` registered against the body stream — see §4. The original
account is kept, since its measurements stand and its one over-broad conclusion
is instructive.**

**Original status: fixed. The captured body is allocation-free, every block it still
touches is owned for the life of the graph, and the graph path now survives a
live vLLM engine — 2904 requests, zero empty transcripts, zero
`cudaErrorIllegalAddress`, zero EngineCore restarts, and 2.0–2.1× end-to-end.
Recommendation in §8.**

Companion to `indic_conformer_rnnt_cuda_graph_report.md`, which describes the
optimisation itself. This document covers the lifecycle failure and its fix.

Environment: RTX 4090, driver 580.126.09 (supports CUDA **13.0**), torch
2.13.0+cu130 on the host; the `indic-conformer:latest` container carries torch
2.13.0+cu132. The GPU is shared with other services; free memory during this work
ranged from 3.4 to 8.2 GiB.

---

## 1. Root cause

**The captured body subgraph read memory that the PyTorch caching allocator
believed was free, and reclaimed.**

`_body()` allocated temporaries while it was being captured. Those allocations
were made on `_body_stream`, the side stream that `cudaStreamBeginCaptureToGraph`
records the body onto. `torch.cuda.graph(pool=…)` binds only the **capture**
stream to the graph's memory pool, so the body's temporaries never entered that
pool — they were ordinary allocations in the default pool, freed the moment
capture ended.

Freeing them is correct as far as the allocator can tell. The body subgraph was
assembled through the driver API (`cuGraphAddNode` with a
`CU_GRAPH_COND_TYPE_WHILE` node), so torch never sees those nodes and has no way
to know the addresses are read and written on **every replay**. From then on the
graph was one segment release away from pointing at unmapped memory.

### The evidence

| experiment | before | after |
|---|---|---|
| 20 captures back to back | survives | survives |
| …with unrelated CUDA work and interleaved replays | survives | survives |
| …without `gc.collect()`; private pool per capture; dropping superseded graphs | survives | survives |
| capture once, free large blocks, replay 60× | survives | survives |
| captures interleaved with allocate/free churn | **dies at the 3rd capture** | survives |
| …with a private pool per capture instead of a shared one | **dies** | survives |
| capture everything first, then churn + 540 replays | survives | survives |
| capture, then `torch.cuda.empty_cache()`, then replay | **dies immediately** | survives |
| same, but a **plain** torch-captured graph (no conditional node) | survives | survives |

The `empty_cache` pair was the decisive one. A plain graph survives because torch
owns its blocks; the conditional-node graph did not, because the body's blocks
were never attributed to it.

### What this corrected

An earlier report concluded the trigger was *capture during live serving*, and
that pre-capturing at warmup would fix it. That was wrong in an instructive way.
Capture is not the unsafe operation — **block release is**. The
capture-under-churn runs died because the churn's `free` forced a segment
release, not because a capture was in flight.

## 2. What the upstream research settled

Before writing code, NeMo's production implementation and the relevant PyTorch
issues were read. Two findings decided the approach:

- **NeMo does no allocator trickery at all.**
  `cuda_graph_rnnt_greedy_decoding.py` ships this same conditional-node technique
  using plain `torch.cuda.graph(..., capture_error_mode="thread_local")`,
  pre-allocated static buffers, and strictly in-place ops (`index_copy_`,
  `fill_`, `logical_or_`) inside the loop body. Its
  `nemo/core/utils/cuda_python_utils.py::with_conditional_node` has **zero**
  memory-pool interaction. An allocation-free body is the upstream-proven answer.
- **Pool pinning fights an unfixed upstream bug.**
  [pytorch#159594](https://github.com/pytorch/pytorch/issues/159594) — "During
  CUDA graph capture, CUDACachingAllocator could potentially trigger
  `cudaFree()`", via `release_available_cached_blocks` — is exactly the
  `cudaErrorStreamCaptureUnsupported` seen when binding the thread to the pool
  with `_cuda_beginAllocateCurrentThreadToPool`. There is no landed fix, and any
  pool-priming miss falls straight into that path.

The pool *premise* was correct — private-pool blocks are never returned by
`empty_cache()`, only on graph destruction — but reaching that state safely is
not. So the allocations were removed rather than relocated.

## 3. The allocation audit

`benchmarks/kernels/rnnt_graph_lifecycle/probe_allocations.py` inventories the
body two ways: `torch.cuda.memory._record_memory_history` for every caching
allocator block (including ones no Python object names), and a
`TorchDispatchMode` to map each one back to an aten op and source line.

Batch 2, 384-frame bucket, after warmup:

| | allocations | bytes |
|---|---|---|
| before | 33 | 81,603 |
| after | **4** | 76,832 |

All 33 were eliminable except the four the prediction LSTM makes. Their identity
matters, because it is what the fix turns on:

| allocation | bytes (B=2,H=32,L=2) | reachable? | disposition |
|---|---|---|---|
| LSTM `output` | 256 | yes | retained |
| LSTM `h_n` | 512 | yes | retained |
| LSTM `c_n` | 512 | yes | retained |
| cuDNN RNN **workspace** | 75,552 | **no** | claimed back after capture |

The workspace was confirmed by scaling: it tracks batch, hidden size and layer
count (B=4 → 85,280; H=64 → 281,888; L=1 → 8,429,344). `_cudnn_rnn` accepts a
`weight_buf` argument, and hoisting it does work — the flat weight buffer is
provably reused (`weight_buf reused: True`, results bit-identical) — but the
workspace is a separate internal `at::empty` with no API to supply it.

## 4. The fix

### An allocation-free body

`_GraphState.__init__` now pre-allocates scratch for every intermediate, and
`_body()` writes into it with `out=`/in-place forms only. The ops and their order
are unchanged, which is what preserves bit-exactness — only the destinations
differ. Two structural changes were needed:

- `self.projected[self.lane, frame]` — advanced indexing has no out-of-place-free
  form — became an `index_select` with `out=` over a flat `[batch*frames, joint]`
  view, with the lane offsets precomputed.
- `RNNTJoint.forward_into` was added beside `RNNTJoint.forward`
  (`indic_conformer_rnnt.py`), taking caller-owned buffers for the prediction
  projection, the joint activation, and the logits. Eager `forward` is untouched;
  the two are adjacent so drift is visible. The `head_weight.transpose(1, 2)`
  operand is left exactly as it was — storing it pre-transposed selects a
  different cuBLAS path and loses bit-exactness on near-ties.

The embedding gather also moved to `index_select` with `out=`. **The cuDNN LSTM
is unchanged**, because any reimplementation would not be bit-identical to the
eager path it is checked against.

### Keeping what remains

**Superseded (2026-09-01).** The text below describes `_claim_body_blocks`, which
has been removed. It is kept because its measurements still hold and because its
conclusion — that pool pinning does not work — was *too broad*, and that is worth
recording rather than quietly overwriting.

What was actually tested was one mechanism, twice: `torch.cuda.use_mem_pool` and
`torch._C._cuda_beginAllocateCurrentThreadToPool`, and `use_mem_pool` **is** the
thread variant internally. Stream-scoped registration
(`_cuda_beginAllocateCurrentStreamToPool`) was never tried. Per
[pytorch#114320](https://github.com/pytorch/pytorch/issues/114320), PR #96542
made a private pool serve only allocations *on the stream it was registered
with*, which is exactly why the body's blocks landed in the default pool — and
exactly the knob that had not been turned.

`conditional_while` now registers the body stream to a `torch.cuda.MemPool` that
belongs to that one `_GraphState` and is held for the life of the process. Two
properties do the work, both measured by
`benchmarks/kernels/rnnt_graph_lifecycle/probe_streampool.py`:

- **Placement.** All 5 body allocations land in the graph's own pool; none in
  `(0, 0)`. Its own pool, not the graph's pool: registering to the latter fails
  with `beginAllocateToPool: already recording to mempool_id`, because the
  capture stream already holds it. A private pool per graph also means a block
  freed at capture end can never be handed to a different graph's body.
- **Release.** `empty_cache()` on a fully-free segment: default pool `1 → 0`, held
  `MemPool` `1 → 1`. The allocator never returns a live pool's blocks to the
  driver.

Note what is *not* evidence: `empty_cache()` on the real graph survives either
way, because the workspace segment happens to hold ~1.5 KiB of unrelated data and
so is not releasable. §5's `test_survives_empty_cache_between_replays` passes in
both configurations. The old note that "`probe_emptycache.py` passed without the
claim, but only by luck" was right, and it applies to that test too — which is
why the regression test now asserts *placement* directly.

Cost: ~2.8 MiB of pool overhead per graph (68 MiB across 24 graphs), against
~77 KiB per graph for the claim it replaces. `memory_bytes()` counts it, so the
budget stays honest; it previously under-reported by 3.6×.

<details>
<summary>Original text (mechanism removed)</summary>

`_GraphState._claim_body_blocks` closed the rest.
</details>

### Cubin, not PTX — and never fatal

Running the real container surfaced a second failure the host could not: the
engine died at startup with
`ConditionalNodeError: CUDA call failed: CUDA_ERROR_UNSUPPORTED_PTX_VERSION`.

The predicate kernel was compiled with `--gpu-architecture=compute_89` and loaded
as PTX, which the driver JITs. NVRTC in the container is **13.2**; the host driver
supports **13.0**, so it rejected the newer PTX ISA outright. The host venv's
NVRTC is 13.0, which is why this never appeared in local testing.

`_condition_kernel` now compiles with `--gpu-architecture=sm_89` and loads a
**cubin** via `nvrtcGetCUBIN` — SASS for the exact device, loaded as-is, with no
JIT and no ISA-version check. This removes the whole failure class rather than
pinning a toolkit version.

The include paths that accompanied it are gone too — see §9.

Separately, `precapture` now catches `ConditionalNodeError` per shape, logs, and
falls back to the eager decoder for that shape. An environment that cannot
capture must decode eagerly; refusing to serve at all is strictly worse than
doing without the optimisation. That this was previously fatal was the more
serious of the two bugs.

### What did not change

`CudaGraphRNNTManager` keeps process-lifetime ownership of every `_GraphState`,
the pool, the NVRTC module and the capture stream; `precapture`/`seal`, the
lookup-only `get`, and eager fallback on a miss are all as they were. The stated
*reason* for sealing changed: capture now claims allocator blocks for the process
lifetime and reads allocator history, which is sound at warmup and not something
to do between requests. The RNN-T algorithm, CTC path, transcript carrier,
`IndicConformerModelState` and `TranscriptSpeculator` are untouched.

## 5. Correctness

### Unit — 87/87 passing

The 43-test IndicConformer suite unchanged, plus 44 in
`test_indic_conformer_rnnt_decode.py`. Every OLD-vs-NEW case asserts
`torch.equal` on every lane's global ids across batches 1/4/8/16/32, ragged
lengths, mixed languages, blank- and emission-heavy regimes, `max_symbols`
termination, multiple tokens per frame, wide buckets, graph reuse and repeated
shape switching. Two new regression tests:

- `test_body_allocates_nothing_the_allocator_can_reclaim` — asserts the body
  makes no more allocations than are retained.
- `test_survives_empty_cache_between_replays` — the regression itself: capture,
  `empty_cache()`, replay, assert identical ids, three times over.

### End-to-end — exact where exactness is measurable

363 FLEURS ne_np clips (4088.9 s of audio), graph vs eager transcripts:

| concurrency | graph vs eager | **eager vs eager** | **graph vs graph** |
|---|---|---|---|
| 1 | **363/363** | — | — |
| 4 | **363/363** | — | — |
| 8 | 362/363 | — | — |
| 16 | 362/363 | 358/363 | 351/363 |
| 32 | 347/363 | — | 347/363, 349/363 |

**The same-mode controls are the point.** At concurrency 16 the graph path
matches eager (362) *better* than eager matches itself across two runs (358). At
concurrency 32 graph-vs-eager (347) is indistinguishable from graph-vs-graph
(347, 349). The residual divergence is pre-existing run-to-run nondeterminism
from dynamic batch composition — batch shape changes the encoder's batched GEMM
reductions — and is not attributable to the graph path. At concurrency 1 and 4,
where batch composition is deterministic, the match is exact.

This is why HTTP 200 is not the gate and neither is a raw diff count: without the
same-mode control the c=32 row reads like a graph bug, and it is not one.

## 6. Stability

Eight soak runs on one server instance, ~2904 requests, clips of varied duration:

- empty transcripts: **0**
- `cudaErrorIllegalAddress`: **0**
- EngineCore restarts / tracebacks / ERROR lines: **0**
- server healthy at the end
- 933 graph decodes over batches 1–17, all pre-captured; no capture ever
  attempted from the serving path

24 graphs pre-captured in 489.1 MiB; batches 25–32 skipped against the 512 MiB
default budget and decoded eagerly, as designed.

### In the real container

The `indic-conformer:latest` container on port 8311 (`--gpus all`, the repo
mounted at `/workspace/vllm`, `VLLM_INDIC_RNNT_CUDA_GRAPH=1`) starts clean,
pre-captures the same 24 graphs in 489.1 MiB, and serves with zero empties, zero
`cudaErrorIllegalAddress`, zero capture failures and zero ERROR lines.

| | rtfx | mean ms | p99 | empty | vs host eager |
|---|---|---|---|---|---|
| c=1 | 307.5 | 36.6 | 59.5 | 0 | **363/363 identical** |
| c=16 | 1136.0 | 156.6 | 439.9 | 0 | 350/363 (within the noise band, §5) |

The c=1 row is worth noting: the container runs torch **cu132** and the host
reference torch **cu130**, and the transcripts are still identical across all 363
clips.

One deviation from the container's normal configuration: it is started at
`--gpu-memory-utilization 0.25` rather than `0.35`, because with the GPU shared
only 7.15 GiB was free against the 8.23 GiB that 0.35 requests. That is a
host-capacity constraint, unrelated to this work.

## 7. Performance

### Decoder-only — 300 encoder frames, subprocess-isolated per `(mode, batch)`

| batch | eager ms | graph ms | speedup | CPU self ms | device ms | launch API calls | token ids |
|---|---|---|---|---|---|---|---|
| 1 | 103.79 | **23.52** | 4.41× | 139.1 → 25.1 | 49.8 → 0.2 | 13,725 → 37 | identical |
| 4 | 194.36 | **47.27** | 4.11× | 262.8 → 51.8 | 104.9 → 0.3 | 25,780 → 36 | identical |
| 8 | 413.52 | **116.80** | 3.54× | 554.4 → 126.4 | 291.6 → 0.5 | 55,861 → 37 | identical |
| 16 | 390.94 | **116.25** | 3.36× | 512.6 → 124.8 | 283.3 → 0.6 | 50,503 → 37 | identical |
| 32 | 277.64 | **78.63** | 3.53× | 374.1 → 84.6 | 205.9 → 1.1 | 36,402 → 36 | identical |

Slightly better than the pre-rewrite 3.34–4.27×, which is expected: the `out=`
rewrite removes per-step allocator traffic as well as launch overhead.

Re-measured 2026-09-01 after the `MemPool` change and the `out=` aliasing of the
prediction/state updates (three fewer kernels per loop iteration): 3.38–4.53×,
token ids identical at every batch. Launch API calls per decode are unchanged at
35–36.

### End-to-end — 363 clips, 4088.9 s of audio, `gpu-memory-utilization 0.25`

| concurrency | eager rtfx | graph rtfx | **e2e speedup** | eager mean ms | graph mean ms | eager p99 | graph p99 | empty |
|---|---|---|---|---|---|---|---|---|
| 1 | 151.5 | **305.8** | 2.02× | 74.3 | 36.8 | 133.1 | 58.8 | 0 |
| 4 | 273.6 | **606.6** | 2.22× | 163.5 | 73.7 | 233.3 | 97.6 | 0 |
| 8 | 469.6 | **937.6** | 2.00× | 188.1 | 94.1 | 257.8 | 125.1 | 0 |
| 16 | 588.7 | **1198.9** | 2.04× | 303.3 | 148.6 | 481.6 | 232.1 | 0 |
| 32 | 680.1 | **1429.3** | 2.10× | 512.4 | 246.7 | 870.4 | 405.9 | 0 |

Mean latency roughly halves at every concurrency and p99 improves by more. The
e2e gain is smaller than the decoder-only gain because the decoder is 67–69% of
prefill, which is the expected Amdahl ceiling.

CUPTI still cannot attribute work inside a conditional node's body, so the
device-time column above is launch-side only and no GPU-utilization claim is
made.

## 8. Memory overhead

489.1 MiB for 24 graphs (batches 1–24 at a 384-frame bucket) against the 512 MiB
default, up from 482 MiB before the rewrite: the scratch buffers add ~7 MiB
across all 24 graphs, and `memory_bytes()` counts them so the budget stays
honest. Blocks claimed by `_claim_body_blocks` add ~77 KiB per graph.

## 9. Limitations

- Bit-exactness is provable only where batch composition is deterministic
  (concurrency 1 and 4, and the unit tests). At higher concurrency the server is
  already nondeterministic run-to-run; the graph path is shown to be within that
  noise, not below it.
- The body's blocks are kept mapped by `torch._C._cuda_beginAllocateCurrentStreamToPool`,
  which is private (`torch.cuda.MemPool` itself is public). This replaced
  `_claim_body_blocks`, which parsed the private `_snapshot()["device_traces"]`
  debug format — a strict improvement, because a fixed-arity C entry point raises
  loudly where an unversioned dict schema silently yielded nothing, but it is
  still not a supported API and will need re-checking on a torch upgrade.
- The allocator's dependence on a just-freed exact-size block returning to the
  next same-size request is gone with the claim.
- Multimodal profiling did not run in this configuration, so pre-capture sizes
  itself from `max_num_seqs` rather than `mm_max_items_per_batch`; it may capture
  shapes that never occur. In the soak, no batch above 17 was seen.
- Requires CUDA ≥ 12.4, `cuda-python`, and a PyTorch exposing
  `CUDAGraph.raw_cuda_graph`. The NVRTC *header* dependency is gone:
  `cudaGraphSetConditional` is `__cudart_builtin__`, so the kernel self-declares
  it and compiles with no include path, replacing a hardcoded x86_64-only list of
  toolkit paths. `conditional_nodes_supported()` gates all
  of it. CPU inputs always take the eager path.
- The saturated-buffer token overwrite in the eager decoder (report §5) is
  untouched and still reproduced deliberately for bit-exactness.

## 10. Recommendation

**Ship it, but default `VLLM_INDIC_RNNT_CUDA_GRAPH=0` for one more release.**

The case is now strong on every axis that was previously missing: the failure is
understood and fixed at its cause rather than mitigated, the fix is the same one
NeMo ships, the body is allocation-free with a verified invariant covering what
remains, and the engine survives 2904 requests with 2.0–2.2× end-to-end and
roughly half the mean latency.

What argues for one more release behind the flag is not the graph path itself but
its two private-API dependencies (§9) and the fact that exactness is only
*provable* at low concurrency. Turn it on by default once it has run under real
traffic behind the flag and a torch-upgrade check exists for
`_claim_body_blocks`. There is no known correctness or stability reason to hold
it back beyond that.
