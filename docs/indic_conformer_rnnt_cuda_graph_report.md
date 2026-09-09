# GPU-resident greedy RNN-T decoding for IndicConformer — implementation and benchmark report

**Status: implemented, benchmarked, and correct at the decoder level. Blocked at
vLLM server integration. The optimisation is opt-in and must stay OFF by
default until the blocker in §8 is resolved.**

> **§8's diagnosis is superseded.** The trigger is not capture during live
> serving; it is the caching allocator reclaiming memory the captured body
> subgraph still reads. Mid-serving capture has since been removed anyway, and
> the engine still crashes. See
> [`indic_conformer_rnnt_graph_lifecycle.md`](indic_conformer_rnnt_graph_lifecycle.md)
> for the proven root cause, the persistent graph manager, and current results.

Environment: RTX 4090, driver 580.126.09, CUDA 13.3, torch 2.13.0+cu130,
cuda-python 13.3.1, vLLM fork `797a19f26` (base `687db5974`).

---

## 1. What the Speed-of-Light approach does

Galvez, Bataev, Xu and Kaldewey, *"Speed of Light Exact Greedy Decoding for
RNN-T Speech Recognition Models on GPU"* (Interspeech 2024, arXiv:2406.03791),
observes that production RNN-T greedy decoders leave the GPU idle ~80% of the
time. The decode loop runs from Python: each iteration does microscopic work
across ~30 kernels, so the host cannot queue launches as fast as the device
retires them, and the loop becomes launch-bound rather than compute-bound.

Their fix uses **CUDA graph conditional nodes** (CUDA 12.4+): the loop body is
captured once into a graph, and a `CU_GRAPH_COND_TYPE_WHILE` node re-executes
that body on the device until a GPU-evaluated predicate clears. The host issues
one graph launch per decode instead of one launch per kernel per step. The paper
reports 2.5× end-to-end on a 1.1B RNN-T.

The mechanics are three steps: a kernel that computes the predicate and publishes
it via `cudaGraphSetConditional()`; a conditional node bound to that handle; and
the loop body captured into the node's subgraph. The paper also catalogues the
implicit host syncs that must be removed first — `.item()` in control flow,
`a[mask] = b[mask]`, and scalar indexing.

## 2. How it maps to our decoder

NeMo's `RNNTGreedyDecodeCudaGraph` nests an outer FOR over frames around an inner
WHILE over labels, because NeMo's algorithm is nested. **Ours is already flat**:
one loop in which an `emit` mask decides whether a lane advances its frame
pointer or its symbol counter. So we need exactly **one WHILE node**, whose body
is a line-for-line transcription of the existing step.

That is the whole correctness argument: the arithmetic does not change, only who
drives the loop.

```
continue = any(frame < lengths) && step < max_steps
```

is computed in-body with ordinary torch ops into an `int64` flag, and the
NVRTC-compiled kernel only forwards it to `cudaGraphSetConditional`. This
replaces the eager path's periodic `bool(active.any())` host sync entirely.

Loop-invariant work stays outside the graph and is shared verbatim with the
eager path — the encoder projection, the existing `gather_head()`, and the
`blank_as_pad` priming step — so both paths run identical kernels on identical
shapes.

All the IndicConformer-specific semantics are preserved and individually tested:
language-local ids into the prediction network, global blank at step 0, the
local→global `+ language_index * block_size` conversion applied once after the
loop, the 22 stacked heads, mixed-language batching, per-lane `frame < lengths`
for ragged audio, and `max_symbols` termination. CTC is untouched.

## 3. Files changed

| File | Change |
| --- | --- |
| `vllm/model_executor/models/indic_conformer_rnnt_graph.py` | **new** — conditional-node plumbing, `_GraphState`, `CudaGraphRNNTDecoder` |
| `vllm/model_executor/models/indic_conformer_rnnt.py` | `use_cuda_graph` kwarg, `_maybe_graph_decoder()` delegation head; eager body untouched |
| `vllm/model_executor/models/indic_conformer.py` | passes the flag at construction |
| `vllm/envs.py` | `VLLM_INDIC_RNNT_CUDA_GRAPH`, default `0` |
| `tests/models/multimodal/processing/test_indic_conformer_rnnt_decode.py` | **new** — 23 tests |
| `benchmarks/kernels/benchmark_indic_conformer_rnnt.py` | **new** — decoder benchmark |
| `examples/speech_to_text/indic_conformer/bench_asr.py` | **new** — the e2e script the previous report cited but which was missing |
| `docs/design/indic_conformer_rnnt_cuda_graph.md` | **new** — design |

Untouched, as required: the transcript carrier, `IndicConformerModelState`,
`TranscriptSpeculator`, and the CTC path.

## 4. CUDA graph design

One graph per batch size, keyed `(batch, device)`. The frame dimension is padded
to 128-frame buckets so modest length variation reuses a capture; **batch is
never padded**, because cuBLAS and cuDNN select kernels by shape and a padded
batch would pick a different algorithm than eager runs at the true batch.

Static buffers: `projected`, `head_weight`, `head_bias`, `lengths`, `frame`,
`symbols`, `written`, `tokens`, `prediction`, `state (h, c)`, `step`,
`max_steps`, `slot_limit`, `flag`, plus a pinned host mirror of `written`. One
D2H remains after the replay to slice variable-length hypotheses — the eager path
pays the same one.

Three details are load-bearing for bit-exactness, all found by differential
testing:

1. **Head layout.** `gather_head()` returns a *transposed view*. cuBLAS resolves
   a transposed operand by a different GEMM path that rounds differently, so the
   buffer stores the pre-transpose layout and the body transposes it. Storing it
   pre-transposed changed one token in a 240-token lane at batch 32.
2. **The slot clamp uses the true frame count**, not the padded buffer width —
   see §5.
3. **Capture keyed on batch size**, per above.

Four CUDA-13 API differences from NeMo's CUDA-12 `cuda_python_utils.py`:
`cuda.bindings.{driver,runtime}` module paths; `cuGraphConditionalHandleCreate`
takes a context argument; `cuGraphAddNode` takes `dependencyData`; and
`cudaStreamSetCaptureDependencies` moved under
`cudaStreamUpdateCaptureDependenciesFlags`.

## 5. Correctness validation

**23/23 tests pass**, plus the existing 43-test IndicConformer suite unchanged.

Every OLD-vs-NEW case asserts `torch.equal` on every lane's global ids:
batches 1/4/8/16/32; ragged lengths in one batch; mixed languages in one batch;
blank-heavy and emission-heavy regimes; `max_symbols` ∈ {1, 2, 10}; lanes
finishing at different times; all-empty; single frame; graph recapture across
growing and shrinking shapes; repeated replay. The suite also adds the first
coverage of the *eager* decoder, which previously had none.

### A latent bug found in the existing eager decoder

When a lane emits its full `frames * max_symbols` budget, `written` reaches
`capacity` and `slot = written.clamp(max=capacity - 1)` aims at the last
**committed** slot. Subsequent steps overwrite a token that is inside the
returned range. The comment at `indic_conformer_rnnt.py:203-206` argues the
unconditional write is harmless because a non-emitting lane "only dirties the
slot it has not claimed yet" — which holds until the buffer is full.

This is pre-existing and unrelated to this change. It is reachable only when a
lane emits `max_symbols` on *every* frame, so it is unlikely on real audio. It is
**reproduced deliberately** here (via a runtime `slot_limit`) because the
contract is bit-identical output; fixing it in one path only would make the two
disagree. It should be fixed in both paths as a separate change with its own eval.

## 6. OLD vs NEW benchmark

`benchmark_indic_conformer_rnnt.py`, 300 encoder frames (~24 s of audio),
realistic 1.24 tokens/frame emission rate, RTX 4090.

| batch | eager ms | graph ms | speedup | CPU self ms | launch API calls | token ids |
|---|---|---|---|---|---|---|
| 1 | 104.37 | **23.93** | 4.36× | 140.7 → **26.2** | 13,725 → **36** | identical |
| 4 | 194.67 | **47.89** | 4.06× | 263.7 → **52.9** | 25,780 → **35** | identical |
| 8 | 413.12 | **119.59** | 3.45× | 553.2 → **128.5** | 55,861 → **36** | identical |
| 16 | 382.31 | **113.53** | 3.37× | 507.9 → **122.4** | 50,503 → **36** | identical |
| 32 | 277.55 | **82.37** | 3.37× | 377.3 → **88.5** | 36,402 → **35** | identical |

Latency is not monotonic in batch because each row uses a different seed and so a
different emission count (batch 8 emits 3.98 tokens/frame ≈ 1495 steps; batch 32
emits 1.97 ≈ 892 steps). Speedup per unit work is stable at 3.4–4.4×.

## 7. Profiling comparison

The mechanism is confirmed, not just the wall clock:

- **Launch API calls per decode: ~38 per *step* → ~36 for the *entire decode***,
  independent of batch size and step count. This is the paper's claim reproduced.
- **CPU self time drops 4–5×** and now tracks measured latency closely, which is
  what you expect once the host stops being the bottleneck.
- Peak memory rises modestly, from the padded static buffers: 95→105 MiB at
  batch 1, 178→237 MiB at batch 32.

**What could not be measured, and why.** CUPTI does not attribute work executed
inside a conditional node's body subgraph: at batch 1 the profiler reports
0.2 ms of device time against a 24 ms measured decode. Consequently the
profiler's device-time and GPU-idle columns are **not comparable between the two
paths**, and no "GPU utilization went from X% to Y%" claim is made here. Whole-device
`nvidia-smi` sampling was also unusable on this host, which runs ~8 unrelated GPU
processes belonging to other services.

The honest summary of the utilization question: launch count and CPU time — the
two things that *cause* the idle gaps — improved by 3 orders of magnitude and
4–5× respectively. The idle time itself was not directly measured.

## 8. Limitations and the integration blocker

### Blocker: engine crash on repeated capture inside the vLLM server

The graph decoder is **correct but not yet stable inside the vLLM engine
process**. With `VLLM_INDIC_RNNT_CUDA_GRAPH=1`:

- a single request transcribes correctly;
- instrumented logging confirms the decode itself is right — sensible per-lane
  token counts (`counts=[25, 104, 69]` for `lengths=[72, 205, 170]`);
- after **3–4 decodes that each trigger a new capture** (a new batch size, or a
  frame count exceeding the cached bucket), `EngineCore` dies with
  `cudaErrorIllegalAddress`.

Once the engine is dead, vLLM's fault tolerance returns HTTP 200 with **empty
transcripts**, and a benchmark that only checks status codes reads this as a
spectacular speedup. It is not: it is measuring failed requests. Any future
e2e run of this path must compare transcript text, not just latency.

Using one shared `torch.cuda.graph_pool_handle()` across all captures, and
retaining superseded graphs rather than freeing them, made the failure much
later but did not eliminate it. The remaining trigger is **capture happening
while the engine is live**.

The likely fix, not implemented here: **pre-capture a fixed set of
(batch, frame-bucket) shapes during model warmup and never capture during
serving**, falling back to the eager decoder for any shape not pre-captured.
That removes mid-serving capture, which is the operation that fails.

### Other limitations

- **Profiling the graph path is fragile.** Capturing a conditional-node graph in
  a process where CUPTI has already been initialised, then replaying under
  `torch.profiler`, reliably produces an illegal memory access. Capture before
  any profiling works. The benchmark therefore isolates every `(mode, batch)`
  pair in its own subprocess.
- **Capture-stability requirements**: the body subgraph must be captured on a
  long-lived stream (a per-capture `torch.cuda.Stream()` is collected and its
  handle recycled, after which cuDNN rejects the LSTM with
  `CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH`), and `gc.collect()` is required
  before `capture_begin` so no discarded `CUDAGraph` finalises mid-capture.
- **Requires** CUDA driver ≥ 12.4, `cuda-python`, NVRTC-visible CUDA headers, and
  a PyTorch exposing `CUDAGraph.raw_cuda_graph`. `conditional_nodes_supported()`
  gates all of it; the eager decoder runs whenever any condition fails.
- **CPU inputs** always take the eager path.

### E2E measurements

An eager-path e2e baseline was captured on 64 FLEURS ne_np clips at concurrency
8: **rtfx 388.2**, wall 1.897 s, mean 232.9 ms, p50 215.1 ms, p99 467.6 ms, 64/64
non-empty transcripts, output verified as correct Nepali. **No valid graph-path
e2e number exists**, because of the blocker above. Prefill, engine-step counts
and scheduler overhead were likewise not measured for the graph path.

## 9. Should it become the default?

**No — not yet.** It must stay `VLLM_INDIC_RNNT_CUDA_GRAPH=0`.

The decoder-level case is strong: 3.4–4.4× on the component that was 67–69% of
prefill, bit-identical output, 23 tests. But an optimisation that kills the
engine after a handful of requests cannot ship on by default, and the failure
mode is the worst kind — silent empty transcripts rather than a loud error.

Recommended sequence: implement warmup pre-capture (§8), re-run the e2e
comparison **with transcript equality as a gate**, and revisit the default then.

## 10. Further optimisation opportunities found

1. **Fix the saturated-buffer token overwrite** (§5) in both paths.
2. **`sync_interval` is now dead weight on the eager path** for callers that
   never enable graphs — the periodic `active.any()` sync could be replaced by a
   cheaper device-side counter even without graphs.
3. **The joint's `baddbmm` gathers a `[batch, 257, 640]` head per lane.** For a
   single-language batch — the common case — all lanes share one head, and the
   batched matmul could collapse to a plain GEMM.
4. **Encoder projection is already hoisted, but the prediction projection is
   not**: `prediction_proj(prediction)` runs every step on a vector that only
   changes on emission. On blank-heavy audio that is a recomputation.
5. **A single fused step kernel.** Even inside the graph the body is ~36
   operations; the joint, argmax and mask updates are elementwise-cheap and
   fusible, which would cut the device-side critical path the graph exposes.
