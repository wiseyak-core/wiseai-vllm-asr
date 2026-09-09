# GPU-resident greedy RNN-T decoding for IndicConformer

## Why

`RNNTGreedyDecoder.decode` drives its loop from Python. Each step launches
roughly thirty kernels — a gather, the joint's `baddbmm`, an `argmax`, several
`where`s, an embedding lookup and a two-layer cuDNN LSTM step — and every one of
them does microscopic work at the batch sizes this model serves. Profiling at
batch 8 measured **145.6 ms self CPU against 50.3 ms self CUDA**, GPU
utilization of 35–53%, and RNN-T greedy decode taking 67–69% of prefill. The
loop is host-launch bound.

`sync_interval=8` already amortises the `active.any()` device sync, so what is
left is not synchronisation but launch overhead: the GPU finishes each step long
before the host has queued the next.

This is precisely the problem addressed by Galvez, Bataev, Xu and Kaldewey,
*"Speed of Light Exact Greedy Decoding for RNN-T Speech Recognition Models on
GPU"* (Interspeech 2024, arXiv:2406.03791), which reports current RNN-T decoders
leaving the GPU idle 80% of the time. The fix is to stop launching the step
kernel-by-kernel: capture the step **once** as a CUDA graph and replay it.

An earlier version of this path put the whole loop on the device with a
`CU_GRAPH_COND_TYPE_WHILE` conditional node. It worked and was bit-exact, but it
required an NVRTC-compiled predicate kernel, `cuda.bindings` driver calls, a
side capture stream, a private `torch._C._cuda_beginAllocateCurrentStreamToPool`
registration and CUDA >= 12.4 — and, because the body was assembled behind
torch's back, an entire class of memory-lifetime bugs
(`docs/indic_conformer_rnnt_graph_lifecycle.md`). Measured against it, the plain
per-step graph below is within noise (3.4-4.7x vs 3.4-4.5x), so all of that
machinery was removed. This is also NeMo's own documented mode when conditional
nodes are unavailable, and matches how the rest of vLLM drives multi-step graph
work (`vllm/v1/spec_decode/llm_base_proposer.py`,
`vllm/v1/worker/encoder_cudagraph.py`).

## What changes

Nothing about the algorithm. The decode step keeps its exact arithmetic; only
the entity driving the loop changes, from the Python interpreter to the GPU.

```
before                                  after
------                                  -----
for step in range(max_steps):           for step in range(max_steps):
    host launches ~30 kernels               host launches 1 graph replay
    every 8 steps: D2H sync                 every 8 steps: D2H sync of `flag`
```

At 300 frames this takes the host from 13,725 launch API calls to 485.
The loop still lives in Python; what it launches is one node instead of thirty.

## The replay loop

`_body()` is captured as an ordinary `torch.cuda.CUDAGraph` on torch's own
capture stream, into a memory pool private to the graph manager. There is no
conditional node, no side stream and no driver-API work: torch owns every block
the body allocates (the cuDNN LSTM outputs) for the life of the graph.

`_body` computes the termination predicate into `flag` as its last act, so
polling it is a read rather than extra work:

```python
for step in range(max_steps):
    state.graph.replay()
    if step % sync_interval == sync_interval - 1:
        state.flag_host.copy_(state.flag, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        if int(state.flag_host[0]) == 0:
            break
```

`sync_interval` is the decoder's existing one (default 8) — the same knob that
already amortises the eager path's `active.any()` sync. Measured at 300 frames
it is worth about 3% across {4, 8, 16, 32}, so the default stands.

### Why over-replaying is safe

The loop only tests `flag` every `sync_interval` steps, so a decode runs up to
`sync_interval - 1` steps past the point where the last lane finished, and it is
bounded by `max_steps` rather than by the flag alone. Those extra steps are
provably no-ops: with no lane active `emit` is false everywhere, so `written`,
`frame`, `symbols`, `prediction` and `state` are all unchanged, and the
unconditional token write lands in the not-yet-committed slot at
`min(written, slot_limit)`. This is the same argument that makes the eager
path's own `sync_interval` overshoot harmless, and it is pinned by
`test_replaying_past_completion_does_not_corrupt_output`.

## Static buffers

Everything the body touches must live at a fixed address across replays.

| Buffer | Shape | Role |
| --- | --- | --- |
| `projected` | `[B, F', joint]` | encoder frames, projected outside the graph |
| `head_weight` | `[B, local, joint]` | per-lane head, **pre-transpose layout** |
| `head_bias` | `[B, 1, local]` | per-lane bias |
| `lengths` | `[B]` | per-lane valid frame count |
| `frame`, `symbols`, `written` | `[B]` | per-lane pointers and counters |
| `tokens` | `[B, F' * max_symbols]` | emitted local ids |
| `prediction`, `state (h, c)` | `[B, pred]`, `[L, B, pred]` | LSTM state |
| `step`, `max_steps`, `slot_limit` | scalar | loop bounds |
| `flag` | `[1]` | termination predicate, polled from the host |

Loop-invariant work stays **outside** the graph and is shared with the eager
path verbatim: the encoder projection, `gather_head()`, and the `blank_as_pad`
priming step. After the loop one further D2H reads `written` so the
variable-length hypotheses can be sliced — the eager path pays the same one.

## Three things that are load-bearing for bit-exactness

These were all found by differential testing against the eager decoder, and each
one silently changed a token before it was fixed.

**1. The head must keep `gather_head`'s layout.** `gather_head` returns
`head_weight[language_index].transpose(1, 2)` — a non-contiguous view. cuBLAS
resolves a transposed operand with a different GEMM path than a contiguous one,
and the two round differently. Storing the buffer already-transposed changed one
token in a 240-token lane at batch 32. The buffer therefore holds the
pre-transpose layout and the body transposes it, exactly as the eager path does.

**2. The slot clamp is bounded by the true frame count, not the buffer width.**
The frame dimension is padded to a bucket so modest length variation reuses a
capture. Padding is numerically inert for the gather — but the eager decoder's
`slot = written.clamp(max=capacity - 1)` uses `capacity = num_frames *
max_symbols` computed from the *real* frame count. Once a lane saturates that
budget, eager keeps writing into the final slot and overwrites an
already-committed token. That is a latent bug in the eager decoder (see
below), but the contract here is bit-identical output, so it is reproduced by
making the clamp bound a runtime buffer (`slot_limit`) rather than the padded
width.

**3. The capture is keyed on batch size.** cuBLAS and cuDNN select kernels by
shape. Capturing at a padded batch and masking would let the graph pick a
different algorithm than eager runs at the true batch, breaking bit-exactness on
near-ties. Only the frame dimension is padded, because frames feed a gather
index and never an accumulation.

### A latent bug in the eager decoder

When a lane emits its full `frames * max_symbols` budget, `written` reaches
`capacity` and `written.clamp(max=capacity - 1)` aims at the last *committed*
slot. Subsequent steps overwrite a token that is inside the returned range. The
comment at `indic_conformer_rnnt.py:203-206` argues the unconditional write is
harmless because a non-emitting lane "only dirties the slot it has not claimed
yet" — which holds until the buffer is full.

This is reachable only when a lane emits `max_symbols` on *every* frame, so it
is unlikely on real audio, but it is not impossible. It is preserved here rather
than fixed, because fixing it in the new path only would make the two paths
disagree. It should be fixed in both, as a separate change with its own
evaluation.

## Synchronisation

The eager loop tests `bool(active.any())` every `sync_interval` steps, each test
a device sync over a batch-wide reduction launched from the host. The graph path
keeps the same cadence but the predicate is already computed on device by the
body, so the poll is a 8-byte D2H copy of `flag` and nothing more. Termination
is therefore identical to eager's, including the overshoot — see above.

## Fallback

The eager decoder remains the default and the reference. The graph path is opted
into with `VLLM_INDIC_RNNT_CUDA_GRAPH=1` and falls back silently when the input
is on CPU, when CUDA is unavailable, and — per shape — whenever capture fails or
the shape was never pre-captured. There is no CUDA-version floor and no optional
dependency: the path needs only `torch.cuda.CUDAGraph`.

Capture happens once at warmup, in `precapture_graphs`, after which the manager
is sealed. A shape with no captured graph decodes eagerly rather than capturing
on the serving path.

## Environment notes

Two capture hazards, both handled in `_GraphState.capture()`:

- The three warmup `_body()` calls and the capture itself must run on the **same**
  stream. cuDNN binds its handle to the stream in use, and a mismatch trips
  `CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH` once several graphs have been captured
  in one process. `capture()` therefore resolves `current_stream()` once, *before*
  the warmup, and passes that same stream to `torch.cuda.graph()`. Resolving it at
  the capture line instead would reintroduce the mismatch, because
  `current_stream()` sets the process stream as a side effect.
- A discarded `CUDAGraph` finalising mid-capture calls back into CUDA and
  invalidates the capture in progress (`cudaErrorStreamCaptureInvalidated`).
  `gc.collect()` before capture keeps destructors out of the window.

The stream comes from `vllm.utils.torch_utils.current_stream()`, not
`torch.cuda.current_stream()`. The vLLM helper guarantees a non-default stream —
it creates a dedicated per-process one if none is set, precisely because the
default stream cannot be captured on — which is what makes
`stream=current_stream()` safe here as it is in
`vllm/v1/worker/encoder_cudagraph.py` and `vllm/v1/worker/gpu/cudagraph_utils.py`.
It also returns the same stream on every call, satisfying torch's request that
captures sharing a memory pool share a stream; all graphs here share the manager's
pool.

Warmup and capture both run under `torch.inference_mode()`, matching
`encoder_cudagraph.py`. `decode()` stays `@torch.no_grad()`: the loop-invariant
work it runs outside the graph is shared verbatim with the eager path, which is
itself `@torch.no_grad()`.

## Two deliberate divergences from vLLM's graph precedents

Both are decisions, not oversights.

**The `sync_interval` poll stays.** vLLM's speculative-decoding drafter
(`vllm/v1/spec_decode/llm_base_proposer.py`) is deliberately zero-H↔D inside its
loop — it even invalidates CPU-side shadows to avoid a sync — because its trip
count is fixed at `num_speculative_tokens`. RNN-T's trip count is data-dependent,
and a data-dependent loop cannot terminate without reading device state.
Eliminating the poll would mean always running `max_steps` replays: measured 3300
versus ~450 at 300 frames. The poll is amortised instead, on the cadence the eager
decoder already used.

**No zero-and-slice-copy padding.** The encoder graph manager's
`_copy_padded_buffer` zeroes a buffer before slice-copying into it, because it pads
a *batch* dimension whose stale rows the model would otherwise read. This path pads
a *frame* dimension that `frame_limit` provably clamps away — see "Three things
that are load-bearing for bit-exactness" above, and
`test_gather_clamp_bound_tracks_the_true_frame_count`. The intent of the pattern is
met by the clamp, and adding the memset would cost the widest one on the serving
path (`tokens` is `[B, F' * max_symbols]` int64) for no correctness gain.
