# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Greedy RNN-T decoding with one CUDA-graph-captured step per replay.

The eager decoder in `indic_conformer_rnnt.py` drives its loop from Python, so
every step pays ~30 kernel launches for microscopic work. At the batch sizes
this model serves the loop is host-launch bound, not compute bound.

This module captures a single decode step as an ordinary `torch.cuda.CUDAGraph`
and replays it from a host loop, collapsing those ~30 launches into one. The
loop predicate is computed on device into `flag` and polled every
`sync_interval` replays, so the host sync is amortised rather than paid per
step — the same trick the eager decoder already uses, and the same shape as
vLLM's multi-step drafter (`vllm/v1/spec_decode/llm_base_proposer.py`) and
encoder graph manager (`vllm/v1/worker/encoder_cudagraph.py`). It is also
NeMo's documented mode when conditional nodes are unavailable.

The body is a transcription of the eager step with no arithmetic changes, which
is what makes the output bit-identical rather than merely equivalent. Loop-
invariant work (encoder projection, head gather, the `blank_as_pad` priming
step) stays outside the graph and is shared verbatim with the eager path.
"""

import gc
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.torch_utils import current_stream

if TYPE_CHECKING:
    from vllm.model_executor.models.indic_conformer_rnnt import RNNTGreedyDecoder

logger = init_logger(__name__)

# Re-exported: callers treat this module as the entry point to the graph path.
__all__ = [
    "CudaGraphRNNTDecoder",
    "CudaGraphRNNTManager",
    "RNNTGraphCaptureError",
]


class RNNTGraphCaptureError(RuntimeError):
    """Raised when a decode-step graph cannot be captured, or capture is closed."""


def _frame_capacity(num_frames: int) -> int:
    """Round frames up so modest length variation reuses a captured graph."""
    return max(128, -(-num_frames // 128) * 128)


class _GraphState:
    """One captured graph plus the static buffers its body reads and writes.

    A capture is keyed on batch size because the joint's `baddbmm` and the
    prediction LSTM select kernels by shape: capturing at a padded batch could
    pick a different cuBLAS/cuDNN algorithm than the eager path runs at the
    true batch, which would break bit-exactness. The frame dimension is padded
    instead, because frames only feed a gather index and never change numerics.
    """

    graph: torch.cuda.CUDAGraph | None

    def __init__(
        self,
        decoder: "RNNTGreedyDecoder",
        batch: int,
        frames: int,
        device: torch.device,
    ) -> None:
        self.batch = batch
        self.frames = _frame_capacity(frames)
        self.device = device
        # Resolved once. `torch.device("cuda")` carries no index, and the body
        # stream is keyed on the *current* device, so deriving this twice from
        # different places is how the two silently disagree.
        self.device_index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        self.capacity = self.frames * decoder.max_symbols

        joint_hidden = decoder.joint.encoder_proj.out_features
        pred_hidden = decoder.prediction.lstm.hidden_size
        layers = decoder.prediction.lstm.num_layers
        num_local = decoder.block_size + 1
        opts = {"device": device}

        self.projected = torch.zeros(batch, self.frames, joint_hidden, **opts)
        # Held in `gather_head`'s pre-transpose layout and transposed in the
        # body. cuBLAS resolves a transposed operand with a different GEMM
        # path than a contiguous one, and the two round differently: storing
        # this already-transposed loses bit-exactness on near-ties.
        self.head_weight = torch.zeros(batch, num_local, joint_hidden, **opts)
        self.head_bias = torch.zeros(batch, 1, num_local, **opts)
        self.lengths = torch.zeros(batch, dtype=torch.long, **opts)
        self.frame = torch.zeros(batch, dtype=torch.long, **opts)
        self.symbols = torch.zeros(batch, dtype=torch.long, **opts)
        self.written = torch.zeros(batch, dtype=torch.long, **opts)
        self.tokens = torch.zeros(batch, self.capacity, dtype=torch.long, **opts)
        self.prediction = torch.zeros(batch, pred_hidden, **opts)
        self.state = (
            torch.zeros(layers, batch, pred_hidden, **opts),
            torch.zeros(layers, batch, pred_hidden, **opts),
        )
        # The eager decoder's slot clamp is bounded by a capacity derived from
        # the *true* frame count, so it must be a runtime value here rather
        # than this buffer's padded width. See `decode` for why it matters.
        self.slot_limit = torch.zeros((), dtype=torch.long, **opts)
        # Likewise the gather clamp: eager bounds it by the true frame count,
        # not the padded width. A finished lane keeps gathering its clamped
        # frame, and a wider clamp reads a different row and so a different
        # `best` — invisible until a saturated buffer writes that `best` over an
        # already-committed token. Pre-captured buckets are much wider than the
        # utterance, so this has to be a runtime value.
        self.frame_limit = torch.zeros((), dtype=torch.long, **opts)
        self.step = torch.zeros((), dtype=torch.long, **opts)
        self.max_steps = torch.zeros((), dtype=torch.long, **opts)
        self.flag = torch.ones(1, dtype=torch.long, **opts)
        self.lane = torch.arange(batch, **opts)

        self.written_host = torch.zeros(batch, dtype=torch.long).pin_memory()
        # The loop predicate, read back once every `sync_interval` replays.
        self.flag_host = torch.zeros(1, dtype=torch.long).pin_memory()

        # Scratch for every intermediate `_body` would otherwise allocate. Keeps
        # the step's allocator traffic at zero, so a replay costs one launch of
        # fixed work rather than a walk through the caching allocator.
        bools = {"dtype": torch.bool, **opts}
        longs = {"dtype": torch.long, **opts}
        self._active = torch.zeros(batch, **bools)
        self._not_emit = torch.zeros(batch, **bools)
        self._is_symbol = torch.zeros(batch, **bools)
        self._under_limit = torch.zeros(batch, **bools)
        self._emit = torch.zeros(batch, **bools)
        self._still = torch.zeros(batch, **bools)
        self._any_active = torch.zeros((), **bools)
        self._under_steps = torch.zeros((), **bools)
        self._clamped_frame = torch.zeros(batch, **longs)
        self._flat_index = torch.zeros(batch, **longs)
        self._delta = torch.zeros(batch, **longs)
        self._slot = torch.zeros(batch, **longs)
        self._next_symbols = torch.zeros(batch, **longs)
        self._no_symbols = torch.zeros(batch, **longs)
        self._best = torch.zeros(batch, **longs)
        self._current = torch.zeros(batch, joint_hidden, **opts)
        self._joint_projected = torch.zeros(batch, joint_hidden, **opts)
        self._joint_active = torch.zeros(batch, joint_hidden, **opts)
        self._logits = torch.zeros(batch, 1, num_local, **opts)
        self._embedded = torch.zeros(batch, 1, pred_hidden, **opts)
        # `projected` indexed as one flat row per (lane, frame), so the gather is
        # an `index_select` with an `out=` rather than advanced indexing, which
        # has no out-of-place-free form.
        self._projected_flat = self.projected.view(batch * self.frames, joint_hidden)
        self._lane_offset = self.lane * self.frames

        self._decoder = decoder
        self.graph = None

    def _body(self) -> None:
        """One decode step, in place. Mirrors the eager loop body exactly.

        Every operation writes into a buffer allocated in `__init__`. The ops and
        their order are unchanged from the eager loop, so the results are
        bit-identical; only the destinations differ.
        """
        decoder = self._decoder
        torch.lt(self.frame, self.lengths, out=self._active)

        torch.clamp(self.frame, max=self.frame_limit, out=self._clamped_frame)
        torch.add(self._lane_offset, self._clamped_frame, out=self._flat_index)
        torch.index_select(self._projected_flat, 0, self._flat_index, out=self._current)
        logits = decoder.joint.forward_into(
            self._current,
            self.prediction,
            (self.head_weight.transpose(1, 2), self.head_bias),
            self._joint_projected,
            self._joint_active,
            self._logits,
        )
        torch.argmax(logits, dim=-1, out=self._best)

        torch.ne(self._best, decoder.local_blank_id, out=self._is_symbol)
        torch.lt(self.symbols, decoder.max_symbols, out=self._under_limit)
        torch.logical_and(self._active, self._is_symbol, out=self._emit)
        self._emit.logical_and_(self._under_limit)

        torch.minimum(self.written, self.slot_limit, out=self._slot)
        self.tokens.index_put_((self.lane, self._slot), self._best)
        self._delta.copy_(self._emit)
        self.written.add_(self._delta)

        torch.logical_not(self._emit, out=self._not_emit)
        self._not_emit.logical_and_(self._active)
        self._delta.copy_(self._not_emit)
        self.frame.add_(self._delta)
        torch.add(self.symbols, 1, out=self._next_symbols)
        torch.where(self._emit, self._next_symbols, self._no_symbols, out=self.symbols)

        next_prediction, next_state = self._predict()
        keep = self._emit.unsqueeze(-1)
        # `out=` aliases the false-branch input. The overlap is exact and
        # same-layout, so TensorIterator reads each element before writing it;
        # verified bit-identical against the scratch-buffer form. This removes
        # three kernels and three buffers from the hottest loop in the module.
        torch.where(keep, next_prediction, self.prediction, out=self.prediction)
        for index in (0, 1):
            torch.where(
                keep.unsqueeze(0),
                next_state[index],
                self.state[index],
                out=self.state[index],
            )

        # Replaces the eager path's periodic `bool(active.any())` host sync: the
        # same predicate, evaluated on device and consumed by the WHILE node.
        self.step.add_(1)
        torch.lt(self.frame, self.lengths, out=self._still)
        torch.any(self._still, out=self._any_active)
        torch.lt(self.step, self.max_steps, out=self._under_steps)
        self._any_active.logical_and_(self._under_steps)
        self.flag.copy_(self._any_active)

    def _predict(self) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """`RNNTPredictionNetwork.forward` with the embedding gather hoisted.

        The embedding is an `index_select` into a static buffer. The LSTM is left
        exactly as the eager path runs it — a different implementation would not
        be bit-identical — so its three outputs are still allocated by cuDNN.
        Under an ordinary capture those allocations land in the graph's own pool
        and torch keeps them alive for as long as the graph is, so nothing here
        has to hold a reference to them.
        """
        prediction = self._decoder.prediction
        torch.index_select(
            prediction.embedding.weight, 0, self._best, out=self._embedded[:, 0]
        )
        output, state = prediction.lstm(self._embedded, self.state)
        return output.squeeze(1), state

    def capture(self, pool: Any | None = None) -> None:
        """Warm up, then capture one decode step as an ordinary CUDA graph.

        Args:
            pool: Graph memory pool handle. Everything the body allocates —
                the cuDNN LSTM outputs — lands here and is owned by torch for
                the life of the graph.

        Raises:
            RNNTGraphCaptureError: If the capture device does not match the
                device this state was built for.
        """
        if pool is None:
            pool = current_platform.graph_pool_handle()
        # The static buffers were allocated on this state's device. Capturing
        # from a different current device would build a graph against the wrong
        # context, so fail rather than proceed.
        if torch.cuda.current_device() != self.device_index:
            raise RNNTGraphCaptureError(
                f"rnnt-graph: state built for device {self.device_index} but "
                f"capture ran on device {torch.cuda.current_device()}"
            )
        # vLLM's tracked accessor, matching `encoder_cudagraph.py` — but it only
        # guarantees a non-default stream when it is the one lazily creating it.
        # Pre-capture runs from `warmup_encoder_graphs()`, where the stream is
        # already set and can be the default one, which cannot be captured on:
        # passing it unconditionally failed every capture in serving and silently
        # dropped the whole path to eager. Fall back to torch's own side stream,
        # which is what `stream=None` selects.
        stream = current_stream()
        if (
            stream.cuda_stream
            == torch.cuda.default_stream(self.device_index).cuda_stream
        ):
            stream = None

        self.frame_limit.fill_(self.frames - 1)
        with torch.inference_mode():
            for _ in range(3):
                self._body()
        torch.cuda.synchronize()
        self.reset()

        # A discarded CUDAGraph finalising mid-capture calls back into CUDA and
        # invalidates the capture in progress. Collect first so no destructor
        # can fire between capture_begin and capture_end.
        gc.collect()

        graph = torch.cuda.CUDAGraph()
        # Every graph here shares the manager's pool, and torch asks that captures
        # sharing a pool also share a stream. Both branches above are stable for
        # the life of the process, so that holds either way.
        with (
            torch.inference_mode(),
            torch.cuda.graph(graph, pool=pool, stream=stream),
        ):
            self._body()
        self.graph = graph

    def memory_bytes(self) -> int:
        """Bytes held by this graph, for the pre-capture budget.

        Enumerated from `__dict__` rather than a hand-listed tuple: the previous
        list had already drifted, silently under-reporting `lane`, `flag`, the
        scalar limits and `_lane_offset`.
        """
        seen: set[int] = set()
        total = 0
        for value in list(self.__dict__.values()):
            for tensor in value if isinstance(value, tuple) else (value,):
                if not isinstance(tensor, torch.Tensor) or not tensor.is_cuda:
                    continue
                storage = tensor.untyped_storage()
                if storage.data_ptr() in seen:
                    continue
                seen.add(storage.data_ptr())
                total += storage.nbytes()
        return total

    def reset(self) -> None:
        self.frame.zero_()
        self.symbols.zero_()
        self.written.zero_()
        # `tokens` is deliberately not cleared: `decode` returns only
        # `tokens[i, :written[i]]`, and every one of those slots is written by a
        # committed emit before it is read. Zeroing it is the single widest
        # memset on the serving path.
        self.step.zero_()


class CudaGraphRNNTManager:
    """Owns every captured graph and everything a replay depends on.

    Capture happens once, in a burst, before the server accepts requests, and
    the manager is then sealed. Each capture claims a memory pool for the life of
    the process and is expensive and disruptive to a live stream, so the serving
    path only ever looks a graph up, and an uncaptured shape decodes eagerly.

    So ownership here is explicit rather than incidental. The manager holds, for
    the life of the process, every `_GraphState` — and therefore every static
    buffer, whose addresses are baked into the captured graph — and the graph
    memory pool. Nothing is ever released.

    The graph pool is private to this manager rather than
    `current_platform.get_global_graph_pool()`. A shared pool is released when
    any graph using it is reset, and the safety of this path rests on nothing
    here ever being released. The isolation is deliberate.
    """

    def __init__(self, decoder: "RNNTGreedyDecoder") -> None:
        self._decoder = decoder
        self._states: dict[tuple[int, int], _GraphState] = {}
        self._pool = None
        self._sealed = False

    @staticmethod
    def _key(batch: int, device: torch.device) -> tuple[int, int]:
        return (batch, device.index if device.index is not None else 0)

    @property
    def sealed(self) -> bool:
        return self._sealed

    @property
    def num_graphs(self) -> int:
        return len(self._states)

    def memory_bytes(self) -> int:
        return sum(state.memory_bytes() for state in self._states.values())

    def precapture(
        self,
        shapes: Iterable[tuple[int, int]],
        device: torch.device,
        memory_budget_bytes: int | None = None,
    ) -> int:
        """Capture one graph per `(batch, frames)`, largest batch first.

        Args:
            shapes: `(batch_size, frame_count)` pairs. Frames are rounded up to
                a bucket by `_frame_capacity`.
            device: The device to capture on.
            memory_budget_bytes: Stop capturing once the static buffers would
                exceed this. Shapes left uncaptured fall back to the eager
                decoder rather than failing.

        Returns:
            The number of graphs captured.

        Raises:
            RNNTGraphCaptureError: If the manager is already sealed.
        """
        if self._sealed:
            raise RNNTGraphCaptureError(
                "RNN-T graph capture attempted after warmup. Capture claims a "
                "memory pool for the life of the process and is not safe to run "
                "between requests; all shapes must be pre-captured."
            )

        if self._pool is None:
            self._pool = current_platform.graph_pool_handle()

        wanted: dict[tuple[int, int], int] = {}
        for batch, frames in shapes:
            key = self._key(batch, device)
            wanted[key] = max(wanted.get(key, 0), _frame_capacity(int(frames)))

        used = self.memory_bytes()
        captured = 0
        # Smallest batch first. A graph's static buffers scale with the batch,
        # while the speedup runs the other way — the launch overhead the graph
        # removes is per step, so a small batch, which does the least device
        # work per step, gains the most. Ascending order therefore buys the most
        # covered shapes per byte, and covers the sizes a scheduler group
        # actually lands on most often.
        for key, frames in sorted(wanted.items()):
            batch = key[0]
            if key in self._states and frames <= self._states[key].frames:
                continue
            state = _GraphState(self._decoder, batch, frames, device)
            cost = state.memory_bytes()
            if memory_budget_bytes is not None and used + cost > memory_budget_bytes:
                logger.warning(
                    "rnnt-graph: skipping batch=%d frames=%d, %.1f MiB would "
                    "exceed the %.1f MiB budget; this shape uses the eager "
                    "decoder",
                    batch,
                    frames,
                    cost / 2**20,
                    memory_budget_bytes / 2**20,
                )
                continue
            try:
                state.capture(pool=self._pool)
            # `RNNTGraphCaptureError` is a `RuntimeError`, as is anything torch
            # raises for a refused capture or an OOM during it.
            except RuntimeError:
                # An environment that cannot capture must decode eagerly, not
                # take the engine down at startup. A refused capture is a reason
                # to do without the optimisation — never a reason to refuse to
                # serve.
                logger.warning(
                    "rnnt-graph: capture failed for batch=%d frames=%d; this "
                    "shape uses the eager decoder",
                    batch,
                    frames,
                    exc_info=True,
                )
                continue
            self._states[key] = state
            used += cost
            captured += 1

        logger.info(
            "rnnt-graph: pre-captured %d graph(s) over %d shape(s), %.1f MiB",
            captured,
            len(self._states),
            used / 2**20,
        )
        return captured

    def seal(self) -> None:
        """Close the manager to further capture. Irreversible by design."""
        self._sealed = True

    def get(self, batch: int, frames: int, device: torch.device) -> _GraphState | None:
        """Look up a pre-captured graph. Never captures; `None` means eager."""
        state = self._states.get(self._key(batch, device))
        if state is None or frames > state.frames:
            return None
        return state


class CudaGraphRNNTDecoder:
    """Drop-in replacement for `RNNTGreedyDecoder.decode` on CUDA.

    Replays a pre-captured graph, or returns `None` for a shape that was not
    pre-captured so the caller runs the eager loop.
    """

    def __init__(
        self, decoder: "RNNTGreedyDecoder", manager: CudaGraphRNNTManager
    ) -> None:
        self._decoder = decoder
        self._manager = manager
        self._logged_misses: set[tuple[int, int]] = set()

    @torch.no_grad()
    def decode(
        self,
        encoder_output: torch.Tensor,
        lengths: torch.Tensor,
        language_index: torch.Tensor,
    ) -> list[torch.Tensor] | None:
        """Greedily decode a batch to global token ids on the device.

        Args:
            encoder_output: `[batch, frames, encoder_hidden]`.
            lengths: Valid frame count per lane, `[batch]`.
            language_index: Language index per lane, `[batch]`.

        Returns:
            One 1-D tensor of global token ids per lane, or `None` if this shape
            was not pre-captured and the caller should run the eager loop.
        """
        decoder = self._decoder
        batch, num_frames, _ = encoder_output.shape
        device = encoder_output.device

        state = self._manager.get(batch, num_frames, device)
        if state is None:
            miss = (batch, _frame_capacity(num_frames))
            if miss not in self._logged_misses:
                self._logged_misses.add(miss)
                logger.info(
                    "rnnt-graph: no pre-captured graph for batch=%d frames=%d; "
                    "using the eager decoder for this shape",
                    batch,
                    num_frames,
                )
            return None

        lengths = lengths.to(device)
        language_index = language_index.to(device)
        state.reset()

        # Loop-invariant work stays outside the graph, exactly as in the eager
        # path, so both paths run the identical kernels on identical shapes.
        projected = decoder.joint.encoder_proj(encoder_output)
        weight, bias = decoder.joint.gather_head(language_index)
        state.projected[:, :num_frames].copy_(projected)
        state.head_weight.copy_(weight.transpose(1, 2))
        state.head_bias.copy_(bias)
        state.lengths.copy_(lengths)

        # `blank_as_pad`: the priming step is fed the global blank and is run at
        # the true batch size, matching the eager path bit for bit.
        previous = torch.full(
            (batch,), decoder.global_blank_id, dtype=torch.long, device=device
        )
        prediction, hidden = decoder.prediction(previous, None)
        state.prediction.copy_(prediction)
        state.state[0].copy_(hidden[0])
        state.state[1].copy_(hidden[1])

        # Both bounds come from the true frame count, never the padded buffer
        # width. The slot clamp in particular is load-bearing: once a lane has
        # emitted its full `frames * max_symbols` budget the eager decoder
        # keeps writing into the final slot, overwriting an already-committed
        # token. That is reproduced here deliberately, because the contract is
        # bit-identical output rather than better output.
        state.slot_limit.fill_(int(num_frames) * decoder.max_symbols - 1)
        state.frame_limit.fill_(int(num_frames) - 1)
        max_steps = int(num_frames) * (1 + decoder.max_symbols)
        state.max_steps.fill_(max_steps)
        state.flag.copy_((state.frame < state.lengths).any().long().reshape(1))

        # One launch per step instead of ~30, with the termination test read
        # back every `sync_interval` steps rather than every step. Replaying
        # past the point where every lane has finished is harmless: `_body`
        # leaves `written` and `frame` alone once no lane is active, and its
        # token write lands in the uncommitted slot at `min(written, slot_limit)`.
        sync_interval = decoder.sync_interval
        # Hoisted: `torch.cuda.current_stream()` builds a new stream object on
        # every call, which is why vLLM keeps its own tracked accessor. This one
        # is read once per poll, inside the loop.
        stream = current_stream()
        for step in range(max_steps):
            state.graph.replay()
            if step % sync_interval == sync_interval - 1:
                state.flag_host.copy_(state.flag, non_blocking=True)
                stream.synchronize()
                if int(state.flag_host[0]) == 0:
                    break

        state.written_host.copy_(state.written, non_blocking=True)
        stream.synchronize()
        counts = state.written_host.tolist()
        if envs.VLLM_INDIC_RNNT_GRAPH_DEBUG:
            logger.warning(
                "rnnt-graph: batch=%d frames=%d cap=%d lengths=%s counts=%s "
                "flag=%s step=%s",
                batch,
                num_frames,
                state.frames,
                lengths.tolist(),
                counts,
                int(state.flag.item()),
                int(state.step.item()),
            )

        # Slice first: `tokens` is padded to the frame bucket, so offsetting it
        # whole materialises up to ~1.3 MiB to read a few rows out of it.
        used = max(counts) if counts else 0
        offsets = (language_index * decoder.block_size).unsqueeze(1)
        tokens = state.tokens[:, :used] + offsets
        return [tokens[i, : counts[i]] for i in range(batch)]
