# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RNN-T transducer and CTC decoding for IndicConformer.

Three properties of this checkpoint drive the implementation, and getting any
of them wrong produces fluent-looking but wrong text rather than an error:

* The joint has one `block_size + 1`-wide output head per language (256 local
  tokens plus a local blank), while the auxiliary CTC head is a single
  `22 * block_size + 1`-wide output with one shared blank. Local and global id
  spaces are therefore different and must be converted explicitly.
* NeMo's `blank_as_pad: true` means the prediction network's step-0 input is
  the embedding row of the *global* blank, not zeros.
* The prediction network is fed the **language-local** id. Feeding the global
  id instead yields fluent but stuttering output.
"""

import torch
from torch import nn

from vllm.logger import init_logger

logger = init_logger(__name__)


class RNNTPredictionNetwork(nn.Module):
    """Embedding + LSTM prediction network, shared across all languages."""

    def __init__(self, vocab_size: int, hidden_size: int, num_layers: int):
        super().__init__()
        # One extra row for `blank_as_pad`: the step-0 input and the padding row.
        self.embedding = nn.Embedding(vocab_size + 1, hidden_size)
        self.lstm = nn.LSTM(
            hidden_size, hidden_size, num_layers=num_layers, batch_first=True
        )

    def forward(
        self, tokens: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor] | None
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        embedded = self.embedding(tokens).unsqueeze(1)
        output, new_state = self.lstm(embedded, state)
        return output.squeeze(1), new_state


class RNNTJoint(nn.Module):
    """Joint network with one output head per language.

    The heads are held stacked rather than as a `ModuleList` so a batch may mix
    languages: each lane indexes its own head and the projection is a single
    batched matmul.
    """

    def __init__(
        self,
        encoder_hidden: int,
        pred_hidden: int,
        joint_hidden: int,
        num_local_tokens: int,
        num_languages: int,
    ):
        super().__init__()
        self.encoder_proj = nn.Linear(encoder_hidden, joint_hidden)
        self.prediction_proj = nn.Linear(pred_hidden, joint_hidden)
        self.head_weight = nn.Parameter(
            torch.empty(num_languages, num_local_tokens, joint_hidden)
        )
        self.head_bias = nn.Parameter(torch.empty(num_languages, num_local_tokens))

    def gather_head(
        self, language_index: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Materialise the per-lane output head once for a whole decode.

        A lane's language does not change mid-utterance, so this gather is
        loop-invariant. Left inside the step it copies `[batch, num_local,
        joint]` of weights every iteration — 5 MB per step at batch 8 — on a
        loop that is already host-bound.

        Returns:
            Weight transposed for `baddbmm` and bias shaped to broadcast.
        """
        return (
            self.head_weight[language_index].transpose(1, 2),
            self.head_bias[language_index].unsqueeze(1),
        )

    def forward(
        self,
        encoder_frame: torch.Tensor,
        prediction: torch.Tensor,
        head: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Score one frame against one prediction state for every lane.

        Args:
            encoder_frame: Already-projected encoder frame, `[batch, joint]`.
            prediction: Prediction network output, `[batch, pred]`.
            head: Per-lane output head from `gather_head`.

        Returns:
            Logits over the lane's local vocabulary, `[batch, num_local]`.
        """
        weight, bias = head
        joint = torch.relu(encoder_frame + self.prediction_proj(prediction))
        return torch.baddbmm(bias, joint.unsqueeze(1), weight).squeeze(1)

    def forward_into(
        self,
        encoder_frame: torch.Tensor,
        prediction: torch.Tensor,
        head: tuple[torch.Tensor, torch.Tensor],
        projected: torch.Tensor,
        joint: torch.Tensor,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        """`forward`, writing every intermediate into a caller-owned buffer.

        Kept beside `forward` because the two must stay in lockstep: this is the
        variant the CUDA-graph body calls, and a captured conditional-node body
        may not allocate. Same ops in the same order, so the results are
        bit-identical.

        Args:
            encoder_frame: Already-projected encoder frame, `[batch, joint]`.
            prediction: Prediction network output, `[batch, pred]`.
            head: Per-lane output head from `gather_head`.
            projected: Scratch for the prediction projection, `[batch, joint]`.
            joint: Scratch for the joint activation, `[batch, joint]`.
            logits: Destination, `[batch, 1, num_local]`.

        Returns:
            A `[batch, num_local]` view of `logits`.
        """
        weight, bias = head
        p = self.prediction_proj
        torch.addmm(p.bias, prediction, p.weight.t(), out=projected)
        torch.add(encoder_frame, projected, out=joint)
        torch.relu_(joint)
        torch.baddbmm(bias, joint.unsqueeze(1), weight, out=logits)
        return logits.squeeze(1)


class RNNTGreedyDecoder(nn.Module):
    """Batched greedy transducer decoding, following NeMo's `greedy_batch`.

    Every lane keeps its own frame pointer and per-frame symbol counter, so a
    batch of different-length utterances decodes in one pass.
    """

    def __init__(
        self,
        *,
        encoder_hidden: int,
        pred_hidden: int,
        joint_hidden: int,
        num_layers: int,
        block_size: int,
        num_languages: int,
        max_symbols: int,
        sync_interval: int = 8,
        use_cuda_graph: bool = False,
    ):
        super().__init__()
        self.block_size = block_size
        self.max_symbols = max_symbols
        self.num_languages = num_languages
        # The global vocabulary: one block per language, then the shared blank.
        self.global_blank_id = num_languages * block_size
        # Local id of the blank within a language head.
        self.local_blank_id = block_size
        # How often to test for "every lane finished". Each test is a device
        # sync, so it is amortised over several steps rather than paid per step.
        self.sync_interval = sync_interval
        # Opt-in GPU-resident loop. Populated by `precapture_graphs` at warmup;
        # until then, and for any shape not captured there, decoding is eager.
        self.use_cuda_graph = use_cuda_graph
        self._graph_manager = None
        self._graph_decoder = None

        self.prediction = RNNTPredictionNetwork(
            self.global_blank_id, pred_hidden, num_layers
        )
        self.joint = RNNTJoint(
            encoder_hidden=encoder_hidden,
            pred_hidden=pred_hidden,
            joint_hidden=joint_hidden,
            num_local_tokens=block_size + 1,
            num_languages=num_languages,
        )

    def precapture_graphs(
        self,
        shapes,
        device: torch.device,
        memory_budget_bytes: int | None = None,
    ) -> int:
        """Capture the RNN-T graphs for `shapes`, then seal the manager.

        Must be called during warmup, before the server accepts requests:
        capture claims a memory pool for the life of the process and is
        disruptive to a live stream.

        Args:
            shapes: `(batch_size, frame_count)` pairs to capture.
            device: The device to capture on.
            memory_budget_bytes: Cap on the static buffers; shapes beyond it
                fall back to the eager decoder.

        Returns:
            The number of graphs captured; 0 if the path is off or unsupported.
        """
        if not self.use_cuda_graph or device.type != "cuda":
            return 0

        if not torch.cuda.is_available():
            logger.info(
                "IndicConformer RNN-T CUDA graphs requested but CUDA is "
                "unavailable here; using the eager decoder."
            )
            self.use_cuda_graph = False
            return 0

        from vllm.model_executor.models.indic_conformer_rnnt_graph import (
            CudaGraphRNNTDecoder,
            CudaGraphRNNTManager,
        )

        manager = CudaGraphRNNTManager(self)
        captured = manager.precapture(shapes, device, memory_budget_bytes)
        manager.seal()
        if not captured:
            self.use_cuda_graph = False
            return 0
        self._graph_manager = manager
        self._graph_decoder = CudaGraphRNNTDecoder(self, manager)
        return captured

    def _maybe_graph_decoder(self, encoder_output: torch.Tensor):
        """Return the CUDA-graph decoder, or None to run the eager loop.

        Never constructs anything: the decoder exists only if `precapture_graphs`
        ran at warmup. Lazily capturing here is what crashed the engine.
        """
        if not self.use_cuda_graph or not encoder_output.is_cuda:
            return None
        return self._graph_decoder

    @torch.no_grad()
    def decode(
        self,
        encoder_output: torch.Tensor,
        lengths: torch.Tensor,
        language_index: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Greedily decode a batch to global token ids.

        Args:
            encoder_output: `[batch, frames, encoder_hidden]`.
            lengths: Valid frame count per lane, `[batch]`.
            language_index: Language index per lane, `[batch]`.

        Returns:
            One 1-D tensor of global token ids per lane.
        """
        graph_decoder = self._maybe_graph_decoder(encoder_output)
        if graph_decoder is not None:
            hypotheses = graph_decoder.decode(encoder_output, lengths, language_index)
            # `None` means this shape was not pre-captured. Fall through to the
            # eager loop rather than capturing one now.
            if hypotheses is not None:
                return hypotheses

        batch, num_frames, _ = encoder_output.shape
        device = encoder_output.device

        lengths = lengths.to(device)
        language_index = language_index.to(device)
        # Project every frame once rather than once per emitted symbol, and
        # gather each lane's output head once rather than once per step.
        projected = self.joint.encoder_proj(encoder_output)
        head = self.joint.gather_head(language_index)

        frame = torch.zeros(batch, dtype=torch.long, device=device)
        symbols = torch.zeros(batch, dtype=torch.long, device=device)
        # `blank_as_pad`: step 0 is fed the global blank's embedding row.
        previous = torch.full(
            (batch,), self.global_blank_id, dtype=torch.long, device=device
        )
        state: tuple[torch.Tensor, torch.Tensor] | None = None
        prediction, state = self.prediction(previous, state)

        # Upper bound on emissions: `max_symbols` per frame.
        capacity = int(num_frames) * self.max_symbols
        tokens = torch.zeros(batch, capacity, dtype=torch.long, device=device)
        written = torch.zeros(batch, dtype=torch.long, device=device)
        lane = torch.arange(batch, device=device)

        max_steps = int(num_frames) * (1 + self.max_symbols)
        for step in range(max_steps):
            active = frame < lengths
            if step % self.sync_interval == 0 and not bool(active.any()):
                break

            current = projected[lane, frame.clamp(max=num_frames - 1)]
            logits = self.joint(current, prediction, head)
            best = logits.argmax(dim=-1)

            emit = active & (best != self.local_blank_id) & (symbols < self.max_symbols)

            # Record emissions. The write is unconditional: `written` is what
            # commits a slot, so a non-emitting lane only dirties the slot it
            # has not claimed yet, and either overwrites it on a later emit or
            # leaves it beyond its own `counts` and never reads it back.
            slot = written.clamp(max=capacity - 1)
            tokens[lane, slot] = best
            written = written + emit.long()

            # A blank (or hitting the symbol cap) advances the frame pointer and
            # resets the counter; an emission holds the frame and counts up.
            frame = frame + (~emit & active).long()
            symbols = torch.where(emit, symbols + 1, torch.zeros_like(symbols))

            # The prediction network advances only on a non-blank emission, and
            # is fed the language-local id.
            next_prediction, next_state = self.prediction(best, state)
            keep = emit.unsqueeze(-1)
            prediction = torch.where(keep, next_prediction, prediction)
            state = (
                torch.where(keep.unsqueeze(0), next_state[0], state[0]),
                torch.where(keep.unsqueeze(0), next_state[1], state[1]),
            )

        # Local ids become global by offsetting into the language's block.
        offsets = language_index * self.block_size
        tokens = tokens + offsets.unsqueeze(1)
        counts = written.tolist()
        return [tokens[i, : counts[i]] for i in range(batch)]


def ctc_greedy_decode(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    language_index: torch.Tensor,
    block_size: int,
) -> list[torch.Tensor]:
    """Collapse CTC frame logits to global token ids, one language at a time.

    The argmax is restricted to the request's own language block plus the shared
    blank. This is deliberately a different decoding rule from NeMo's, which
    argmaxes over the whole aggregate vocabulary: without the restriction the
    model will happily emit Hindi pieces for Nepali audio.

    Args:
        logits: `[batch, frames, aggregate_vocab + 1]`, blank last.
        lengths: Valid frame count per lane, `[batch]`.
        language_index: Language index per lane, `[batch]`.
        block_size: Tokens per language block.

    Returns:
        One 1-D tensor of global token ids per lane.
    """
    blank_id = logits.shape[-1] - 1
    hypotheses = []
    for i in range(logits.shape[0]):
        start = int(language_index[i]) * block_size
        frames = logits[i, : int(lengths[i])]
        block = torch.cat(
            [frames[:, start : start + block_size], frames[:, blank_id : blank_id + 1]],
            dim=-1,
        )
        best = block.argmax(dim=-1)
        collapsed = torch.unique_consecutive(best)
        emitted = collapsed[collapsed != block_size]
        hypotheses.append(emitted + start)
    return hypotheses
