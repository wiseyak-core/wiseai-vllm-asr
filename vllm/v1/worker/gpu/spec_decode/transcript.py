# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speculator for models whose output is fully decided at prefill.

A non-autoregressive ASR model such as IndicConformer knows the entire
transcript by the end of prefill, yet the engine still spends one step per
token emitting it. This speculator hands the scheduler the next
`num_speculative_tokens` transcript tokens each step, so the transcript is
verified in batches instead of one token at a time.

The draft is not a prediction: `ModelState.prepare_inputs` forces the very same
ids at the very same positions, so verification accepts every token by
construction. It is the same gather, widened along the position axis.
"""

from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator


class TranscriptSpeculator(BaseSpeculator):
    """Draft the next K tokens of an already-decided output sequence."""

    # No draft model, so nothing to capture and no attention of its own.
    supports_mm_inputs = False
    draft_attn_layer_names: set[str] = set()
    # Greedy verification only; probabilistic rejection sampling would need
    # draft logits, which a copied-out answer does not have.
    draft_logits = None
    draft_token_confidence_probs = None

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        assert vllm_config.speculative_config is not None
        self.num_speculative_steps = (
            vllm_config.speculative_config.num_speculative_tokens
        )
        self.device = device
        self.model_state: Any = None
        self.req_states: Any = None

    def bind_runner_state(self, model_state: Any, req_states: Any) -> None:
        if not hasattr(model_state, "output_tokens"):
            raise ValueError(
                "speculative method 'transcript' requires a model state that "
                "exposes an `output_tokens(slots, total_lens, num_steps)` "
                "gather; "
                f"{type(model_state).__name__} does not. This method is only "
                "usable with models that decide their whole output at prefill."
            )
        self.model_state = model_state
        self.req_states = req_states

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        pass

    def capture(self) -> None:
        pass

    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync: DPSyncState | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
    ) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        slots = input_batch.idx_mapping[:num_reqs].to(torch.long)

        if dummy_run:
            return torch.zeros(
                num_reqs,
                self.num_speculative_steps,
                dtype=torch.int64,
                device=self.device,
            )

        # `propose` runs after `postprocess_sampled`, so `total_len` already
        # counts every token emitted so far. The model state turns that into an
        # index into its own answer, using the same prompt lengths its forced
        # gather uses — the two must not disagree, or nothing is accepted.
        return self.model_state.output_tokens(
            slots,
            self.req_states.total_len.gpu[slots].to(torch.long),
            self.num_speculative_steps,
        )
