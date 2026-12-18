# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-request language scale for the gated IndicCanary adapter.

The adapter's gate is scaled per request by the language in its decoder prompt.
Only the prefill step sees the prompt, so the scale is resolved once in
`add_request`, kept in a slot buffer, and expanded to one value per scheduled
token on every step.
"""

from typing import Any

import torch

from vllm.model_executor.models.indic_canary_gated import prompt_language_scale
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_states.encoder_decoder import EncoderDecoderModelState
from vllm.v1.worker.gpu.states import RequestState


class IndicCanaryGatedModelState(EncoderDecoderModelState):
    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        model.check_gated_language_ids(self.model_config)
        # Weights are loaded before the ModelState is built, so the learned
        # scales are final here and `add_request` needs no GPU sync.
        self._lang_scales, self._default_scale = model.gated_language_scales()

        self.slot_scale = torch.zeros(
            self.max_num_reqs, dtype=torch.float32, device=device
        )
        # FULL CUDA graph replay reads a fixed address, so every step writes
        # into this buffer instead of allocating.
        self._token_scale = torch.zeros(
            self.max_num_tokens, dtype=torch.float32, device=device
        )

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        prompt = new_req_data.prompt_token_ids or new_req_data.prefill_token_ids or []
        self.slot_scale[req_index] = prompt_language_scale(
            prompt, self._lang_scales, self._default_scale
        )

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, Any]:
        model_inputs = super().prepare_inputs(input_batch, req_states)

        num_reqs = input_batch.num_reqs
        num_tokens = input_batch.num_tokens
        token_scale = self._token_scale[: input_batch.num_tokens_after_padding]
        token_scale[:num_tokens] = torch.repeat_interleave(
            self.slot_scale[input_batch.idx_mapping[:num_reqs]],
            torch.from_numpy(input_batch.num_scheduled_tokens[:num_reqs]).to(
                self.device, non_blocking=True
            ),
            output_size=num_tokens,
        )
        token_scale[num_tokens:] = 0.0

        model_inputs["gate_lang_scale"] = token_scale
        return model_inputs

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        model_inputs["gate_lang_scale"] = self._token_scale[:num_tokens]
        return model_inputs
