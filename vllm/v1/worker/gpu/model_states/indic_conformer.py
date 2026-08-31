# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-request transcript state for IndicConformer.

IndicConformer decides a request's entire transcript during prefill, but vLLM
samples one token per scheduler step. This state bridges the two: it reads the
finished transcript out of the prefill embeddings, keeps it in an indexed slot
buffer, and hands `forward` the single id each row must emit on each step.
"""

from typing import Any

import torch

from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.states import RequestState


class IndicConformerModelState(DefaultModelState):
    # The transcript is carried in the multimodal embeddings, which leaves no
    # room for user-provided prompt embeddings.
    supports_prompt_embeds = False

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)

        from vllm.model_executor.models.indic_conformer import (
            _ID_HIGH,
            _ID_LOW,
            _ID_RADIX,
        )

        self._id_high = _ID_HIGH
        self._id_low = _ID_LOW
        self._id_radix = _ID_RADIX
        self.eos_token_id = self.model_config.hf_config.eos_token_id

        # A transcript can be at most one token per audio placeholder, and the
        # placeholders are the prompt, so `max_model_len` bounds it.
        self.transcripts = torch.full(
            (self.max_num_reqs, self.max_model_len),
            self.eos_token_id,
            dtype=torch.int32,
            device=device,
        )
        # Prompt length per slot, needed to turn a token position into an index
        # into that request's transcript.
        self.prompt_lens = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device=device
        )

        # Persistent output buffer. FULL CUDA graph capture and replay must see
        # the same address, so `prepare_dummy_inputs` returns a slice of this
        # very tensor rather than a fresh allocation.
        self._forced_buffer = torch.zeros(
            self.max_num_tokens, dtype=torch.int64, device=device
        )

    def get_supported_generation_tasks(self):
        return ("transcription",)

    def prepare_inputs_embeds(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> torch.Tensor:
        inputs_embeds = super().prepare_inputs_embeds(
            scheduled_encoder_inputs, input_batch, req_states
        )
        self._capture_transcripts(inputs_embeds, input_batch)
        return inputs_embeds

    def _capture_transcripts(
        self, inputs_embeds: torch.Tensor, input_batch: InputBatch
    ) -> None:
        """Copy each prefilling row's transcript into its slot.

        Only prefill rows carry multimodal embeddings, and because the model is
        attention-free chunked prefill is disabled, so a prefilling row always
        holds its whole prompt.
        """
        if not input_batch.has_prefill:
            return

        decoded = inputs_embeds[:, self._id_high].round().to(
            torch.int32
        ) * self._id_radix + inputs_embeds[:, self._id_low].round().to(torch.int32)

        query_start_loc = input_batch.query_start_loc_np
        for i in range(input_batch.num_reqs):
            if not input_batch.is_prefilling_np[i]:
                continue
            slot = int(input_batch.idx_mapping_np[i])
            start = int(query_start_loc[i])
            end = int(query_start_loc[i + 1])
            length = end - start
            self.transcripts[slot, :length] = decoded[start:end]
            self.transcripts[slot, length:] = self.eos_token_id
            self.prompt_lens[slot] = length

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, Any]:
        model_inputs = super().prepare_inputs(input_batch, req_states)

        num_tokens = input_batch.num_tokens_after_padding
        forced = self._forced_buffer[:num_tokens]

        slots = torch.repeat_interleave(
            input_batch.idx_mapping[: input_batch.num_reqs],
            torch.from_numpy(
                input_batch.num_scheduled_tokens[: input_batch.num_reqs]
            ).to(self.device, non_blocking=True),
            output_size=input_batch.num_tokens,
        ).to(torch.long)

        positions = input_batch.positions[: input_batch.num_tokens]
        # The token sampled after consuming the token at `position` is the one
        # at `position - prompt_len + 1` in the transcript: the final prompt
        # position yields transcript token 0.
        index = positions - self.prompt_lens[slots].to(torch.long) + 1
        index = index.clamp_(0, self.max_model_len - 1)

        forced[: input_batch.num_tokens] = self.transcripts[slots, index].to(
            torch.int64
        )
        forced[input_batch.num_tokens :] = self.eos_token_id

        model_inputs["forced_token_ids"] = forced
        return model_inputs

    def output_tokens(
        self, slots: torch.Tensor, total_lens: torch.Tensor, num_steps: int
    ) -> torch.Tensor:
        """The next `num_steps` transcript tokens each slot will emit.

        Read by `TranscriptSpeculator` so the transcript is verified in batches
        rather than one token per engine step. `total_lens` counts prompt plus
        tokens already emitted, so `total_lens - prompt_lens` is the index of
        the next transcript token — the same arithmetic `prepare_inputs` does
        for the final prompt position, and it must stay in step with it.
        """
        start = total_lens - self.prompt_lens[slots].to(torch.long)
        steps = torch.arange(num_steps, device=slots.device, dtype=torch.long)
        index = (start.unsqueeze(1) + steps).clamp_(0, self.max_model_len - 1)
        return self.transcripts[slots.unsqueeze(1), index].to(torch.int64)

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        model_inputs["forced_token_ids"] = self._forced_buffer[:num_tokens]
        return model_inputs

    def remove_request(self, req_id: str) -> None:
        super().remove_request(req_id)
