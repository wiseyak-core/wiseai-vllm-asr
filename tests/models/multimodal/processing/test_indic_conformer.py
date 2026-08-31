# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for IndicConformer's pure, GPU-free logic.

These cover the parts that fail silently rather than loudly: the subsampling
length arithmetic (a one-frame error is a hard assert deep inside multimodal
merging), the id carrier (a dtype-dependent rounding error would emit a
plausible wrong token), and the language/vocabulary mapping.
"""

import pytest
import torch

from vllm.model_executor.models.indic_conformer import (
    _ID_HIGH,
    _ID_LOW,
    _ID_RADIX,
    CARRIER_WIDTH,
    num_audio_frames,
)
from vllm.transformers_utils.configs.indic_conformer import (
    INDIC_CONFORMER_LANGUAGES,
    IndicConformerConfig,
)


@pytest.fixture
def config() -> IndicConformerConfig:
    return IndicConformerConfig(
        encoder_config={
            "hidden_size": 1024,
            "subsampling_factor": 8,
            "subsampling_conv_kernel_size": 3,
            "subsampling_conv_stride": 2,
        }
    )


class TestSubsamplingLength:
    """`num_audio_frames` must equal the encoder's real output length.

    The reference values were measured by running NeMo's own ConformerEncoder
    and HF's ParakeetEncoder on FLEURS ne_np utterances; both agree.
    """

    @pytest.mark.parametrize(
        "mel_frames,expected",
        [(960, 120), (1632, 204), (1296, 162), (570, 72)],
    )
    def test_matches_reference_encoder(self, config, mel_frames, expected):
        got = num_audio_frames(torch.tensor([mel_frames]), config)
        assert int(got[0]) == expected

    def test_odd_lengths_are_not_truncated(self, config):
        """Regression: an `add_pad` of -2 instead of -1 loses the last frame.

        The two formulas agree only when every intermediate length is even, so
        an even-only test suite passes while odd inputs silently lose a frame.
        """
        assert int(num_audio_frames(torch.tensor([570]), config)[0]) == 72

    def test_is_monotonic(self, config):
        lengths = torch.arange(100, 2000)
        frames = num_audio_frames(lengths, config)
        assert bool((frames[1:] >= frames[:-1]).all())

    def test_batched_matches_scalar(self, config):
        lengths = torch.tensor([960, 1632, 1296, 570])
        batched = num_audio_frames(lengths, config)
        for i, length in enumerate(lengths):
            assert int(batched[i]) == int(
                num_audio_frames(length.reshape(1), config)[0]
            )


class TestTokenIdCarrier:
    """Ids ride from prefill to decode inside the multimodal embeddings.

    A bf16 mantissa is 8 bits, so an id above 256 is not exactly representable
    as a single float. Splitting into two base-128 digits keeps both halves
    exact in every dtype vLLM may run the model in.
    """

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    def test_round_trips_every_id_in_every_dtype(self, dtype):
        ids = torch.arange(5634)

        carrier = torch.zeros(len(ids), CARRIER_WIDTH, dtype=dtype)
        carrier[:, _ID_HIGH] = torch.div(ids, _ID_RADIX, rounding_mode="floor").to(
            dtype
        )
        carrier[:, _ID_LOW] = (ids % _ID_RADIX).to(dtype)

        recovered = (
            carrier[:, _ID_HIGH].round().long() * _ID_RADIX
            + carrier[:, _ID_LOW].round().long()
        )
        assert torch.equal(recovered, ids)

    def test_single_channel_would_lose_ids_in_bf16(self):
        """Documents why the split exists rather than a plain float id."""
        ids = torch.arange(5634)
        naive = ids.to(torch.bfloat16).round().long()
        assert not torch.equal(naive, ids)


class TestLanguageMapping:
    def test_language_count_and_order(self, config):
        assert len(config.languages) == 22
        assert config.languages == INDIC_CONFORMER_LANGUAGES
        # The index is the joint head index and the vocabulary block index, so
        # reordering it silently mistranscribes every language.
        assert config.language_index("ne") == 13

    def test_blocks_tile_the_vocabulary(self, config):
        for index, language in enumerate(config.languages):
            low, high = config.language_token_range(language)
            assert low == index * config.block_size
            assert high == low + config.block_size
        assert high == config.blank_token_id

    def test_special_ids_sit_above_every_block(self, config):
        assert config.blank_token_id == 22 * 256
        assert config.eos_token_id == config.blank_token_id + 1
        assert config.vocab_size == config.eos_token_id + 1

    def test_unknown_language_is_rejected(self, config):
        with pytest.raises(ValueError, match="not in this checkpoint"):
            config.language_index("fr")


class TestValidateLanguage:
    """The model has a head per language and nothing to fall back on, so an
    unservable language must be rejected rather than warned about."""

    @pytest.fixture
    def model_cls(self):
        from vllm.model_executor.models.indic_conformer import (
            IndicConformerForTranscription,
        )

        return IndicConformerForTranscription

    @pytest.mark.parametrize("language", ["ne", "hi", "ta"])
    def test_accepts_iso_639_1_languages(self, model_cls, language):
        assert model_cls.validate_language(language) == language

    @pytest.mark.parametrize("language", ["or", "ks", "brx", "sat"])
    def test_accepts_languages_missing_from_the_vllm_table(self, model_cls, language):
        """`or`/`ks` are valid ISO 639-1 but absent from vLLM's language map;
        the others are 639-3 only. All eight are real checkpoint languages."""
        assert model_cls.validate_language(language) == language

    def test_rejects_a_language_the_checkpoint_cannot_serve(self, model_cls):
        with pytest.raises(ValueError, match="Unsupported language"):
            model_cls.validate_language("fr")

    def test_declared_languages_cover_the_checkpoint(self, model_cls):
        declared = {**model_cls.supported_languages, **model_cls.extra_languages}
        assert set(declared) == set(INDIC_CONFORMER_LANGUAGES)


class TestTranscriptDraftGather:
    """`output_tokens` must agree with the forced gather in `prepare_inputs`.

    `TranscriptSpeculator` drafts from `output_tokens` while the model forces
    ids from `prepare_inputs`. If the two index the transcript differently by
    even one position, every draft is rejected and the speculator silently
    costs latency instead of saving it.
    """

    EOS = 2

    @pytest.fixture
    def state(self):
        from vllm.v1.worker.gpu.model_states.indic_conformer import (
            IndicConformerModelState,
        )

        state = object.__new__(IndicConformerModelState)
        state.max_model_len = 16
        state.eos_token_id = self.EOS
        # Two slots with different prompt lengths, so a per-slot offset error
        # cannot hide behind a uniform batch.
        state.prompt_lens = torch.tensor([5, 3], dtype=torch.int32)
        state.transcripts = torch.full((2, 16), self.EOS, dtype=torch.int32)
        state.transcripts[0, :4] = torch.tensor([10, 11, 12, 13])
        state.transcripts[1, :2] = torch.tensor([20, 21])
        return state

    def forced_at(self, state, slot, position):
        """The id `prepare_inputs` forces after consuming `position`."""
        index = position - int(state.prompt_lens[slot]) + 1
        return int(state.transcripts[slot, max(0, min(index, state.max_model_len - 1))])

    def test_first_draft_matches_the_id_forced_at_the_last_prompt_position(self, state):
        slots = torch.tensor([0, 1])
        total_lens = state.prompt_lens[slots].to(torch.long)
        draft = state.output_tokens(slots, total_lens, 4)

        for lane, slot in enumerate(slots.tolist()):
            last_prompt_position = int(state.prompt_lens[slot]) - 1
            assert int(draft[lane, 0]) == self.forced_at(
                state, slot, last_prompt_position
            )

    def test_draft_continues_from_tokens_already_emitted(self, state):
        slots = torch.tensor([0, 1])
        # Slot 0 has emitted two tokens, slot 1 has emitted one.
        total_lens = state.prompt_lens[slots].to(torch.long) + torch.tensor([2, 1])
        draft = state.output_tokens(slots, total_lens, 3)

        assert draft[0].tolist() == [12, 13, self.EOS]
        assert draft[1].tolist() == [21, self.EOS, self.EOS]

    def test_drafting_past_the_end_yields_eos_rather_than_wrapping(self, state):
        slots = torch.tensor([1])
        total_lens = state.prompt_lens[slots].to(torch.long) + 2
        draft = state.output_tokens(slots, total_lens, 5)
        assert draft[0].tolist() == [self.EOS] * 5

    def test_draft_is_int64_as_the_draft_token_buffer_requires(self, state):
        slots = torch.tensor([0])
        draft = state.output_tokens(slots, state.prompt_lens[slots].to(torch.long), 2)
        assert draft.dtype == torch.int64


class TestEncoderLengthGroups:
    """Bucketing must never lose an item, and must not fire when it cannot pay.

    Every index has to reach the encoder exactly once: a partition bug here
    drops or duplicates a transcript rather than raising.
    """

    @staticmethod
    def groups(lengths):
        from vllm.model_executor.models.indic_conformer import (
            IndicConformerForTranscription,
        )

        return IndicConformerForTranscription._length_groups(lengths)

    @pytest.mark.parametrize("num_items", [1, 2, 7, 8, 9, 16, 31, 32])
    def test_every_item_is_encoded_exactly_once(self, num_items):
        import random

        random.seed(num_items)
        # FLEURS ne_np spans 3.2-27.9 s at 100 mel frames per second.
        lengths = [random.randint(320, 2790) for _ in range(num_items)]
        groups = self.groups(lengths)
        assert sorted(i for g in groups for i in g) == list(range(num_items))

    def test_small_batches_stay_in_one_encoder_call(self):
        """Splitting below the minimum group width costs more launches than
        the padding it saves."""
        assert len(self.groups([320, 2790, 800, 1500])) == 1

    def test_a_wide_spread_batch_is_split(self):
        lengths = [320] * 16 + [2790] * 16
        groups = self.groups(lengths)
        assert len(groups) > 1
        # The split must actually separate short from long.
        for group in groups:
            assert len({lengths[i] for i in group}) == 1

    def test_uniform_lengths_are_not_split(self):
        """No padding waste to recover, so the extra calls buy nothing."""
        assert len(self.groups([1000] * 32)) == 1

    def test_groups_are_scored_in_ascending_length_order(self):
        """Each group's cost is `size x its longest`, which assumes the group
        is sorted; an unsorted group would be mis-scored and mis-padded."""
        import random

        random.seed(7)
        lengths = [random.randint(320, 2790) for _ in range(32)]
        for group in self.groups(lengths):
            assert [lengths[i] for i in group] == sorted(lengths[i] for i in group)


class TestTranscriptSpeculatorContract:
    """`TranscriptSpeculator` must stay compatible with the runner that calls it.

    Both couplings are duck-typed, so drift is invisible until a server start:
    the model runner calls `propose` with keyword arguments, and the speculator
    reaches into the model state by attribute name. A signature rename in
    `BaseSpeculator` previously shipped as a `TypeError` during engine warmup.
    """

    def test_propose_signature_matches_the_base_class(self):
        import inspect

        from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator
        from vllm.v1.worker.gpu.spec_decode.transcript import TranscriptSpeculator

        base = inspect.signature(BaseSpeculator.propose)
        override = inspect.signature(TranscriptSpeculator.propose)

        # Names and order, not just membership: the runner passes some of these
        # positionally.
        assert list(override.parameters) == list(base.parameters)
        for name, expected in base.parameters.items():
            got = override.parameters[name]
            assert got.kind == expected.kind, name
            assert got.default == expected.default, name

    def test_bind_rejects_a_model_state_without_the_gather_it_drafts_from(self):
        from vllm.v1.worker.gpu.spec_decode.transcript import TranscriptSpeculator

        speculator = object.__new__(TranscriptSpeculator)
        with pytest.raises(ValueError, match="output_tokens"):
            speculator.bind_runner_state(object(), None)

    def test_bind_accepts_the_indic_conformer_model_state(self):
        from vllm.v1.worker.gpu.model_states.indic_conformer import (
            IndicConformerModelState,
        )
        from vllm.v1.worker.gpu.spec_decode.transcript import TranscriptSpeculator

        speculator = object.__new__(TranscriptSpeculator)
        model_state = object.__new__(IndicConformerModelState)
        speculator.bind_runner_state(model_state, None)
        assert speculator.model_state is model_state
