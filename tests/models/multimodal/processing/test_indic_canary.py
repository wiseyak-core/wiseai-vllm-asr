# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for IndicCanary's pure, GPU-free logic.

These cover the parts that fail silently rather than loudly: the subsampling
length arithmetic (a one-frame error is a hard assert deep inside multimodal
merging), the fixed decoder prompt (a wrong slot yields confidently wrong
script rather than an error), and the language table.
"""

import pytest
import torch

from vllm.model_executor.models.indic_canary import (
    EXTRA_LANGS,
    ISO639_1_SUPPORTED_LANGS,
    PROMPT_LEN,
    IndicCanaryEncoder,
    build_prompt_pieces,
)
from vllm.transformers_utils.configs.indic_canary import (
    INDIC_CANARY_MODES,
    IndicCanaryConfig,
)
from vllm.transformers_utils.processors.indic_canary import IndicCanaryFilterbank


@pytest.fixture
def config() -> IndicCanaryConfig:
    return IndicCanaryConfig()


class TestSubsamplingLength:
    """`num_encoder_frames` must equal the encoder's real output length.

    Three stride-2 convs of `floor((L - 1) / 2 + 1)` round up at every stage,
    so the plausible-looking `num_mel_frames // subsampling_factor` is wrong.
    """

    @pytest.mark.parametrize("seconds", [1.0, 2.5, 5.0, 30.0, 45.0])
    def test_matches_nemo_calc_lengths(self, config, seconds):
        expected = torch.tensor([config.num_mel_frames(seconds)], dtype=torch.float)
        for _ in range(3):
            expected = torch.floor((expected - 1.0) / 2.0 + 1.0)
        assert config.num_encoder_frames(seconds) == int(expected)

    def test_matches_the_encoder_itself(self, config):
        """The placeholder count and the encoder must not drift apart."""
        small = IndicCanaryConfig(
            d_model=32,
            encoder_layers=1,
            encoder_attention_heads=2,
            encoder_ffn_dim=64,
            subsampling_conv_channels=8,
        )
        encoder = IndicCanaryEncoder(small).eval()
        seconds = 2.5
        num_mel = small.num_mel_frames(seconds)
        feats = torch.randn(1, small.num_mel_bins, num_mel)
        with torch.no_grad():
            states, lengths = encoder(feats, torch.tensor([num_mel]))
        assert states.shape[1] == small.num_encoder_frames(seconds)
        assert int(lengths[0]) == small.num_encoder_frames(seconds)

    @pytest.mark.parametrize("num_mel", [56, 57, 64])
    def test_pads_faulting_length(self, monkeypatch, num_mel):
        """Encoder never runs at a cuBLAS-faulting length; valid frames unchanged."""
        from vllm.model_executor.models import indic_canary

        small = IndicCanaryConfig(
            d_model=32,
            encoder_layers=1,
            encoder_attention_heads=2,
            encoder_ffn_dim=64,
            subsampling_conv_channels=8,
        )
        torch.manual_seed(0)
        encoder = IndicCanaryEncoder(small).eval()
        feats = torch.randn(1, small.num_mel_bins, num_mel)
        lengths = torch.tensor([num_mel])
        with torch.no_grad():
            states, out_lengths = encoder(feats, lengths)
            monkeypatch.setattr(
                indic_canary, "_CUBLAS_FAULT_ENCODER_FRAMES", frozenset()
            )
            ref, _ = encoder(feats, lengths)

        n = int(out_lengths[0])
        assert n == ref.shape[1]
        assert states.shape[1] == (n + 1 if n == 8 else n)
        torch.testing.assert_close(states[:, :n], ref, atol=1e-5, rtol=1e-5)

    def test_is_not_naive_floor_division(self, config):
        """Guards the specific wrong formula, which agrees only sometimes."""
        naive = config.num_mel_frames(45.0) // config.subsampling_factor
        assert config.num_encoder_frames(45.0) != naive


class TestDecoderPrompt:
    """The canary2 prompt is a fixed 10-token layout; only slots 6 and 7 vary.

    Reference layout, from the checkpoint's own tokenizer:
        <|startofcontext|><|startoftranscript|><|emo:undefined|><|LANG|><|LANG|>
        <|pnc|><|noitn or itn|><|noromanized or romanized|>
        <|notimestamp|><|nodiarize|>
    """

    @pytest.mark.parametrize("mode", sorted(INDIC_CANARY_MODES))
    def test_length_is_mode_independent(self, mode):
        assert len(build_prompt_pieces("hi", mode)) == PROMPT_LEN == 10

    def test_native_layout(self):
        assert build_prompt_pieces("hi", "native") == [
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|emo:undefined|>",
            "<|hi|>",
            "<|hi|>",
            "<|pnc|>",
            "<|noitn|>",
            "<|noromanized|>",
            "<|notimestamp|>",
            "<|nodiarize|>",
        ]

    @pytest.mark.parametrize(
        "mode,slot,piece",
        [("mixed", 6, "<|itn|>"), ("romanized", 7, "<|romanized|>")],
    )
    def test_mode_switches_exactly_one_slot(self, mode, slot, piece):
        native = build_prompt_pieces("hi", "native")
        switched = build_prompt_pieces("hi", mode)
        assert switched[slot] == piece
        differing = [i for i in range(PROMPT_LEN) if native[i] != switched[i]]
        assert differing == [slot]

    def test_language_occupies_both_slots(self):
        pieces = build_prompt_pieces("ta", "native")
        assert pieces[3] == pieces[4] == "<|ta|>"


class TestLanguages:
    def test_covers_the_checkpoints_27(self, config):
        assert set(ISO639_1_SUPPORTED_LANGS) | set(EXTRA_LANGS) == set(config.languages)
        assert len(config.languages) == 27

    def test_extra_and_supported_are_disjoint(self):
        assert not set(ISO639_1_SUPPORTED_LANGS) & set(EXTRA_LANGS)


class TestFilterbank:
    def test_frame_count_matches_config(self, config):
        fb = IndicCanaryFilterbank()
        num_samples = int(2.5 * config.sample_rate)
        audio = torch.zeros(1, num_samples)
        features, lengths = fb(audio, torch.tensor([num_samples]))
        assert features.shape[1] == config.num_mel_bins
        assert int(lengths[0]) == config.num_mel_frames(2.5)

    def test_padded_rows_are_zeroed(self):
        """Rows shorter than the batch must not leak into the encoder."""
        fb = IndicCanaryFilterbank()
        audio = torch.randn(2, 16000) * 0.1
        features, lengths = fb(audio, torch.tensor([16000, 8000]))
        assert torch.all(features[1, :, int(lengths[1]) :] == 0)

    def test_rejects_audio_shorter_than_one_hop(self):
        fb = IndicCanaryFilterbank()
        with pytest.raises(ValueError, match="shorter than one hop"):
            fb(torch.zeros(1, 100), torch.tensor([100]))
