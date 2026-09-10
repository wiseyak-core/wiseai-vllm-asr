# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from transformers import PretrainedConfig

INDIC_CANARY_LANGUAGES = [
    "en", "as", "bn", "brx", "doi", "gu", "hi", "kn", "ks", "kok", "mai",
    "ml", "mni", "mr", "ne", "or", "pa", "sa", "sat", "sd", "ta", "te",
    "ur", "bho", "hne", "bgc", "bhb",
]  # fmt: skip

# `mode` -> the (itn, romanized) prompt slots that select the output script.
INDIC_CANARY_MODES: dict[str, tuple[bool, bool]] = {
    "native": (False, False),
    "mixed": (True, False),
    "romanized": (False, True),
}


class IndicCanaryConfig(PretrainedConfig):
    """Config for the Bodhan IndicCanary AED speech model.

    The checkpoint is a NeMo `EncDecMultiTaskModel` (Canary-2): a FastConformer
    encoder feeding an autoregressive Transformer decoder over cross-attention.
    Language and output script are selected by a fixed 10-token decoder prompt,
    so one set of weights serves all 27 languages in three modes.

    `max_source_positions` is absent from the upstream config because HF sizes
    cross-attention per batch. vLLM needs it before any audio arrives, to size
    `max_encoder_len` and the cross-attention block table, so it is derived from
    `max_audio_clip_s` when not given.

    `max_target_positions` is a hard cap rather than a hint: the decoder's fixed
    positional table cannot be extended, so `max_model_len` must not exceed it.
    """

    model_type = "indic_canary"

    def __init__(
        self,
        vocab_size: int = 7152,
        d_model: int = 1024,
        num_mel_bins: int = 128,
        encoder_layers: int = 32,
        encoder_attention_heads: int = 8,
        encoder_ffn_dim: int = 4096,
        conv_kernel_size: int = 9,
        subsampling_factor: int = 8,
        subsampling_conv_channels: int = 256,
        decoder_layers: int = 24,
        decoder_attention_heads: int = 8,
        decoder_ffn_dim: int = 4096,
        max_target_positions: int = 1024,
        max_generation_delta: int = 50,
        max_source_positions: int | None = None,
        languages: list[str] | None = None,
        sample_rate: int = 16000,
        max_audio_clip_s: float = 45.0,
        overlap_chunk_second: int = 1,
        hop_length: int = 160,
        **kwargs,
    ) -> None:
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_mel_bins = num_mel_bins
        self.encoder_layers = encoder_layers
        self.encoder_attention_heads = encoder_attention_heads
        self.encoder_ffn_dim = encoder_ffn_dim
        self.conv_kernel_size = conv_kernel_size
        self.subsampling_factor = subsampling_factor
        self.subsampling_conv_channels = subsampling_conv_channels
        self.decoder_layers = decoder_layers
        self.decoder_attention_heads = decoder_attention_heads
        self.decoder_ffn_dim = decoder_ffn_dim
        self.max_target_positions = max_target_positions
        self.max_generation_delta = max_generation_delta
        self.languages = languages or list(INDIC_CANARY_LANGUAGES)
        self.sample_rate = sample_rate
        self.max_audio_clip_s = max_audio_clip_s
        self.overlap_chunk_second = overlap_chunk_second
        self.hop_length = hop_length

        if max_source_positions is None:
            max_source_positions = self.num_encoder_frames(max_audio_clip_s)
        self.max_source_positions = max_source_positions

        self.hidden_size = d_model
        self.num_attention_heads = decoder_attention_heads
        self.num_hidden_layers = decoder_layers

        kwargs.setdefault("pad_token_id", 2)
        # Both <|endoftext|> and <pad> terminate, per generation_config.json.
        kwargs.setdefault("eos_token_id", [3, 2])
        kwargs.setdefault("bos_token_id", 4)
        kwargs.setdefault("decoder_start_token_id", 7)
        kwargs.setdefault("is_encoder_decoder", True)
        kwargs.setdefault("tie_word_embeddings", True)
        super().__init__(**kwargs)

    def num_mel_frames(self, audio_seconds: float) -> int:
        """Mel frames for a clip, per the feature extractor's `get_seq_len`."""
        return int(audio_seconds * self.sample_rate) // self.hop_length + 1

    def num_encoder_frames(self, audio_seconds: float) -> int:
        """Encoder output frames for a clip.

        Mirrors `IndicCanaryPreEncode.calc_lengths`: three stride-2 convs of
        `floor((L - 1) / 2 + 1)` each. This rounds up at every stage, so it is
        not `num_mel_frames // subsampling_factor`; the naive form under-counts
        and a one-frame disagreement is a hard assert in
        `_merge_multimodal_embeddings`.
        """
        length = self.num_mel_frames(audio_seconds)
        for _ in range(3):
            length = (length - 1) // 2 + 1
        return length
