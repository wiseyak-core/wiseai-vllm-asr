# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from transformers import PretrainedConfig

# Order is significant: a language's position here is its block index into the
# aggregate vocabulary and its index into the RNN-T joint's per-language heads.
INDIC_CONFORMER_LANGUAGES = [
    "as", "bn", "brx", "doi", "kok", "gu", "hi", "kn", "ks", "mai", "ml",
    "mr", "mni", "ne", "or", "pa", "sa", "sat", "sd", "ta", "te", "ur",
]  # fmt: skip


class IndicConformerConfig(PretrainedConfig):
    """Config for the AI4Bharat IndicConformer hybrid RNN-T/CTC model.

    The checkpoint is a NeMo `EncDecHybridRNNTCTCBPEModel` with a multilingual
    aggregate vocabulary: `len(languages)` equally sized SentencePiece blocks of
    `block_size` tokens each, plus one shared blank at the end. The RNN-T joint
    carries one `(block_size + 1)`-wide output head per language.

    The model is attention-free (`IsAttentionFree`), so unlike a decoder-only
    config there is no KV cache, no attention heads and no layer count to
    describe here. `hidden_size` is the width of the carrier tensor that moves
    already-decided token ids from prefill to the sampler, not a model
    dimension; the encoder's real width is `encoder_config["hidden_size"]`.
    """

    model_type = "indic_conformer"

    def __init__(
        self,
        encoder_config: dict | None = None,
        languages: list[str] | None = None,
        block_size: int = 256,
        decoder_branch: str = "rnnt",
        rnnt: dict | None = None,
        hidden_size: int = 8,
        max_position_embeddings: int = 4096,
        **kwargs,
    ) -> None:
        self.encoder_config = encoder_config or {}
        self.languages = languages or list(INDIC_CONFORMER_LANGUAGES)
        self.block_size = block_size
        self.decoder_branch = decoder_branch
        self.rnnt = rnnt or {}
        self.hidden_size = hidden_size
        self.max_position_embeddings = max_position_embeddings

        # Aggregate vocabulary: one block per language, then the shared blank,
        # then an end-of-sequence token that the checkpoint itself does not
        # have. The blank doubles as the RNN-T `blank_as_pad` embedding row, so
        # it is the last id the prediction network can be fed; EOS sits past it
        # and is only ever emitted to tell vLLM the transcript is finished.
        self.blank_token_id = len(self.languages) * block_size
        eos_token_id = self.blank_token_id + 1
        kwargs.setdefault("eos_token_id", eos_token_id)
        kwargs.setdefault("pad_token_id", self.blank_token_id)
        kwargs.setdefault("vocab_size", eos_token_id + 1)

        super().__init__(**kwargs)

    def language_index(self, language: str) -> int:
        try:
            return self.languages.index(language)
        except ValueError:
            raise ValueError(
                f"Language {language!r} is not in this checkpoint. "
                f"Available: {self.languages}"
            ) from None

    def language_token_range(self, language: str) -> tuple[int, int]:
        """[start, end) of `language`'s block in the aggregate vocabulary."""
        i = self.language_index(language)
        return i * self.block_size, (i + 1) * self.block_size
