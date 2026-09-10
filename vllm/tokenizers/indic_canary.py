# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tokenizer for IndicCanary, built from its two SentencePiece vocabularies.

The upstream repo ships `IndicCanaryTokenizer`, a plain object over
`tokenizer_spl_tokens.model` and `tokenizer_multilingual.model`, and its
`auto_map` has no `AutoTokenizer` entry -- so HF cannot instantiate it even with
`--trust-remote-code`. This builds a decode-only fast tokenizer over the
concatenated vocabulary instead, in memory, so the checkpoint needs no
conversion step.
"""

from pathlib import Path

from transformers import PreTrainedTokenizerFast

from vllm.logger import init_logger
from vllm.transformers_utils.repo_utils import get_hf_file_bytes

from .hf import get_cached_tokenizer

logger = init_logger(__name__)

SPL_FILE = "tokenizer_spl_tokens.model"
MULTI_FILE = "tokenizer_multilingual.model"

# One Private Use Area codepoint per source vocabulary, to make repeated pieces
# unique keys. The decoder strips them again, so decoded text is unaffected.
PUA_BASE = 0xE000

MODEL_MAX_LENGTH = 1024


def _read_vocabularies(
    path_or_repo_id: str | Path, revision: str | None
) -> tuple[list[str], int]:
    """Return the concatenated pieces and the size of the spl block."""
    import sentencepiece as spm

    processors = []
    for file_name in (SPL_FILE, MULTI_FILE):
        data = get_hf_file_bytes(file_name, path_or_repo_id, revision=revision)
        if data is None:
            raise FileNotFoundError(
                f"{file_name} not found in {path_or_repo_id}; it is required to "
                "build the IndicCanary tokenizer."
            )
        processors.append(spm.SentencePieceProcessor(model_proto=data))

    spl, multi = processors
    spl_pieces = [spl.id_to_piece(i) for i in range(spl.get_piece_size())]
    multi_pieces = [multi.id_to_piece(i) for i in range(multi.get_piece_size())]
    return spl_pieces + multi_pieces, len(spl_pieces)


def _disambiguate(vocabulary: list[str], spl_size: int) -> list[str]:
    """Make repeated pieces unique by suffixing a per-block PUA codepoint.

    `models.WordLevel` is keyed by piece, so a piece present in both the
    spl_tokens and multilingual vocabularies would keep only one id and the
    other would vanish. The spl block comes first, so every control token keeps
    its clean name and stays resolvable by `convert_tokens_to_ids`.
    """
    seen: set[str] = set()
    disambiguated: list[str] = []
    for index, piece in enumerate(vocabulary):
        if piece in seen:
            piece += chr(PUA_BASE + (0 if index < spl_size else 1))
        seen.add(piece)
        disambiguated.append(piece)
    return disambiguated


def _build_tokenizer(vocabulary: list[str], spl_size: int):
    """Build a decode-only tokenizer over the aggregate vocabulary.

    The vocabulary is two concatenated SentencePiece vocabularies, so a global
    piece->id map is not injective. That only rules out *encoding*: decoding is
    a plain id->piece function, and the model emits global ids.

    The reference tokenizer decodes by piece-join --
    `''.join(pieces).replace('▁', ' ')` -- not `spm.decode`, which the
    `Replace` decoders below reproduce exactly.
    """
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models

    pieces = _disambiguate(vocabulary, spl_size)
    piece_to_id = {piece: index for index, piece in enumerate(pieces)}
    if len(piece_to_id) != len(pieces):
        raise ValueError("disambiguation failed: vocabulary still has duplicates")

    tokenizer = Tokenizer(models.WordLevel(vocab=piece_to_id, unk_token=None))
    # Replace, not Metaspace: Metaspace decides spacing from a token's position
    # in the sequence, so vLLM's incremental detokenizer and a one-shot decode
    # would disagree at chunk boundaries. A per-token replacement is
    # context-free and streams identically.
    tokenizer.decoder = decoders.Sequence(
        [
            decoders.Replace(Regex(f"[{chr(PUA_BASE)}-{chr(PUA_BASE + 1)}]"), ""),
            decoders.Replace("▁", " "),
        ]
    )
    # Tag every control token special so `skip_special_tokens` drops it. The
    # ids already exist; this only marks them and renumbers nothing.
    control = [p for p in pieces if p.startswith("<|") and p.endswith("|>")]
    control += ["<pad>", "<unk>", "<s>", "</s>"]
    tokenizer.add_special_tokens(
        [AddedToken(p, special=True) for p in control if p in piece_to_id]
    )
    return tokenizer


class IndicCanaryTokenizer:
    """Loads the IndicCanary vocabularies into a `PreTrainedTokenizerFast`."""

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo_id: str | Path,
        *args,
        trust_remote_code: bool = False,
        revision: str | None = None,
        download_dir: str | None = None,
        **kwargs,
    ) -> PreTrainedTokenizerFast:
        if args:
            logger.debug_once(
                "Ignoring extra positional args for IndicCanaryTokenizer."
            )

        vocabulary, spl_size = _read_vocabularies(path_or_repo_id, revision)
        logger.debug_once(
            "IndicCanary vocabulary: %d pieces (spl %d)", len(vocabulary), spl_size
        )

        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=_build_tokenizer(vocabulary, spl_size),
            model_max_length=MODEL_MAX_LENGTH,
            eos_token="<|endoftext|>",
            pad_token="<pad>",
            clean_up_tokenization_spaces=False,
            truncation_side=kwargs.get("truncation_side", "left"),
        )
        return get_cached_tokenizer(tokenizer)
