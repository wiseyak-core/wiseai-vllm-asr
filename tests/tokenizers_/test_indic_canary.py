# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the IndicCanary tokenizer.

The tokenizer is built in memory from two concatenated SentencePiece
vocabularies, so a global piece->id map is not injective. These cover the two
ways that silently corrupts output: a piece present in both blocks losing one
of its ids, and the disambiguating Private Use Area suffix leaking into
decoded text.
"""

import tokenizers
from transformers import PreTrainedTokenizerFast

from vllm.tokenizers.indic_canary import PUA_BASE, _build_tokenizer, _disambiguate

# A control block and a multilingual block sharing the piece "▁the".
SPL_PIECES = ["<pad>", "<unk>", "<|endoftext|>", "▁the"]
MULTI_PIECES = ["▁the", "▁cat", "s", "▁sat"]
SPL_SIZE = len(SPL_PIECES)
VOCAB = SPL_PIECES + MULTI_PIECES


def build() -> PreTrainedTokenizerFast:
    return PreTrainedTokenizerFast(
        tokenizer_object=_build_tokenizer(VOCAB, SPL_SIZE),
        eos_token="<|endoftext|>",
        pad_token="<pad>",
        clean_up_tokenization_spaces=False,
    )


def test_duplicate_pieces_keep_distinct_ids():
    """A piece in both blocks must not collapse to one id."""
    pieces = _disambiguate(VOCAB, SPL_SIZE)
    assert len(pieces) == len(set(pieces))
    assert len(build().get_vocab()) == len(VOCAB)


def test_control_tokens_keep_clean_names():
    """The spl block comes first, so control tokens stay resolvable by name."""
    tokenizer = build()
    for piece in ("<pad>", "<unk>", "<|endoftext|>"):
        assert tokenizer.convert_tokens_to_ids(piece) == VOCAB.index(piece)


def test_decode_joins_pieces_without_pua_suffix():
    """Decoding is piece-join with ▁->space; the PUA suffix must not leak."""
    tokenizer = build()
    ids = [VOCAB.index("▁the"), 5, 6, 7]  # "▁the" from the spl block, then multi
    decoded = tokenizer.decode(ids, skip_special_tokens=True)
    assert decoded == " the cats sat"
    assert chr(PUA_BASE) not in decoded
    assert chr(PUA_BASE + 1) not in decoded


def test_duplicate_piece_decodes_the_same_from_either_block():
    tokenizer = build()
    spl_id, multi_id = VOCAB.index("▁the"), SPL_SIZE
    assert tokenizer.decode([spl_id]) == tokenizer.decode([multi_id]) == " the"


def test_incremental_decode_matches_one_shot():
    """The Replace decoder must be context-free so streaming does not drift.

    `Metaspace` would decide spacing from a token's position in the sequence,
    making vLLM's incremental detokenizer disagree with a one-shot decode at
    chunk boundaries.
    """
    tokenizer = build()
    ids = [3, 4, 5, 6, 7, 5, 6]
    stream = tokenizers.decoders.DecodeStream(ids=[], skip_special_tokens=True)
    streamed = "".join(stream.step(tokenizer._tokenizer, i) or "" for i in ids)
    assert streamed == tokenizer.decode(ids, skip_special_tokens=True)


def test_special_tokens_are_skippable():
    tokenizer = build()
    ids = [0, 3, 5, 2]  # <pad> ▁the ▁cat <|endoftext|>
    assert tokenizer.decode(ids, skip_special_tokens=True) == " the cat"
    assert "<|endoftext|>" in tokenizer.decode(ids, skip_special_tokens=False)
