# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Convert an AI4Bharat IndicConformer ``.nemo`` checkpoint for vLLM.

The NeMo ``ConformerEncoder`` and HF's ``ParakeetEncoder`` are the same
architecture under different parameter names, so the encoder conversion is a
pure rename: no reshapes, no transposes, no dtype casts. The RNN-T prediction
network, joint projections and 22 per-language output heads are renamed onto
the module tree of ``IndicConformerForTranscription``.

NeMo itself is never imported -- and cannot be, for this checkpoint: it declares
``tokenizer.type: multilingual`` and ``joint.multisoftmax: true``, both
AI4Bharat fork features that upstream NeMo does not implement. The archive is
just a tar holding ``model_config.yaml`` and a plain ``model_weights.ckpt``.

Usage:
    python convert_indic_conformer.py \
        --nemo indicconformer_stt_multi_hybrid_rnnt_600m.nemo \
        --out ./indic-conformer-600m
"""

import argparse
import io
import json
import re
import tarfile
from pathlib import Path

import torch
import yaml

BLANK_PIECE = "<blk>"
EOS_PIECE = "</s>"

# Unicode Private Use Area, used to disambiguate pieces repeated across
# language blocks. Stripped again by the tokenizer's decoder.
PUA_BASE = 0xE000

# NeMo -> vLLM encoder names, applied in order. Layer indices are preserved.
ENCODER_RENAMES: list[tuple[str, str]] = [
    (r"^encoder\.pre_encode\.conv\.", "encoder.subsampling.layers."),
    (r"^encoder\.pre_encode\.out\.", "encoder.subsampling.linear."),
    (r"\.self_attn\.linear_q\.", ".self_attn.q_proj."),
    (r"\.self_attn\.linear_k\.", ".self_attn.k_proj."),
    (r"\.self_attn\.linear_v\.", ".self_attn.v_proj."),
    (r"\.self_attn\.linear_out\.", ".self_attn.o_proj."),
    (r"\.self_attn\.linear_pos\.", ".self_attn.relative_k_proj."),
    (r"\.self_attn\.pos_bias_u$", ".self_attn.bias_u"),
    (r"\.self_attn\.pos_bias_v$", ".self_attn.bias_v"),
    (r"\.conv\.batch_norm\.", ".conv.norm."),
    (r"^ctc_decoder\.decoder_layers\.0\.", "ctc_head."),
]

# NeMo -> vLLM RNN-T names. The per-language output heads are handled
# separately by `_map_joint_head` because their NeMo name embeds the language.
RNNT_RENAMES: list[tuple[str, str]] = [
    (r"^decoder\.prediction\.embed\.", "rnnt.prediction.embedding."),
    (r"^decoder\.prediction\.dec_rnn\.lstm\.", "rnnt.prediction.lstm."),
    (r"^joint\.enc\.", "rnnt.joint.encoder_proj."),
    (r"^joint\.pred\.", "rnnt.joint.prediction_proj."),
]

# Dropped: vLLM recomputes the mel filterbank analytically, and SpecAugment is
# training-only.
DROPPED = re.compile(r"^(preprocessor|spec_augment)\.")

# `joint.joint_net.<index>.<language>.<weight|bias>`. Only one index carries
# parameters: dropout and the activation are identity at inference, so NeMo's
# Sequential leaves the earlier indices empty.
JOINT_HEAD = re.compile(
    r"^joint\.joint_net\.\d+\.(?P<language>[a-z]+)\.(?P<param>weight|bias)$"
)


def _map_joint_head(name: str, languages: list[str]) -> str | None:
    match = JOINT_HEAD.match(name)
    if match is None:
        return None
    language = match["language"]
    if language not in languages:
        raise ValueError(
            f"joint head {name!r} names language {language!r}, which is absent "
            f"from joint.language_keys ({languages})"
        )
    index = languages.index(language)
    return f"rnnt.joint.heads.{index}.{match['param']}"


def map_parameter_name(name: str, languages: list[str]) -> str | None:
    """Return the vLLM parameter name for a NeMo one, or None to drop it."""
    if DROPPED.match(name):
        return None

    head = _map_joint_head(name, languages)
    if head is not None:
        return head

    for pattern, replacement in ENCODER_RENAMES + RNNT_RENAMES:
        name = re.sub(pattern, replacement, name)
    return name


def read_nemo(path: Path) -> tuple[dict, dict[str, torch.Tensor]]:
    with tarfile.open(path) as tar:
        names = tar.getnames()

        def member(suffix: str) -> str:
            return next(name for name in names if name.endswith(suffix))

        config = yaml.safe_load(tar.extractfile(member("model_config.yaml")).read())
        blob = tar.extractfile(member("model_weights.ckpt")).read()

    state = torch.load(io.BytesIO(blob), weights_only=True, map_location="cpu")
    return config, state


def convert_weights(
    state: dict[str, torch.Tensor], languages: list[str]
) -> dict[str, torch.Tensor]:
    """Rename every tensor, refusing to silently pass an unrecognised one through.

    A name that matches no rule is almost always a checkpoint variant the rules
    have not been taught about. Passing it through unchanged would leave the
    corresponding parameter randomly initialised with no error anywhere, so it
    is a hard failure here instead.
    """
    converted: dict[str, torch.Tensor] = {}
    unrecognised: list[str] = []

    for name, tensor in state.items():
        mapped = map_parameter_name(name, languages)
        if mapped is None:
            continue
        if mapped == name and not name.startswith("encoder."):
            unrecognised.append(name)
        converted[mapped] = tensor.contiguous()

    if unrecognised:
        raise ValueError(
            f"{len(unrecognised)} checkpoint tensors matched no rename rule, "
            f"e.g. {sorted(unrecognised)[:5]}"
        )
    return converted


def _disambiguate(vocabulary: list[str], block_size: int) -> list[str]:
    """Make repeated pieces unique by suffixing a per-block PUA codepoint.

    `models.WordLevel` is keyed by piece, so a piece appearing in several
    language blocks would keep only one id and the rest would vanish from the
    tokenizer -- 1819 of 5632 ids for this checkpoint. Suffixing a Unicode
    Private Use Area codepoint (one per language block, and a piece is unique
    *within* a block) makes every key distinct; the decoder strips the suffix
    again, so decoded text is unaffected.
    """
    seen: set[str] = set()
    disambiguated: list[str] = []
    for index, piece in enumerate(vocabulary):
        if piece in seen:
            piece += chr(PUA_BASE + index // block_size)
        seen.add(piece)
        disambiguated.append(piece)
    return disambiguated


def build_tokenizer(vocabulary: list[str], block_size: int, out_dir: Path) -> None:
    """Write a decode-only tokenizer over the full aggregate vocabulary.

    The aggregate vocabulary is 22 concatenated per-language SentencePiece
    vocabularies, so a global piece->id map is not injective. That only rules
    out *encoding*: a decode-only tokenizer is a plain id->piece function, so
    with duplicates disambiguated a single tokenizer serves all 22 languages and
    the model can emit global ids.
    """
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models

    pieces = [*_disambiguate(vocabulary, block_size), BLANK_PIECE, EOS_PIECE]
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
            decoders.Replace(Regex(f"[{chr(PUA_BASE)}-{chr(PUA_BASE + 255)}]"), ""),
            decoders.Replace("▁", " "),
        ]
    )
    # Mark blank and EOS special so `skip_special_tokens` drops them. Both ids
    # already exist, so this only tags them; it does not renumber anything.
    tokenizer.add_special_tokens(
        [AddedToken(BLANK_PIECE, special=True), AddedToken(EOS_PIECE, special=True)]
    )
    tokenizer.save(str(out_dir / "tokenizer.json"))

    (out_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "model_max_length": 4096,
                "eos_token": EOS_PIECE,
                "pad_token": BLANK_PIECE,
                "clean_up_tokenization_spaces": False,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def build_feature_extractor(out_dir: Path) -> None:
    """Write the mel front-end config matching NeMo's preprocessor.

    Verified against the filterbank and window stored in the checkpoint itself:
    slaney norm with a slaney mel scale (max abs diff 1.9e-09) and a *symmetric*
    Hann window (5.9e-08). Dither is deliberately omitted: it would make the
    features non-deterministic and so make vLLM's multimodal processor cache
    unsound.
    """
    (out_dir / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "feature_extractor_type": "ParakeetFeatureExtractor",
                "processor_class": "ParakeetProcessor",
                "feature_size": 80,
                "sampling_rate": 16000,
                "hop_length": 160,
                "n_fft": 512,
                "win_length": 400,
                "preemphasis": 0.97,
                "padding_value": 0.0,
                "return_attention_mask": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def build_config(nemo_config: dict, languages: list[str], decoder_branch: str) -> dict:
    encoder = nemo_config["encoder"]
    prednet = nemo_config["decoder"]["prednet"]
    jointnet = nemo_config["joint"]["jointnet"]
    vocabulary = nemo_config["aux_ctc"]["decoder"]["vocabulary"]

    return {
        "architectures": ["IndicConformerForTranscription"],
        "model_type": "indic_conformer",
        "languages": languages,
        "block_size": len(vocabulary) // len(languages),
        "decoder_branch": decoder_branch,
        "encoder_config": {
            "model_type": "parakeet_encoder",
            "hidden_size": encoder["d_model"],
            "num_hidden_layers": encoder["n_layers"],
            "num_attention_heads": encoder["n_heads"],
            "intermediate_size": encoder["d_model"] * encoder["ff_expansion_factor"],
            "conv_kernel_size": encoder["conv_kernel_size"],
            "subsampling_factor": encoder["subsampling_factor"],
            "subsampling_conv_channels": encoder["subsampling_conv_channels"],
            "num_mel_bins": encoder["feat_in"],
            "max_position_embeddings": encoder["pos_emb_max_len"],
            "scale_input": encoder["xscaling"],
            "dropout": 0.0,
            "attention_dropout": 0.0,
            "dropout_positions": 0.0,
        },
        "rnnt": {
            "pred_hidden": prednet["pred_hidden"],
            "pred_rnn_layers": prednet["pred_rnn_layers"],
            "joint_hidden": jointnet["joint_hidden"],
            "encoder_hidden": jointnet["encoder_hidden"],
            "max_symbols": nemo_config["decoding"]["greedy"]["max_symbols"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nemo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--decoder",
        choices=("rnnt", "ctc"),
        default="rnnt",
        help="rnnt is the checkpoint's primary branch; ctc is the auxiliary head.",
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    nemo_config, state = read_nemo(args.nemo)

    languages = list(nemo_config["joint"]["language_keys"])
    vocabulary = nemo_config["aux_ctc"]["decoder"]["vocabulary"]
    if len(vocabulary) % len(languages) != 0:
        raise ValueError(
            f"aggregate vocabulary of {len(vocabulary)} does not divide evenly "
            f"into {len(languages)} language blocks"
        )

    weights = convert_weights(state, languages)

    from safetensors.torch import save_file

    save_file(weights, str(args.out / "model.safetensors"), metadata={"format": "pt"})

    config = build_config(nemo_config, languages, args.decoder)
    (args.out / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    build_tokenizer(vocabulary, config["block_size"], args.out)
    build_feature_extractor(args.out)

    print(f"converted {len(weights)} tensors -> {args.out}")
    print(f"  dropped  {len(state) - len(weights)} (preprocessor / spec_augment)")
    print(
        f"  {len(languages)} languages x {config['block_size']} tokens "
        f"+ blank + eos = {len(vocabulary) + 2}"
    )


if __name__ == "__main__":
    main()
