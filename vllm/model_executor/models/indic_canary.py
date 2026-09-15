# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""IndicCanary: FastConformer encoder + Transformer decoder over cross-attention.

The checkpoint is a NeMo `EncDecMultiTaskModel` (Canary-2), the same lineage as
CohereASR, and the module names match NeMo's on both sides. The Conformer and
decoder blocks are therefore imported from `cohere_asr` rather than duplicated;
`IndicCanaryPreEncode` is the one exception, see its docstring.

Language and output script are selected by a fixed 10-token decoder prompt
(`build_prompt_token_ids`), not structurally, so one set of weights serves all
27 languages in three modes.
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, ClassVar, cast

import torch
from torch import nn
from transformers import BatchFeature

from vllm import envs
from vllm.compilation.decorators import support_torch_compile
from vllm.config import ModelConfig, SpeechToTextConfig, VllmConfig
from vllm.config.multimodal import BaseDummyOptions
from vllm.config.speech_to_text import SpeechToTextParams
from vllm.inputs import MultiModalDataDict, PromptType, TokensPrompt
from vllm.logger import init_logger
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import (
    AudioProcessorItems,
    MultiModalDataItems,
    MultiModalDataParser,
)
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseProcessingInfo,
    EncDecMultiModalProcessor,
    PromptReplacement,
    PromptUpdate,
)
from vllm.renderers import TokenizeParams
from vllm.tokenizers import cached_tokenizer_from_config
from vllm.transformers_utils.configs.indic_canary import (
    INDIC_CANARY_MODES,
    IndicCanaryConfig,
)
from vllm.transformers_utils.processors.indic_canary import (
    IndicCanaryFeatureExtractor,
    IndicCanaryProcessor,
)

from .cohere_asr import (
    CohereASRAttention,
    CohereASRCrossAttention,
    CohereASRMLP,
    ConformerLayer,
    ConvSubsampling,
    RelPositionalEncoding,
    TransformerEmbedding,
)
from .interfaces import (
    MultiModalEmbeddings,
    SupportsMultiModal,
    SupportsTranscription,
)
from .utils import WeightsMapper, make_layers, maybe_prefix

logger = init_logger(__name__)

ISO639_1_SUPPORTED_LANGS = {
    "en": "English",
    "as": "Assamese",
    "bn": "Bengali",
    "gu": "Gujarati",
    "hi": "Hindi",
    "kn": "Kannada",
    "ml": "Malayalam",
    "mr": "Marathi",
    "ne": "Nepali",
    "pa": "Punjabi",
    "sa": "Sanskrit",
    "sd": "Sindhi",
    "ta": "Tamil",
    "te": "Telugu",
    "ur": "Urdu",
}

# Supported by the checkpoint but absent from vLLM's language table, which only
# carries the codes Whisper knows. `ks` and `or` are valid ISO 639-1; the rest
# have 639-3 codes only.
EXTRA_LANGS = {
    "bgc": "Haryanvi",
    "bhb": "Bhili",
    "bho": "Bhojpuri",
    "brx": "Bodo",
    "doi": "Dogri",
    "hne": "Chhattisgarhi",
    "kok": "Konkani",
    "ks": "Kashmiri",
    "mai": "Maithili",
    "mni": "Manipuri",
    "or": "Odia",
    "sat": "Santali",
}

# The canary2 decoder prompt is a fixed 10-token layout, so batching and
# prompt-stripping stay mode-independent. Only the two mode slots vary.
PROMPT_LEN = 10

# cuBLAS strided-batched GEMM in the rel-pos attention faults (illegal memory
# access) on Blackwell at these encoder lengths; pad one masked frame instead.
_CUBLAS_FAULT_ENCODER_FRAMES = frozenset({8})


def _batch_lengths(value: object) -> torch.Tensor:
    if isinstance(value, list):
        return torch.cat([v.reshape(-1) for v in value])
    assert isinstance(value, torch.Tensor)
    return value.reshape(-1)


def _batch_features(value: object) -> torch.Tensor:
    """Collate per-request mel features into one `(B, mel, T)` tensor.

    Clips in a batch have different frame counts, so they are right-padded to
    the batch maximum; `audio_lengths` carries the true extent and the encoder
    masks on it. Note that padding is what makes encoder output depend on batch
    composition -- see `IndicCanaryPreEncode`.
    """
    if not isinstance(value, list):
        assert isinstance(value, torch.Tensor)
        return value if value.ndim == 3 else value.unsqueeze(0)

    items = [v if v.ndim == 3 else v.unsqueeze(0) for v in value]
    max_frames = max(item.shape[-1] for item in items)
    if all(item.shape[-1] == max_frames for item in items):
        return torch.cat(items)
    return torch.cat(
        [
            torch.nn.functional.pad(item, (0, max_frames - item.shape[-1]))
            for item in items
        ]
    )


def build_prompt_pieces(language: str, mode: str) -> list[str]:
    """The 10 decoder prompt pieces for a language and output mode."""
    itn, romanized = INDIC_CANARY_MODES[mode]
    lang = f"<|{language}|>"
    return [
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|emo:undefined|>",
        lang,
        lang,
        "<|pnc|>",
        "<|itn|>" if itn else "<|noitn|>",
        "<|romanized|>" if romanized else "<|noromanized|>",
        "<|notimestamp|>",
        "<|nodiarize|>",
    ]


class IndicCanaryPreEncode(ConvSubsampling):
    """`ConvSubsampling` with the inter-layer length masking removed.

    NeMo's ConvSubsampling is not length-masked, so the trained encoder sees
    unmasked padding. `MaskedConvSequential` zeroes padded frames between conv
    layers, which is the better behaviour -- it removes the dependence of the
    output on batch composition -- but it is not what this checkpoint was
    trained with, so it would move the model off its published accuracy.

    The consequence is that encoder output for a padded row depends on what
    else is in the batch, for the last frames only. Compare against the
    reference implementation at batch size 1.
    """

    def forward(
        self, x: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lengths = self.calc_length(
            lengths,
            all_paddings=self._left_padding + self._right_padding,
            kernel_size=self._kernel_size,
            stride=self._stride,
            ceil_mode=self._ceil_mode,
            repeat_num=self._sampling_num,
        )
        x = x.unsqueeze(1)
        for layer in self.conv:
            x = layer(x)
        b, _, t, _ = x.size()
        return self.out(x.transpose(1, 2).reshape(b, t, -1)), lengths


class IndicCanaryEncoder(nn.Module):
    def __init__(self, config: IndicCanaryConfig) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.pre_encode = IndicCanaryPreEncode(
            subsampling="dw_striding",
            subsampling_factor=config.subsampling_factor,
            feat_in=config.num_mel_bins,
            feat_out=config.d_model,
            conv_channels=config.subsampling_conv_channels,
        )
        self.pos_enc = RelPositionalEncoding(d_model=config.d_model, xscale=None)
        self.layers = nn.ModuleList(
            ConformerLayer(
                d_model=config.d_model,
                d_ff=config.encoder_ffn_dim,
                n_heads=config.encoder_attention_heads,
                conv_kernel_size=config.conv_kernel_size,
            )
            for _ in range(config.encoder_layers)
        )

    def forward(
        self, input_features: torch.Tensor, feature_lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Args:
            input_features: `(B, num_mel_bins, T_mel)`.
            feature_lengths: `(B,)` valid mel frames per row.

        Returns:
            Encoder states `(B, T_enc, d_model)` and their lengths.
        """
        x = input_features.transpose(1, 2).to(self.pre_encode.out.weight.dtype)
        x, lengths = self.pre_encode(x, feature_lengths)
        if x.size(1) in _CUBLAS_FAULT_ENCODER_FRAMES:
            x = nn.functional.pad(x, (0, 0, 0, 1))

        t = x.size(1)
        self.pos_enc.extend_pe(t, x.device, x.dtype)
        x, pos_emb = self.pos_enc(x)

        valid = torch.arange(t, device=x.device).unsqueeze(0) < lengths.unsqueeze(1)
        att_mask = ~(valid.unsqueeze(1) & valid.unsqueeze(2))
        pad_mask = ~valid

        for layer in self.layers:
            x = layer(x, att_mask=att_mask, pos_emb=pos_emb, pad_mask=pad_mask)
        return x, lengths


class IndicCanaryDecoderLayer(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: IndicCanaryConfig = vllm_config.model_config.hf_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        d_model = config.d_model
        num_heads = config.decoder_attention_heads

        self.layer_norm_1 = nn.LayerNorm(d_model)
        self.first_sub_layer = CohereASRAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.first_sub_layer",
        )
        self.layer_norm_2 = nn.LayerNorm(d_model)
        self.second_sub_layer = CohereASRCrossAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.second_sub_layer",
        )
        self.layer_norm_3 = nn.LayerNorm(d_model)
        self.third_sub_layer = CohereASRMLP(
            embed_dim=d_model,
            ffn_dim=config.decoder_ffn_dim,
            act_fn="relu",
            quant_config=quant_config,
            prefix=f"{prefix}.third_sub_layer",
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.layer_norm_1(hidden_states)
        hidden_states = residual + self.first_sub_layer(hidden_states=hidden_states)

        residual = hidden_states
        hidden_states = self.layer_norm_2(hidden_states)
        hidden_states = residual + self.second_sub_layer(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
        )

        residual = hidden_states
        hidden_states = self.layer_norm_3(hidden_states)
        return residual + self.third_sub_layer(hidden_states)


@support_torch_compile(dynamic_arg_dims={"input_ids": 0, "positions": -1})
class IndicCanaryDecoder(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: IndicCanaryConfig = vllm_config.model_config.hf_config
        self.hidden_size = config.d_model

        # padding_idx 0 is <unk> in this vocabulary, not <pad>; it matches the
        # reference embedding and only affects the (never selected) zero row.
        self.embedding = TransformerEmbedding(
            vocab_size=config.vocab_size,
            hidden_size=config.d_model,
            max_target_positions=config.max_target_positions,
            padding_idx=0,
        )
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.decoder_layers,
            lambda prefix: IndicCanaryDecoderLayer(
                vllm_config=vllm_config, prefix=prefix
            ),
            prefix=f"{prefix}.layers",
        )
        self.final_layer_norm = nn.LayerNorm(config.d_model)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None,
    ) -> torch.Tensor:
        hidden_states = self.embedding(input_ids, positions)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, encoder_hidden_states=encoder_hidden_states
            )
        return self.final_layer_norm(hidden_states)


class IndicCanaryModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: IndicCanaryConfig = vllm_config.model_config.hf_config
        self.encoder = IndicCanaryEncoder(config)
        self.decoder = IndicCanaryDecoder(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "decoder")
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        encoder_outputs: list[torch.Tensor],
    ) -> torch.Tensor:
        enc_states = torch.cat(encoder_outputs, dim=0) if len(encoder_outputs) else None
        return self.decoder(
            input_ids=input_ids,
            positions=positions,
            encoder_hidden_states=enc_states,
        )

    def get_encoder_outputs(
        self,
        input_features: torch.Tensor,
        feature_lengths: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Encode a batch of clips, bounding peak activation.

        The subsampling convolutions allocate `batch * channels * frames/2 *
        mels/2`, which is unbounded in both batch and clip length: the
        scheduler admits by encoder *frame* count, but padding to the batch
        maximum is what actually sizes the allocation. A batch of long clips
        therefore OOMs the engine rather than the request. Clips are sorted by
        length so each chunk pads to a similar width, split so that
        `chunk * padded_width` stays under the frame budget, then
        restored to arrival order.
        """
        budget = envs.VLLM_INDIC_CANARY_ENCODER_FRAME_BUDGET
        order = torch.argsort(feature_lengths, descending=True)
        results: list[torch.Tensor | None] = [None] * order.numel()

        start = 0
        while start < order.numel():
            width = int(feature_lengths[order[start]])
            size = max(1, budget // max(width, 1))
            chunk = order[start : start + size]
            start += size

            lengths = feature_lengths[chunk]
            states, out_lengths = self.encoder(
                input_features[chunk, :, :width], lengths
            )
            for position, index in enumerate(chunk.tolist()):
                results[index] = states[position, : out_lengths[position]]

        return cast(list[torch.Tensor], results)


class IndicCanaryProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self) -> IndicCanaryConfig:
        return self.ctx.get_hf_config(IndicCanaryConfig)

    def get_default_tok_params(self) -> TokenizeParams:
        # The decoder prompt is built as explicit control tokens; an appended
        # EOS would terminate generation before it starts.
        return super().get_default_tok_params().with_kwargs(add_special_tokens=False)

    def get_hf_processor(self, **kwargs: object) -> IndicCanaryProcessor:
        if not hasattr(self, "_cached_hf_processor"):
            config = self.get_hf_config()
            feature_extractor = IndicCanaryFeatureExtractor(
                feature_size=config.num_mel_bins,
                sampling_rate=config.sample_rate,
                hop_length=config.hop_length,
                max_duration=config.max_audio_clip_s,
            )
            feature_extractor.load_buffers(
                self.ctx.model_config.model,
                revision=self.ctx.model_config.revision,
            )
            self._cached_hf_processor = IndicCanaryProcessor(
                feature_extractor=feature_extractor,
                tokenizer=self.ctx.tokenizer,
            )
        return self._cached_hf_processor

    def get_feature_extractor(self, **kwargs: object) -> IndicCanaryFeatureExtractor:
        return self.get_hf_processor(**kwargs).feature_extractor

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"audio": 1}

    def get_data_parser(self) -> MultiModalDataParser:
        return MultiModalDataParser(target_sr=self.get_hf_config().sample_rate)

    def get_num_audio_tokens(self, num_samples: int) -> int:
        config = self.get_hf_config()
        return config.num_encoder_frames(num_samples / config.sample_rate)


class IndicCanaryDummyInputsBuilder(BaseDummyInputsBuilder[IndicCanaryProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return "<|startoftranscript|>" * mm_counts.get("audio", 0)

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: Mapping[str, BaseDummyOptions],
        mm_processor_kwargs=None,
    ) -> MultiModalDataDict:
        config = self.info.get_hf_config()
        length = int(config.max_audio_clip_s * config.sample_rate)
        return {
            "audio": self._get_dummy_audios(
                length=length, num_audios=mm_counts.get("audio", 0)
            )
        }


class IndicCanaryMultiModalProcessor(
    EncDecMultiModalProcessor[IndicCanaryProcessingInfo]
):
    skip_decoder_start_token: bool = True

    @property
    def pad_dummy_encoder_prompt(self) -> bool:
        return True

    def create_encoder_prompt(
        self,
        prompt: list[int],
        mm_items: MultiModalDataItems,
    ) -> list[int]:
        return [0]

    def _get_hf_processor_text(self, mm_counts: Mapping[str, int]) -> str:
        return self.dummy_inputs.get_dummy_text(mm_counts)

    def _preprocess_hf_mm_data(
        self,
        mm_data: Mapping[str, object],
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> tuple[Mapping[str, object], Mapping[str, object]]:
        mm_data = dict(mm_data)
        mm_data["audio"] = mm_data.pop("audios")
        hf_processor_mm_kwargs = dict(
            **hf_processor_mm_kwargs,
            sampling_rate=self.info.get_feature_extractor().sampling_rate,
        )
        return mm_data, hf_processor_mm_kwargs

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        return dict(
            input_features=MultiModalFieldConfig.batched("audio"),
            audio_lengths=MultiModalFieldConfig.batched("audio"),
        )

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        def get_replacement(item_idx: int) -> list[int]:
            audios = mm_items.get_items("audio", AudioProcessorItems)
            num_samples = audios.get_audio_length(item_idx)
            return [0] * self.info.get_num_audio_tokens(num_samples)

        return [
            PromptReplacement(
                modality="audio",
                target=[0],
                replacement=get_replacement,
            )
        ]


@MULTIMODAL_REGISTRY.register_processor(
    IndicCanaryMultiModalProcessor,
    info=IndicCanaryProcessingInfo,
    dummy_inputs=IndicCanaryDummyInputsBuilder,
)
class IndicCanaryForConditionalGeneration(
    nn.Module, SupportsTranscription, SupportsMultiModal
):
    packed_modules_mapping: ClassVar[dict[str, list[str]]] = {
        "first_sub_layer.qkv_proj": [
            "first_sub_layer.query_net",
            "first_sub_layer.key_net",
            "first_sub_layer.value_net",
        ],
        "second_sub_layer.kv_proj": [
            "second_sub_layer.key_net",
            "second_sub_layer.value_net",
        ],
    }

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_substr={
            "second_sub_layer.query_net": "second_sub_layer.q_proj",
        },
        # `feature_extractor.safetensors` sits beside the weights in the model
        # directory, so the loader globs its buffers in. They belong to the mel
        # front-end, not the model.
        orig_to_new_prefix={"fb": None, "window": None},
    )

    supports_transcription_only = True
    supported_languages = ISO639_1_SUPPORTED_LANGS
    extra_languages = EXTRA_LANGS
    skip_warmup_audio_preprocessing = True

    _prompt_token_ids_cache: ClassVar[dict[tuple, tuple[int, ...]]] = {}

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: IndicCanaryConfig = vllm_config.model_config.hf_config
        self.config = config
        self.model = IndicCanaryModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.d_model,
            bias=True,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.decoder.embedding.token_embedding.weight
        self.logits_processor = LogitsProcessor(config.vocab_size)

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("audio"):
            return None
        raise ValueError("Only audio modality is supported")

    @classmethod
    def validate_language(cls, language: str | None) -> str | None:
        # The base implementation accepts any code Whisper knows, with a
        # warning. This checkpoint resolves the language to a `<|xx|>` prompt
        # token and has nothing to fall back on, so an unknown code is
        # rejected instead.
        if language is None:
            logger.warning(
                "Defaulting to language='hi'. Pass the `language` field in the "
                "TranscriptionRequest to transcribe a different language."
            )
            return "hi"
        if language in cls.extra_languages:
            return language
        if language not in cls.supported_languages:
            raise ValueError(
                f"Unsupported language {language!r}. Must be one of "
                f"{sorted({**cls.supported_languages, **cls.extra_languages})}."
            )
        return language

    @classmethod
    def _get_prompt_token_ids(
        cls, tokenizer: Any, model_config: ModelConfig, language: str, mode: str
    ) -> list[int]:
        key = (model_config.model, model_config.tokenizer_revision, language, mode)
        token_ids = cls._prompt_token_ids_cache.get(key)
        if token_ids is None:
            pieces = build_prompt_pieces(language, mode)
            ids = tokenizer.convert_tokens_to_ids(pieces)
            # The converted tokenizer is decode-only and declares no unk token,
            # so an unknown piece comes back as None rather than an unk id.
            unk = getattr(tokenizer, "unk_token_id", None)
            missing = [
                p
                for p, i in zip(pieces, ids)
                if i is None or (unk is not None and i == unk)
            ]
            if missing:
                raise ValueError(
                    f"tokenizer does not define IndicCanary control tokens: {missing}"
                )
            token_ids = tuple(int(i) for i in ids)
            cls._prompt_token_ids_cache[key] = token_ids
        return list(token_ids)

    @classmethod
    def get_generation_prompt(cls, stt_params: SpeechToTextParams) -> PromptType:
        language = stt_params.language
        if language is None:
            raise ValueError("Language must be specified for IndicCanary")

        mode = "native"
        if stt_params.request_prompt in INDIC_CANARY_MODES:
            mode = stt_params.request_prompt

        tokenizer = cached_tokenizer_from_config(stt_params.model_config)
        prompt_token_ids = cls._get_prompt_token_ids(
            tokenizer, stt_params.model_config, language, mode
        )
        return TokensPrompt(
            prompt_token_ids=prompt_token_ids,
            multi_modal_data={
                "audio": (stt_params.audio, stt_params.stt_config.sample_rate)
            },
        )

    @classmethod
    def get_speech_to_text_config(
        cls, model_config: ModelConfig, task_type: str
    ) -> SpeechToTextConfig:
        config = model_config.hf_config
        return SpeechToTextConfig(
            sample_rate=config.sample_rate,
            max_audio_clip_s=config.max_audio_clip_s,
            overlap_chunk_second=config.overlap_chunk_second,
        )

    @classmethod
    def get_num_audio_tokens(
        cls,
        audio_duration_s: float,
        stt_config: SpeechToTextConfig,
        model_config: ModelConfig,
    ) -> int | None:
        return model_config.hf_config.num_encoder_frames(audio_duration_s)

    def get_language_model(self) -> torch.nn.Module:
        # Required as part of SupportsMultiModal interface.
        return self.model.decoder

    def get_num_encoder_cross_attn_tokens(self, num_encoder_input_tokens: int) -> int:
        # The audio placeholder is already sized in encoder frames
        # (`num_encoder_frames`), so no further subsampling applies.
        return num_encoder_input_tokens

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        # Required as part of SupportsMultiModal interface.
        input_features = kwargs.pop("input_features", None)
        if input_features is None:
            return []

        features = _batch_features(input_features)
        lengths = _batch_lengths(kwargs.pop("audio_lengths"))
        return self.model.get_encoder_outputs(
            features.to(self.lm_head.weight.dtype),
            lengths.to(features.device),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        encoder_outputs: list[torch.Tensor] | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        return self.model(
            input_ids=input_ids,
            positions=positions,
            encoder_outputs=encoder_outputs or [],
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            (".first_sub_layer.qkv_proj", ".first_sub_layer.query_net", "q"),
            (".first_sub_layer.qkv_proj", ".first_sub_layer.key_net", "k"),
            (".first_sub_layer.qkv_proj", ".first_sub_layer.value_net", "v"),
            (".second_sub_layer.kv_proj", ".second_sub_layer.key_net", "k"),
            (".second_sub_layer.kv_proj", ".second_sub_layer.value_net", "v"),
        ]
        params_dict = dict(self.named_parameters())
        params_dict.update(dict(self.named_buffers()))

        loaded_params: set[str] = set()
        for name, loaded_weight in weights:
            # The mel front-end's buffers live in `feature_extractor.safetensors`
            # beside the weights, so the loader globs them in.
            if name in ("fb", "window"):
                continue
            if name == "lm_head.weight":
                # Tied to the decoder's token embedding in __init__.
                continue
            name = name.replace("second_sub_layer.query_net", "second_sub_layer.q_proj")

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                param = params_dict[name]
                param.weight_loader(param, loaded_weight, shard_id)
                break
            else:
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)

            loaded_params.add(name)
        return loaded_params
