# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AI4Bharat IndicConformer: a hybrid RNN-T/CTC ASR model for 22 Indic languages.

The model is non-autoregressive. One encoder pass plus a transducer (or CTC)
decode produces the entire transcript at prefill, before a single token has been
sampled. vLLM's transcription endpoint, however, reads tokens one scheduler step
at a time, so the finished hypothesis has to survive from prefill to the last
decode step.

It does so as ordinary per-request state on a `ModelState`:

* `embed_multimodal` runs the encoder and the decoder branch, and returns the
  transcript encoded into the multimodal embeddings, one token id per audio
  placeholder. vLLM's encoder cache keys these by `mm_hash` for free.
* `IndicConformerModelState.prepare_inputs_embeds` reads the ids back out at
  prefill and stores them in a per-request slot buffer.
* `IndicConformerModelState.prepare_inputs` gathers the id each row must emit
  this step and passes it to `forward` as `forced_token_ids`.

There is therefore no language model, no attention layer, and no KV cache: the
model is `IsAttentionFree`, so vLLM allocates no KV blocks and chunked prefill
is disabled automatically.
"""

from collections.abc import Iterable, Mapping
from typing import ClassVar, Literal

import torch
from torch import nn

from vllm import envs
from vllm.config import ModelConfig, SpeechToTextConfig, VllmConfig
from vllm.config.speech_to_text import SpeechToTextParams
from vllm.inputs.llm import PromptType
from vllm.logger import init_logger
from vllm.model_executor.models.indic_conformer_rnnt import (
    RNNTGreedyDecoder,
    ctc_greedy_decode,
)
from vllm.model_executor.models.interfaces import (
    IsAttentionFree,
    SupportsMultiModal,
    SupportsTranscription,
)
from vllm.model_executor.models.utils import (
    _merge_multimodal_embeddings,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFieldConfig
from vllm.multimodal.parse import MultiModalDataParser
from vllm.multimodal.processing import (
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
)
from vllm.multimodal.processing.dummy_inputs import BaseDummyInputsBuilder

# The prompt is a single placeholder token that the processor expands into one
# copy per encoder frame. Its id is arbitrary: it is never embedded, only
# counted.
AUDIO_TOKEN_ID = 0
AUDIO_PLACEHOLDER = "<|audio|>"

logger = init_logger(__name__)

SAMPLE_RATE = 16_000

# Token ids are carried from prefill to decode inside the multimodal embeddings.
# A bf16 mantissa is 8 bits, so an id up to 5633 is not exactly representable as
# a single float; splitting it into two base-128 digits keeps both halves under
# 128 and therefore exact in bf16, fp16 and fp32 alike.
_ID_RADIX = 128
_ID_HIGH = 0
_ID_LOW = 1
# Width of the carrier tensor. Only the two id channels are used; the rest is
# padding to keep the tensor a friendlier shape.
CARRIER_WIDTH = 8

# `compute_logits` emits a one-hot with this margin. It is large enough that the
# argmax survives division by any temperature the API accepts, so sampling
# parameters cannot corrupt a transcript that is already decided.
_LOGIT_MARGIN = 1e4


def num_audio_frames(num_mel_frames: torch.Tensor, config) -> torch.Tensor:
    """Encoder frames produced from `num_mel_frames` mel frames.

    Mirrors `ParakeetPreTrainedModel._get_subsampling_output_length`. The
    placeholder count must equal the encoder's real output length exactly: a
    one-frame disagreement is a hard assert inside
    `_merge_multimodal_embeddings`.
    """
    encoder = config.encoder_config
    kernel_size = encoder.get("subsampling_conv_kernel_size", 3)
    stride = encoder.get("subsampling_conv_stride", 2)
    num_layers = int(encoder["subsampling_factor"]).bit_length() - 1

    # NOTE: `all_paddings - kernel_size` is -1 for the default kernel size of 3,
    # not -2. Using -2 agrees with the encoder only when every intermediate
    # length is even, and silently drops the final frame otherwise.
    add_pad = (kernel_size - 1) // 2 * 2 - kernel_size
    lengths = num_mel_frames
    for _ in range(num_layers):
        lengths = torch.div(lengths + add_pad, stride, rounding_mode="floor") + 1
    return lengths


class IndicConformerProcessor:
    """Wraps the mel front-end and reports the placeholder count.

    Stands in for an HF `Processor`, which this checkpoint does not ship.
    """

    def __init__(self, feature_extractor, config):
        self.feature_extractor = feature_extractor
        self.config = config

    def __call__(
        self,
        text: str | None = None,
        audio=None,
        sampling_rate: int | None = None,
        language: str | None = None,
        **kwargs,
    ):
        from transformers.feature_extraction_utils import BatchFeature

        features = self.feature_extractor(
            audio, sampling_rate=sampling_rate or SAMPLE_RATE, return_tensors="pt"
        )
        # NOTE: size the placeholder count from the feature tensor, not the
        # attention mask. The extractor marks one fewer row valid than it
        # actually returns, and the encoder consumes every returned row.
        num_mel = torch.tensor([features["input_features"].shape[-2]])
        language = language or self.config.languages[0]

        return BatchFeature(
            {
                "input_features": features["input_features"],
                "num_frames": num_audio_frames(num_mel, self.config),
                "language_index": torch.tensor(
                    [self.config.language_index(language)], dtype=torch.long
                ),
            }
        )


class IndicConformerProcessingInfo(BaseProcessingInfo):
    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"audio": 1}

    def get_hf_processor(self, **kwargs) -> IndicConformerProcessor:
        from transformers import ParakeetFeatureExtractor

        feature_extractor = ParakeetFeatureExtractor.from_pretrained(
            self.ctx.model_config.model
        )
        return IndicConformerProcessor(feature_extractor, self.get_hf_config())

    def get_data_parser(self) -> MultiModalDataParser:
        return MultiModalDataParser(target_sr=SAMPLE_RATE, target_channels=1)


class IndicConformerDummyInputsBuilder(
    BaseDummyInputsBuilder[IndicConformerProcessingInfo]
):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return AUDIO_PLACEHOLDER * mm_counts.get("audio", 0)

    def get_dummy_mm_data(
        self, seq_len: int, mm_counts: Mapping[str, int], mm_options=None
    ):
        return {
            "audio": self._get_dummy_audios(
                length=30 * SAMPLE_RATE, num_audios=mm_counts.get("audio", 0)
            )
        }


class IndicConformerMultiModalProcessor(
    BaseMultiModalProcessor[IndicConformerProcessingInfo]
):
    def _preprocess_hf_mm_data(self, mm_data, hf_processor_mm_kwargs):
        # The data parser hands audio through under `audios`; the feature
        # extractor wants `audio` and needs to be told the sample rate.
        mm_data = dict(mm_data)
        if "audios" in mm_data:
            mm_data["audio"] = mm_data.pop("audios")
        return mm_data, {**hf_processor_mm_kwargs, "sampling_rate": SAMPLE_RATE}

    def _get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs):
        return {
            "input_features": MultiModalFieldConfig.batched("audio"),
            "num_frames": MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
            "language_index": MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
        }

    def _get_prompt_updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs):
        def replacement(item_idx: int):
            out_item = out_mm_kwargs["audio"][item_idx]
            num_frames = int(out_item["num_frames"].data)
            return [AUDIO_TOKEN_ID] * num_frames

        return [
            PromptReplacement(
                modality="audio", target=[AUDIO_TOKEN_ID], replacement=replacement
            )
        ]


@MULTIMODAL_REGISTRY.register_processor(
    IndicConformerMultiModalProcessor,
    info=IndicConformerProcessingInfo,
    dummy_inputs=IndicConformerDummyInputsBuilder,
)
class IndicConformerForTranscription(
    nn.Module, SupportsTranscription, SupportsMultiModal, IsAttentionFree
):
    supports_transcription_only: ClassVar[bool] = True

    # Only codes present in vLLM's ISO-639-1 table may appear here; the rest of
    # the checkpoint's 22 languages are accepted by `validate_language` below.
    supported_languages: ClassVar[Mapping[str, str]] = {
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

    # Supported by the checkpoint but absent from vLLM's language table, which
    # only carries the codes Whisper knows. `ks` and `or` are valid ISO 639-1;
    # the rest have 639-3 codes only.
    extra_languages: ClassVar[Mapping[str, str]] = {
        "brx": "Bodo",
        "doi": "Dogri",
        "kok": "Konkani",
        "ks": "Kashmiri",
        "mai": "Maithili",
        "mni": "Manipuri",
        "or": "Odia",
        "sat": "Santali",
    }

    @staticmethod
    def get_model_state_cls():
        from vllm.v1.worker.gpu.model_states.indic_conformer import (
            IndicConformerModelState,
        )

        return IndicConformerModelState

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        return AUDIO_PLACEHOLDER if modality == "audio" else None

    @classmethod
    def validate_language(cls, language: str | None) -> str | None:
        # The base implementation accepts any code Whisper knows, with a
        # warning. This checkpoint has a head per language and nothing to fall
        # back on, so an unknown code is rejected instead.
        if language is None or language in cls.extra_languages:
            return language
        if language not in cls.supported_languages:
            raise ValueError(
                f"Unsupported language {language!r}. Must be one of "
                f"{sorted({**cls.supported_languages, **cls.extra_languages})}."
            )
        return language

    @classmethod
    def get_generation_prompt(cls, stt_params: SpeechToTextParams) -> PromptType:
        language = stt_params.language or "hi"
        return {
            "prompt_token_ids": [AUDIO_TOKEN_ID],
            "multi_modal_data": {"audio": (stt_params.audio, SAMPLE_RATE)},
            "mm_processor_kwargs": {"language": language},
        }

    @classmethod
    def get_speech_to_text_config(
        cls, model_config: ModelConfig, task_type: Literal["transcribe", "translate"]
    ) -> SpeechToTextConfig:
        return SpeechToTextConfig(
            sample_rate=SAMPLE_RATE,
            max_audio_clip_s=30,
            overlap_chunk_second=1,
            min_energy_split_window_size=1600,
        )

    @classmethod
    def get_num_audio_tokens(
        cls,
        audio_duration_s: float,
        stt_config: SpeechToTextConfig,
        model_config: ModelConfig,
    ) -> int | None:
        num_mel = 1 + int(audio_duration_s * stt_config.sample_rate) // 160
        return int(num_audio_frames(torch.tensor([num_mel]), model_config.hf_config)[0])

    @classmethod
    def post_process_output(cls, text: str) -> str:
        # The vocabulary's word-initial marker decodes to a leading space.
        return text.strip()

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        self.model_config = vllm_config.model_config

        if not vllm_config.use_v2_model_runner:
            raise ValueError(
                "IndicConformer requires the V2 model runner, because it keeps "
                "its per-request transcript on a ModelState. Set "
                "VLLM_USE_V2_MODEL_RUNNER=1."
            )
        speculative_config = vllm_config.speculative_config
        if speculative_config is not None and speculative_config.method != "transcript":
            raise ValueError(
                "IndicConformer does not support speculative decoding: its "
                "output is fully determined at prefill. Use "
                "method='transcript', which replays that already-decided "
                "output several tokens per step instead of predicting it."
            )

        from transformers import ParakeetEncoder
        from transformers.models.parakeet.configuration_parakeet import (
            ParakeetEncoderConfig,
        )

        encoder_config = {
            key: value
            for key, value in config.encoder_config.items()
            if key != "model_type"
        }
        self.encoder = ParakeetEncoder(ParakeetEncoderConfig(**encoder_config))

        self.decoder_branch = config.decoder_branch
        self.blank_token_id = config.blank_token_id
        self.eos_token_id = config.eos_token_id
        self.block_size = config.block_size

        # The auxiliary CTC head is a single output over the aggregate
        # vocabulary plus one shared blank.
        self.ctc_head = nn.Conv1d(
            config.encoder_config["hidden_size"], config.blank_token_id + 1, 1
        )

        rnnt = config.rnnt
        self.rnnt = RNNTGreedyDecoder(
            encoder_hidden=rnnt["encoder_hidden"],
            pred_hidden=rnnt["pred_hidden"],
            joint_hidden=rnnt["joint_hidden"],
            num_layers=rnnt["pred_rnn_layers"],
            block_size=config.block_size,
            num_languages=len(config.languages),
            max_symbols=rnnt["max_symbols"],
            use_cuda_graph=envs.VLLM_INDIC_RNNT_CUDA_GRAPH,
        )

    def warmup_graphs(self, max_batch_size: int) -> int:
        """Pre-capture the RNN-T CUDA graphs. Call before serving starts.

        Capturing a conditional-node graph inside a live engine corrupts the
        capture and the next replay dies with `cudaErrorIllegalAddress`, so
        every graph the server will replay has to exist before the first
        request. Shapes that are not captured here decode eagerly.

        Args:
            max_batch_size: Largest number of audio items one encoder call can
                receive, from the multimodal budget.

        Returns:
            The number of graphs captured; 0 if the path is off or unsupported.
        """
        if self.decoder_branch != "rnnt" or not envs.VLLM_INDIC_RNNT_CUDA_GRAPH:
            return 0

        device = next(self.rnnt.parameters()).device
        if device.type != "cuda":
            return 0

        configured = envs.VLLM_INDIC_RNNT_GRAPH_BATCHES
        if configured:
            batches = [int(value) for value in configured.split(",") if value.strip()]
            dropped = [b for b in batches if b > max_batch_size]
            if dropped:
                logger.warning(
                    "VLLM_INDIC_RNNT_GRAPH_BATCHES: dropping %s, above the "
                    "multimodal budget of %d items per batch",
                    dropped, max_batch_size,
                )
            batches = [b for b in batches if 0 < b <= max_batch_size]
        else:
            # Every size is reachable: a batch is however many audio items the
            # scheduler grouped this step, not a power of two.
            batches = list(range(1, max_batch_size + 1))

        buckets_env = envs.VLLM_INDIC_RNNT_GRAPH_FRAME_BUCKETS
        if buckets_env:
            buckets = [int(v) for v in buckets_env.split(",") if v.strip()]
        else:
            # One bucket covering the longest clip the API accepts. Longer audio
            # is chunked upstream, so nothing exceeds it.
            stt_config = self.get_speech_to_text_config(
                self.model_config, "transcribe"
            )
            buckets = [
                self.get_num_audio_tokens(
                    float(stt_config.max_audio_clip_s),
                    stt_config,
                    self.model_config,
                )
            ]

        shapes = [(b, f) for b in batches for f in buckets]
        budget = envs.VLLM_INDIC_RNNT_GRAPH_MEM_MB * 2**20
        return self.rnnt.precapture_graphs(shapes, device, budget)

    def embed_multimodal(self, **kwargs) -> list[torch.Tensor]:
        """Transcribe, and return the transcript as multimodal embeddings.

        Each audio item becomes a `[frames, CARRIER_WIDTH]` tensor whose first
        two channels hold the token id the model must emit at that output
        position, EOS-padded.
        """
        features = kwargs["input_features"]
        num_frames = kwargs["num_frames"]
        language_index = kwargs["language_index"]

        items = (
            [item for item in features]
            if isinstance(features, list)
            else list(features)
        )
        language_index = torch.as_tensor(
            [int(value) for value in language_index], dtype=torch.long
        )
        frames = torch.as_tensor([int(value) for value in num_frames], dtype=torch.long)

        hidden = self._encode(items)
        lengths = frames.to(hidden.device)

        if self.decoder_branch == "rnnt":
            hypotheses = self.rnnt.decode(hidden.float(), lengths, language_index)
        else:
            logits = self.ctc_head(hidden.transpose(1, 2)).transpose(1, 2).float()
            hypotheses = ctc_greedy_decode(
                logits, lengths, language_index, self.block_size
            )

        return [
            self._encode_transcript(ids, int(frames[i]), hidden.device)
            for i, ids in enumerate(hypotheses)
        ]

    # Keep each encoder call wide enough to be worth its own launch, and only
    # split when doing so removes a real share of the padded work.
    _MIN_GROUP = 8
    _MIN_SAVING = 0.15

    @classmethod
    def _length_groups(cls, lengths: list[int]) -> list[list[int]]:
        """Partition item indices into groups of similar length.

        Padding every item to the batch's longest wastes half the encoder's
        work at width 32 on FLEURS-like traffic, because utterances run
        3.2-27.9 s. Sorting by length and encoding similar lengths together
        trades a few extra encoder calls for that waste, so it is only worth
        doing when the trade actually pays.
        """
        num_items = len(lengths)
        order = sorted(range(num_items), key=lambda i: lengths[i])
        # Padded work is proportional to `group size x group's longest item`.
        baseline = num_items * max(lengths)

        best_groups = [order]
        best_work = baseline
        for size in range(cls._MIN_GROUP, num_items):
            groups = [order[i : i + size] for i in range(0, num_items, size)]
            # A short tail would be its own narrow encoder call; fold it back.
            if len(groups) > 1 and len(groups[-1]) < cls._MIN_GROUP:
                groups[-2].extend(groups.pop())
            work = sum(len(group) * lengths[group[-1]] for group in groups)
            if work < best_work:
                best_work, best_groups = work, groups

        if best_work > baseline * (1 - cls._MIN_SAVING):
            return [list(range(num_items))]
        return best_groups

    def _encode(self, items: list[torch.Tensor]) -> torch.Tensor:
        """Pad ragged `[mel_frames, num_mel_bins]` items and run the encoder.

        Items are encoded in groups of similar length and scattered back into
        arrival order, so the caller sees one `[batch, frames, hidden]` tensor
        laid out exactly as if a single padded batch had been run.
        """
        device = next(self.encoder.parameters()).device
        dtype = next(self.encoder.parameters()).dtype
        lengths = [item.shape[-2] for item in items]

        groups = self._length_groups(lengths)
        encoded = [self._encode_group(items, group, device, dtype) for group in groups]

        if len(groups) == 1:
            return encoded[0]

        # Groups end at different widths; restore the full padded width so the
        # result is indistinguishable from a single-batch encode.
        width = max(hidden.shape[1] for hidden in encoded)
        out = encoded[0].new_zeros(len(items), width, encoded[0].shape[-1])
        for group, hidden in zip(groups, encoded):
            index = torch.as_tensor(group, device=out.device)
            out[index, : hidden.shape[1]] = hidden
        return out

    def _encode_group(
        self,
        items: list[torch.Tensor],
        group: list[int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        longest = max(items[i].shape[-2] for i in group)
        padded = torch.zeros(
            len(group), longest, items[0].shape[-1], device=device, dtype=dtype
        )
        mask = torch.zeros(len(group), longest, device=device, dtype=torch.long)
        for row, i in enumerate(group):
            length = items[i].shape[-2]
            padded[row, :length] = items[i].to(device=device, dtype=dtype)
            mask[row, :length] = 1

        return self.encoder(padded, attention_mask=mask).last_hidden_state

    def _encode_transcript(
        self, ids: torch.Tensor, num_frames: int, device: torch.device
    ) -> torch.Tensor:
        """Lay a hypothesis out over `num_frames` placeholder slots."""
        slots = torch.full((num_frames,), self.eos_token_id, dtype=torch.long)
        usable = min(len(ids), num_frames)
        if usable:
            slots[:usable] = ids[:usable].cpu()
        if len(ids) > num_frames:
            from vllm.logger import init_logger

            init_logger(__name__).warning(
                "Transcript of %d tokens truncated to %d placeholder slots; "
                "the tail of this utterance is lost.",
                len(ids),
                num_frames,
            )

        carrier = torch.zeros(num_frames, CARRIER_WIDTH, dtype=torch.float32)
        carrier[:, _ID_HIGH] = torch.div(slots, _ID_RADIX, rounding_mode="floor")
        carrier[:, _ID_LOW] = slots % _ID_RADIX
        return carrier.to(device)

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings=None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Text tokens carry nothing: every emitted id comes from the transcript.
        embeddings = torch.zeros(
            input_ids.shape[0],
            CARRIER_WIDTH,
            dtype=self.ctc_head.weight.dtype,
            device=input_ids.device,
        )
        if multimodal_embeddings is not None and is_multimodal is not None:
            embeddings = _merge_multimodal_embeddings(
                embeddings, multimodal_embeddings, is_multimodal=is_multimodal
            )
        return embeddings

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
        forced_token_ids: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Pass the forced token id through to `compute_logits`.

        Deliberately branch-free and static-shaped so it is CUDA-graph
        capturable. `forced_token_ids` is supplied by the model state; during a
        dummy or warmup run it is absent and zeros are emitted.
        """
        if forced_token_ids is None:
            return torch.zeros(
                positions.shape[0],
                CARRIER_WIDTH,
                dtype=self.ctc_head.weight.dtype,
                device=positions.device,
            )

        hidden = torch.zeros(
            forced_token_ids.shape[0],
            CARRIER_WIDTH,
            dtype=self.ctc_head.weight.dtype,
            device=forced_token_ids.device,
        )
        hidden[:, _ID_HIGH] = torch.div(
            forced_token_ids, _ID_RADIX, rounding_mode="floor"
        )
        hidden[:, _ID_LOW] = forced_token_ids % _ID_RADIX
        return hidden

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        token_ids = (
            hidden_states[:, _ID_HIGH].round().long() * _ID_RADIX
            + hidden_states[:, _ID_LOW].round().long()
        ).clamp_(0, self.config.vocab_size - 1)

        logits = torch.full(
            (hidden_states.shape[0], self.config.vocab_size),
            -_LOGIT_MARGIN,
            dtype=torch.float32,
            device=hidden_states.device,
        )
        logits.scatter_(1, token_ids.unsqueeze(1), _LOGIT_MARGIN)
        return logits

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        params.update(dict(self.named_buffers()))
        # Non-persistent buffers (e.g. the encoder's analytically derived
        # positional `inv_freq`) are absent from `state_dict` and from every
        # checkpoint, so they are not required; BatchNorm running stats are
        # persistent and so remain required.
        required = set(self.state_dict())
        loaded: set[str] = set()

        for name, tensor in weights:
            target_name = name
            if name.startswith("rnnt.joint.heads."):
                # `rnnt.joint.heads.<i>.<weight|bias>` indexes into the stacked
                # per-language head parameters.
                _, _, _, index, param = name.split(".")
                target_name = f"rnnt.joint.head_{param}"
                params[target_name].data[int(index)].copy_(tensor)
                loaded.add(target_name)
                continue

            param = params.get(target_name)
            if param is None:
                raise ValueError(f"unexpected checkpoint tensor {name!r}")
            param.data.copy_(tensor)
            loaded.add(target_name)

        missing = required - loaded
        if missing:
            raise ValueError(
                f"{len(missing)} parameters received no weights, e.g. "
                f"{sorted(missing)[:5]}"
            )

        # A near-tie in the transducer argmax changes the text, so the RNN-T
        # branch stays in fp32 even when the encoder runs in bf16.
        self.rnnt.float()
        return loaded
