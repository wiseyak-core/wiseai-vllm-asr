# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""IndicCanary with a gated decoder adapter.

Serves checkpoints trained by `trainer_indic_transcribe`'s `gated_adapter`
tuning (`model/gated_adapter.py` in the training pipeline). The base model is
`indic_canary.py`, unchanged; this file adds one extra decoder layer that is
blended in per token::

    h      = layer_N(...)                        # base decoder output
    g      = sigmoid(W_o (phi(h W_g) * h W_v))   # (T, 1), in (0, 1)
    g      = g * s                               # s: per-request language scale
    h'     = h + g * (adapter(h) - h)            # adapter: its own decoder layer
    logits = lm_head(final_layer_norm(h'))

`s == 0` is exactly the base model, so languages the adapter was not trained
for (e.g. `en`) are served unchanged by the same engine.

Differences from the training code, all forced by how vLLM runs a model:

- Training attaches the adapter with forward hooks so the vendor modeling code
  stays untouched. Hooks do not survive torch.compile / CUDA graphs, so here
  the blend is written into the decoder's `forward`.
- Training grows the KV cache by hand (`_ensure_cache_slot`). Here the adapter
  layer is built with its own prefix (`...decoder.gated_adapter.layer`), so vLLM
  allocates its self- and cross-attention KV cache like any other layer.
- Training reads the language scale from the prompt in a pre-hook and keeps it
  per sequence. vLLM flattens all requests into one token batch and decode
  steps never see the prompt again, so the scale is resolved once per request
  by `IndicCanaryGatedModelState` (`v1/worker/gpu/model_states/`) and handed
  to `forward` as one value per token (`gate_lang_scale`).
- Training skips the adapter when every sequence's scale is 0. A data-dependent
  branch breaks CUDA graph capture, so the adapter layer always runs and a
  scale of 0 cancels it. Cost: one extra decoder layer of compute and KV cache.
- The learned language scales (`lang_logit`, `default_logit`) are fixed once
  the weights are loaded; inference never changes them.

Checkpoint layout: the base IndicCanary folder, plus

- `config.json`: `"architectures": ["IndicCanaryGatedForConditionalGeneration"]`
  and a `"gated_adapter"` block, the same dict the trainer writes to
  `gated_adapter.json` (`attach_gated_adapter` sets it on `model.config`).
- the adapter weights, either prefixed `model.decoder.gated_adapter.` or as
  the trainer saves them (`gated_adapter.safetensors`, keys `layer.*`,
  `gate.*`, `lang_logit`, `default_logit`); `load_weights` accepts both.

Requires Model Runner V2 (`VLLM_USE_V2_MODEL_RUNNER=1`, set by the ASR image).
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import ModelConfig, VllmConfig
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.tokenizers import cached_tokenizer_from_config

from .cohere_asr import TransformerEmbedding
from .indic_canary import (
    IndicCanaryDecoderLayer,
    IndicCanaryEncoder,
    IndicCanaryForConditionalGeneration,
    IndicCanaryModel,
)
from .utils import make_layers, maybe_prefix

#: Where the adapter sits in the vLLM module tree; prefixes its weight names.
ADAPTER_PREFIX = "model.decoder.gated_adapter."
#: Top-level names in the trainer's `gated_adapter.safetensors`.
_TRAINER_ADAPTER_ROOTS = ("layer.", "gate.")
_TRAINER_ADAPTER_PARAMS = ("lang_logit", "default_logit")

#: The language token sits inside the 10-token decoder prompt (same as training).
PROMPT_SCAN = 10

GATE_ACTIVATIONS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "glu": torch.sigmoid,
    "reglu": torch.relu,
    "geglu": nn.functional.gelu,
    "swiglu": nn.functional.silu,
}


@dataclass(frozen=True)
class GatedAdapterSettings:
    """The `gated_adapter` block of `config.json`, as the trainer writes it."""

    gate_hidden_dim: int
    gate_activation: str
    #: Language token id -> scale, in the trainer's order (it indexes `lang_logit`).
    lang_gate_ids: dict[int, float] | None
    default_scale: float
    lang_trainable: bool
    adapt_ids: frozenset[int] | None
    #: Language name -> scale. Informational in training; used here to check
    #: that `lang_gate_ids` still match the served tokenizer.
    lang_gate: dict[str, float] | None

    @classmethod
    def from_config(cls, config: Any) -> "GatedAdapterSettings":
        raw = getattr(config, "gated_adapter", None)
        if not isinstance(raw, dict):
            raise ValueError(
                "IndicCanaryGatedForConditionalGeneration needs a `gated_adapter` "
                "block in config.json (the trainer's gated_adapter.json)."
            )
        activation = raw.get("gate_activation", "glu")
        if activation not in GATE_ACTIVATIONS:
            raise ValueError(
                f"gated_adapter.gate_activation={activation!r}; "
                f"expected one of {sorted(GATE_ACTIVATIONS)}"
            )
        ids = raw.get("lang_gate_ids")
        adapt = raw.get("adapt_ids")
        settings = cls(
            gate_hidden_dim=int(raw.get("gate_hidden_dim", 3072)),
            gate_activation=activation,
            lang_gate_ids=({int(k): float(v) for k, v in ids.items()} if ids else None),
            default_scale=float(raw.get("default_scale", 0.0)),
            lang_trainable=bool(raw.get("lang_trainable", False)),
            adapt_ids=frozenset(int(i) for i in adapt) if adapt is not None else None,
            lang_gate=dict(raw["lang_gate"]) if raw.get("lang_gate") else None,
        )
        if settings.adapt_ids is not None and not (
            settings.lang_trainable and settings.lang_gate_ids
        ):
            raise ValueError(
                "gated_adapter.adapt_ids needs lang_trainable and lang_gate_ids"
            )
        return settings

    @property
    def learned_ids(self) -> list[int]:
        """Token ids whose scale is learned, in `lang_logit` order.

        Mirrors `GatedDecoderAdapter.__init__`: with `adapt_ids` every listed
        language is learned, otherwise only the switched-on ones (scale > 0).
        """
        if not (self.lang_trainable and self.lang_gate_ids):
            return []
        learn_all = self.adapt_ids is not None
        return [t for t, v in self.lang_gate_ids.items() if learn_all or v > 0]


class GluGate(nn.Module):
    """Per-token scalar gate: `sigmoid(W_o (phi(x W_g) * x W_v))`.

    Same module names as the trainer's `GluGate`, so its weights load as-is.
    Plain `nn.Linear`: the gate is small and replicated, not tensor-parallel.
    """

    def __init__(self, d_model: int, hidden_dim: int, activation: str) -> None:
        super().__init__()
        self.phi = GATE_ACTIVATIONS[activation]
        self.value = nn.Linear(d_model, hidden_dim)
        self.gate = nn.Linear(d_model, hidden_dim)
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.out(self.phi(self.gate(hidden)) * self.value(hidden)))


class IndicCanaryGatedAdapter(nn.Module):
    """The extra decoder layer, its gate, and the learned language scales."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        settings: GatedAdapterSettings,
        prefix: str,
    ) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        d_model = config.d_model
        self.settings = settings
        # Own prefix -> own Attention layers -> own KV cache. vLLM orders KV
        # caches by the single integer in each attention layer's name, so the
        # adapter takes index `decoder_layers` (one past the base layers, the
        # cache slot training gives it too). Only the attention-layer names
        # carry it; the module path, and so the weight names, stay `layer.*`.
        self.layer = IndicCanaryDecoderLayer(
            vllm_config=vllm_config,
            prefix=f"{prefix}.layers.{config.decoder_layers}",
        )
        self.gate = GluGate(d_model, settings.gate_hidden_dim, settings.gate_activation)
        # The trainer saves these only when they exist; creating them under the
        # same condition keeps vLLM's strict "every weight loaded" check honest.
        learned = settings.learned_ids
        if learned:
            self.lang_logit = nn.Parameter(
                torch.zeros(len(learned), dtype=torch.float32), requires_grad=False
            )
        if settings.adapt_ids is not None:
            self.default_logit = nn.Parameter(
                torch.zeros((), dtype=torch.float32), requires_grad=False
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None,
        gate_lang_scale: torch.Tensor,
    ) -> torch.Tensor:
        adapted = self.layer(hidden_states, encoder_hidden_states=encoder_hidden_states)
        g = self.gate(hidden_states) * gate_lang_scale.to(
            hidden_states.dtype
        ).unsqueeze(-1)
        return hidden_states + g * (adapted - hidden_states)

    def language_scales(self) -> tuple[dict[int, float] | None, float]:
        """`(token id -> scale, scale for unlisted languages)`, fixed after load.

        `(None, 1.0)` when the adapter has no language switch: the gate alone
        decides for every request, as in training with `lang_gate=None`.
        """
        s = self.settings
        if s.lang_gate_ids is None:
            return None, 1.0
        scales = dict(s.lang_gate_ids)
        learned = s.learned_ids
        if learned:
            values = torch.sigmoid(self.lang_logit.detach().float()).tolist()
            scales.update(zip(learned, values))
        if s.adapt_ids is not None:
            default = float(torch.sigmoid(self.default_logit.detach().float()))
        else:
            default = s.default_scale
        return scales, default


@support_torch_compile(
    dynamic_arg_dims={"input_ids": 0, "positions": -1, "gate_lang_scale": 0}
)
class IndicCanaryGatedDecoder(nn.Module):
    """`IndicCanaryDecoder` plus the gated adapter after the last layer.

    Not a subclass: `IndicCanaryDecoder` is already wrapped by
    `support_torch_compile`, and its forward signature has no room for the
    per-token scale.
    """

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        settings: GatedAdapterSettings,
        prefix: str = "",
    ) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.hidden_size = config.d_model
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
        self.gated_adapter = IndicCanaryGatedAdapter(
            vllm_config=vllm_config,
            settings=settings,
            prefix=f"{prefix}.gated_adapter",
        )
        self.final_layer_norm = nn.LayerNorm(config.d_model)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None,
        gate_lang_scale: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.embedding(input_ids, positions)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, encoder_hidden_states=encoder_hidden_states
            )
        # Training hooks the adapter onto the last layer's output, i.e. before
        # the final norm; same place here.
        hidden_states = self.gated_adapter(
            hidden_states, encoder_hidden_states, gate_lang_scale
        )
        return self.final_layer_norm(hidden_states)


class IndicCanaryGatedModel(IndicCanaryModel):
    """`IndicCanaryModel` with the gated decoder; the encoder is unchanged."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        settings: GatedAdapterSettings,
        prefix: str = "",
    ) -> None:
        # Skip IndicCanaryModel.__init__: it would build (and register the KV
        # cache of) a second, ungated decoder.
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        self.encoder = IndicCanaryEncoder(config)
        self.decoder = IndicCanaryGatedDecoder(
            vllm_config=vllm_config,
            settings=settings,
            prefix=maybe_prefix(prefix, "decoder"),
        )

    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        encoder_outputs: list[torch.Tensor],
        gate_lang_scale: torch.Tensor,
    ) -> torch.Tensor:
        enc_states = torch.cat(encoder_outputs, dim=0) if len(encoder_outputs) else None
        return self.decoder(
            input_ids=input_ids,
            positions=positions,
            encoder_hidden_states=enc_states,
            gate_lang_scale=gate_lang_scale,
        )


class IndicCanaryGatedForConditionalGeneration(IndicCanaryForConditionalGeneration):
    """IndicCanary + gated decoder adapter. Prompting, audio processing and
    transcription behaviour are inherited unchanged."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # Mirrors IndicCanaryForConditionalGeneration.__init__ with the gated
        # model; calling it would build the base model as well.
        nn.Module.__init__(self)
        if not vllm_config.use_v2_model_runner:
            raise ValueError(
                "IndicCanaryGatedForConditionalGeneration needs Model Runner V2 "
                "(VLLM_USE_V2_MODEL_RUNNER=1): the per-request language scale "
                "is supplied by its ModelState."
            )
        config = vllm_config.model_config.hf_config
        self.config = config
        self.gated_settings = GatedAdapterSettings.from_config(config)
        self.model = IndicCanaryGatedModel(
            vllm_config=vllm_config,
            settings=self.gated_settings,
            prefix=maybe_prefix(prefix, "model"),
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

    def get_model_state_cls(self) -> type:
        # Picked up by `resolve_model_state_cls`; imported lazily so the model
        # module does not pull in the worker at import time.
        from vllm.v1.worker.gpu.model_states.indic_canary_gated import (
            IndicCanaryGatedModelState,
        )

        return IndicCanaryGatedModelState

    def gated_language_scales(self) -> tuple[dict[int, float] | None, float]:
        return self.model.decoder.gated_adapter.language_scales()

    def check_gated_language_ids(self, model_config: ModelConfig) -> None:
        """Fail at startup if `lang_gate_ids` no longer match the tokenizer.

        The ids were taken from the training tokenizer; a mismatch would switch
        the adapter on for the wrong languages without any other symptom.
        """
        s = self.gated_settings
        if not (s.lang_gate and s.lang_gate_ids):
            return
        tokenizer = cached_tokenizer_from_config(model_config)
        names = list(s.lang_gate)
        ids = tokenizer.convert_tokens_to_ids([f"<|{lang}|>" for lang in names])
        served = {lang: i for lang, i in zip(names, ids)}
        if set(served.values()) != set(s.lang_gate_ids):
            raise ValueError(
                "gated_adapter.lang_gate_ids do not match the served tokenizer: "
                f"config has {sorted(s.lang_gate_ids)}, tokenizer maps "
                f"{served}."
            )

    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        encoder_outputs: list[torch.Tensor] | None = None,
        gate_lang_scale: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        if gate_lang_scale is None:
            raise RuntimeError(
                "gate_lang_scale missing: IndicCanaryGatedModelState was not used"
            )
        return self.model(
            input_ids=input_ids,
            positions=positions,
            encoder_outputs=encoder_outputs or [],
            gate_lang_scale=gate_lang_scale,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(_with_adapter_prefix(weights))


def _with_adapter_prefix(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterable[tuple[str, torch.Tensor]]:
    """Accept the trainer's `gated_adapter.safetensors` dropped in unrenamed.

    vLLM loads every `*.safetensors` in the model folder, so the adapter file
    can sit beside `model.safetensors`. Its keys are relative to the adapter
    (`layer.*`, `gate.*`, `lang_logit`, `default_logit`); base weights all start
    with `model.` or `lm_head.`, so the two never collide.
    """
    for name, tensor in weights:
        if name.startswith(_TRAINER_ADAPTER_ROOTS) or name in _TRAINER_ADAPTER_PARAMS:
            name = ADAPTER_PREFIX + name
        yield name, tensor


def prompt_language_scale(
    prompt_token_ids: Sequence[int],
    scales: dict[int, float] | None,
    default: float,
) -> float:
    """The gate scale for one request, from its decoder prompt.

    Mirrors `GatedDecoderAdapter.scales_for`: scan the first `PROMPT_SCAN`
    tokens; a listed language token sets the scale (later entries win, as in
    training), anything else gets `default`.
    """
    if scales is None:
        return default
    head = set(prompt_token_ids[:PROMPT_SCAN])
    scale = default
    for token, value in scales.items():
        if token in head:
            scale = value
    return scale
