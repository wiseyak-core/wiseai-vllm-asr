# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mel front-end for IndicCanary, numerically matching NeMo.

The mel filterbank and the analysis window are *loaded from the checkpoint*
rather than recomputed, so this cannot be expressed with the shared
`FilterbankFeatures` used by CohereASR: a recomputed filterbank differs from
the trained one in the last bits and that shift propagates through 32
Conformer layers. `IndicCanaryFeatureExtractor.load_buffers` reads them from
`feature_extractor.safetensors`.

Dither is training-only and inert here, so features are deterministic and safe
to cache.
"""

import numpy as np
import torch
from torch import nn
from transformers.feature_extraction_sequence_utils import SequenceFeatureExtractor
from transformers.feature_extraction_utils import BatchFeature
from transformers.processing_utils import ProcessorMixin

# NeMo's normalize_batch epsilon and log floor.
CONSTANT = 1e-5
LOG_ZERO_GUARD = 2**-24

FEATURE_FILE = "feature_extractor.safetensors"


class IndicCanaryFilterbank(nn.Module):
    """Preemphasis -> STFT -> power -> mel -> log -> per-feature normalize."""

    def __init__(
        self,
        num_mel_bins: int = 128,
        sampling_rate: int = 16000,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        preemph: float = 0.97,
    ) -> None:
        super().__init__()
        self.num_mel_bins = num_mel_bins
        self.sampling_rate = sampling_rate
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.preemph = preemph

        self.register_buffer(
            "window", torch.hann_window(win_length, periodic=False), persistent=False
        )
        self.register_buffer(
            "fb", torch.zeros(1, num_mel_bins, n_fft // 2 + 1), persistent=False
        )

    def get_seq_len(self, sample_lens: torch.Tensor) -> torch.Tensor:
        return torch.floor_divide(sample_lens, self.hop_length) + 1

    @torch.no_grad()
    def forward(
        self, audio: torch.Tensor, sample_lens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = audio.to(torch.float32)
        seq_len = self.get_seq_len(sample_lens).to(torch.long)
        if bool((seq_len <= 1).any()):
            # A single frame makes the unbiased std NaN; NeMo raises here too.
            raise ValueError("audio shorter than one hop (160 samples); pad to >= 1s")

        x = torch.cat((x[:, :1], x[:, 1:] - self.preemph * x[:, :-1]), dim=1)
        with torch.amp.autocast(x.device.type, enabled=False):
            x = torch.stft(
                x,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window.to(dtype=torch.float),
                center=True,
                return_complex=True,
            )
        x = torch.view_as_real(x)
        x = torch.sqrt(x.pow(2).sum(-1)).pow(2.0)
        with torch.amp.autocast(x.device.type, enabled=False):
            x = torch.matmul(self.fb.to(x.dtype), x)
        x = torch.log(x + LOG_ZERO_GUARD)

        b, _, t = x.shape
        steps = torch.arange(t, device=x.device).unsqueeze(0).expand(b, t)
        valid = (steps < seq_len.unsqueeze(1)).unsqueeze(1)
        denom = valid.squeeze(1).sum(dim=1).unsqueeze(1)
        mean = torch.where(valid, x, 0.0).sum(dim=2) / denom
        var = torch.sum(torch.where(valid, x - mean.unsqueeze(2), 0.0) ** 2, dim=2)
        std = torch.sqrt(var / (denom - 1.0)) + CONSTANT
        x = (x - mean.unsqueeze(2)) / std.unsqueeze(2)

        return x.masked_fill(~valid, 0.0), seq_len


class IndicCanaryFeatureExtractor(SequenceFeatureExtractor):
    model_input_names = ["input_features"]

    def __init__(
        self,
        feature_size: int = 128,
        sampling_rate: int = 16000,
        padding_value: float = 0.0,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        preemph: float = 0.97,
        max_duration: float = 45.0,
        **kwargs,
    ) -> None:
        super().__init__(
            feature_size=feature_size,
            sampling_rate=sampling_rate,
            padding_value=padding_value,
            **kwargs,
        )
        self.max_duration = max_duration
        self.hop_length = hop_length
        self._filterbank = IndicCanaryFilterbank(
            num_mel_bins=feature_size,
            sampling_rate=sampling_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            preemph=preemph,
        )

    @property
    def filterbank(self) -> IndicCanaryFilterbank:
        return self._filterbank

    def load_buffers(self, model_path: str, revision: str | None = None) -> None:
        """Load the trained filterbank and window from the checkpoint.

        Args:
            model_path: A local directory or a Hugging Face repo id.
            revision: Repo revision, when `model_path` is a repo id.
        """
        from safetensors.torch import load

        from vllm.transformers_utils.repo_utils import get_hf_file_bytes

        data = get_hf_file_bytes(FEATURE_FILE, model_path, revision=revision)
        if data is None:
            raise FileNotFoundError(f"{FEATURE_FILE} not found in {model_path}")

        tensors = load(data)
        self._filterbank.fb.copy_(tensors["fb"])
        self._filterbank.window.copy_(tensors["window"])

    def get_seq_len(self, num_samples: int) -> int:
        return num_samples // self.hop_length + 1

    def __call__(
        self,
        raw_speech: np.ndarray | list[float],
        sampling_rate: int | None = None,
        **kwargs,
    ) -> BatchFeature:
        if sampling_rate is not None and sampling_rate != self.sampling_rate:
            raise ValueError(
                f"expected {self.sampling_rate} Hz audio, got {sampling_rate}"
            )
        audio = torch.as_tensor(np.asarray(raw_speech), dtype=torch.float32)
        if audio.ndim == 1:
            audio = audio.unsqueeze(0)
        lengths = torch.tensor([audio.shape[-1]] * audio.shape[0])
        features, feat_lens = self._filterbank(audio, lengths)
        return BatchFeature({"input_features": features, "audio_lengths": feat_lens})


class IndicCanaryProcessor(ProcessorMixin):
    attributes = ["feature_extractor", "tokenizer"]
    feature_extractor_class = "IndicCanaryFeatureExtractor"
    tokenizer_class = "AutoTokenizer"

    def __init__(self, feature_extractor, tokenizer) -> None:
        super().__init__(feature_extractor, tokenizer)

    def __call__(self, audio=None, sampling_rate=None, **kwargs) -> BatchFeature:
        return self.feature_extractor(audio, sampling_rate=sampling_rate, **kwargs)
