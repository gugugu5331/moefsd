from __future__ import annotations

import math
from functools import lru_cache

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio


def normalize_waveform(waveform: torch.Tensor) -> torch.Tensor:
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    waveform = waveform - waveform.mean(dim=-1, keepdim=True)
    scale = waveform.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
    return waveform / scale


def crop_or_pad_waveform(
    waveform: torch.Tensor,
    target_length: int,
    random_crop: bool = False,
) -> torch.Tensor:
    current_length = waveform.size(-1)
    if current_length == target_length:
        return waveform
    if current_length > target_length:
        if random_crop:
            start = torch.randint(
                low=0,
                high=current_length - target_length + 1,
                size=(1,),
                device=waveform.device,
            ).item()
        else:
            start = 0
        return waveform[..., start : start + target_length]

    repeats = (target_length + current_length - 1) // current_length
    tiled = waveform.repeat(repeats)
    return tiled[:target_length]


class LogSpectrogramExtractor(nn.Module):
    def __init__(
        self,
        n_fft: int = 1024,
        hop_length: int = 160,
        win_length: int = 400,
        power: float = 2.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.transform = torchaudio.transforms.Spectrogram(
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            power=power,
            center=True,
        )

    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        specs = self.transform(waveforms)
        return torch.log(specs + self.eps)


@lru_cache(maxsize=32)
def _dct_matrix(size: int) -> torch.Tensor:
    basis = torch.zeros(size, size, dtype=torch.float32)
    scale = math.sqrt(2.0 / size)
    for k in range(size):
        for n in range(size):
            basis[k, n] = math.cos(math.pi * (n + 0.5) * k / size)
    basis[0] *= 1.0 / math.sqrt(2.0)
    basis *= scale
    return basis


def two_dimensional_dct(
    feature_map: torch.Tensor,
    out_freq: int = 64,
    out_time: int = 128,
) -> torch.Tensor:
    if feature_map.dim() != 3:
        raise ValueError(f"Expected (B, F, T), got {tuple(feature_map.shape)}")

    pooled = F.adaptive_avg_pool2d(feature_map.unsqueeze(1), (out_freq, out_time)).squeeze(1)
    dct_f = _dct_matrix(out_freq).to(device=pooled.device, dtype=pooled.dtype)
    dct_t = _dct_matrix(out_time).to(device=pooled.device, dtype=pooled.dtype)
    transformed = torch.einsum("af,bft,tc->bac", dct_f, pooled, dct_t.t())
    return transformed
