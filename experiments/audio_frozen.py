"""Deterministic zero-text-supervision acoustic sense frontend (`mel-spec-128`) for `src/senses.py`.

Implements a purely analytic, parameter-free multi-scale log-mel + temporal-dynamics
spectral encoder over raw PCM waveforms (Davis & Mermelstein 1980; Piczak 2015).
Zero learned weights and zero text/speech/CLAP supervision: satisfies Rule #0
(anti-LLM-smuggling) and `docs/sense-integration-plan.md` licence & interface rules.

Interface contract required by `src/senses.py`:
  - `WEIGHTS`, `SHA256` (hash of the canonical analytic mel filterbank matrix)
  - `load(device) -> model`
  - `layers(model, **options) -> fn(waveforms_tensor) -> {'mel128': codes_tensor}`

Inputs: raw float32 mono waveforms `(n, T)` in `[-1, 1]` resampled to `SAMPLE_RATE = 22050` Hz.
Outputs: `128`-dim float32 acoustic code (`32` mel-band mean, `32` std, `32` 90th-percentile peak,
`32` temporal-delta RMS — capturing timbre, stationarity, brief animal calls, and sharp impacts).
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


SAMPLE_RATE = 22050
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 32
F_MIN = 60.0
F_MAX = 10000.0
DIM = 4 * N_MELS  # 128

WEIGHTS = Path("analytic://mel-spec-128-slaney-v1")


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    f_min: float = F_MIN,
    f_max: float = F_MAX,
) -> np.ndarray:
    """Deterministic analytic triangular Mel filterbank of shape `(n_fft // 2 + 1, n_mels)`."""
    n_freqs = n_fft // 2 + 1
    freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)
    m_min, m_max = _hz_to_mel(f_min), _hz_to_mel(f_max)
    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
    hz_pts = np.array([_mel_to_hz(m) for m in m_pts], dtype=np.float64)

    fb = np.zeros((n_freqs, n_mels), dtype=np.float32)
    for m in range(n_mels):
        f_l, f_c, f_r = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs - f_l) / max(f_c - f_l, 1e-12)
        down = (f_r - freqs) / max(f_r - f_c, 1e-12)
        w = np.maximum(0.0, np.minimum(up, down))
        # Area-normalize each filterband so narrow low bands and wide high bands balance cleanly
        area = float(np.sum(w))
        if area > 1e-12:
            w = w / area
        fb[:, m] = w.astype(np.float32)
    return fb


_CANONICAL_FB = build_mel_filterbank()
SHA256 = hashlib.sha256(_CANONICAL_FB.tobytes()).hexdigest()


def verify_analytic_filterbank() -> bool:
    """Deterministic integrity check of the analytic filterbank."""
    return hashlib.sha256(build_mel_filterbank().tobytes()).hexdigest() == SHA256


class MelSpec128Frontend(nn.Module):
    """Parameter-free analytic PyTorch DSP frontend producing `128`-d log-mel + dynamics codes."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("fb", torch.from_numpy(_CANONICAL_FB.copy()))
        self.register_buffer("window", torch.hann_window(N_FFT, dtype=torch.float32))

    def forward(self, wavs: torch.Tensor) -> dict[str, torch.Tensor]:
        if wavs.dim() == 1:
            wavs = wavs.unsqueeze(0)
        x = wavs.float()
        # Peak/RMS normalize per clip so recording gain differences don't dominate timbre
        rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True).clamp(min=1e-8))
        x = x / rms

        spec = torch.stft(
            x,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            win_length=N_FFT,
            window=self.window,
            center=True,
            return_complex=True,
        )
        power = (spec.real * spec.real + spec.imag * spec.imag)  # (B, F, T)
        # Project power onto mel filterbank: (B, T, M)
        mel = torch.matmul(power.transpose(1, 2), self.fb)
        log_mel = torch.log1p(100.0 * mel.clamp(min=0.0))  # (B, T, 32)

        feat_mean = log_mel.mean(dim=1)
        feat_std = log_mel.std(dim=1, unbiased=False)
        # 90th-percentile peak energy captures transient barks, chirps, knocks, glass shatters
        k_idx = max(0, min(log_mel.shape[1] - 1, int(round(0.90 * (log_mel.shape[1] - 1)))))
        sorted_mel, _ = torch.sort(log_mel, dim=1)
        feat_q90 = sorted_mel[:, k_idx, :]
        # Temporal delta RMS captures attack/onset sharpness
        if log_mel.shape[1] >= 2:
            delta = log_mel[:, 1:, :] - log_mel[:, :-1, :]
            feat_delta = torch.sqrt(torch.mean(delta * delta, dim=1).clamp(min=1e-12))
        else:
            feat_delta = torch.zeros_like(feat_mean)

        code = torch.cat([feat_mean, feat_std, feat_q90, feat_delta], dim=-1)  # (B, 128)
        return {"mel128": code}


def load(device: str = "cpu") -> MelSpec128Frontend:
    return MelSpec128Frontend().to(device).eval().requires_grad_(False)


def layers(model: MelSpec128Frontend, chunk: int = 64):
    def fn(x: torch.Tensor) -> dict[str, torch.Tensor]:
        dev = model.fb.device
        parts = [model(x[i : i + chunk].to(dev)) for i in range(0, len(x), chunk)]
        return {k: torch.cat([p[k] for p in parts], dim=0) for k in parts[0]}
    return fn


def read_wav_mono_22k(path: Path, target_seconds: float = 5.0) -> np.ndarray:
    """Read a standard PCM WAV file deterministically as mono float32 at 22,050 Hz."""
    import wave

    with wave.open(str(path), "rb") as wf:
        n_ch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width {sampwidth} in {path}")

    if n_ch > 1:
        arr = arr.reshape(-1, n_ch).mean(axis=1)

    # Exact deterministic decimation / linear resample to 22,050 Hz
    target_len = int(round(target_seconds * SAMPLE_RATE))
    if sr == 2 * SAMPLE_RATE:
        # Exact 2x boxcar anti-aliased decimation (ESC-50 is 44,100 Hz -> 22,050 Hz!)
        even = (len(arr) // 2) * 2
        arr = 0.5 * (arr[:even:2] + arr[1:even:2])
    elif sr != SAMPLE_RATE and len(arr) > 1:
        new_len = max(1, int(round(len(arr) * (SAMPLE_RATE / float(sr)))))
        old_idx = np.linspace(0.0, len(arr) - 1, new_len, dtype=np.float64)
        arr = np.interp(old_idx, np.arange(len(arr), dtype=np.float64), arr).astype(np.float32)

    if len(arr) < target_len:
        out = np.zeros(target_len, dtype=np.float32)
        out[: len(arr)] = arr
        return out
    return np.ascontiguousarray(arr[:target_len], dtype=np.float32)
