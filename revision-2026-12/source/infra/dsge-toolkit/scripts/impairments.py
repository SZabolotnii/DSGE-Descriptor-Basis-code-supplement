"""Parametric impairment injection for synthetic transmitter fingerprinting.

Per the DeepResearch report (2026-04-27), real OcuSync raw I/Q data with
multiple identical drone units is essentially unavailable in the public
domain. Synthesis-augmented training is therefore a first-class
methodology contribution. This module provides parametric impairment
injection covering the realistic AD9361-class transceiver impairments
that drive transmitter-specific fingerprints in commercial radios.

Each impairment is parametrically controlled and reproducible via seed.
For training data of M synthetic transmitters, draw M independent
impairment configurations from `default_impairment_distributions()` and
apply each via `apply_impairments(signal, config)`.

Implemented impairments (in physical order — the same order they appear
in a real RF chain):

    1. DC offset                  — constant additive Re/Im bias
    2. IQ amplitude imbalance     — ε ∈ [-3, 3]% gain mismatch I vs Q
    3. IQ phase imbalance         — ϕ ∈ [-3, 3]° non-orthogonality
    4. Phase noise (Lorentzian)   — frequency-dependent oscillator jitter
    5. Carrier frequency offset   — f_c drift, ppm-level (~1 ppm @ 5.8 GHz)
    6. PA non-linearity (Saleh)   — amplitude-amplitude + amp-phase distortion

Each impairment can be turned on/off independently. Defaults match
typical commercial AD9361-class transceiver datasheets (IQ ±3%, phase
noise -90 dBc/Hz @ 1 kHz). PA non-linearity uses the Saleh model standard
in Sat-Comm / 5G literature.

Usage:
    from impairments import default_impairment_distributions, apply_impairments

    rng = np.random.default_rng(42)
    M = 10  # number of synthetic transmitters
    configs = [draw_impairment_config(rng) for _ in range(M)]

    for tx_idx, config in enumerate(configs):
        x_clean = generate_ofdm_burst(...)         # your signal source
        x_imp = apply_impairments(x_clean, config, fs=20e6, fc=5.8e9)
        # x_imp is now "transmitter tx_idx's specific signature"
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

import numpy as np


# ----------- Configuration dataclass --------------------------------


@dataclass
class ImpairmentConfig:
    """Parameters defining one transmitter's impairment signature."""

    # DC offset (linear units relative to signal scale)
    dc_offset_re: float = 0.0
    dc_offset_im: float = 0.0

    # IQ amplitude imbalance (multiplier; 0.0 means perfect)
    iq_amplitude_imbalance: float = 0.0  # epsilon, dimensionless

    # IQ phase imbalance (degrees; 0.0 means perfect)
    iq_phase_imbalance_deg: float = 0.0

    # Phase noise (Lorentzian). dBc_at_offset is in dBc/Hz, offset_hz from carrier.
    phase_noise_dbc_per_hz_at_1k: float = -120.0  # very low = effectively off
    phase_noise_corner_hz: float = 1e3
    enable_phase_noise: bool = False

    # Carrier frequency offset (ppm of fc)
    cfo_ppm: float = 0.0

    # Saleh PA model: amplitude saturates, phase shifts with amplitude
    # alpha_a / beta_a control amplitude conversion: A_out = α_a·A / (1 + β_a·A²)
    # alpha_phi / beta_phi control phase: Φ(A) = α_φ·A² / (1 + β_φ·A²)
    pa_alpha_a: float = 1.0      # 1.0 = linear
    pa_beta_a: float = 0.0       # 0.0 = no saturation
    pa_alpha_phi: float = 0.0    # 0.0 = no AM-PM
    pa_beta_phi: float = 1.0
    enable_pa: bool = False

    # Bookkeeping
    transmitter_id: int | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ----------- Realistic distributions for AD9361-class radios --------


def default_impairment_distributions() -> dict[str, dict]:
    """Distribution parameters typical for commercial transceivers (AD9361-class).

    Keys map to ImpairmentConfig fields. Values describe the distribution
    type and parameters; use draw_impairment_config(rng) to sample.

    These are not "calibrated to a specific datasheet" — they are
    reasonable, diverse, and parametrically controlled so the resulting
    synthetic dataset has interpretable per-Tx variability.
    """
    return {
        "dc_offset_re": {"dist": "normal", "mean": 0.0, "std": 0.005},
        "dc_offset_im": {"dist": "normal", "mean": 0.0, "std": 0.005},
        "iq_amplitude_imbalance": {"dist": "uniform", "low": -0.03, "high": 0.03},
        "iq_phase_imbalance_deg": {"dist": "uniform", "low": -3.0, "high": 3.0},
        "phase_noise_dbc_per_hz_at_1k": {"dist": "uniform", "low": -95.0, "high": -85.0},
        "cfo_ppm": {"dist": "normal", "mean": 0.0, "std": 1.0},   # ~1 ppm RMS
        # PA: shape parameters per device
        "pa_alpha_a": {"dist": "uniform", "low": 1.0, "high": 1.05},
        "pa_beta_a": {"dist": "uniform", "low": 0.0, "high": 0.25},
        "pa_alpha_phi": {"dist": "uniform", "low": 0.0, "high": 0.3},
        "pa_beta_phi": {"dist": "uniform", "low": 0.5, "high": 2.0},
    }


def draw_impairment_config(rng: np.random.Generator,
                            transmitter_id: int | None = None,
                            enable_phase_noise: bool = True,
                            enable_pa: bool = True,
                            distributions: dict | None = None,
                            ) -> ImpairmentConfig:
    """Draw one transmitter's impairment vector from the distributions.

    Different transmitters get different draws; same `rng` state on subsequent
    calls produces deterministic differences. Within one call, all parameters
    are drawn independently — they are not correlated, which is the simplest
    realistic model.
    """
    dists = distributions or default_impairment_distributions()
    config_dict = {}
    for field_name, dist_spec in dists.items():
        kind = dist_spec["dist"]
        if kind == "normal":
            v = rng.normal(dist_spec["mean"], dist_spec["std"])
        elif kind == "uniform":
            v = rng.uniform(dist_spec["low"], dist_spec["high"])
        else:
            raise ValueError(f"Unknown distribution kind: {kind}")
        config_dict[field_name] = float(v)
    return ImpairmentConfig(
        transmitter_id=transmitter_id,
        enable_phase_noise=enable_phase_noise,
        enable_pa=enable_pa,
        **config_dict,
    )


# ----------- Apply impairments --------------------------------------


def _apply_dc_offset(x: np.ndarray, c: ImpairmentConfig) -> np.ndarray:
    return x + (c.dc_offset_re + 1j * c.dc_offset_im)


def _apply_iq_imbalance(x: np.ndarray, c: ImpairmentConfig) -> np.ndarray:
    """Standard model: y = (1+ε/2)·Re(x) + j(1-ε/2)·exp(-jϕ)·Im(x).

    Common simplifications use only ε for amplitude or only ϕ for phase;
    we apply both as independent perturbations. This is the form used in
    most SEI literature (Sankhe et al. 2020, Hanna et al. 2022).
    """
    eps = c.iq_amplitude_imbalance
    phi = np.deg2rad(c.iq_phase_imbalance_deg)
    re = (1.0 + eps / 2.0) * x.real
    im = (1.0 - eps / 2.0) * (np.cos(phi) * x.imag + np.sin(phi) * x.real)
    return re + 1j * im


def _apply_phase_noise(x: np.ndarray, c: ImpairmentConfig,
                        fs: float, rng: np.random.Generator) -> np.ndarray:
    """Lorentzian phase noise via filtered Gaussian innovations.

    Approximate: integrated white noise with variance set by dBc/Hz @ 1 kHz.
    Phase noise SSB level S_φ(f_offset) = 10^(L/10) [rad²/Hz], where L is dBc/Hz.
    For random walk model, integrated phase noise rms ≈ √(2 π S_φ(f_off) Δf).
    """
    if not c.enable_phase_noise:
        return x
    L_dbc = c.phase_noise_dbc_per_hz_at_1k
    S_phi = 10 ** (L_dbc / 10)  # rad²/Hz at 1 kHz offset
    # White Gaussian innovations driving the phase walk
    sigma_per_sample = np.sqrt(2 * np.pi * S_phi * fs)
    innov = rng.normal(0, sigma_per_sample, size=len(x))
    # Approximate integration with a leaky integrator (corner = c.phase_noise_corner_hz)
    alpha_leak = np.exp(-2 * np.pi * c.phase_noise_corner_hz / fs)
    phi = np.zeros(len(x))
    state = 0.0
    for i, v in enumerate(innov):
        state = alpha_leak * state + v
        phi[i] = state
    return x * np.exp(1j * phi)


def _apply_cfo(x: np.ndarray, c: ImpairmentConfig, fs: float,
               fc: float) -> np.ndarray:
    if c.cfo_ppm == 0.0:
        return x
    cfo_hz = c.cfo_ppm * 1e-6 * fc
    t = np.arange(len(x)) / fs
    return x * np.exp(2j * np.pi * cfo_hz * t)


def _apply_saleh_pa(x: np.ndarray, c: ImpairmentConfig) -> np.ndarray:
    """Saleh model: amplitude-amplitude + amplitude-phase non-linearities."""
    if not c.enable_pa:
        return x
    amp = np.abs(x)
    phase = np.angle(x)
    # AM-AM
    amp_out = c.pa_alpha_a * amp / (1.0 + c.pa_beta_a * amp ** 2)
    # AM-PM
    phase_shift = c.pa_alpha_phi * amp ** 2 / (1.0 + c.pa_beta_phi * amp ** 2)
    return amp_out * np.exp(1j * (phase + phase_shift))


def apply_impairments(
    x: np.ndarray,
    config: ImpairmentConfig,
    fs: float = 20e6,
    fc: float = 5.8e9,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply the full impairment chain to a complex signal.

    Order matches a real RF chain: baseband (DC, IQ) → upconversion
    impairments (CFO, phase noise) → PA. Each impairment is independent;
    disabling one (via config flags) skips it.

    Parameters
    ----------
    x : complex array — baseband signal
    config : ImpairmentConfig — transmitter-specific parameters
    fs : sample rate (Hz). Default 20 MHz, matches OcuSync 2/3.
    fc : carrier frequency (Hz). Default 5.8 GHz.
    rng : optional RNG for stochastic impairments (phase noise).
          If None, draws fresh internal RNG (non-reproducible).

    Returns
    -------
    y : impaired complex array of same length as x.
    """
    if rng is None:
        rng = np.random.default_rng()
    x = np.asarray(x, dtype=np.complex128)

    y = _apply_dc_offset(x, config)
    y = _apply_iq_imbalance(y, config)
    y = _apply_cfo(y, config, fs=fs, fc=fc)
    y = _apply_phase_noise(y, config, fs=fs, rng=rng)
    y = _apply_saleh_pa(y, config)

    return y.astype(np.complex64)


def make_synthetic_transmitter_dataset(
    signal_generator,
    n_transmitters: int = 4,
    n_signals_per_tx: int = 200,
    fs: float = 20e6,
    fc: float = 5.8e9,
    base_seed: int = 42,
    enable_phase_noise: bool = True,
    enable_pa: bool = True,
) -> dict:
    """Generate a multi-transmitter synthetic dataset for fingerprinting.

    Parameters
    ----------
    signal_generator : callable taking (rng) -> complex array
        E.g. an OFDM-burst generator. Each call produces one signal.
    n_transmitters : how many distinct synthetic Tx to simulate.
    n_signals_per_tx : signals per transmitter.

    Returns
    -------
    dict with keys X (complex array), y (Tx labels), configs (per-Tx
    ImpairmentConfig list), source descriptor.
    """
    rng = np.random.default_rng(base_seed)
    configs = [
        draw_impairment_config(
            rng, transmitter_id=tx_idx,
            enable_phase_noise=enable_phase_noise,
            enable_pa=enable_pa,
        )
        for tx_idx in range(n_transmitters)
    ]

    X_list, y_list = [], []
    for tx_idx, config in enumerate(configs):
        for _ in range(n_signals_per_tx):
            sig_clean = signal_generator(rng)
            sig_imp = apply_impairments(sig_clean, config, fs=fs, fc=fc, rng=rng)
            X_list.append(sig_imp)
            y_list.append(tx_idx)

    return {
        "X": np.array(X_list),
        "y": np.array(y_list),
        "configs": configs,
        "source": f"synthetic-{n_transmitters}tx (seed={base_seed})",
        "fs": fs,
        "fc": fc,
    }


__all__ = [
    "ImpairmentConfig",
    "default_impairment_distributions",
    "draw_impairment_config",
    "apply_impairments",
    "make_synthetic_transmitter_dataset",
]
