"""
vip_gpm.observed_reality.driven_dissipative_sc — Seeded Driven-Dissipative & Spectral-Cascade (DD-SC-v2.1)
==========================================================================================================
Observed-reality proof of concept: Open driven-dissipative phase separation coupled to a
Kolmogorov-like high-frequency spectral cascade. Prevents multi-generation autophagy
(variance & edge collapse) using a compact 14-scalar seed (12 quantiles + log-power-law
slope/intercept), upgraded with:
  1. Automatic band-limited noise-floor gating.
  2. Energy-conservation variance clamp (Milestone 11 fix for Milestone 8's +24.9%
     variance overshoot under repeated burst corruption).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True, slots=True)
class DDSeed:
    quantiles_q: tuple[float, ...]
    quantiles_v: tuple[float, ...]
    spec_a0: float
    spec_beta: float
    hf_energy_active: bool
    target_std: float = 1.0


class DrivenDissipativeSC:
    """14-scalar seeded driven-dissipative free-energy + masked spectral-cascade interpolator."""

    def __init__(self, n_quantiles: int = 12, hf_cutoff_frac: float = 0.10) -> None:
        self.n_quantiles = n_quantiles
        self.hf_cutoff_frac = hf_cutoff_frac

    def fit_seed(self, u0: np.ndarray) -> DDSeed:
        N = len(u0)
        qs = np.linspace(0.02, 0.98, self.n_quantiles)
        vs = np.quantile(u0, qs)

        spec = (np.abs(np.fft.rfft(u0)) ** 2) / float(N)
        k_start = max(2, int(round(N * self.hf_cutoff_frac)))
        k_end = len(spec)
        ks = np.arange(k_start, k_end, dtype=np.float64)
        hf_power = spec[k_start:k_end]
        total_power = float(np.sum(spec[1:]) + 1e-12)
        hf_share = float(np.sum(hf_power) / total_power)

        hf_active = hf_share >= 0.005
        if hf_active and len(ks) >= 4:
            log_k = np.log(ks)
            log_p = np.log(np.maximum(hf_power, 1e-9))
            beta, a0 = np.polyfit(log_k, log_p, 1)
        else:
            a0, beta = -20.0, -2.0

        return DDSeed(
            quantiles_q=tuple(float(x) for x in qs),
            quantiles_v=tuple(float(x) for x in vs),
            spec_a0=float(a0),
            spec_beta=float(beta),
            hf_energy_active=hf_active,
            target_std=float(np.std(u0) + 1e-9),
        )

    def reconstruct(
        self,
        y_obs: np.ndarray,
        obs_mask: np.ndarray,
        seed: DDSeed,
        *,
        macro_prior: np.ndarray | None = None,
        macro_weight: float = 0.0,
        steps: int = 60,
        kappa: float = 0.35,
        eta_pot_bulk: float = 0.35,
        clamp_variance: bool = True,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        N = len(y_obs)
        rng = rng or np.random.default_rng(2026)
        idx = np.arange(N)
        obs_idx = idx[obs_mask]
        if len(obs_idx) == 0:
            return macro_prior.copy() if macro_prior is not None else np.zeros(N)

        u = np.interp(idx, obs_idx, y_obs[obs_mask])
        if macro_prior is not None and macro_weight > 0.0:
            u = np.where(obs_mask, y_obs, (1.0 - macro_weight) * u + macro_weight * macro_prior)

        mask_f = obs_mask.astype(np.float64)
        for _ in range(steps):
            grad_r = np.roll(u, -1) - u
            grad_l = u - np.roll(u, 1)
            c_r = 1.0 / np.sqrt(1.0 + (grad_r / kappa) ** 2)
            c_l = 1.0 / np.sqrt(1.0 + (grad_l / kappa) ** 2)
            div = c_r * grad_r - c_l * grad_l
            tether = 0.45 * mask_f * (y_obs - u)
            anchor_pull = (
                macro_weight * 0.25 * (1.0 - mask_f) * (macro_prior - u)
                if (macro_prior is not None and macro_weight > 0.0)
                else 0.0
            )
            u = u + 0.18 * div + tether + anchor_pull

        ranks = np.argsort(np.argsort(u)) / max(1.0, float(N - 1))
        u_target_q = np.interp(ranks, np.array(seed.quantiles_q), np.array(seed.quantiles_v))
        eta = np.where(obs_mask, 0.05, eta_pot_bulk)
        u = (1.0 - eta) * u + eta * u_target_q

        if seed.hf_energy_active:
            U_f = np.fft.rfft(u)
            cur_p = (np.abs(U_f) ** 2) / float(N)
            k_start = max(2, int(round(N * self.hf_cutoff_frac)))
            ks = np.arange(k_start, len(U_f), dtype=np.float64)
            target_p = np.exp(seed.spec_a0 + seed.spec_beta * np.log(ks))
            deficit = np.maximum(0.0, target_p - cur_p[k_start:])
            inj_f = np.zeros_like(U_f)
            phases = rng.uniform(0.0, 2.0 * math.pi, size=len(ks))
            inj_f[k_start:] = np.sqrt(N * deficit) * np.exp(1j * phases)
            fluct = np.fft.irfft(inj_f, n=N)
            u = u + np.where(obs_mask, 0.0, fluct)

        # Energy-conservation variance clamp: prevents spectral-pump overshoot under burst corruption
        if clamp_variance and seed.target_std > 1e-6:
            cur_std = float(np.std(u))
            if cur_std > 1.04 * seed.target_std:
                mu = float(np.mean(u))
                scale = (1.02 * seed.target_std) / cur_std
                u = np.where(obs_mask, u, mu + scale * (u - mu))

        return u
