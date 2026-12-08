"""
vip_gpm.observed_reality.immune_cs_shm — Epitope-Masked Clonal Selection, SHM & Negative Selection
==================================================================================================
Observed-reality proof of concept: Vertebrate adaptive immunity under sparse coordinate/byte
observability (p_obs in [0.20, 0.50]). Uses epitope-masked affinity normalized by observed
cardinality ||m_t||_1, coordinate-masked inverse-affinity SHM, homeostatic apoptosis, and
negative-selection OOD gating — with an explicit online linear fallback guard below p_obs <= 0.12.
"""

from __future__ import annotations

import math
from typing import Tuple
import numpy as np


class ImmuneCSSHM:
    """Backprop-free streaming seed compiler with epitope masking and negative selection."""

    def __init__(
        self,
        dim: int,
        n_receptors: int = 48,
        *,
        tau_init: float = 1.25,
        eta: float = 0.25,
        sigma0: float = 0.25,
        beta_shm: float = 1.5,
        theta_novel: float = 0.35,
        use_negative_selection: bool = True,
        seed: int = 2026,
    ) -> None:
        self.dim = dim
        self.n_receptors = n_receptors
        self.eta = eta
        self.sigma0 = sigma0
        self.beta_shm = beta_shm
        self.theta_novel = theta_novel
        self.use_negative_selection = use_negative_selection
        self.rng = np.random.default_rng(seed)

        self.receptors = self.rng.normal(0.0, 0.5, size=(n_receptors, dim))
        self.labels = np.array([0 if i < n_receptors // 2 else 1 for i in range(n_receptors)], dtype=int)
        self.taus = np.full(n_receptors, tau_init, dtype=np.float64)
        self.stim = np.zeros(n_receptors, dtype=np.float64)
        self._running_self_aff = 0.65
        # Guard fallback: online linear weights for ultra-sparse packets (p_obs <= 0.12)
        self._w_lin = np.zeros(dim, dtype=np.float64)
        self._b_lin = 0.0

    def _affinities(self, x: np.ndarray, mask: np.ndarray) -> np.ndarray:
        obs_cnt = max(1.0, float(np.sum(mask)))
        diff = (self.receptors - x[None, :]) * mask[None, :]
        dist2 = np.sum(diff ** 2, axis=1)
        return np.exp(-dist2 / (2.0 * (self.taus ** 2) * obs_cnt))

    def predict_proba(self, x: np.ndarray, mask: np.ndarray) -> Tuple[float, bool]:
        """Returns (P(threat=1), used_linear_fallback)."""
        p_obs = float(np.mean(mask))
        if p_obs <= 0.12:
            # Cliff guard: fall back to additive linear projection below 12% observability
            logit = float(np.dot(self._w_lin, x * mask) + self._b_lin)
            return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit)))), True

        aff = self._affinities(x, mask)
        self_mask = self.labels == 0
        threat_mask = self.labels == 1
        s0 = float(np.max(aff[self_mask])) if np.any(self_mask) else 0.0
        s1 = float(np.max(aff[threat_mask])) if np.any(threat_mask) else 0.0
        prob = s1 / (s0 + s1 + 1e-9)

        if self.use_negative_selection and s0 < 0.55 * self._running_self_aff:
            prob = max(prob, 0.80)
        return prob, False

    def update(self, x: np.ndarray, mask: np.ndarray, y: int) -> None:
        # Keep lightweight linear fallback synced
        p_lin = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(np.dot(self._w_lin, x * mask) + self._b_lin)))))
        err = float(y) - p_lin
        self._w_lin += 0.05 * err * (x * mask)
        self._b_lin += 0.05 * err

        aff = self._affinities(x, mask)
        cls_idx = np.where(self.labels == y)[0]
        best_local = int(np.argmax(aff[cls_idx]))
        k_star = int(cls_idx[best_local])
        a_star = float(aff[k_star])

        if y == 0:
            self._running_self_aff = 0.95 * self._running_self_aff + 0.05 * a_star

        self.stim *= 0.98
        if a_star < self.theta_novel:
            # Homeostatic apoptosis: replace least-stimulated stale receptor of same class
            stale_idx = int(cls_idx[int(np.argmin(self.stim[cls_idx]))])
            self.receptors[stale_idx] = np.where(mask > 0, x, self.receptors[stale_idx])
            self.stim[stale_idx] = 1.0
        else:
            # Coordinate-masked inverse-affinity somatic hypermutation (SHM)
            mut_std = self.sigma0 * math.exp(-self.beta_shm * a_star)
            delta = (self.eta * (x - self.receptors[k_star]) + self.rng.normal(0.0, mut_std, size=self.dim)) * mask
            self.receptors[k_star] += delta
            self.stim[k_star] += 1.0
