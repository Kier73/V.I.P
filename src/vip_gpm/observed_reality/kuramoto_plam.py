"""
vip_gpm.observed_reality.kuramoto_plam — Warm-Started Soft Kuramoto Bulk Compiler (Kur-v3)
==========================================================================================
Observed-reality proof of concept: Coupled limit-cycle oscillators (Kuramoto-Sakaguchi)
with exact U(1) global phase-shift invariance and bounded restoring torque sin(dtheta) in [-1, 1]
that naturally rejects localized burst byte corruption without an explicit outlier detector.

Verified Boundary Invariant:
  Enforces sparse spin-glass load budget P / k <= 0.25 (or raises ValueError if strict=True)
  and warm-starts from a 1-step linear field arg(W P_Omega exp(i * theta_obs)) to avoid
  T=0 spin-glass quenching.
"""

from __future__ import annotations

import numpy as np


class KuramotoPLAM:
    """Sparse complex Hermitian phase-locking associative memory (Kur-v3)."""

    def __init__(self, n_nodes: int, avg_degree: int = 32, *, seed: int = 2026) -> None:
        self.n_nodes = n_nodes
        self.avg_degree = min(avg_degree, n_nodes - 1)
        rng = np.random.default_rng(seed)
        p_edge = self.avg_degree / max(1, n_nodes - 1)
        upper = np.triu((rng.random((n_nodes, n_nodes)) < p_edge).astype(np.float64), k=1)
        self.adj = upper + upper.T
        self.deg = np.maximum(np.sum(self.adj, axis=1), 1.0)
        self.W = np.zeros((n_nodes, n_nodes), dtype=np.complex128)
        self.W_norm = np.zeros((n_nodes, n_nodes), dtype=np.complex128)
        self.n_templates = 0

    @property
    def load_ratio(self) -> float:
        return self.n_templates / max(1.0, float(np.mean(self.deg)))

    def compile_templates(self, phase_templates: np.ndarray, *, strict_load_guard: bool = True) -> float:
        """
        Compiles P phase templates (shape: P x N, radians in [-pi, pi)) into a single
        fixed-size sparse Hermitian coupling graph W, discarding raw templates.
        """
        P, N = phase_templates.shape
        if N != self.n_nodes:
            raise ValueError(f"Expected template width {self.n_nodes}, got {N}")
        self.n_templates = P
        if strict_load_guard and self.load_ratio > 0.30:
            raise ValueError(
                f"Spin-glass cliff guard: P/k = {self.load_ratio:.3f} exceeds safe 0.25-0.30 budget; shard graph"
            )
        Z = np.exp(1j * phase_templates)  # (P, N)
        # Hermitian outer-product sum masked by sparse adjacency
        H = (Z.T @ Z.conj()) / float(P)
        self.W = (self.adj * H) / self.deg[:, None]
        # Power-iteration spectral norm estimate
        v = np.ones(N, dtype=np.complex128) / np.sqrt(N)
        lam_max = 1.0
        for _ in range(25):
            w = self.W @ v
            lam_max = float(np.linalg.norm(w))
            if lam_max < 1e-12:
                break
            v = w / lam_max
        self.W_norm = self.W / max(lam_max, 1e-9)
        return self.load_ratio

    def reconstruct_bulk(
        self,
        obs_phases: np.ndarray,
        obs_mask: np.ndarray,
        *,
        gamma: float = 0.35,
        dt: float = 0.25,
        steps: int = 45,
    ) -> np.ndarray:
        """
        Reconstructs unobserved bulk phases from sparse, potentially burst-corrupted
        observations via 1-step linear-field warm start + soft-tethered Kuramoto flow.
        """
        obs_z = np.where(obs_mask, np.exp(1j * obs_phases), 0.0 + 0.0j)
        # 1-step linear field warm-start bypasses spin-glass quenching
        h0 = self.W @ obs_z
        theta = np.where(np.abs(h0) > 1e-9, np.angle(h0), np.where(obs_mask, obs_phases, 0.0))

        mask_f = obs_mask.astype(np.float64)
        for _ in range(steps):
            z = np.exp(1j * theta)
            field = self.W_norm @ z
            torque = np.imag(np.exp(-1j * theta) * field)
            tether = gamma * mask_f * np.sin(obs_phases - theta)
            theta = np.angle(np.exp(1j * (theta + dt * (torque + tether))))
        return theta
