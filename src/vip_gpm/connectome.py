"""
vip_gpm.connectome — Procedural Connectome Geometry & E/I Row-Balancing
=======================================================================
Implements the verified Milestone 6-7 connectome primitives:
  - `ei_balance_rows`: cortical E/I postsynaptic row balancing suppressing
    Perron-Frobenius dominant-mode collapse (BUG-04 fix).
  - `scale_spectral_radius`: pins spectral radius to edge-of-chaos / stability.
  - `build_modular_fns_connectome`: 24-byte FNS complex-boundary kernel +
    multi-module Poincare-disk hyperbolic mask (20.7x distractor-shock gain
    and 4.0x cross-module hierarchical integration gain vs Erdos-Renyi in M7).
"""

from __future__ import annotations

import math
import numpy as np

from .schemas import GeometricSeed


def effective_rank(W: np.ndarray) -> float:
    s = np.linalg.svd(W, compute_uv=False)
    p = s / (np.sum(s) + 1e-12)
    p = p[p > 1e-12]
    return float(math.exp(-np.sum(p * np.log(p))))


def scale_spectral_radius(W: np.ndarray, target_rho: float = 0.95) -> np.ndarray:
    rho = float(np.max(np.abs(np.linalg.eigvals(W))))
    if rho < 1e-12:
        return W.copy()
    return W * (target_rho / rho)


def ei_balance_rows(W: np.ndarray) -> np.ndarray:
    """Balances excitatory/inhibitory row sums on the existing sparse support."""
    W_bal = W.copy()
    for i in range(W_bal.shape[0]):
        pos_mask = W_bal[i] > 0
        neg_mask = W_bal[i] < 0
        e_sum = float(np.sum(W_bal[i, pos_mask]))
        i_sum = float(-np.sum(W_bal[i, neg_mask]))
        if e_sum > 1e-9 and i_sum > 1e-9:
            W_bal[i, neg_mask] *= e_sum / i_sum
    return W_bal


def build_modular_fns_connectome(
    n: int,
    density: float,
    seed: GeometricSeed,
    *,
    n_modules: int = 3,
    max_iter: int = 32,
) -> np.ndarray:
    """Synthesizes an (n, n) modular hyperbolic connectome from a 24-byte GeometricSeed."""
    span = 1.0 / max(seed.zoom, 1e-12)
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    u = np.linspace(-0.5, 0.5, n)[None, :]
    v = np.linspace(-0.5, 0.5, n)[:, None]
    idx = (np.arange(n * n, dtype=np.float64).reshape(n, n) * phi) % 1.0 - 0.5
    c = (seed.cx + span * (u + 0.15 * idx)) + 1j * (seed.cy + span * (v + 0.15 * np.roll(idx, 1, axis=1)))

    z = np.zeros_like(c)
    smooth = np.zeros((n, n), dtype=np.float64)
    escaped = np.zeros((n, n), dtype=bool)
    log_b = math.log(256.0)
    for it in range(1, max_iter + 1):
        active = ~escaped
        if not np.any(active):
            break
        z[active] = z[active] * z[active] + c[active]
        mag_sq = z.real * z.real + z.imag * z.imag
        newly = active & (mag_sq > 65536.0)
        if np.any(newly):
            smooth[newly] = it + 1.0 - np.log(np.log(np.maximum(np.sqrt(mag_sq[newly]), 1.0001)) / log_b) / math.log(2.0)
            escaped[newly] = True
    interior = ~escaped
    if np.any(interior):
        smooth[interior] = float(max_iter) + np.tanh(np.abs(z[interior])) * np.cos(np.angle(z[interior]))
    smooth = (smooth - np.mean(smooth)) / (np.std(smooth) + 1e-12)

    mod_id = np.arange(n) // max(1, (n // max(1, n_modules) + 1))
    base_angles = np.linspace(0.0, 2.0 * math.pi, max(1, n_modules), endpoint=False)
    angles = base_angles[mod_id % max(1, n_modules)] + 0.45 * ((np.arange(n) * phi) % 1.0 - 0.5)
    radii = 0.20 + 0.70 * ((np.arange(n) * (phi ** 2)) % 1.0)
    pts = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])

    diff_sq = np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=-1)
    nr_sq = np.sum(pts ** 2, axis=-1)
    denom = np.maximum((1.0 - nr_sq[:, None]) * (1.0 - nr_sq[None, :]), 1e-9)
    dist = np.arccosh(np.maximum(1.0 + 2.0 * diff_sq / denom, 1.0))

    mask = (dist <= np.quantile(dist, density)).astype(np.float64)
    np.fill_diagonal(mask, 0.0)
    signs = np.ones(n, dtype=np.float64)
    signs[np.argsort(radii)[: max(1, n // 4)]] = -1.0
    W = np.abs(smooth) * mask * signs[None, :]
    if seed.ei_row_balanced:
        W = ei_balance_rows(W)
    return scale_spectral_radius(W, seed.target_rho_ppm / 1_000_000.0)


def build_modular_fns_connectome_ppm(
    n: int,
    density_ppm: int,
    seed: GeometricSeed,
    *,
    n_modules: int = 3,
    max_iter: int = 32,
) -> np.ndarray:
    """Mathematics: use density = density_ppm / 10^6 to build the modular connectome."""
    if type(density_ppm) is not int or not 1 <= density_ppm <= 1_000_000:
        raise ValueError("density_ppm must be an integer from 1 through 1000000")
    return build_modular_fns_connectome(
        n,
        density=density_ppm / 1_000_000.0,
        seed=seed,
        n_modules=n_modules,
        max_iter=max_iter,
    )
