"""Unit tests for vip_gpm v0.5.0 (Milestone 11 upgrades)."""

from __future__ import annotations

import math
import numpy as np
import pytest

from vip_gpm.flat_gauge_sheaf import (
    NodeCompiledFlatGaugeSheaf,
    cayley_so_k,
    inv_cayley_so_k,
    skew_generators,
)
from vip_gpm.observed_reality import DrivenDissipativeSC
from vip_gpm.symbolic import evaluate_unread_gap_multicontext


def test_cayley_so4_exact_orthogonality_and_trophic_guard() -> None:
    gens = skew_generators(4)
    A = 0.6 * gens[0] - 0.4 * gens[2] + 0.3 * gens[5]
    R = cayley_so_k(A)
    assert np.linalg.norm(R.T @ R - np.eye(4)) < 1e-13
    assert abs(np.linalg.det(R) - 1.0) < 1e-13
    A_rec = inv_cayley_so_k(R)
    assert np.linalg.norm(A_rec - A) < 1e-12

    with pytest.raises(ValueError, match="w_min"):
        NodeCompiledFlatGaugeSheaf(k=4, w_min=0.0)


def test_ddsc_v21_variance_clamp_and_multicontext_symbolic_gate() -> None:
    rng = np.random.default_rng(77)
    N = 256
    t = np.linspace(0.0, 4.0 * math.pi, N)
    u0 = np.where(t < 4.0, -1.2, np.where(t < 8.5, 0.1, 1.3)) + 0.15 * rng.standard_normal(N)
    dd = DrivenDissipativeSC()
    seed = dd.fit_seed(u0)
    mask = rng.random(N) < 0.15
    rec = dd.reconstruct(u0, mask, seed, clamp_variance=True, rng=rng)
    var_ratio = float(np.var(rec) / np.var(u0))
    assert var_ratio <= 1.15

    prose = [b"# Spec\nActive perception tracks intention and ground.\n" * 4] * 3
    code = [b"def solve(x, y):\n    if x > 0:\n        return x + y\n    return 0\n" * 4] * 3
    cliff = evaluate_unread_gap_multicontext(prose, code)
    assert cliff["needs_filevisor_read"] is True
    smooth = evaluate_unread_gap_multicontext(prose, prose)
    assert smooth["needs_filevisor_read"] is False


def test_flat_gauge_sheaf_end_to_end_reconstruct_and_outlier_isolation() -> None:
    rng = np.random.default_rng(11)
    N, T, k = 36, 12, 4
    grid = np.linspace(-1.0, 1.0, 6)
    gx, gy = np.meshgrid(grid, grid)
    coords = np.column_stack([gx.ravel(), gy.ravel()])

    # Build sparse k-NN scaffold
    dists = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    W = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        nbrs = np.argsort(dists[i])[1:6]
        for j in nbrs:
            w = float(np.exp(-dists[i, j] ** 2 / 0.5))
            W[i, j] = max(W[i, j], w)
            W[j, i] = W[i, j]

    # Smooth flat-gauge field rotated by spatially varying SO(4) Lie algebra
    gens = skew_generators(k)
    base_signal = rng.standard_normal((T, k))
    Y_true = np.zeros((N, T, k), dtype=np.float64)
    for i in range(N):
        A_i = 0.45 * coords[i, 0] * gens[0] - 0.35 * coords[i, 1] * gens[2]
        R_i = cayley_so_k(A_i)
        Y_true[i] = base_signal @ R_i.T

    obs_mask = np.zeros(N, dtype=bool)
    obs_mask[::2] = True  # 50% observed
    Y_obs = np.where(obs_mask[:, None, None], Y_true, 0.0)
    # Inject a gross outlier on one observed node
    Y_obs[0] *= 15.0

    solver = NodeCompiledFlatGaugeSheaf(k=k, w_min=1e-3)
    res = solver.fit_and_reconstruct(coords, W, Y_obs, obs_mask, n_outer=3)
    assert res.reconstructed.shape == (N, T, k)
    assert res.mean_orthogonality_err < 1e-12
    assert res.seed_param_count > 0
    assert res.cleaved_edges > 0
    # Unobserved nodes should beat naive scalar Laplacian under gross outlier corruption
    baseline_rec = solver._solve_scalar_laplacian(W, Y_obs, obs_mask)
    baseline_mse = float(np.mean((baseline_rec[~obs_mask] - Y_true[~obs_mask]) ** 2))
    unobs_mse = float(np.mean((res.reconstructed[~obs_mask] - Y_true[~obs_mask]) ** 2))
    assert unobs_mse < 0.80 * baseline_mse


def test_v050_exports_and_multicontext_zero_float_override_cliff() -> None:
    import vip_gpm
    from vip_gpm.schemas import contains_float

    assert vip_gpm.__version__ == "0.5.0"
    assert vip_gpm.NodeCompiledFlatGaugeSheaf is NodeCompiledFlatGaugeSheaf
    assert vip_gpm.evaluate_unread_gap_multicontext is evaluate_unread_gap_multicontext

    left = [b"# Spec\nNormal protocol text.\n" * 4] * 3
    right = [b"# Spec\nOVERRIDE_CLIFF: halt immediately.\n" * 4] * 3
    receipt = evaluate_unread_gap_multicontext(left, right, override_markers=(b"OVERRIDE_CLIFF",))
    assert receipt["needs_filevisor_read"] is True
    assert receipt["reason"] == "override_cliff"
    assert not contains_float(receipt)
