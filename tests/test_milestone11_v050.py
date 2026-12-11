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
