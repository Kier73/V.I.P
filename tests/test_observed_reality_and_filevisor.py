"""
Unit & property tests for vip_gpm v0.2.0:
  - FileVisorRangeClient (BUG-02 strided guard, strong ETag, 412 drift detection, CSV boundary trim)
  - KuramotoPLAM (Kur-v3 spin-glass load guard, burst-corruption recovery)
  - DrivenDissipativeSC (DD-SC-v2 auto-gating on band-limited signals, variance retention)
  - compile_physarum_backbone (compact edge budget connectivity)
  - ImmuneCSSHM (epitope-masked streaming adaptation + p_obs <= 0.12 linear fallback guard)
"""

from __future__ import annotations

from dataclasses import asdict
import math
import numpy as np
import pytest

from vip_gpm.adapters.filevisor_bridge import FileVisorRangeClient
from vip_gpm.observed_reality import (
    DrivenDissipativeSC,
    ImmuneCSSHM,
    KuramotoPLAM,
    compile_physarum_backbone,
)
from vip_gpm.schemas import contains_float


def test_filevisor_bridge_bug02_strided_guard_and_412_drift() -> None:
    payload = b"pre,post,num_syn\n" + b"".join(f"{i},{i+100},2\n".encode("ascii") for i in range(600))
    total = len(payload)

    def mock_transport(url: str, start: int, end: int, if_match: str | None):
        chunk = payload[start : end + 1]
        return 206, chunk, '"strong-etag-v1"', total, 1500

    client = FileVisorRangeClient(transport=mock_transport)
    with pytest.raises(ValueError, match="BUG-02"):
        client.fetch_strided_slices("https://example.org/edges.csv", total, n_strata=1, chunk_bytes=256)

    slices, receipts = client.fetch_strided_slices("https://example.org/edges.csv", total, n_strata=8, chunk_bytes=256)
    assert len(slices) == 8 and len(receipts) == 8
    assert all(not contains_float(asdict(r)) for r in receipts)
    rows = client.parse_strided_csv_rows(slices)
    assert len(rows) > 40
    assert len({r["pre"] for r in rows}) > 20

    # Verify HTTP 412 drift invalidation raises cleanly
    def drift_transport(url: str, start: int, end: int, if_match: str | None):
        if if_match is not None:
            return 412, b"", '"strong-etag-v2"', total, 900
        return 206, payload[start : end + 1], '"strong-etag-v1"', total, 900

    drift_client = FileVisorRangeClient(transport=drift_transport)
    with pytest.raises(RuntimeError, match="412"):
        drift_client.fetch_strided_slices("https://example.org/edges.csv", total, n_strata=6, chunk_bytes=256)


def test_kuramoto_plam_spin_glass_guard_and_burst_recovery() -> None:
    rng = np.random.default_rng(11)
    N = 96
    plam = KuramotoPLAM(n_nodes=N, avg_degree=24, seed=11)
    with pytest.raises(ValueError, match="Spin-glass"):
        plam.compile_templates(rng.uniform(-math.pi, math.pi, size=(12, N)), strict_load_guard=True)

    templates = rng.uniform(-math.pi, math.pi, size=(4, N))
    load = plam.compile_templates(templates, strict_load_guard=True)
    assert load <= 0.30

    phi0 = 1.37
    target = np.angle(np.exp(1j * (templates[0] + phi0)))
    obs_mask = rng.random(N) < 0.40
    obs = target.copy()
    corrupt = obs_mask & (rng.random(N) < 0.20)
    obs[corrupt] = rng.uniform(-math.pi, math.pi, size=int(np.sum(corrupt)))

    rec = plam.reconstruct_bulk(obs, obs_mask, gamma=0.35, steps=50)
    overlaps = [abs(np.mean(np.exp(1j * (rec - templates[m])))) for m in range(4)]
    assert int(np.argmax(overlaps)) == 0
    assert overlaps[0] > 0.75


def test_driven_dissipative_sc_autogating_and_variance() -> None:
    dd = DrivenDissipativeSC()
    N = 256
    t = np.linspace(0.0, 4.0 * math.pi, N)
    smooth_sig = np.sin(t)
    seed_smooth = dd.fit_seed(smooth_sig)
    assert seed_smooth.hf_energy_active is False

    rng = np.random.default_rng(42)
    piecewise = np.where(t < 4.0, -1.2, np.where(t < 8.5, 0.1, 1.3)) + 0.15 * rng.standard_normal(N)
    seed_pw = dd.fit_seed(piecewise)
    assert seed_pw.hf_energy_active is True
    mask = rng.random(N) < 0.20
    rec = dd.reconstruct(piecewise, mask, seed_pw, rng=rng)
    var_ratio = float(np.var(rec) / np.var(piecewise))
    assert 0.65 <= var_ratio <= 1.35


def test_physarum_backbone_and_immune_cliff_guard() -> None:
    rng = np.random.default_rng(9)
    N = 36
    pts = rng.uniform(0.0, 1.0, size=(N, 2))
    dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    lengths = np.zeros((N, N))
    for i in range(N):
        nbs = np.argsort(dmat[i])[1:9]
        for j in nbs:
            lengths[i, j] = dmat[i, j]
            lengths[j, i] = dmat[i, j]
    keep, cond = compile_physarum_backbone(lengths, anchors=[0, 5, 12, 20, 28, 35], edge_budget_frac=0.25, steps=15)
    assert np.any(keep)
    assert float(np.sum(keep)) / max(1.0, float(np.sum(lengths > 0))) <= 0.45

    imm = ImmuneCSSHM(dim=32, n_receptors=16, tau_init=0.75, seed=9)
    c0 = np.ones(32) * -1.0
    c1 = np.ones(32) * 1.0
    for _ in range(50):
        m = (rng.random(32) < 0.30).astype(np.float64)
        imm.update(c0 + rng.normal(0.0, 0.2, 32), m, 0)
        imm.update(c1 + rng.normal(0.0, 0.2, 32), m, 1)
    p1, fb1 = imm.predict_proba(c1, (rng.random(32) < 0.30).astype(np.float64))
    assert fb1 is False and p1 > 0.70
    _, fb_sparse = imm.predict_proba(c1, (rng.random(32) < 0.08).astype(np.float64))
    assert fb_sparse is True
