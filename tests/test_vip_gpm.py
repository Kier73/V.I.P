"""
Falsifiable verification suite for vip-gpm v0.1.0 (P0 + P1 + Core Operators).
Tests:
  1. BUG-06 Fix: Zero-float VL-E audit parity on GeometricSeed.to_vl_genome_cert()
     and FiveGateCertificationEnvelope.to_certified_dict().
  2. Intention / Ground / AppendOnlyReflectionLog lineage (ADAPTIVE_INVARIANT_SUBSTRATE v0.02):
     revisiting the same Ground with a new Intention preserves prior reflection chain.
  3. BUG-01 Fix: BoundedSVStreamObserver (real Drive Structural-Vision OnlineObserver
     + whitened CUSUM confirmation) on a mixed stream at w_mu = 1e-3 achieves
     10/10 true-positive recall AND < 20 false positives (down from 450 in Milestone 6).
  4. BUG-04 Fix: Modular 24-byte FNS + E/I row-balancing pins rho=0.95 and preserves rank.
  5. BUG-05 Guard: resolve_sheaf_h1_cleavage rejects w_min <= 0 and succeeds at w_min=1e-3.
  6. End-to-End Certified Synthetic Dataset: WeakFormLocalRGAtlas + Allen-Cahn H_SWR
     + Drive minimize_future_observer emits 100% CERTIFIED zero-float 5-Gate envelope.
"""

from __future__ import annotations

import hashlib
import math
import numpy as np
import pytest

from structural_vision.quotient import FiniteObservationSystem

from vip_gpm import (
    AppendOnlyReflectionLog,
    GeometricSeed,
    GroundContract,
    Intention,
    ObservationReceipt,
    WeakFormLocalRGAtlas,
    build_certified_synthetic_dataset,
    build_modular_fns_connectome,
    build_modular_fns_connectome_ppm,
    contains_float,
    resolve_sheaf_h1_cleavage,
    resolve_sheaf_h1_cleavage_scaled,
)
from vip_gpm.adapters.sv_bridge import BoundedSVStreamObserver, certify_finite_quotient


def test_p0_zero_float_vl_genome_cert_and_strong_etag() -> None:
    seed = GeometricSeed(seed_id="vip-seed-001", cx=-0.743643887037151, cy=0.131825904205330, zoom=80.0)
    assert len(seed.raw_24b_hex) == 48  # exact 24 bytes

    cert = seed.to_vl_genome_cert(
        model_id="vip-cgptb-64",
        architecture={"d_model": 64, "n_heads": 4, "n_modules": 3},
        dense_bytes_total=131_072,
        procedural_bytes_total=24,
        max_rel_frob_error_num=1,
        max_rel_frob_error_den=10_000,
        tensors=[{"name": "blk0.attn.q", "shape": [64, 64], "dtype": "BF16"}],
    )
    assert cert["schema"] == "vl.procedural-model-genome.v1"
    assert cert["compression_ratio_num"] == 131_072
    assert cert["compression_ratio_den"] == 24
    assert not contains_float(cert)
    assert len(cert["genome_digest"]) == 64

    # Weak ETag must be rejected
    with pytest.raises(ValueError, match="Strong ETag"):
        ObservationReceipt(
            source_url="https://example.org/data.csv",
            http_status=206,
            strong_etag='W/"weak-tag"',
            byte_start=0,
            byte_end=4095,
            total_bytes=65536,
            payload_sha256="a" * 64,
            latency_us=120_000,
            stratum_id=0,
            observed_at_utc="2026-12-07T20:00:00Z",
        )


def test_intention_ground_append_only_reflection_lineage() -> None:
    ground = GroundContract(
        ground_id="microns-minnie65",
        ground_version="v1.0",
        state_revision="etag-4de121fc",
        source_uri="https://raw.githubusercontent.com/AllenInstitute/MicronsFunctionalConnectomics/main/Fig%207/Fig7abc/edgelist.csv",
    )
    intent_1 = Intention(
        intention_id="i-001",
        intention_rev=1,
        objective="estimate_excitatory_share",
        horizon_steps=1,
        budget_bytes=65_536,
        budget_reads=16,
    )
    intent_2 = Intention(
        intention_id="i-001",
        intention_rev=2,
        objective="extract_full_rank_modular_subgraph",
        horizon_steps=10,
        budget_bytes=65_536,
        budget_reads=16,
    )
    log = AppendOnlyReflectionLog()
    e0 = log.append(ground, intent_1, "HYPOTHESIS", "Prefix 64KiB slice yielded 65.56% E", "1" * 64)
    e1 = log.append(ground, intent_2, "REFUTED", "Prefix slice was rank-1 star graph; requires strided HTTP 206", "2" * 64)
    e2 = log.append(ground, intent_2, "CERTIFIED", "16x4KiB strided HTTP 206 recovered bipartite rank 14.92", "3" * 64)

    assert len(log.entries) == 3
    assert e0.ground_digest == e2.ground_digest
    assert e0.intention_digest != e1.intention_digest
    assert log.verify_chain() is True


def test_p1_bug01_fix_sv_observer_cusum_low_fp_and_full_recall() -> None:
    """
    Reproduces Milestone 6 Exp 2 worst-case rare tail (w_mu = 1e-3, stream length 96,000)
    where raw OnlineObserver had 450 false positives across 10 trials.
    Verifies BoundedSVStreamObserver achieves 10/10 true-positive recall and < 20 FP.
    """
    rng = np.random.default_rng(2026)
    d = 8
    Q0, _ = np.linalg.qr(rng.standard_normal((d, d)))
    Q1, _ = np.linalg.qr(rng.standard_normal((d, d)))
    W_base, W_tail = 0.85 * Q0, 0.85 * Q1
    noise_std = 0.08
    burst_len = 16
    w_mu = 0.001
    L = 96_000
    n_bursts = 6
    is_tail = np.zeros(L, dtype=bool)
    stride = (L - 50) // n_bursts
    for b in range(n_bursts):
        st = 35 + b * stride + int(rng.integers(0, stride - burst_len - 2))
        is_tail[st : st + burst_len] = True

    X_stream = rng.standard_normal((L, d))
    Y_stream = np.empty((L, d))
    for i in range(L):
        Y_stream[i] = (W_tail if is_tail[i] else W_base) @ X_stream[i] + rng.normal(0.0, noise_std, size=d)

    tp, fp = 0, 0
    scan_step = burst_len // 2
    for trial in range(10):
        obs = BoundedSVStreamObserver(
            stream_id=f"test-bug01-{trial}",
            expected_noise_std=noise_std,
            state_dim=d,
            cusum_threshold=12.0,
        )
        for i in range(10):
            obs.observe_residual(f"w{i}", Y_stream[i] - W_base @ X_stream[i])
        pos = 10 + int(rng.integers(0, scan_step))
        found_in_trial = False
        while pos < L and not found_in_trial:
            sig = obs.observe_residual(f"s{pos}", Y_stream[pos] - W_base @ X_stream[pos])
            if sig.confirmed_novel:
                if is_tail[pos]:
                    tp += 1
                    found_in_trial = True
                else:
                    fp += 1
            pos += scan_step

    assert tp == 10, f"Expected 10/10 true-positive recall, got {tp}"
    assert fp < 20, f"Expected < 20 false positives (down from 450), got {fp}"


def test_bug04_modular_fns_and_bug05_trophic_floor_guard() -> None:
    seed = GeometricSeed(seed_id="fns-mod3", cx=-0.743643887037151, cy=0.131825904205330, zoom=80.0)
    W = build_modular_fns_connectome(64, density=0.10, seed=seed, n_modules=3)
    rho = float(np.max(np.abs(np.linalg.eigvals(W))))
    assert abs(rho - 0.95) < 1e-3

    adj = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    stalks = np.array([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])
    with pytest.raises(ValueError, match="w_min"):
        resolve_sheaf_h1_cleavage(adj, stalks, w_min=0.0)
    W_cl, info = resolve_sheaf_h1_cleavage(adj, stalks, w_min=1e-3)
    assert float(np.min(W_cl[adj > 0])) >= 1e-3
    assert info["cleaved_edges"] >= 0.0


def test_exact_integer_scaled_connectome_and_sheaf_parameters() -> None:
    """Mathematics: integer-scaled parameters reproduce the legacy rational thresholds."""
    seed = GeometricSeed(seed_id="fns-exact-ppm", cx=-0.743643887037151, cy=0.131825904205330, zoom=80.0)
    legacy_weights = build_modular_fns_connectome(32, density=0.10, seed=seed, n_modules=3)
    exact_weights = build_modular_fns_connectome_ppm(32, density_ppm=100_000, seed=seed, n_modules=3)
    assert np.allclose(legacy_weights, exact_weights)
    with pytest.raises(ValueError, match="density_ppm must be an integer"):
        build_modular_fns_connectome_ppm(32, density_ppm=100_000.0, seed=seed, n_modules=3)

    adj = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    stalks = np.array([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])
    legacy_cleavage, legacy_metrics = resolve_sheaf_h1_cleavage(
        adj, stalks, w_min=1e-3, beta=4.0, kappa=1.5
    )
    exact_cleavage, exact_metrics = resolve_sheaf_h1_cleavage_scaled(
        adj, stalks, w_min_ppm=1_000, beta_milli=4_000, kappa_milli=1_500
    )
    assert np.allclose(legacy_cleavage, exact_cleavage)
    assert legacy_metrics == exact_metrics
    with pytest.raises(ValueError, match="w_min_ppm must be an integer"):
        resolve_sheaf_h1_cleavage_scaled(adj, stalks, w_min_ppm=1_000.0)


def test_end_to_end_weakform_swr_certified_synthetic_dataset() -> None:
    def fhn_step(s: np.ndarray, dt: float = 0.25) -> np.ndarray:
        def rhs(x: np.ndarray) -> np.ndarray:
            v1, w1, v2, w2 = x
            return np.array([
                v1 - (v1 ** 3) / 3.0 - w1 + 0.52 + 0.12 * (v2 - v1),
                (v1 + 0.7 - 0.8 * w1) / 12.5,
                v2 - (v2 ** 3) / 3.0 - w2 + 0.48 + 0.12 * (v1 - v2),
                (v2 + 0.7 - 0.8 * w2) / 12.5,
            ])
        k1 = rhs(s)
        k2 = rhs(s + 0.5 * dt * k1)
        k3 = rhs(s + 0.5 * dt * k2)
        k4 = rhs(s + dt * k3)
        return s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    rng = np.random.default_rng(7)
    traj = [np.array([-1.1, -0.5, 0.8, 0.2])]
    for _ in range(199):
        traj.append(fhn_step(traj[-1]))
    noisy = np.array(traj) + rng.normal(0.0, 0.04, size=(200, 4))
    windows = [noisy[0:15], noisy[65:80], noisy[130:145], noisy[185:200]]

    atlas = WeakFormLocalRGAtlas(n_charts=12, bandwidth=0.85, ridge=0.08)
    rel_res = atlas.fit_weakform(windows, dt=0.25, sub_len=9)
    assert rel_res < 0.35

    sys_raw = FiniteObservationSystem(
        states=("QUIET_A", "QUIET_B", "RISING", "SPIKE", "FALLING", "REFRACT"),
        actions=("step",),
        observations={"QUIET_A": "QUIET", "QUIET_B": "QUIET", "RISING": "RISING", "SPIKE": "SPIKE", "FALLING": "FALLING", "REFRACT": "REFRACT"},
        transitions={("QUIET_A", "step"): "RISING", ("QUIET_B", "step"): "RISING", ("RISING", "step"): "SPIKE", ("SPIKE", "step"): "FALLING", ("FALLING", "step"): "REFRACT", ("REFRACT", "step"): "QUIET_A"},
    )
    q_cert, valid_labels = certify_finite_quotient("fhn-phase", sys_raw)
    assert q_cert.quotient_state_count == 5 and q_cert.verified

    receipts = [
        ObservationReceipt(
            source_url="https://example.org/fhn.bin",
            http_status=206,
            strong_etag='"fhn-rev-1"',
            byte_start=i * 1024,
            byte_end=(i + 1) * 1024 - 1,
            total_bytes=65536,
            payload_sha256=hashlib.sha256(w.tobytes()).hexdigest(),
            latency_us=25_000,
            stratum_id=i,
            observed_at_utc="2026-12-07T20:05:00Z",
        )
        for i, w in enumerate(windows)
    ]

    def classify(x: np.ndarray, rhs: np.ndarray) -> str:
        if x[0] >= 1.0:
            return "SPIKE"
        if x[0] <= -1.0:
            return "REFRACT"
        return "RISING" if rhs[0] > 0.05 else ("FALLING" if rhs[0] < -0.05 else "QUIET")

    records, env = build_certified_synthetic_dataset(
        batch_id="vip-m7-test",
        anchors_s0=np.vstack(windows),
        atlas=atlas,
        quotient_cert=q_cert,
        valid_quotient_labels=valid_labels,
        classify_fn=classify,
        target_fn=lambda xf: np.array([math.cos(float(xf[0] - xf[2])), float(xf[0] ** 2 + xf[1] ** 2)]),
        receipts=receipts,
        n_records=120,
    )
    cert_dict = env.to_certified_dict()
    assert len(records) == 120
    assert not contains_float(cert_dict)
    assert cert_dict["certification_status"] == "CERTIFIED"
    assert all(not contains_float(r.to_canonical_dict()) for r in records[:10])
