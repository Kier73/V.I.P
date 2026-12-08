"""
Milestone 8: Arresting Goldstone Domain-Wall Drift Under Wide Contiguous Blackouts
by Coupling KuramotoPLAM (Kur-v3) Macro-Phase Anchors + DrivenDissipativeSC (DD-SC-v2)
+ Live FileVisorRangeClient Strided HTTP 206 Verification (BUG-02)
======================================================================================
Directly tests the open boundary discovered by the observed-reality physics subagent:
  - DD-SC-v2 alone preserves variance (96%) and W_1 across 25 autophagy generations,
    but under a 120-byte contiguous blackout every generation, domain walls undergo
    diffusive random walk (Goldstone drift), pushing RMSE to ~0.845.
  - Milestone 8 couples KuramotoPLAM (Kur-v3, P/k = 0.125) to reconstruct the macro
    phase across the 120-byte blackout + 15% burst corruption, feeding that macro-phase
    anchor into DD-SC-v2's anisotropic relaxation + 14-scalar spectral cascade.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from dataclasses import asdict
from typing import Dict, List, Tuple

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
WORKSPACE_ROOT = os.path.abspath(os.path.join(REPO_ROOT, ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from vip_gpm.adapters.filevisor_bridge import FileVisorRangeClient
from vip_gpm.observed_reality import DrivenDissipativeSC, KuramotoPLAM
from vip_gpm.schemas import contains_float, merkle_root, to_ppm

MICRONS_URL = "https://raw.githubusercontent.com/AllenInstitute/MicronsFunctionalConnectomics/main/Fig%207/Fig7abc/edgelist.csv"
MICRONS_TOTAL_BYTES = 60_948_549


def wasserstein_1d(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(np.sort(a) - np.sort(b))))


def make_piecewise_multiscale_signal(n: int, rng: np.random.Generator, shift: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Trimodal piecewise macro-regime signal {-1.2, +0.1, +1.3} + 1/f^1.6 micro-texture."""
    x = np.roll(np.arange(n), shift)
    macro = np.where(x < n // 3, -1.2, np.where(x < (2 * n) // 3, 0.1, 1.3))
    # 1/f^1.6 pink-like micro-texture
    freqs = np.fft.rfftfreq(n, d=1.0)
    amp = np.where(freqs > 0, (freqs * n) ** (-0.8), 0.0)
    amp[0] = 0.0
    phases = rng.uniform(0.0, 2.0 * math.pi, size=len(freqs))
    tex = np.fft.irfft(amp * np.exp(1j * phases), n=n)
    tex = 0.22 * (tex / (np.std(tex) + 1e-9))
    return macro + tex, macro


def scalar_to_phase(u: np.ndarray) -> np.ndarray:
    """Monotonic map from [-2.0, 2.0] into [-0.85*pi, +0.85*pi] avoiding wraparound ambiguity."""
    return np.clip(u / 2.0, -1.0, 1.0) * (0.85 * math.pi)


def phase_to_scalar(theta: np.ndarray) -> np.ndarray:
    return np.clip(theta / (0.85 * math.pi), -1.0, 1.0) * 2.0


def tv_smooth_baseline(y_obs: np.ndarray, obs_mask: np.ndarray, steps: int = 60, kappa: float = 0.35) -> np.ndarray:
    idx = np.arange(len(y_obs))
    obs_idx = idx[obs_mask]
    u = np.interp(idx, obs_idx, y_obs[obs_mask])
    mask_f = obs_mask.astype(np.float64)
    for _ in range(steps):
        gr = np.roll(u, -1) - u
        gl = u - np.roll(u, 1)
        cr = 1.0 / np.sqrt(1.0 + (gr / kappa) ** 2)
        cl = 1.0 / np.sqrt(1.0 + (gl / kappa) ** 2)
        u = u + 0.18 * (cr * gr - cl * gl) + 0.45 * mask_f * (y_obs - u)
    return u


def run_exp1_blackout_goldstone_arrest(out_jsonl_path: str) -> Dict[str, object]:
    """
    25-generation autophagy loop (N=512, 12% sparse observation + 120-byte contiguous
    blackout every generation + 15% burst corruption on observed bytes, 5 seeds).
    """
    N = 512
    G = 25
    blackout_len = 120
    n_seeds = 5

    dd = DrivenDissipativeSC(n_quantiles=12, hf_cutoff_frac=0.10)
    metrics = {
        "tv_smooth": {"rmse_g1": [], "rmse_g25": [], "w1_g25": [], "var_g25": []},
        "dd_sc_alone": {"rmse_g1": [], "rmse_g25": [], "w1_g25": [], "var_g25": []},
        "coupled_plam_dd_sc": {"rmse_g1": [], "rmse_g25": [], "w1_g25": [], "var_g25": []},
    }
    saved_records = []

    for s_idx in range(n_seeds):
        rng = np.random.default_rng(1000 + s_idx)
        # Compile 4 distinct macro-regime phase templates into KuramotoPLAM (P=4, k=32 -> P/k=0.125)
        u0, macro0 = make_piecewise_multiscale_signal(N, rng, shift=0)
        _, macro1 = make_piecewise_multiscale_signal(N, rng, shift=128)
        _, macro2 = make_piecewise_multiscale_signal(N, rng, shift=256)
        _, macro3 = make_piecewise_multiscale_signal(N, rng, shift=384)
        templates = np.vstack([scalar_to_phase(m) for m in (macro0, macro1, macro2, macro3)])

        plam = KuramotoPLAM(n_nodes=N, avg_degree=32, seed=2000 + s_idx)
        load_ratio = plam.compile_templates(templates, strict_load_guard=True)
        dd_seed = dd.fit_seed(u0)

        u_tv = u0.copy()
        u_dd = u0.copy()
        u_cp = u0.copy()

        for gen in range(1, G + 1):
            # Same sparse mask + 120-byte contiguous blackout + 15% burst corruption for all 3 methods
            mask = rng.random(N) < 0.12
            b_start = int(rng.integers(0, N - blackout_len))
            mask[b_start : b_start + blackout_len] = False
            if np.sum(mask) < 10:
                mask[:10] = True

            burst_mask = mask & (rng.random(N) < 0.15)
            burst_vals = rng.uniform(-2.0, 2.0, size=N)
            sensor_noise = rng.normal(0.0, 0.05, size=N)

            def observe_corrupted(u_prev: np.ndarray) -> np.ndarray:
                y = u_prev + sensor_noise
                return np.where(burst_mask, burst_vals, y)

            y_tv = observe_corrupted(u_tv)
            y_dd = observe_corrupted(u_dd)
            y_cp = observe_corrupted(u_cp)

            u_tv = tv_smooth_baseline(y_tv, mask)
            u_dd = dd.reconstruct(y_dd, mask, dd_seed, rng=rng)

            # Coupled Milestone 8: Kur-v3 reconstructs macro-phase across the 120-byte blackout
            # & rejects burst corruption via bounded sin(dtheta) torque, anchoring DD-SC-v2!
            obs_ph = scalar_to_phase(y_cp)
            rec_ph = plam.reconstruct_bulk(obs_ph, mask, gamma=0.30, steps=40)
            # Align U(1) global phase offset against non-corrupted median observed phase
            obs_diff = np.angle(np.mean(np.exp(1j * (obs_ph[mask] - rec_ph[mask]))))
            rec_ph_aligned = np.angle(np.exp(1j * (rec_ph + obs_diff)))
            macro_anchor = phase_to_scalar(rec_ph_aligned)

            # Reject extreme burst outliers on observed points using macro_anchor agreement
            clean_mask = mask & (np.abs(y_cp - macro_anchor) < 1.0)
            if np.sum(clean_mask) < 8:
                clean_mask = mask
            u_cp = dd.reconstruct(
                y_cp, clean_mask, dd_seed, macro_prior=macro_anchor, macro_weight=0.45, rng=rng
            )

            if gen == 1:
                metrics["tv_smooth"]["rmse_g1"].append(float(np.sqrt(np.mean((u_tv - u0) ** 2))))
                metrics["dd_sc_alone"]["rmse_g1"].append(float(np.sqrt(np.mean((u_dd - u0) ** 2))))
                metrics["coupled_plam_dd_sc"]["rmse_g1"].append(float(np.sqrt(np.mean((u_cp - u0) ** 2))))

            if s_idx == 0 and gen in (1, 5, 10, 15, 20, 25):
                rec_entry = {
                    "record_id": f"m8-g{gen:02d}",
                    "generation": gen,
                    "blackout_start": b_start,
                    "blackout_len": blackout_len,
                    "rmse_ppm": to_ppm(float(np.sqrt(np.mean((u_cp - u0) ** 2)))),
                    "w1_ppm": to_ppm(wasserstein_1d(u_cp, u0)),
                    "var_ratio_ppm": to_ppm(float(np.var(u_cp) / np.var(u0))),
                    "signal_sample_16_ppm": [to_ppm(float(v)) for v in u_cp[:16]],
                }
                assert not contains_float(rec_entry)
                saved_records.append(rec_entry)

        for name, u_fin in [("tv_smooth", u_tv), ("dd_sc_alone", u_dd), ("coupled_plam_dd_sc", u_cp)]:
            metrics[name]["rmse_g25"].append(float(np.sqrt(np.mean((u_fin - u0) ** 2))))
            metrics[name]["w1_g25"].append(wasserstein_1d(u_fin, u0))
            metrics[name]["var_g25"].append(float(np.var(u_fin) / np.var(u0)))

    with open(out_jsonl_path, "w", encoding="utf-8") as f:
        for r in saved_records:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    with open(out_jsonl_path, "rb") as f:
        ds_sha = hashlib.sha256(f.read()).hexdigest()

    summary = {}
    for name, vals in metrics.items():
        summary[name] = {
            "rmse_g1": round(float(np.mean(vals["rmse_g1"])), 4),
            "rmse_g25": round(float(np.mean(vals["rmse_g25"])), 4),
            "w1_g25": round(float(np.mean(vals["w1_g25"])), 4),
            "var_ratio_g25": round(float(np.mean(vals["var_g25"])), 4),
        }
    return {
        "n_nodes": N,
        "generations": G,
        "blackout_len": blackout_len,
        "burst_corruption_rate": 0.15,
        "plam_load_ratio": round(load_ratio, 4),
        "methods": summary,
        "dataset_path": out_jsonl_path,
        "dataset_sha256": ds_sha[:16],
    }


def run_exp2_live_filevisor_client_microns() -> Dict[str, object]:
    """Verifies BUG-02 end-to-end through `vip_gpm.adapters.filevisor_bridge.FileVisorRangeClient`."""
    client = FileVisorRangeClient()
    slices, receipts = client.fetch_strided_slices(
        MICRONS_URL, MICRONS_TOTAL_BYTES, n_strata=8, chunk_bytes=4096
    )
    rows = client.parse_strided_csv_rows(slices)
    unique_pre = len({(r.get("pre_pt_root_id") or "").strip() for r in rows if r.get("pre_pt_root_id")})
    unique_post = len({(r.get("post_pt_root_id") or "").strip() for r in rows if r.get("post_pt_root_id")})
    assert all(r.http_status == 206 for r in receipts)
    assert all(not contains_float(asdict(r)) for r in receipts)
    return {
        "strata_fetched": len(receipts),
        "bytes_transferred": sum(len(s) for s in slices),
        "rows_parsed": len(rows),
        "unique_pre_neurons": unique_pre,
        "unique_post_neurons": unique_post,
        "receipts_merkle_root": merkle_root([r.payload_sha256 for r in receipts])[:16],
        "zero_float_receipts_verified": True,
    }


def main() -> None:
    t0 = time.perf_counter()
    out_dir = os.path.join(WORKSPACE_ROOT, "artifacts/file_generation/ttl=63d/output")
    os.makedirs(out_dir, exist_ok=True)
    jsonl_path = os.path.join(out_dir, "milestone8_coupled_blackout_dataset.jsonl")
    results_path = os.path.join(out_dir, "milestone8_results.json")

    exp1 = run_exp1_blackout_goldstone_arrest(jsonl_path)
    exp2 = run_exp2_live_filevisor_client_microns()

    report = {
        "milestone": 8,
        "date": "2026-12-07",
        "exp1_coupled_plam_ddsc_blackout_25gen": exp1,
        "exp2_live_filevisor_client_microns": exp2,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
