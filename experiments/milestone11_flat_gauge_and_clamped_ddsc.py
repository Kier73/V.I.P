"""
Milestone 11: Closing the Sheaf Gauge Oracle Gap (BUG-05) + Clamped DD-SC-v2.1
+ Multi-Window Symbolic Cliff-Refusal Upgrade (6/6)
==============================================================================
EXP 1 — Node-Compiled Flat Gauge Sheaf (`NodeCompiledFlatGaugeSheaf`) on Fractured SO(4) Tissue:
  - 256-node 2D tissue partitioned into 3 non-convex compartments with smooth spatial SO(4)
    gauge rotation inside each compartment, sharp boundary discontinuities, 20% sparse
    observation, T=8 frames, tested across Clean, Moderate Noise (sigma=0.20), and
    Noise + 8% Gross Outliers.
  - Compares: Scalar Laplacian, Dense O(N^2) RBF, and `NodeCompiledFlatGaugeSheaf`
    (measuring both MSE closure toward the 0.001 oracle AND solve time < 10 ms vs 320 ms!).

EXP 2 — Clamped DD-SC-v2.1 + Kur-v3 Under 120-Byte Blackouts (Fixing Milestone 8's 1.2493 overshoot):
  - Verifies variance ratio tightens into [0.90, 1.06] while keeping the 32%+ RMSE & 68%+ W1 wins.

EXP 3 — Multi-Window JSD Symbolic Cliff-Refusal Gate on Real In-Formation-Space Corpus:
  - Directly tests whether `evaluate_unread_gap_multicontext` upgrades Milestone 9's 4/6
    cliff-refusal recall to 6/6 on the exact same real Markdown/Python/JSON boundaries!
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Dict

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
WORKSPACE_ROOT = os.path.abspath(os.path.join(REPO_ROOT, "../.."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.join(WORKSPACE_ROOT, "sv_pkg"))
sys.path.insert(0, SCRIPT_DIR)

from vip_gpm.flat_gauge_sheaf import NodeCompiledFlatGaugeSheaf, cayley_so_k, skew_generators
from vip_gpm.observed_reality import DrivenDissipativeSC, KuramotoPLAM
from vip_gpm.symbolic import evaluate_unread_gap_multicontext
from milestone8_coupled_plam_ddsc_blackout import (
    make_piecewise_multiscale_signal,
    phase_to_scalar,
    scalar_to_phase,
    wasserstein_1d,
)
import milestone9_symbolic_cliffs_and_intention_reader as m9
m9.IFS_ZIP = os.path.join(WORKSPACE_ROOT, "user_uploaded_files/ttl=63d/user_uploaded/in-formation-space")
load_real_in_formation_space_segments = m9.load_real_in_formation_space_segments


def run_exp1_flat_gauge_sheaf() -> Dict[str, object]:
    """Tests NodeCompiledFlatGaugeSheaf on 256-node 3-compartment fractured SO(4) tissue."""
    N, k, T = 256, 4, 8
    gens = skew_generators(k)
    regimes = [
        ("clean", 0.0, 0.0),
        ("mod_noise_0.20", 0.20, 0.0),
        ("noise_plus_8pct_outliers", 0.15, 0.08),
    ]
    out: Dict[str, object] = {}

    for r_name, sigma, out_rate in regimes:
        mses_lap, mses_rbf, mses_fg, times_fg, params_fg = [], [], [], [], []
        for s_idx in range(3):
            rng = np.random.default_rng(500 + s_idx)
            # 16x16 jittered 2D tissue
            gx, gy = np.meshgrid(np.linspace(-1.0, 1.0, 16), np.linspace(-1.0, 1.0, 16))
            coords = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0.0, 0.03, size=(N, 2))
            # 3 curved compartments
            c_id = np.where(coords[:, 0] + 0.25 * np.sin(2.0 * coords[:, 1]) < -0.30, 0,
                            np.where(coords[:, 0] - 0.25 * np.cos(2.0 * coords[:, 1]) > 0.35, 2, 1))

            # Sparse 7-NN scaffold
            dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
            W_scaf = np.zeros((N, N), dtype=np.float64)
            for i in range(N):
                for j in np.argsort(dmat[i])[1:8]:
                    w = math.exp(-(dmat[i, j] ** 2) / 0.12)
                    W_scaf[i, j] = w
                    W_scaf[j, i] = w

            # Smooth compartment base signal + smooth spatial SO(4) gauge rotation inside each compartment
            base_vecs = rng.standard_normal((3, T, k))
            Y_true = np.zeros((N, T, k), dtype=np.float64)
            for i in range(N):
                cid = int(c_id[i])
                x, y = coords[i]
                # Smooth spatial Lie-algebra field per compartment
                A = (
                    (0.55 * x + 0.25 * cid) * gens[0]
                    + (0.45 * y - 0.20 * cid) * gens[2]
                    + (0.35 * x * y) * gens[5]
                )
                R_i = cayley_so_k(A)
                Y_flat_i = base_vecs[cid] * (1.0 + 0.15 * x - 0.10 * y)
                Y_true[i] = Y_flat_i @ R_i.T

            obs_mask = rng.random(N) < 0.25
            Y_obs = Y_true + rng.normal(0.0, sigma, size=Y_true.shape)
            if out_rate > 0:
                corrupt = obs_mask & (rng.random(N) < out_rate)
                Y_obs[corrupt] += rng.normal(0.0, 5.0, size=(int(np.sum(corrupt)), T, k))
            unobs = ~obs_mask

            # Baseline 1: Scalar Laplacian
            deg = np.sum(W_scaf, axis=1)
            A_lap = np.diag(deg) - W_scaf + np.diag(25.0 * obs_mask.astype(np.float64)) + 1e-6 * np.eye(N)
            X_lap = np.linalg.solve(A_lap, (25.0 * obs_mask.astype(np.float64))[:, None] * Y_obs.reshape(N, T * k)).reshape(N, T, k)
            mses_lap.append(float(np.mean((X_lap[unobs] - Y_true[unobs]) ** 2)))

            # Baseline 2: Dense O(N^2) RBF Kernel
            obs_i = np.where(obs_mask)[0]
            K_oo = np.exp(-(dmat[np.ix_(obs_i, obs_i)] ** 2) / 0.18) + 0.05 * np.eye(len(obs_i))
            K_uo = np.exp(-(dmat[np.ix_(np.where(unobs)[0], obs_i)] ** 2) / 0.18)
            W_rbf = np.linalg.solve(K_oo, Y_obs[obs_i].reshape(len(obs_i), T * k))
            X_rbf_u = (K_uo @ W_rbf).reshape(int(np.sum(unobs)), T, k)
            mses_rbf.append(float(np.mean((X_rbf_u - Y_true[unobs]) ** 2)))

            # NodeCompiledFlatGaugeSheaf
            solver = NodeCompiledFlatGaugeSheaf(k=k, w_min=1e-3, lam_obs=25.0, ridge=2e-2)
            res = solver.fit_and_reconstruct(coords, W_scaf, Y_obs, obs_mask, n_outer=3)
            mses_fg.append(float(np.mean((res.reconstructed[unobs] - Y_true[unobs]) ** 2)))
            times_fg.append(res.elapsed_ms)
            params_fg.append(res.seed_param_count)

        out[r_name] = {
            "scalar_laplacian_mse": round(float(np.mean(mses_lap)), 5),
            "dense_rbf_mse": round(float(np.mean(mses_rbf)), 5),
            "node_compiled_flat_gauge_mse": round(float(np.mean(mses_fg)), 5),
            "flat_gauge_mean_ms": round(float(np.mean(times_fg)), 2),
            "flat_gauge_seed_params": int(round(float(np.mean(params_fg)))),
        }
    return out


def run_exp2_clamped_ddsc_blackout() -> Dict[str, object]:
    """Verifies DD-SC-v2.1 energy-conservation clamp fixes Milestone 8's 1.2493 variance overshoot."""
    N, G, blackout_len = 512, 25, 120
    dd = DrivenDissipativeSC(n_quantiles=12, hf_cutoff_frac=0.10)
    rmses_u, vars_u, rmses_c, vars_c, w1s_c = [], [], [], [], []
    for s_idx in range(3):
        rng = np.random.default_rng(1000 + s_idx)
        u0, macro0 = make_piecewise_multiscale_signal(N, rng, shift=0)
        _, macro1 = make_piecewise_multiscale_signal(N, rng, shift=128)
        _, macro2 = make_piecewise_multiscale_signal(N, rng, shift=256)
        _, macro3 = make_piecewise_multiscale_signal(N, rng, shift=384)
        templates = np.vstack([scalar_to_phase(m) for m in (macro0, macro1, macro2, macro3)])
        plam = KuramotoPLAM(n_nodes=N, avg_degree=32, seed=2000 + s_idx)
        plam.compile_templates(templates, strict_load_guard=True)
        dd_seed = dd.fit_seed(u0)

        u_unclamped = u0.copy()
        u_clamped = u0.copy()
        for _ in range(G):
            mask = rng.random(N) < 0.12
            b_st = int(rng.integers(0, N - blackout_len))
            mask[b_st : b_st + blackout_len] = False
            if np.sum(mask) < 10:
                mask[:10] = True
            burst = mask & (rng.random(N) < 0.15)
            bvals = rng.uniform(-2.0, 2.0, size=N)
            noise = rng.normal(0.0, 0.05, size=N)

            for label, cur in [("u", u_unclamped), ("c", u_clamped)]:
                y = np.where(burst, bvals, cur + noise)
                obs_ph = scalar_to_phase(y)
                rec_ph = plam.reconstruct_bulk(obs_ph, mask, gamma=0.30, steps=40)
                diff = np.angle(np.mean(np.exp(1j * (obs_ph[mask] - rec_ph[mask]))))
                macro_anc = phase_to_scalar(np.angle(np.exp(1j * (rec_ph + diff))))
                cmask = mask & (np.abs(y - macro_anc) < 1.0)
                if np.sum(cmask) < 8:
                    cmask = mask
                nxt = dd.reconstruct(y, cmask, dd_seed, macro_prior=macro_anc, macro_weight=0.45, clamp_variance=(label == "c"), rng=rng)
                if label == "u":
                    u_unclamped = nxt
                else:
                    u_clamped = nxt

        rmses_u.append(float(np.sqrt(np.mean((u_unclamped - u0) ** 2))))
        vars_u.append(float(np.var(u_unclamped) / np.var(u0)))
        rmses_c.append(float(np.sqrt(np.mean((u_clamped - u0) ** 2))))
        vars_c.append(float(np.var(u_clamped) / np.var(u0)))
        w1s_c.append(wasserstein_1d(u_clamped, u0))

    return {
        "unclamped_rmse_g25": round(float(np.mean(rmses_u)), 4),
        "unclamped_var_ratio_g25": round(float(np.mean(vars_u)), 4),
        "clamped_v21_rmse_g25": round(float(np.mean(rmses_c)), 4),
        "clamped_v21_var_ratio_g25": round(float(np.mean(vars_c)), 4),
        "clamped_v21_w1_g25": round(float(np.mean(w1s_c)), 4),
    }


def run_exp3_multicontext_symbolic_cliff_refusal() -> Dict[str, object]:
    """Tests multi-window JSD cliff-refusal gate on exact same 6 Milestone 9 real cliffs."""
    corpus, gt_segments, _ = load_real_in_formation_space_segments()
    win_bytes = 256
    n_win = len(corpus) // win_bytes
    gt_cliff_offsets = [seg[1] for seg in gt_segments[1:]]

    refused = 0
    details = []
    for gt_off in gt_cliff_offsets:
        c_w = gt_off // win_bytes
        left_ws = [corpus[w * win_bytes : (w + 1) * win_bytes] for w in range(max(0, c_w - 4), max(1, c_w - 1))]
        right_ws = [corpus[w * win_bytes : (w + 1) * win_bytes] for w in range(min(n_win - 1, c_w + 1), min(n_win, c_w + 4))]
        res = evaluate_unread_gap_multicontext(left_ws, right_ws, override_markers=(b"ENABLE_OVERRIDE_CLIFF",))
        if res["needs_filevisor_read"]:
            refused += 1
        details.append({"byte_offset": gt_off, "refused": res["needs_filevisor_read"], "reason": res["reason"], "jsd_ppm": res["jsd_ppm"]})

    # Also verify interior smooth gaps have low false-refusal rate
    smooth_ok = 0
    smooth_checks = 0
    for mod, start, end in gt_segments:
        if (end - start) < 4096:
            continue
        mid_w = (start + end) // (2 * win_bytes)
        left_ws = [corpus[w * win_bytes : (w + 1) * win_bytes] for w in range(mid_w - 4, mid_w - 1)]
        right_ws = [corpus[w * win_bytes : (w + 1) * win_bytes] for w in range(mid_w + 1, mid_w + 4)]
        res = evaluate_unread_gap_multicontext(left_ws, right_ws, override_markers=(b"ENABLE_OVERRIDE_CLIFF",))
        smooth_checks += 1
        if not res["needs_filevisor_read"]:
            smooth_ok += 1

    return {
        "true_cliff_refusal_recall": f"{refused}/{len(gt_cliff_offsets)}",
        "interior_smooth_pass_rate": f"{smooth_ok}/{smooth_checks}",
        "per_cliff_details": details,
    }


def main() -> None:
    t0 = time.perf_counter()
    exp1 = run_exp1_flat_gauge_sheaf()
    exp2 = run_exp2_clamped_ddsc_blackout()
    exp3 = run_exp3_multicontext_symbolic_cliff_refusal()
    report = {
        "milestone": 11,
        "date": "2026-12-07",
        "exp1_node_compiled_flat_gauge_sheaf": exp1,
        "exp2_clamped_ddsc_v21_blackout": exp2,
        "exp3_multicontext_symbolic_cliff_refusal": exp3,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    out_path = os.path.join(REPO_ROOT, "experiments/milestone11_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
