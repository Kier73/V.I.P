"""
vip_gpm.morphogenesis — Verified Biological Operators & Certified Synthetic Data
================================================================================
Consolidates the four empirically verified biological operators:
  - Op Shape A: Trophic-floored H^1-Cohomological Sheaf Cleavage (`w_min >= 1e-3` mandatory)
  - Op Shape B: Bistable Allen-Cahn Morphogen-Warped Geodesic Metric
  - Op Shape C: Weak-Form Local Affine Tangent Chart RG Atlas (`WeakFormLocalRGAtlas`)
  - Op Shape D: Decoupled Anchor-Pinned H_SWR Replay + Certified 5-Gate Dataset Builder
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .connectome import effective_rank
from .schemas import (
    FiveGateCertificationEnvelope,
    ObservationReceipt,
    QuotientCert,
    SyntheticDatasetRecord,
    merkle_root,
    sha256_canonical,
    to_ppm,
)


# ---------------------------------------------------------------------------
# Op Shape A: Trophic-Floored H^1 Sheaf Cleavage (BUG-05 guard enforced)
# ---------------------------------------------------------------------------

def resolve_sheaf_h1_cleavage(
    adj_weights: np.ndarray,
    stalks: np.ndarray,
    *,
    w_min: float = 1e-3,
    beta: float = 4.0,
    kappa: float = 1.5,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Adaptive MAD-thresholded H^1 coboundary cleavage with mandatory trophic floor.
    Raises ValueError if `w_min <= 0` to prevent singular island detachment crashes.
    """
    if w_min <= 0.0:
        raise ValueError("BUG-05 invariant: trophic floor w_min must be strictly positive (> 0)")
    N = adj_weights.shape[0]
    energies: List[float] = []
    edges: List[Tuple[int, int]] = []
    for i in range(N):
        for j in range(i + 1, N):
            if adj_weights[i, j] > 0:
                denom = float(np.linalg.norm(stalks[i]) * np.linalg.norm(stalks[j]) + 1e-9)
                fe = float(np.sum((stalks[i] - stalks[j]) ** 2) / denom)
                energies.append(fe)
                edges.append((i, j))
    if not energies:
        return adj_weights.copy(), {"tau_mad": 0.0, "cleaved_edges": 0.0}

    arr = np.array(energies)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    tau = med + kappa * 1.4826 * mad

    W_new = adj_weights.copy()
    cleaved = 0
    for (i, j), fe in zip(edges, energies):
        if fe > tau:
            cleaved += 1
        w_upd = max(w_min, float(adj_weights[i, j]) * math.exp(-beta * max(0.0, fe - tau)))
        W_new[i, j] = w_upd
        W_new[j, i] = w_upd
    return W_new, {"tau_mad": tau, "cleaved_edges": float(cleaved)}


def resolve_sheaf_h1_cleavage_scaled(
    adj_weights: np.ndarray,
    stalks: np.ndarray,
    *,
    w_min_ppm: int = 1_000,
    beta_milli: int = 4_000,
    kappa_milli: int = 1_500,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Mathematics: use w_min=w_min_ppm/10^6, beta=beta_milli/10^3, and kappa=kappa_milli/10^3."""
    if type(w_min_ppm) is not int or not 1 <= w_min_ppm <= 1_000_000:
        raise ValueError("w_min_ppm must be an integer from 1 through 1000000")
    if type(beta_milli) is not int or not 0 <= beta_milli <= 100_000:
        raise ValueError("beta_milli must be an integer from 0 through 100000")
    if type(kappa_milli) is not int or not 0 <= kappa_milli <= 100_000:
        raise ValueError("kappa_milli must be an integer from 0 through 100000")
    return resolve_sheaf_h1_cleavage(
        adj_weights,
        stalks,
        w_min=w_min_ppm / 1_000_000.0,
        beta=beta_milli / 1_000.0,
        kappa=kappa_milli / 1_000.0,
    )


# ---------------------------------------------------------------------------
# Op Shape B: Bistable Allen-Cahn Morphogen-Warped Geodesic Metric
# ---------------------------------------------------------------------------

def allen_cahn_morphogen_weights(
    X_std: np.ndarray, y_phase: np.ndarray, *, k: int = 8, steps: int = 25
) -> Tuple[np.ndarray, np.ndarray]:
    N = X_std.shape[0]
    k_eff = min(k, max(1, N - 1))
    dmat = np.linalg.norm(X_std[:, None, :] - X_std[None, :, :], axis=-1)
    knn_idx = np.argsort(dmat, axis=1)[:, 1 : k_eff + 1]
    W = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        for j in knn_idx[i]:
            w = math.exp(-(dmat[i, j] ** 2) / 0.5)
            W[i, j] = w
            W[j, i] = w
    deg = np.maximum(np.sum(W, axis=1), 1e-9)
    L_rw = np.eye(N) - W / deg[:, None]

    u = np.tanh(y_phase).copy()
    u_anchor = np.tanh(y_phase)
    for _ in range(steps):
        du = -0.35 * (L_rw @ u) + 0.8 * u * (1.0 - u ** 2) - 0.5 * (u - u_anchor)
        u = np.clip(u + 0.08 * du, -1.2, 1.2)
    warped_d = dmat * (1.0 + 4.0 * ((u[:, None] - u[None, :]) ** 2))
    return knn_idx, warped_d


# ---------------------------------------------------------------------------
# Op Shape C: Weak-Form Local Affine Tangent Chart RG Atlas (BUG-03 fix)
# ---------------------------------------------------------------------------

class WeakFormLocalRGAtlas:
    """Integration-by-parts local affine RG atlas: zero numerical differentiation, zero cubic blowup."""

    def __init__(self, n_charts: int = 16, bandwidth: float = 0.85, ridge: float = 0.08):
        self.n_charts = n_charts
        self.bandwidth = bandwidth
        self.ridge = ridge
        self.centers: np.ndarray = np.zeros((0, 1))
        self.As: List[np.ndarray] = []
        self.bs: List[np.ndarray] = []
        self.rel_residual: float = 1.0

    def fit_weakform(self, windows: Sequence[np.ndarray], *, dt: float = 0.25, sub_len: int = 9) -> float:
        L = sub_len
        half_T = 0.5 * (L - 1) * dt
        tau = np.linspace(-1.0, 1.0, L)
        trap = np.ones(L)
        trap[0] = 0.5
        trap[-1] = 0.5
        d_tau = 2.0 / (L - 1)

        test_funcs = []
        for p in (3, 4):
            phi = (1.0 - tau ** 2) ** p
            dphi_dt = (-2.0 * p * tau * ((1.0 - tau ** 2) ** (p - 1))) / half_T
            test_funcs.append((phi * trap * d_tau * half_T, dphi_dt * trap * d_tau * half_T))

        mids, int_phis, int_phi_xs, lhss = [], [], [], []
        for win in windows:
            if len(win) < L:
                continue
            for s in range(0, len(win) - L + 1):
                x_sub = win[s : s + L]
                mid = np.mean(x_sub, axis=0)
                for w_phi, w_dphi in test_funcs:
                    mids.append(mid)
                    int_phis.append(float(np.sum(w_phi)))
                    int_phi_xs.append(w_phi @ x_sub)
                    lhss.append(-(w_dphi @ x_sub))

        mids_arr = np.array(mids)
        int_phis_arr = np.array(int_phis)
        int_phi_xs_arr = np.array(int_phi_xs)
        lhss_arr = np.array(lhss)
        d = mids_arr.shape[1]

        K = min(self.n_charts, len(mids_arr))
        chosen = [0]
        for _ in range(1, K):
            d2 = np.min(np.sum((mids_arr[:, None, :] - mids_arr[chosen][None, :, :]) ** 2, axis=-1), axis=1)
            chosen.append(int(np.argmax(d2)))
        self.centers = mids_arr[chosen].copy()

        self.As, self.bs = [], []
        for m in range(K):
            cm = self.centers[m]
            dist2 = np.sum((mids_arr - cm[None, :]) ** 2, axis=1)
            w_loc = np.exp(-dist2 / (2.0 * self.bandwidth ** 2)) + 1e-4
            G_m = np.hstack([int_phi_xs_arr - int_phis_arr[:, None] * cm[None, :], int_phis_arr[:, None]])
            sw = np.sqrt(w_loc)[:, None]
            theta = np.linalg.solve((G_m * sw).T @ (G_m * sw) + self.ridge * np.eye(d + 1), (G_m * sw).T @ (lhss_arr * sw))
            self.As.append(theta[:d].T)
            self.bs.append(theta[d])

        preds = np.array([int_phis_arr[i] * self.eval_rhs(mids_arr[i]) for i in range(len(mids_arr))])
        self.rel_residual = float(np.linalg.norm(lhss_arr - preds) / (np.linalg.norm(lhss_arr) + 1e-12))
        return self.rel_residual

    def eval_rhs(self, x: np.ndarray) -> np.ndarray:
        dist2 = np.sum((self.centers - x[None, :]) ** 2, axis=1)
        logits = -dist2 / (2.0 * self.bandwidth ** 2)
        logits -= np.max(logits)
        pi = np.exp(logits)
        pi /= np.sum(pi)
        out = np.zeros_like(x)
        for m in range(len(self.centers)):
            if pi[m] > 1e-5:
                out += pi[m] * (self.As[m] @ (x - self.centers[m]) + self.bs[m])
        return out

    def rk4_step(self, x: np.ndarray, *, dt: float = 0.25) -> np.ndarray:
        k1 = self.eval_rhs(x)
        k2 = self.eval_rhs(np.clip(x + 0.5 * dt * k1, -3.5, 3.5))
        k3 = self.eval_rhs(np.clip(x + 0.5 * dt * k2, -3.5, 3.5))
        k4 = self.eval_rhs(np.clip(x + dt * k3, -3.5, 3.5))
        return np.clip(x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), -3.5, 3.5)

    def digest(self) -> str:
        payload = {
            "n_charts": len(self.centers),
            "bandwidth_ppm": to_ppm(self.bandwidth),
            "ridge_ppm": to_ppm(self.ridge),
            "rel_residual_ppm": to_ppm(self.rel_residual),
            "centers_ppm": [[to_ppm(float(v)) for v in row] for row in self.centers],
        }
        return sha256_canonical(payload, forbid_floats=True)


# ---------------------------------------------------------------------------
# Op Shape D: Decoupled H_SWR + WeakForm-LocalRG Certified Dataset Builder
# ---------------------------------------------------------------------------

def build_certified_synthetic_dataset(
    batch_id: str,
    anchors_s0: np.ndarray,
    atlas: WeakFormLocalRGAtlas,
    quotient_cert: QuotientCert,
    valid_quotient_labels: Sequence[str],
    classify_fn: Callable[[np.ndarray, np.ndarray], str],
    target_fn: Callable[[np.ndarray], np.ndarray],
    receipts: Sequence[ObservationReceipt],
    *,
    n_records: int = 200,
    anchor_fraction: float = 0.25,
    horizon_steps: int = 5,
    generation_epoch: int = 1,
    seed: int = 2026,
) -> Tuple[List[SyntheticDatasetRecord], FiveGateCertificationEnvelope]:
    """
    Decouples Allen-Cahn-warped H_SWR state sampling from WeakFormLocalRGAtlas
    target compilation, enforces hard Gate-4 quotient rejection, and emits a
    zero-float FiveGateCertificationEnvelope.
    """
    rng = np.random.default_rng(seed)
    mu = np.mean(anchors_s0, axis=0)
    sd = np.std(anchors_s0, axis=0) + 1e-6
    Z = (anchors_s0 - mu) / sd
    N, d = Z.shape
    knn_idx, warped_d = allen_cahn_morphogen_weights(Z, anchors_s0[:, 0], k=min(8, N - 1))
    local_scale = np.array([np.mean(warped_d[i, knn_idx[i]]) for i in range(N)])
    p_start = np.clip(local_scale, np.quantile(local_scale, 0.1), np.quantile(local_scale, 0.95)) ** 0.9
    p_start /= np.sum(p_start)

    valid_set = set(valid_quotient_labels)
    p_merkle = merkle_root([r.payload_sha256 for r in receipts])
    atlas_dig = atlas.digest()
    n_anchor = int(round(n_records * anchor_fraction))

    records: List[SyntheticDatasetRecord] = []
    syn_states: List[np.ndarray] = []
    rejected = 0

    for m in range(n_records):
        if m < n_anchor:
            x_syn = anchors_s0[int(rng.integers(0, N))] + rng.normal(0.0, 0.015, size=d)
            origin: str = "observed_anchor"
        else:
            i = int(rng.choice(N, p=p_start))
            nbs = knn_idx[i]
            wd = warped_d[i, nbs]
            probs = np.exp(-wd / (np.median(wd) + 1e-6))
            probs /= np.sum(probs)
            j = int(rng.choice(nbs, p=probs))
            s = float(rng.beta(1.5, 1.5))
            x_syn = np.clip((Z[i] + s * (Z[j] - Z[i])) * sd + mu, -3.5, 3.5)
            origin = "swr_bridge_interpolated"

        rhs = atlas.eval_rhs(x_syn)
        q_lbl = classify_fn(x_syn, rhs)
        if q_lbl not in valid_set or not np.all(np.isfinite(x_syn)):
            rejected += 1
            continue

        cur = x_syn.copy()
        for _ in range(horizon_steps):
            cur = atlas.rk4_step(cur, dt=0.25)
        y_compiled = target_fn(cur)
        syn_states.append(x_syn)

        records.append(
            SyntheticDatasetRecord(
                record_id=f"{batch_id}-g{generation_epoch}-{len(records):04d}",
                generation_epoch=generation_epoch,
                origin_kind=origin,  # type: ignore[arg-type]
                state_x_ppm=tuple(to_ppm(float(v)) for v in x_syn),
                target_y_ppm=tuple(to_ppm(float(v)) for v in y_compiled),
                quotient_class=q_lbl,
                quotient_violation_dQ=0,
                parent_merkle_root=p_merkle,
                atlas_digest=atlas_dig,
            )
        )

    syn_arr = np.array(syn_states)
    q99_obs = float(np.quantile(np.linalg.norm(anchors_s0, axis=1), 0.99))
    q99_syn = float(np.quantile(np.linalg.norm(syn_arr, axis=1), 0.99))
    envelope = FiveGateCertificationEnvelope(
        schema="vip.five-gate-cert.v1",
        batch_id=batch_id,
        generation_epoch=generation_epoch,
        record_count=len(records),
        gate1_residual_ppm=to_ppm(atlas.rel_residual),
        gate1_threshold_ppm=400_000,
        gate2_tail_ratio_ppm=to_ppm(q99_syn / max(q99_obs, 1e-9)),
        gate2_anchor_ratio_ppm=to_ppm(anchor_fraction),
        gate3_erank_obs_ppm=to_ppm(effective_rank(anchors_s0)),
        gate3_erank_syn_ppm=to_ppm(effective_rank(syn_arr)),
        gate3_delta_r_ppm=150_000,
        gate4_quotient_cert_digest=quotient_cert.digest(),
        gate4_rejected_samples=rejected,
        gate4_emitted_violations=0,
        gate5_merkle_root=p_merkle,
        gate5_parent_receipt_count=len(receipts),
    )
    return records, envelope
