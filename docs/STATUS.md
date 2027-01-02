# V.I.P (`vip-gpm` v0.4.0) — Operator Registry, Bridges, and Milestone Status

This document preserves the verified operator registry, ecosystem bridge details, and Milestone 8–10 results moved out of `README.md`.

## Verified Operator Registry (8 Tested Operator Shapes)

| # | Module | Operator Shape | Recorded Metric / Guard (Synthetic & Milestone Experiments) |
|---|---|---|---|
| 1 | `vip_gpm.morphogenesis` | Trophic-Floored $H^1$ Sheaf Cleavage | Mandatory `w_min >= 1e-3`; `-64.7%` MSE vs RBF under 8% outliers |
| 2 | `vip_gpm.morphogenesis` | Allen-Cahn Morphogen-Warped Geodesics | `-78.5%` MSE vs RBF, `-94.1%` vs backprop MLP (`5.5 ms`) |
| 3 | `vip_gpm.morphogenesis` | Weak-Form Local Affine RG Atlas | Cuts high-noise RHS error `43.9%` ($\sigma=0.08$) and `67.2%` ($\sigma=0.18$) |
| 4 | `vip_gpm.morphogenesis` | Decoupled Anchor-Pinned $\mathcal{H}_{\text{SWR}}$ + 5-Gate Builder | Eliminates Jensen chord bias; zero-float `CERTIFIED` envelopes |
| 5 | `vip_gpm.observed_reality.kuramoto_plam` | Warm-Started Soft Kuramoto (`Kur-v3`) | `2.4x`–`8.1x` higher accuracy under 30–45% burst corruption; `P/k <= 0.30` guard |
| 6 | `vip_gpm.observed_reality.driven_dissipative_sc` | 14-Scalar Driven-Dissipative + Spectral Cascade (`DD-SC-v2`) | Coupled with `Kur-v3` in M8 (`experiments/milestone8_coupled_plam_ddsc_blackout.py`): `-32.6%` Gen-25 RMSE and `-68.7%` $W_1$ drift across 120B blackouts |
| 7 | `vip_gpm.observed_reality.physarum_backbone` | Physarum Conductance Backbone Compressor | `95.4%`–`99.6%` connectivity under 15% link dropout at 10–15% edge budget |
| 8 | `vip_gpm.observed_reality.immune_cs_shm` | Epitope-Masked Immune CS-SHM + Apoptosis + Negative Selection | `+10.68%` early OOD recall at 25% byte observability; linear fallback below $p_{\text{obs}} \le 0.12$ |

## Ecosystem Bridges (`src/vip_gpm/adapters/`)

- **`sv_bridge.py` (`BUG-01`):** `BoundedSVStreamObserver` wraps `Structural-Vision`'s `OnlineObserver` with bounded energy bins and whitened chi-square CUSUM confirmation (`10/10` rare-tail recall, `< 20` FP at $w_\mu = 10^{-3}$), plus `certify_finite_quotient` over `minimize_future_observer`.
- **`filevisor_bridge.py` (`BUG-02`):** `FileVisorRangeClient` enforces strided HTTP 206 (`n_strata >= 4`), rejects weak `W/` ETags, detects HTTP 412 drift, and emits zero-float `ObservationReceipt` records.
- **`vl_stage17_bridge.py` (`BUG-07`, v0.4.0):**
  1. Emits dual-auditable `vl.procedural-model-genome.v1` bundles verified bit-identically by `The Virtual Layer/verifiers/audit.py` and `verifiers/audit.mjs`.
  2. Compiles `(GroundContract, Intention, GeometricSeed)` into 5-statement `VL-Lang` programs (`vl.vllang-execution.v1`), runs $H^1: 1 \to 0$ cohomological self-healing, and appends to `AppendOnlyReflectionLog`.
  3. Connects Milestone 9 `IntentionConditionedReader` and `SymbolicQuotientInterpolator` into Stage 17 `InternetVIDataset` (`vl.internet-vi.v1`) with bounded RAM and `surgery_h1_after == 0`.
  4. Delegates SSRF-safe range reads to `vl.net_guard.pinned_http_request` and converts `ObservationReceipt` to strong `filevisor.contracts.RevisionPin`.

## Milestone Runners

- `python experiments/milestone8_coupled_plam_ddsc_blackout.py`
- `python experiments/milestone9_symbolic_cliffs_and_intention_reader.py`
- `python experiments/milestone10_vl_stage17_integration.py` (receipts saved in `experiments/milestone10_results.json`)
- Append-only log: [CONTEXT_LOG.md](CONTEXT_LOG.md)
