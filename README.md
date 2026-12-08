# V.I.P (`vip-gpm` v0.4.0) — Virtual Intelligence Procedural

**Procedural Geometric Model Synthesis over Data-in-Motion**, bridged with [`In-Formation-Space`](https://github.com/Kier73/In-Formation-Space) (`ADAPTIVE_INVARIANT_SUBSTRATE_V0_02.md`: Ground, Intention, Append-Only Reflection), [`Structural-Vision`](https://github.com/Kier73/Structural-Vision), [`FileVisor`](https://github.com/Kier73/FileVisor), [`The Virtual Layer`](https://github.com/Kier73/The-Virtual-Layer) (Stage 17 `VL-Lang`, `InternetVIDataset`, `vl.net_guard`, 24-schema zero-import dual auditors), and `G-CPU`.

---

## Core Principles

1. **Never rank a frontier problem as impossible** — only **In Progress**, ranked strictly by *Current Engineering Difficulty* and *Epistemic Uncertainty*. Reality procedurally generated intelligence and architecture; our job is to formalize, execute, and narrow the uncertainty.
2. **Fitted != Certified** — hypotheses stay untrusted (`HYPOTHESIS`) until independently verified by a deterministic auditor or 5-Gate non-collapse envelope (`CERTIFIED`).
3. **Zero-Float Signed Receipts (`BUG-06` & `BUG-07` fixed)** — all certified receipts, `vl.procedural-model-genome.v1` bundles, and 5-Gate envelopes contain zero IEEE-754 floats, encoding all metrics strictly as exact integers, parts-per-million (`*_ppm`), or exact integer `(num, den)` rationals.
4. **External Memory + Changing Intentions** — Ground versions are separated from state revisions and Intention revisions; counterexamples append to a hash-chained `AppendOnlyReflectionLog` without erasing why an earlier view made sense.

---

## Governing Mathematical Shape

1. **Domain-Separated Zero-Float Cryptographic Receipts (`BUG-07` Dual-Auditor Parity):**
   $$\operatorname{domain\_digest}(D, P) = \mathrm{SHA256}\!\bigl(\operatorname{utf8}(D) \parallel \texttt{0x00} \parallel \operatorname{utf8}(\operatorname{canonical\_ascii\_json}(P))\bigr)$$
   Matches `The Virtual Layer`'s `vl.canonical.domain_digest`, `verifiers/audit.py`, and `verifiers/audit.mjs` bit-for-bit across `vl.procedural-model-genome.v1`, `vl.vllang-execution.v1`, and `vl.internet-vi.v1`.
2. **24-Byte Hyperbolic FNS Connectome & E/I Row-Balancing (`BUG-04`):**
   $$W = \frac{\rho_{\text{target}}}{\rho(W_{\text{bal}})}\, W_{\text{bal}}, \qquad
     \sum_{j:\, W_{ij} > 0} W_{ij} = \sum_{j:\, W_{ij} < 0} |W_{ij}|, \qquad
     d_{\mathbb{H}}(p_i, p_j) = \operatorname{arccosh}\!\left(1 + \frac{2\|p_i - p_j\|_2^2}{(1 - \|p_i\|_2^2)(1 - \|p_j\|_2^2)}\right)$$
3. **Trophic-Floored $H^1$ Sheaf Cleavage (`BUG-05`):**
   $$w'_{ij} = \max\!\bigl(w_{\min},\; w_{ij}\exp(-\beta \max(0, \mathcal{E}_{ij} - \tau_{\text{MAD}}))\bigr), \qquad w_{\min} \ge 10^{-3} > 0$$
4. **Weak-Form Local Affine RG Atlas (`BUG-03`, Zero Numerical Differentiation):**
   $$-\int_{t_0}^{t_1} \dot{\varphi}_p(t)\, x(t)\, dt = \int_{t_0}^{t_1} \varphi_p(t)\, \bigl(A_m (x(t) - c_m) + b_m\bigr)\, dt, \qquad \varphi_p(\tau) = (1 - \tau^2)^p$$
5. **5-Gate Non-Collapse Synthetic Certification Envelope:**
   $$\text{CERTIFIED} \iff G_1(\text{residual}) \land G_2(\text{tail} \land \text{anchor}) \land G_3(\text{erank floor}) \land G_4(\Delta Q = 0) \land G_5(\text{Merkle provenance})$$
6. **Coupled Physical Bulk Reconstruction (Milestone 8):**
   $$\dot{\theta}_i = \operatorname{Im}\!\bigl(e^{-i\theta_i} (W_{\text{norm}} e^{i\theta})_i\bigr) + \gamma m_i \sin(\theta_i^{\text{obs}} - \theta_i)
     \;\xrightarrow{\;\text{macro anchor}\;}\; \mathcal{O}_{\text{DD-SC}}(u_{\text{obs}}, \text{DDSeed}_{14})$$
   Strictly guarded below the spin-glass cliff $P/k \le 0.30$ (`Kur-v3`) and band-limited HF auto-gating (`DD-SC-v2`).

---

## Verified Operator Registry (8 Tested Shapes of Operations)

| # | Module | Operator Shape | Verified Empirical Metric / Guard |
|---|---|---|---|
| 1 | `vip_gpm.morphogenesis` | **Trophic-Floored $H^1$ Sheaf Cleavage** | Mandatory `w_min > 0` (`1e-3`); `-64.7%` MSE vs RBF under 8% outliers |
| 2 | `vip_gpm.morphogenesis` | **Allen-Cahn Morphogen-Warped Geodesics** | `-78.5%` MSE vs RBF, `-94.1%` vs backprop MLP (`5.5 ms`) |
| 3 | `vip_gpm.morphogenesis` | **Weak-Form Local Affine RG Atlas** | Cuts high-noise RHS error `43.9%` ($\sigma=0.08$) and `67.2%` ($\sigma=0.18$) |
| 4 | `vip_gpm.morphogenesis` | **Decoupled Anchor-Pinned $\mathcal{H}_{\text{SWR}}$ + 5-Gate Builder** | Eliminates Jensen chord bias; 100% zero-float `CERTIFIED` envelopes |
| 5 | `vip_gpm.observed_reality.kuramoto_plam` | **Warm-Started Soft Kuramoto (`Kur-v3`)** | `2.4x–8.1x` higher accuracy under 30–45% burst corruption; `P/k <= 0.30` guard |
| 6 | `vip_gpm.observed_reality.driven_dissipative_sc` | **14-Scalar Driven-Dissipative + Spectral Cascade (`DD-SC-v2`)** | Coupled with `Kur-v3` in M8: `-32.6%` Gen-25 RMSE & `-68.7%` $W_1$ drift across 120B blackouts |
| 7 | `vip_gpm.observed_reality.physarum_backbone` | ***Physarum* Conductance Backbone Compressor** | `95.4%–99.6%` connectivity under 15% link dropout at 10–15% edge budget |
| 8 | `vip_gpm.observed_reality.immune_cs_shm` | **Epitope-Masked Immune CS-SHM + Apoptosis + Negative Selection** | `+10.68%` early OOD recall at 25% byte observability; linear fallback below $p_{\text{obs}} \le 0.12$ |

---

## Ecosystem Bridges (`src/vip_gpm/adapters/`)

- **`sv_bridge.py` (`BUG-01` fixed):** `BoundedSVStreamObserver` wraps `Structural-Vision`'s `OnlineObserver` with bounded energy bins + whitened chi-square CUSUM confirmation (`10/10` rare-tail recall, `< 20` FP at $w_\mu = 10^{-3}$), plus `certify_finite_quotient` over `minimize_future_observer`.
- **`filevisor_bridge.py` (`BUG-02` fixed):** `FileVisorRangeClient` enforces strided HTTP 206 (`n_strata >= 4`, defeating sorted-CSV rank-1 prefix collapse), rejects weak `W/` ETags, detects HTTP 412 drift, and emits zero-float `ObservationReceipt` records.
- **`vl_stage17_bridge.py` (`BUG-07` fixed — NEW in v0.4.0):**
  1. **Dual-Auditable `vl.procedural-model-genome.v1`:** Standalone `emit_procedural_seed_genome_cert` and live-VL `compile_vip_connectome_genome` (`build_modular_fns_connectome` -> `compile_procedural_genome_from_weights`) verified bit-identically by BOTH `The Virtual Layer/verifiers/audit.py` and `verifiers/audit.mjs`.
  2. **Ground + Intention -> Live `VL-Lang` (`vl.vllang-execution.v1`):** Compiles `(GroundContract, Intention, GeometricSeed)` into a validated 5-statement `VL-Lang` program, executes `VLLangRuntime` ($H^1: 1 \to 0$ cohomological self-healing, lowered to `vlkc` / `wasm` / `verilog_rtl`), dual-audits, and appends to `AppendOnlyReflectionLog`.
  3. **Symbolic Cliff Reader -> Stage 17 `InternetVIDataset` (`vl.internet-vi.v1`):** Runs Milestone 9 `IntentionConditionedReader` + `SymbolicQuotientInterpolator` over multi-regime corpora into Stage 17's `RealTokenEG2Engine` (SentencePiece `EmbeddingGemma-2` + Walsh-Hadamard 4 KiB M1 stripes + `OnlineFlashStreamState` + $H^1$ `CohomologicalWeightSurgeon`), enforcing bounded RAM and `surgery_h1_after == 0`.
  4. **Zero-TOCTOU SSRF-Pinned `FileVisorRangeClient` Transport & `RevisionPin`:** `make_ssrf_safe_filevisor_transport` delegates to `vl.net_guard.pinned_http_request` (blocking metadata `169.254.169.254`, private LAN IPs, non-HTTP schemes, plaintext HTTP without loopback opt-in, and all 3xx redirects) and converts `ObservationReceipt` into strong `filevisor.contracts.RevisionPin`.

---

## Repository Layout

```text
V.I.P/
├── pyproject.toml                       # vip-gpm v0.4.0 + sibling ecosystem pytest pythonpath
├── README.md                            # Architecture, equations, operators, and verification
├── docs/
│   └── CONTEXT_LOG.md                   # Append-only persistent shared memory (Entries 001-004)
├── src/vip_gpm/
│   ├── schemas.py                       # Zero-float contracts, Intention/Ground/ReflectionLog, 5-Gate
│   ├── connectome.py                    # 24B FNS hyperbolic connectome + E/I row-balancing
│   ├── morphogenesis.py                 # H^1 cleavage, Allen-Cahn, WeakFormLocalRGAtlas, H_SWR
│   ├── symbolic.py                      # Milestone 9 IntentionConditionedReader & QuotientInterpolator
│   ├── adapters/
│   │   ├── sv_bridge.py                 # Structural-Vision bounded CUSUM + quotient cert (BUG-01)
│   │   ├── filevisor_bridge.py          # Strided HTTP 206 + strong ETag + 412 drift (BUG-02)
│   │   └── vl_stage17_bridge.py         # The Virtual Layer Stage 17 & dual-auditor bridge (BUG-07)
│   └── observed_reality/
│       ├── kuramoto_plam.py             # Kur-v3 warm-started Hermitian phase-locking memory
│       ├── driven_dissipative_sc.py     # DD-SC-v2 14-scalar spectral-cascade reconstructor
│       ├── physarum_backbone.py         # Fault-tolerant Kirchhoff conductance compressor
│       └── immune_cs_shm.py             # Epitope-masked clonal selection + negative selection
├── experiments/
│   ├── milestone8_coupled_plam_ddsc_blackout.py
│   ├── milestone9_symbolic_cliffs_and_intention_reader.py
│   ├── milestone10_vl_stage17_integration.py
│   └── milestone10_results.json         # Zero-float dual-audited Milestone 10 receipts
└── tests/
    ├── test_vip_gpm.py                  # Core schemas, BUG-01/04/05/06, end-to-end 5-Gate
    ├── test_observed_reality_and_filevisor.py  # BUG-02 + 4 observed-reality operators
    ├── test_symbolic.py                 # Milestone 9 symbolic quotient & cliff refusal
    └── test_vl_stage17_bridge.py        # BUG-07 + VL-Lang + InternetVI + SSRF + dual auditors
```

---

## Running Tests & Milestone 10

Inside the `VL-E` sibling workspace (`pyproject.toml` auto-wires `src`, `../Structural-Vision-main/src`, `../The Virtual Layer`, and `../FileVisor-main/src`):

```bash
cd V.I.P
python -m pytest -v -W error::SyntaxWarning -W error::RuntimeWarning
python experiments/milestone10_vl_stage17_integration.py
```

Or with explicit `PYTHONPATH` from any checkout:

```bash
PYTHONPATH="src:../Structural-Vision-main/src:../The Virtual Layer/python:../The Virtual Layer:../FileVisor-main/src" pytest -v
```
