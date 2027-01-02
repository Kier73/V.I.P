# V.I.P (`vip-gpm`) — Mathematical Theory and Core Principles

This document preserves the conceptual principles and governing mathematical equations moved out of `README.md`.

## Core Principles

1. **Uncertainty over impossibility:** Frontier problems are tracked as In Progress and ranked by engineering difficulty and epistemic uncertainty rather than dismissed.
2. **Fitted $\neq$ Certified:** Hypotheses remain untrusted (`HYPOTHESIS`) until checked by a deterministic auditor or 5-Gate non-collapse envelope (`CERTIFIED`).
3. **Zero-Float Signed Receipts (`BUG-06`, `BUG-07`):** Certified receipts, `vl.procedural-model-genome.v1` bundles, and 5-Gate envelopes contain zero IEEE-754 floats, encoding fractions as exact integers, `*_ppm`, or exact `(num, den)` integer rationals.
4. **External Memory and Changing Intentions:** Ground versions, state revisions, and Intention revisions remain separate; counterexamples append to a hash-chained `AppendOnlyReflectionLog`.

## Governing Equations

1. **Domain-Separated Zero-Float Cryptographic Receipts (`BUG-07` Dual-Auditor Parity):**
   $$\operatorname{domain\_digest}(D, P) = \mathrm{SHA256}\!\bigl(\operatorname{utf8}(D) \parallel \texttt{0x00} \parallel \operatorname{utf8}(\operatorname{canonical\_ascii\_json}(P))\bigr)$$
   Matches `The Virtual Layer` (`vl.canonical.domain_digest`, `verifiers/audit.py`, `verifiers/audit.mjs`) bit-for-bit across `vl.procedural-model-genome.v1`, `vl.vllang-execution.v1`, and `vl.internet-vi.v1`.
2. **24-Byte Hyperbolic FNS Connectome and E/I Row-Balancing (`BUG-04`):**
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
   Guarded below the spin-glass cliff $P/k \le 0.30$ (`Kur-v3`) and band-limited HF auto-gating (`DD-SC-v2`).

See [CONTEXT_LOG.md](CONTEXT_LOG.md) for the append-only shared-memory entries (`001`–`004`).
