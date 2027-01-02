# V.I.P (`vip-gpm`)

V.I.P synthesizes bounded procedural geometric connectome and sheaf-morphogenesis models over streaming observations. It emits zero-float cryptographic receipts and `VL-Lang` execution programs verified against dual Python and Node.js auditors.

## Ecosystem Role

- **Consumes:** `SAVCE` (`savce.holonomy-transform-library`), `I_star` (`istar.holonomy-seal-verifier`), `Structural-Vision-main`, `FileVisor-main`, and `The Virtual Layer` (Stage 17 bridges).
- **Produces:** Zero-float 5-Gate certification envelopes, `vl.procedural-model-genome.v1` bundles, `vl.vllang-execution.v1` and `vl.internet-vi.v1` receipts, and 2 capability manifests (`vip.modular-connectome-builder`, `vip.sheaf-morphogenesis-transition`).
- **Used by:** `The Virtual Layer` Stage 17 integration and cross-repo capability conformance graph.

## Run and Verify

- **Runtime:** Python >=3.11, `numpy>=1.26` (sibling ecosystem `PYTHONPATH` configured in `pyproject.toml`).

```sh
python -m pytest -q -W error::SyntaxWarning -W error::RuntimeWarning
```

Observed result on cold local run: `20 passed` (`0 failed`, zero warnings).

## Layout

- `src/vip_gpm/`: Schemas, hyperbolic FNS connectome, sheaf cleavage/morphogenesis, symbolic cliff reader, `observed_reality/` operators, and `adapters/` (`sv_bridge.py`, `filevisor_bridge.py`, `vl_stage17_bridge.py`).
- `capabilities/`: 15-key zero-float manifests for connectome and morphogenesis capabilities.
- `experiments/`: Milestone 8–10 runnable scripts and zero-float receipts (`milestone10_results.json`).
- `tests/`: Core, observed-reality, symbolic, and Stage 17 bridge pytest suites.
- `docs/`: [THEORY.md](docs/THEORY.md) (equations and principles), [STATUS.md](docs/STATUS.md) (operator registry and milestones), and [CONTEXT_LOG.md](docs/CONTEXT_LOG.md).

## Boundaries

- Hypotheses stay `HYPOTHESIS` until checked by an independent auditor or 5-Gate envelope (`CERTIFIED`).
- Certified receipts ban IEEE-754 floats (`contains_float == False`) and encode metrics as integers, `*_ppm`, or exact `(num, den)` pairs.
- Operator benchmarks in [docs/STATUS.md](docs/STATUS.md) cover bounded synthetic and Milestone 8–10 experiments; they do not establish general physical-substrate recovery.
- Remote HTTP range reads require SSRF-pinned HTTPS allowlists, strong ETags, and fail closed on HTTP 412 drift or 3xx redirects.
