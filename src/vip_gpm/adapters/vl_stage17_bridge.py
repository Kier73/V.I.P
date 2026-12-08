r"""
vip_gpm.adapters.vl_stage17_bridge — Verified Bridge to The Virtual Layer Stage 17
==================================================================================
Connects V.I.P (`vip-gpm`) directly with `The Virtual Layer` Stage 17 runtime and
24-schema zero-import dual auditors (`verifiers/audit.py` + `verifiers/audit.mjs`),
closing integration seam `BUG-07`:

Governing Equations:
1. **Domain-Separated Zero-Float Digest Parity (`BUG-07` Fix):**
   $$\operatorname{domain\_digest}(D, P) = \mathrm{SHA256}\!\bigl(\operatorname{utf8}(D)
     \parallel \texttt{0x00} \parallel \operatorname{utf8}(\operatorname{canonical\_ascii\_json}(P))\bigr)$$
   Matches `vl.canonical.domain_digest`, `verifiers/audit.py`, and `verifiers/audit.mjs`
   bit-for-bit, emitting exact 13-key / 14-key-per-tensor `vl.procedural-model-genome.v1`
   certificates from V.I.P `GeometricSeed` connectomes.
2. **Ground + Intention -> `VL-Lang` Cohomological Execution (`vl.vllang-execution.v1`):**
   $$(\text{GroundContract}, \text{Intention}, \text{GeometricSeed})
     \;\longmapsto\; \Pi_{\text{VL-Lang}}
     \;\xrightarrow{\;\texttt{run\_vl\_program}\;}\;
     \mathcal{R}_{\text{vllang}} \quad (H^1_{\text{after}} = 0)$$
3. **Symbolic Cliff Reading -> Stage 17 `InternetVIDataset` (`vl.internet-vi.v1`):**
   $$\text{IntentionConditionedReader}(\text{Ground}, I)
     \;\xrightarrow{\;\text{cliffs} + \text{QuotientCert}\;}\;
     \text{InternetVIDataset}
     \;\longrightarrow\; \mathcal{R}_{\text{internet-vi}}$$
   preserving $0 \le \texttt{peak\_resident\_bytes} \le \texttt{max\_local\_bytes}$,
   $H^1_{\text{after}} = 0$, and $\mathrm{MRR}_{\text{after}} \ge \mathrm{MRR}_{\text{before}}$.
4. **Zero-TOCTOU Post-DNS IP-Pinned `FileVisorRangeClient` Transport:**
   $$\mathcal{A}(h, p) = \operatorname{getaddrinfo}(h, p), \qquad
     \forall a \in \mathcal{A}(h, p):\, a \notin \mathcal{A}_{\text{forbidden}}(h)$$
   delegated directly to `vl.net_guard.pinned_http_request` with strict strong-ETag
   and `FileVisor` `RevisionPin` conversion.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.parse

import numpy as np

from ..connectome import build_modular_fns_connectome
from ..schemas import (
    AppendOnlyReflectionLog,
    GeometricSeed,
    GroundContract,
    Intention,
    ObservationReceipt,
    canonical_ascii_json,
    contains_float,
    to_ppm,
)
from ..symbolic import (
    IntentionConditionedReader,
    SymbolicQuotientInterpolator,
    build_symbolic_syntax_quotient,
    classify_window_modality,
    window_structural_vector,
)
from .filevisor_bridge import DEFAULT_USER_AGENT, TransportFn

_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_SAFE_TEXT_RE = re.compile(r"\A[A-Za-z0-9._:/@= \-+(),\[\]]{1,256}\Z")
_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


def vl_domain_digest(domain: str, payload: Any) -> str:
    """Bit-identical domain-separated SHA-256 matching `vl.canonical.domain_digest`."""
    if not isinstance(domain, str) or not domain or "\x00" in domain:
        raise ValueError("Invalid domain tag for vl_domain_digest.")
    body_bytes = canonical_ascii_json(payload, forbid_floats=True).encode("utf-8")
    h = hashlib.sha256()
    h.update(domain.encode("utf-8"))
    h.update(b"\x00")
    h.update(body_bytes)
    return h.hexdigest()


def locate_virtual_layer_root(explicit_root: str | Path | None = None) -> Path:
    """Locate sibling `The Virtual Layer` directory cleanly without hardcoding user paths."""
    candidates: list[Path] = []
    if explicit_root is not None:
        candidates.append(Path(explicit_root))
    env_root = os.environ.get("VL_ROOT")
    if env_root:
        candidates.append(Path(env_root))
    here = Path(__file__).resolve()
    # Layout: <workspace>/V.I.P/src/vip_gpm/adapters/vl_stage17_bridge.py
    for parent_idx in (4, 3, 5):
        if len(here.parents) > parent_idx:
            candidates.append(here.parents[parent_idx] / "The Virtual Layer")

    for cand in candidates:
        if (cand / "verifiers" / "audit.py").is_file() and (cand / "python" / "vl" / "__init__.py").is_file():
            return cand.resolve()
    raise FileNotFoundError(
        "Unable to locate 'The Virtual Layer' repository (set VL_ROOT or pass explicit_root)."
    )


def ensure_virtual_layer_importable(vl_root: str | Path | None = None) -> Path:
    """Ensure `vl`, `adapters`, and sibling `FileVisor`/`Structural-Vision` packages are importable."""
    root = locate_virtual_layer_root(vl_root)
    workspace = root.parent
    extra_paths = [
        root / "python",
        root,
        workspace / "FileVisor-main" / "src",
        workspace / "Structural-Vision-main" / "src",
    ]
    for p in extra_paths:
        if p.is_dir():
            s = str(p)
            if s not in sys.path:
                sys.path.insert(0, s)
    return root


# ---------------------------------------------------------------------------
# 1. Exact Dual-Auditable `vl.procedural-model-genome.v1` Emitter & Compiler
# ---------------------------------------------------------------------------


def emit_procedural_seed_genome_cert(
    seed: GeometricSeed,
    *,
    model_id: str,
    architecture: Mapping[str, Any],
    tensors: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """
    Standalone zero-dependency emitter for `vl.procedural-model-genome.v1` (`procedural_seed` mode).
    Fixes BUG-07: emits the EXACT 13-key top-level / 14-key per-tensor schema and exact
    `domain_digest("vl.procedural-model-genome.v1", body)` audited by BOTH
    `The Virtual Layer/verifiers/audit.py` and `verifiers/audit.mjs`.
    """
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty string.")
    if not tensors:
        raise ValueError("tensors must be non-empty.")

    arch_clean = dict(architecture)
    arch_clean.setdefault("vip_seed_id", seed.seed_id)
    arch_clean.setdefault("vip_raw_24b_hex", seed.raw_24b_hex)
    arch_clean.setdefault("vip_aperture", seed.aperture)
    arch_clean.setdefault("vip_spectral_gamma_ppm", int(seed.spectral_gamma_ppm))
    arch_clean.setdefault("vip_target_rho_ppm", int(seed.target_rho_ppm))
    arch_clean.setdefault("vip_ei_row_balanced", bool(seed.ei_row_balanced))
    if contains_float(arch_clean):
        raise ValueError("Zero-float invariant violated in architecture metadata.")

    records: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    sum_dense = 0
    sum_proc = 0

    for raw_t in tensors:
        name = str(raw_t["name"])
        if not name.strip() or name in seen_names:
            raise ValueError(f"Duplicate or invalid tensor name: {name!r}")
        seen_names.add(name)

        kind = str(raw_t.get("kind", "structural_2d"))
        shape = [int(d) for d in raw_t["shape"]]
        if not shape or any(d <= 0 for d in shape):
            raise ValueError(f"Invalid tensor shape for {name!r}: {shape!r}")
        prod = 1
        for d in shape:
            prod *= d
        dense_bytes = 4 * prod

        if kind == "structural_2d":
            if len(shape) != 2:
                raise ValueError(f"structural_2d tensor {name!r} requires 2D shape.")
            rows, cols = shape[0], shape[1]
            has_diag = bool(raw_t.get("has_diag", False))
            orbit_len = int(raw_t.get("orbit_len", 0))
            rank = int(raw_t.get("rank", 0))
            sparse_nnz = int(raw_t.get("sparse_nnz", 0))
            if rank < 0 or rank > min(rows, cols) or sparse_nnz < 0 or sparse_nnz > rows * cols or orbit_len < 0:
                raise ValueError(f"Invalid structural bounds for {name!r}.")
            proc_bytes = (
                (4 * min(rows, cols) if has_diag else 0)
                + 4 * orbit_len
                + 4 * rank * (rows + cols)
                + 12 * sparse_nnz
            )
        elif kind == "dense_vector":
            has_diag = False
            orbit_len = 0
            rank = 0
            sparse_nnz = 0
            proc_bytes = dense_bytes
        else:
            raise ValueError(f"Unsupported tensor kind {kind!r}.")

        factor_digest = raw_t.get("factor_digest")
        if factor_digest is None:
            factor_digest = vl_domain_digest(
                "vip.procedural-factor.v1",
                {
                    "name": name,
                    "seed_digest": seed.seed_digest,
                    "shape": shape,
                    "kind": kind,
                    "has_diag": has_diag,
                    "orbit_len": orbit_len,
                    "rank": rank,
                    "sparse_nnz": sparse_nnz,
                },
            )
        if not isinstance(factor_digest, str) or _HEX64_RE.fullmatch(factor_digest) is None:
            raise ValueError(f"Invalid factor_digest for {name!r}.")

        records.append(
            {
                "dense_bytes": dense_bytes,
                "factor_digest": factor_digest,
                "frob_err_den": 1,
                "frob_err_num": 0,
                "has_diag": has_diag,
                "kind": kind,
                "name": name,
                "orbit_len": orbit_len,
                "procedural_bytes": proc_bytes,
                "rank": rank,
                "rel_frob_err_den": 1,
                "rel_frob_err_num": 0,
                "shape": shape,
                "sparse_nnz": sparse_nnz,
            }
        )
        sum_dense += dense_bytes
        sum_proc += proc_bytes

    if sum_proc <= 0:
        raise ValueError("procedural_bytes_total must be > 0 (supply at least one nonzero structural parameter).")

    records.sort(key=lambda r: r["name"])
    body: dict[str, Any] = {
        "architecture": arch_clean,
        "compression_ratio_den": sum_proc,
        "compression_ratio_num": sum_dense,
        "dense_bytes_total": sum_dense,
        "max_rel_frob_error_den": 1,
        "max_rel_frob_error_num": 0,
        "model_id": model_id,
        "procedural_bytes_total": sum_proc,
        "schema": "vl.procedural-model-genome.v1",
        "seed_digest": seed.seed_digest,
        "synthesis_mode": "procedural_seed",
        "tensors": records,
    }
    body["genome_digest"] = vl_domain_digest("vl.procedural-model-genome.v1", body)
    return body


def compile_vip_connectome_genome(
    seed: GeometricSeed,
    *,
    model_id: str = "vip-fns-connectome-64",
    matrix_dim: int = 64,
    density: float = 0.12,
    n_modules: int = 3,
    max_rank: int = 12,
    max_sparse_outliers: int = 64,
    include_diag: bool = True,
    extra_matrices: Mapping[str, np.ndarray] | None = None,
    extra_vectors: Mapping[str, np.ndarray] | None = None,
    vl_root: str | Path | None = None,
) -> dict[str, Any]:
    """
    Synthesizes a real V.I.P modular hyperbolic FNS connectome matrix from a 24-byte
    `GeometricSeed` and compiles it through `The Virtual Layer`'s live
    `compile_procedural_genome_from_weights` into a zero-float `vl.procedural-model-genome.v1`
    certificate with exact rational Frobenius error enclosures.
    """
    ensure_virtual_layer_importable(vl_root)
    from adapters.intelligence.weight_store import compile_procedural_genome_from_weights

    W = build_modular_fns_connectome(matrix_dim, density=density, seed=seed, n_modules=n_modules)
    rho = float(np.max(np.abs(np.linalg.eigvals(W))))

    weights_map: dict[str, np.ndarray] = {
        "vip.connectome.w_rec": np.ascontiguousarray(W, dtype=np.float32),
    }
    if extra_matrices:
        for k, mat in extra_matrices.items():
            weights_map[str(k)] = np.ascontiguousarray(mat, dtype=np.float32)
    if extra_vectors:
        for k, vec in extra_vectors.items():
            weights_map[str(k)] = np.ascontiguousarray(vec, dtype=np.float32)

    config: dict[str, Any] = {
        "matrix_dim": int(matrix_dim),
        "density_ppm": to_ppm(density),
        "n_modules": int(n_modules),
        "vip_seed_id": seed.seed_id,
        "vip_raw_24b_hex": seed.raw_24b_hex,
        "vip_seed_digest": seed.seed_digest,
        "vip_aperture": seed.aperture,
        "vip_spectral_gamma_ppm": int(seed.spectral_gamma_ppm),
        "vip_target_rho_ppm": int(seed.target_rho_ppm),
        "vip_measured_rho_ppm": to_ppm(rho),
        "vip_ei_row_balanced": bool(seed.ei_row_balanced),
    }
    genome = compile_procedural_genome_from_weights(
        model_id=model_id,
        config=config,
        weights_map=weights_map,
        max_rank=max_rank,
        max_sparse_outliers=max_sparse_outliers,
        include_diag=include_diag,
    )
    cert = genome.to_certificate()
    return {
        "certificate": cert,
        "compression_ratio_ppm": to_ppm(genome.compression_ratio),
        "dense_bytes_total": int(genome.dense_bytes_total),
        "procedural_bytes_total": int(genome.procedural_bytes_total),
        "max_rel_frob_error_num": int(genome.max_rel_frob_error.numerator),
        "max_rel_frob_error_den": int(genome.max_rel_frob_error.denominator),
        "measured_rho_ppm": to_ppm(rho),
        "seed_digest": seed.seed_digest,
    }


# ---------------------------------------------------------------------------
# 2. Cross-Language Dual Auditor Verification (`audit.py` + `audit.mjs`)
# ---------------------------------------------------------------------------


def verify_bundle_with_vl_auditors(
    bundle: Mapping[str, Any],
    *,
    vl_root: str | Path | None = None,
    require_node: bool = True,
) -> dict[str, Any]:
    """
    Independently verifies any Virtual Layer JSON bundle against BOTH zero-import
    standalone auditors (`verifiers/audit.py` and `verifiers/audit.mjs`), asserting
    exit code 0, `"status": "PASS"`, and cross-language output parity.
    """
    if contains_float(bundle):
        raise ValueError("Refusing to audit bundle containing IEEE-754 floats.")
    root = locate_virtual_layer_root(vl_root)
    audit_py = root / "verifiers" / "audit.py"
    audit_mjs = root / "verifiers" / "audit.mjs"

    raw_bytes = (canonical_ascii_json(bundle, forbid_floats=True) + "\n").encode("utf-8")
    with tempfile.TemporaryDirectory(prefix="vip_vl_audit_") as tmp_dir:
        bundle_path = Path(tmp_dir) / "bundle.json"
        bundle_path.write_bytes(raw_bytes)

        py_proc = subprocess.run(
            [sys.executable, str(audit_py), "--bundle", str(bundle_path)],
            capture_output=True,
            text=True,
            timeout=30,
            shell=False,
        )
        if py_proc.returncode != 0:
            raise RuntimeError(
                f"VL audit.py refused bundle (rc={py_proc.returncode}): {(py_proc.stderr or py_proc.stdout).strip()}"
            )
        py_out = json.loads(py_proc.stdout)
        if py_out.get("status") != "PASS":
            raise RuntimeError(f"VL audit.py did not return PASS: {py_out!r}")

        node_out: dict[str, Any] | None = None
        if require_node and audit_mjs.is_file():
            node_proc = subprocess.run(
                ["node", str(audit_mjs), "--bundle", str(bundle_path)],
                capture_output=True,
                text=True,
                timeout=30,
                shell=False,
            )
            if node_proc.returncode != 0:
                raise RuntimeError(
                    f"VL audit.mjs refused bundle (rc={node_proc.returncode}): "
                    f"{(node_proc.stderr or node_proc.stdout).strip()}"
                )
            node_out = json.loads(node_proc.stdout)
            if node_out.get("status") != "PASS":
                raise RuntimeError(f"VL audit.mjs did not return PASS: {node_out!r}")
            if py_out != node_out:
                raise RuntimeError(f"Cross-language audit parity mismatch: py={py_out!r} vs node={node_out!r}")

        return {
            "status": "PASS",
            "python_result": py_out,
            "node_result": node_out,
            "parity_verified": node_out is not None and py_out == node_out,
        }


# ---------------------------------------------------------------------------
# 3. Ground + Intention -> Live `VL-Lang` Execution (`vl.vllang-execution.v1`)
# ---------------------------------------------------------------------------


def _validate_vllang_literal(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not _SAFE_TEXT_RE.fullmatch(value):
        raise ValueError(
            f"Unsafe or malformed {field_name} for VL-Lang compilation (fail-closed): {value!r}"
        )
    return value


def compile_vip_vllang_program(
    ground: GroundContract,
    intention: Intention,
    seed: GeometricSeed,
    *,
    rank: int = 4,
    mrl_dims: tuple[int, int] = (64, 128),
    top_k: int = 4,
    projection: str = "parity_moore",
    targets: Sequence[str] = ("vlkc", "wasm", "verilog_rtl"),
) -> str:
    """
    Compiles a V.I.P `(GroundContract, Intention, GeometricSeed)` triple into a
    deterministic 5-statement `VL-Lang` program (`ground`, `locus`, `exec`, `cert`, `lower`).
    Strictly validates all interpolated literals to prevent syntax injection.
    """
    uri = _validate_vllang_literal(ground.source_uri, "ground.source_uri")
    query = _validate_vllang_literal(
        f"{intention.objective} [seed={seed.seed_id} rev={intention.intention_rev}]",
        "intention.objective",
    )
    if not re.fullmatch(r"\A[A-Za-z_][A-Za-z0-9_]{0,63}\Z", projection):
        raise ValueError(f"Unsafe VL-Lang projection identifier: {projection!r}")
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1 or rank > 64:
        raise ValueError("rank must be an integer in [1, 64].")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1 or top_k > 32:
        raise ValueError("top_k must be an integer in [1, 32].")
    d0, d1 = int(mrl_dims[0]), int(mrl_dims[1])
    if d0 <= 0 or d1 < d0:
        raise ValueError(f"Invalid mrl_dims: {mrl_dims!r}")
    valid_targets = {"vlkc", "wasm", "verilog_rtl"}
    target_list = list(targets)
    if not target_list or any(t not in valid_targets for t in target_list):
        raise ValueError(f"Invalid lowering targets: {target_list!r}")

    targets_str = ", ".join(target_list)
    return "\n".join(
        [
            f'ground g0 := mount("{uri}") \u2295 lora_online(rank: {rank}, mrl: [{d0}, {d1}])',
            f'locus  l0 := fab16m.route(g0, query: "{query}", mrl: {d0} -> {d1}, top_k: {top_k})',
            "exec   e0 := l0 |> dispatch(rust_native | python_exact) |> fold(softmax_monoid)",
            "cert   c0 := sheaf.H1(e0) == 0 ? commit(g0) : expand_rank(g0, witness: sheaf.fredholm(e0))",
            f"lower  k0 := intent(c0, proj: {projection}) -> {{ {targets_str} }}",
        ]
    )


def execute_vip_vllang_reflection(
    ground: GroundContract,
    intention: Intention,
    seed: GeometricSeed,
    reflection_log: AppendOnlyReflectionLog,
    *,
    vl_root: str | Path | None = None,
    audit_dual: bool = True,
    rank: int = 4,
    mrl_dims: tuple[int, int] = (64, 128),
    top_k: int = 4,
) -> dict[str, Any]:
    """
    Compiles & executes a V.I.P `(GroundContract, Intention, GeometricSeed)` triple on
    `The Virtual Layer`'s live `VL-Lang` runtime, dual-audits the resulting
    `vl.vllang-execution.v1` receipt, and appends a hash-chained `CERTIFIED` entry
    into V.I.P's `AppendOnlyReflectionLog`.
    """
    ensure_virtual_layer_importable(vl_root)
    from vl.vl_lang import run_vl_program, verify_vllang_receipt

    program = compile_vip_vllang_program(
        ground, intention, seed, rank=rank, mrl_dims=mrl_dims, top_k=top_k
    )
    receipt = run_vl_program(program)
    verify_vllang_receipt(receipt)

    audit_report: dict[str, Any] | None = None
    if audit_dual:
        audit_report = verify_bundle_with_vl_auditors(receipt, vl_root=vl_root, require_node=True)

    status = "CERTIFIED" if (receipt["sheaf_h1_after"] == 0 and receipt["bit_identical"]) else "HYPOTHESIS"
    entry = reflection_log.append(
        ground=ground,
        intention=intention,
        status=status,
        summary=(
            f"VL-Lang executed {receipt['statement_count']} stmts "
            f"(H1: {receipt['sheaf_h1_before']} -> {receipt['sheaf_h1_after']}, "
            f"targets={','.join(receipt['lowered_targets'])})"
        ),
        evidence_digest=receipt["receipt_digest"],
    )
    return {
        "program": program,
        "receipt": receipt,
        "audit": audit_report,
        "reflection_entry_seq": entry.entry_seq,
        "reflection_chain_verified": reflection_log.verify_chain(),
    }


# ---------------------------------------------------------------------------
# 4. V.I.P Symbolic Cliff Reader <-> Stage 17 `InternetVIDataset` (`vl.internet-vi.v1`)
# ---------------------------------------------------------------------------


def run_vip_symbolic_internet_vi_pipeline(
    documents: Mapping[str, bytes],
    ground: GroundContract,
    intention: Intention,
    reflection_log: AppendOnlyReflectionLog,
    *,
    queries: Sequence[str],
    override_markers: Sequence[bytes] = (),
    window_bytes: int = 256,
    stride_windows: int = 4,
    phase_offset: int = 0,
    max_local_bytes: int = 32_768,
    train: bool = True,
    force_byte_fallback: bool = False,
    vl_root: str | Path | None = None,
    audit_dual: bool = True,
) -> dict[str, Any]:
    """
    End-to-end zero-mock bridge uniting V.I.P Milestone 9 (`IntentionConditionedReader`,
    `SymbolicQuotientInterpolator`, `QuotientCert`) with `The Virtual Layer` Stage 17
    `InternetVIDataset` (`RealTokenEG2Engine` + `WalshHadamardFleetBank` +
    `OnlineFlashStreamState` + $H^1$ `CohomologicalWeightSurgeon`).
    """
    if not documents:
        raise ValueError("documents must be a non-empty mapping of name -> bytes.")
    ensure_virtual_layer_importable(vl_root)
    from adapters.intelligence.internet_vi import run_internet_vi_session

    q_cert, valid_labels = build_symbolic_syntax_quotient()
    ordered_names = sorted(documents.keys())
    corpus_parts: list[bytes] = []
    for name in ordered_names:
        raw = documents[name]
        pad = (window_bytes - (len(raw) % window_bytes)) % window_bytes
        corpus_parts.append(raw + (b" " * pad))
    corpus = b"".join(corpus_parts)

    reader = IntentionConditionedReader(window_bytes=window_bytes)
    hits, reader_stats = reader.scan_for_cliffs(
        corpus,
        ground,
        intention,
        reflection_log,
        stride_windows=stride_windows,
        phase_offset=phase_offset,
        override_markers=override_markers,
    )

    # Fit V.I.P SymbolicQuotientInterpolator on strided windows
    n_win = max(1, len(corpus) // window_bytes)
    obs_pairs: list[tuple[str, bytes]] = []
    for wi in range(0, n_win, max(1, stride_windows)):
        raw_w = corpus[wi * window_bytes : (wi + 1) * window_bytes]
        mod_w = classify_window_modality(window_structural_vector(raw_w), raw_w, override_markers=override_markers)
        obs_pairs.append((mod_w, raw_w))
    interp = SymbolicQuotientInterpolator(smoothing=0.25)
    interp.fit_on_observed_windows(obs_pairs)

    # Feed bounded document views into Stage 17 InternetVIDataset
    offline_docs: dict[str, bytes] = {name: documents[name] for name in ordered_names}
    vi_session = run_internet_vi_session(
        offline_documents=offline_docs,
        queries=list(queries),
        train=train,
        max_local_bytes=max_local_bytes,
        vi_session_id=f"vip-{ground.ground_id}-r{intention.intention_rev}",
        force_byte_fallback=force_byte_fallback,
    )
    receipt = vi_session["receipt"]

    audit_report: dict[str, Any] | None = None
    if audit_dual:
        audit_report = verify_bundle_with_vl_auditors(receipt, vl_root=vl_root, require_node=True)

    status = (
        "CERTIFIED"
        if (
            receipt["surgery_h1_after"] == 0
            and receipt["peak_resident_bytes"] <= receipt["max_local_bytes"]
            and receipt["mrr_after_ppm"] >= receipt["mrr_before_ppm"]
        )
        else "HYPOTHESIS"
    )
    entry = reflection_log.append(
        ground=ground,
        intention=intention,
        status=status,
        summary=(
            f"VIP+InternetVI indexed {receipt['tokens_indexed']} tokens "
            f"({receipt['tokenizer_kind']}), MRR {receipt['mrr_before_ppm']}->{receipt['mrr_after_ppm']} ppm, "
            f"H1_after={receipt['surgery_h1_after']}, cliffs={len(hits)}"
        ),
        evidence_digest=receipt["receipt_digest"],
    )

    return {
        "quotient_cert_digest": q_cert.digest(),
        "valid_quotient_labels": list(valid_labels),
        "cliff_hits": [
            {
                "byte_offset": h.byte_offset,
                "window_index": h.window_index,
                "modality": h.modality,
                "surprise_norm_ppm": h.surprise_norm_ppm,
                "reason": h.reason,
            }
            for h in hits
        ],
        "reader_stats": reader_stats,
        "internet_vi_receipt": receipt,
        "hits_by_query": vi_session["hits_by_query"],
        "audit": audit_report,
        "reflection_entry_seq": entry.entry_seq,
        "reflection_chain_verified": reflection_log.verify_chain(),
    }


# ---------------------------------------------------------------------------
# 5. SSRF-Safe `FileVisorRangeClient` Transport & `RevisionPin` Bridge
# ---------------------------------------------------------------------------


def make_ssrf_safe_filevisor_transport(
    *,
    allowed_hosts: Sequence[str] | frozenset[str],
    allow_loopback: bool = False,
    max_response_bytes: int = 1_048_576,
    timeout_seconds: float = 15.0,
    vl_root: str | Path | None = None,
) -> TransportFn:
    """
    Builds a zero-TOCTOU post-DNS IP-pinned `TransportFn` for `FileVisorRangeClient`
    backed by `The Virtual Layer`'s `vl.net_guard.pinned_http_request`.

    Fail-closed invariants:
      - Refuses non-HTTP(S) schemes, URL userinfo, CRLF, private/LAN/cloud-metadata IPs,
        DNS rebinding, and ALL 3xx redirects (`refuse_redirects=True`).
      - Refuses plaintext `http://` unless `allow_loopback=True` AND host is loopback.
    """
    ensure_virtual_layer_importable(vl_root)
    from vl.authority import AuthorityRefusedError
    from vl.net_guard import pinned_http_request

    allow_set = frozenset(h.strip().lower().strip("[]") for h in allowed_hosts if isinstance(h, str) and h.strip())
    if not allow_set:
        raise ValueError("allowed_hosts must be non-empty.")

    def _transport(
        url: str,
        byte_start: int,
        byte_end: int,
        if_match_etag: str | None = None,
    ) -> tuple[int, bytes, str, int, int]:
        parsed = urllib.parse.urlparse(url)
        scheme = parsed.scheme.lower()
        host = (parsed.hostname or "").strip().lower().strip("[]")
        if scheme == "http":
            if not (allow_loopback and host in _LOOPBACK_HOSTS):
                raise AuthorityRefusedError(
                    f"Plaintext HTTP refused for host {host!r} (allow_loopback={allow_loopback})."
                )
        elif scheme != "https":
            raise AuthorityRefusedError(f"Unsupported URL scheme {parsed.scheme!r} for FileVisor range transport.")

        req_headers: dict[str, str] = {
            "User-Agent": DEFAULT_USER_AGENT,
            "Range": f"bytes={int(byte_start)}-{int(byte_end)}",
        }
        if if_match_etag is not None:
            req_headers["If-Match"] = if_match_etag

        t0 = time.perf_counter()
        resp = pinned_http_request(
            url,
            method="GET",
            headers=req_headers,
            allowed_hosts=allow_set,
            timeout_seconds=timeout_seconds,
            max_response_bytes=max_response_bytes,
            refuse_redirects=True,
            allow_private_dns_ips=False,
            allow_private_ip_literals=(allow_loopback and host in _LOOPBACK_HOSTS),
        )
        latency_us = int(round((time.perf_counter() - t0) * 1_000_000))
        raw = resp.body
        etag = resp.headers.get("etag", "") or (if_match_etag if resp.status in (304, 412) and if_match_etag else "")
        if not etag and resp.status == 206:
            etag = f'"sha256-{hashlib.sha256(raw).hexdigest()[:16]}"'

        cr = resp.headers.get("content-range", "")
        total_bytes = len(raw)
        if "/" in cr:
            tail = cr.split("/")[-1].strip()
            if tail.isdigit():
                total_bytes = int(tail)
        return int(resp.status), raw, etag, total_bytes, latency_us

    return _transport


def observation_receipt_to_revision_pin(
    receipt: ObservationReceipt,
    *,
    vl_root: str | Path | None = None,
) -> Any:
    """Converts a zero-float V.I.P `ObservationReceipt` into a canonical `filevisor.contracts.RevisionPin`."""
    ensure_virtual_layer_importable(vl_root)
    from filevisor.contracts import RevisionPin

    src_id = vl_domain_digest("vip.filevisor.source.v1", {"source_url": receipt.source_url})
    rev_id = vl_domain_digest(
        "vip.filevisor.revision.v1",
        {
            "source_id": src_id,
            "strong_etag": receipt.strong_etag,
            "total_bytes": int(receipt.total_bytes),
            "payload_sha256": receipt.payload_sha256,
            "byte_start": int(receipt.byte_start),
            "byte_end": int(receipt.byte_end),
        },
    )
    return RevisionPin(
        source_id=src_id,
        revision_id=rev_id,
        strength="strong",
        etag=receipt.strong_etag,
        last_modified=None,
        size=int(receipt.total_bytes),
    )


__all__ = [
    "compile_vip_connectome_genome",
    "compile_vip_vllang_program",
    "emit_procedural_seed_genome_cert",
    "ensure_virtual_layer_importable",
    "execute_vip_vllang_reflection",
    "locate_virtual_layer_root",
    "make_ssrf_safe_filevisor_transport",
    "observation_receipt_to_revision_pin",
    "run_vip_symbolic_internet_vi_pipeline",
    "verify_bundle_with_vl_auditors",
    "vl_domain_digest",
]
