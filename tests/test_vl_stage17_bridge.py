"""
Zero-mock & adversarial verification suite for `vip_gpm.adapters.vl_stage17_bridge` (v0.4.0).

Verifies:
  1. BUG-07 Fix: Standalone `emit_procedural_seed_genome_cert` AND live-VL
     `compile_vip_connectome_genome` emit exact 13-key / 14-key-per-tensor
     `vl.procedural-model-genome.v1` bundles passing BOTH `verifiers/audit.py`
     and `verifiers/audit.mjs` with bit-identical output — AND that adversarial
     tampering (extra legacy keys, wrong digest, float injection, bad bytes)
     is strictly refused by BOTH auditors.
  2. Ground + Intention -> Live `VL-Lang` execution (`vl.vllang-execution.v1`):
     dual-audited PASS, H^1 -> 0 cohomological self-healing, verified
     `AppendOnlyReflectionLog`, AND fail-closed syntax-injection rejection.
  3. V.I.P Symbolic Cliff Reader -> Stage 17 `InternetVIDataset` (`vl.internet-vi.v1`):
     dual-audited PASS, bounded RAM (`peak_resident_bytes <= max_local_bytes`),
     `surgery_h1_after == 0`, `mrr_after_ppm >= mrr_before_ppm`, override cliff
     detection, and verified hash-chained `AppendOnlyReflectionLog`.
  4. Zero-TOCTOU SSRF-pinned `FileVisorRangeClient` transport (`vl.net_guard`):
     refuses cloud metadata (`169.254.169.254`), non-HTTP schemes (`file://`),
     disallowed hosts, plaintext HTTP without loopback opt-in, and 3xx redirects;
     succeeds on live loopback HTTP 206 strided reads + detects HTTP 412 drift +
     converts `ObservationReceipt` into strong `filevisor.contracts.RevisionPin`.
"""

from __future__ import annotations

import copy
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any

import pytest

from vip_gpm.adapters.filevisor_bridge import FileVisorRangeClient
from vip_gpm.adapters.vl_stage17_bridge import (
    compile_vip_connectome_genome,
    compile_vip_vllang_program,
    emit_procedural_seed_genome_cert,
    execute_vip_vllang_reflection,
    locate_virtual_layer_root,
    make_ssrf_safe_filevisor_transport,
    observation_receipt_to_revision_pin,
    run_vip_symbolic_internet_vi_pipeline,
    verify_bundle_with_vl_auditors,
)
from vip_gpm.schemas import (
    AppendOnlyReflectionLog,
    GeometricSeed,
    GroundContract,
    Intention,
    contains_float,
)


def _assert_both_auditors_reject(tmp_path: Path, bad_bundle: dict[str, Any], name: str) -> None:
    vl_root = locate_virtual_layer_root()
    p = tmp_path / f"{name}.json"
    p.write_text(json.dumps(bad_bundle, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    py_proc = subprocess.run(
        [sys.executable, str(vl_root / "verifiers" / "audit.py"), "--bundle", str(p)],
        capture_output=True,
        text=True,
        timeout=30,
        shell=False,
    )
    node_proc = subprocess.run(
        ["node", str(vl_root / "verifiers" / "audit.mjs"), "--bundle", str(p)],
        capture_output=True,
        text=True,
        timeout=30,
        shell=False,
    )
    assert py_proc.returncode != 0, f"audit.py unexpectedly accepted forged bundle {name}"
    assert node_proc.returncode != 0, f"audit.mjs unexpectedly accepted forged bundle {name}"


def test_bug07_procedural_model_genome_dual_audit_and_tamper_controls(tmp_path: Path) -> None:
    seed = GeometricSeed(seed_id="vip-s17-seed", cx=-0.743643887037151, cy=0.131825904205330, zoom=80.0)

    # 1. Standalone procedural_seed certificate -> PASS on BOTH audit.py and audit.mjs
    seed_cert = emit_procedural_seed_genome_cert(
        seed,
        model_id="vip-cgptb-64-seed",
        architecture={"d_model": 64, "n_heads": 4, "n_modules": 3},
        tensors=[
            {
                "name": "blk0.attn.q",
                "kind": "structural_2d",
                "shape": [64, 64],
                "has_diag": True,
                "orbit_len": 8,
                "rank": 4,
                "sparse_nnz": 12,
            },
            {
                "name": "blk0.ln.gamma",
                "kind": "dense_vector",
                "shape": [64],
            },
        ],
    )
    assert not contains_float(seed_cert)
    res_seed = verify_bundle_with_vl_auditors(seed_cert, require_node=True)
    assert res_seed["status"] == "PASS"
    assert res_seed["parity_verified"] is True

    # 2. Live-VL compiled modular FNS connectome -> PASS on BOTH audit.py and audit.mjs
    compiled = compile_vip_connectome_genome(
        seed,
        model_id="vip-fns-connectome-48",
        matrix_dim=48,
        density=0.12,
        n_modules=3,
        max_rank=10,
        max_sparse_outliers=48,
    )
    cert = compiled["certificate"]
    assert not contains_float(cert)
    assert abs(compiled["measured_rho_ppm"] - 950_000) < 2_000
    res_compiled = verify_bundle_with_vl_auditors(cert, require_node=True)
    assert res_compiled["status"] == "PASS"
    assert res_compiled["parity_verified"] is True

    # 3. Adversarial tamper controls: BOTH audit.py and audit.mjs must reject!
    bad_digest = copy.deepcopy(seed_cert)
    bad_digest["genome_digest"] = "0" * 64
    _assert_both_auditors_reject(tmp_path, bad_digest, "bad_digest")

    bad_extra_key = copy.deepcopy(seed_cert)
    bad_extra_key["seed_id"] = "legacy-unallowed-top-key"
    _assert_both_auditors_reject(tmp_path, bad_extra_key, "extra_legacy_key")

    bad_proc_bytes = copy.deepcopy(seed_cert)
    bad_proc_bytes["tensors"][0]["procedural_bytes"] += 4
    _assert_both_auditors_reject(tmp_path, bad_proc_bytes, "bad_proc_bytes")

    bad_float = copy.deepcopy(seed_cert)
    bad_float["architecture"]["leak"] = 0.5
    with pytest.raises(ValueError, match="floats"):
        verify_bundle_with_vl_auditors(bad_float, require_node=True)


def test_vip_ground_intention_vllang_execution_and_injection_guard() -> None:
    seed = GeometricSeed(seed_id="vip-vllang-01", cx=-0.7436, cy=0.1318, zoom=80.0)
    ground = GroundContract(
        ground_id="vip-connectome-ground",
        ground_version="v0.4.0",
        state_revision="rev-stage17",
        source_uri="hf://kier73/vip-procedural-connectome",
    )
    intent = Intention(
        intention_id="vllang-cert",
        intention_rev=1,
        objective="verify sheaf cohomology across modular hyperbolic seed",
        horizon_steps=5,
        budget_bytes=32_768,
        budget_reads=16,
        evidence_standard="exact",
    )
    log = AppendOnlyReflectionLog()

    out = execute_vip_vllang_reflection(ground, intent, seed, log, audit_dual=True)
    receipt = out["receipt"]
    assert receipt["schema"] == "vl.vllang-execution.v1"
    assert receipt["statement_count"] == 5
    assert receipt["sheaf_h1_after"] == 0
    assert receipt["bit_identical"] is True
    assert not contains_float(receipt)
    assert out["audit"]["parity_verified"] is True
    assert out["reflection_chain_verified"] is True
    assert log.entries[-1].status == "CERTIFIED"
    assert log.entries[-1].evidence_digest == receipt["receipt_digest"]

    # Fail-closed injection guard on quotes / newlines in Ground URI or Intention objective
    evil_ground = GroundContract(
        ground_id="evil",
        ground_version="v1",
        state_revision="r1",
        source_uri='hf://a") ; lower x := intent(c0, proj: p) -> { wasm } //',
    )
    with pytest.raises(ValueError, match="Unsafe or malformed"):
        compile_vip_vllang_program(evil_ground, intent, seed)


def test_vip_symbolic_reader_to_stage17_internet_vi_dual_audited() -> None:
    prose = (b"# V.I.P Architecture\nProcedural geometric synthesis preserves bounded memory and exact receipts.\n") * 24
    code = (
        b"def resolve_sheaf(adj, stalks, w_min=1e-3):\n"
        b"    if w_min <= 0:\n"
        b"        raise ValueError('trophic floor required')\n"
        b"    return adj\n"
    ) * 24
    override = (
        b"# SEMANTIC OVERRIDE CLIFF\n"
        b"POLICY_STATUS = 'REFUTED'\n"
        b"ENABLE_STAGE17_OVERRIDE = True\n"
    ) * 10
    docs = {
        "01_architecture.md": prose,
        "02_sheaf_solver.py": code,
        "03_override_cliff.txt": override,
    }
    ground = GroundContract(
        ground_id="vip-sym-ground",
        ground_version="v0.4.0",
        state_revision="rev-sym-1",
        source_uri="local://vip/symbolic-test",
    )
    intent = Intention(
        intention_id="sym-internet-vi",
        intention_rev=1,
        objective="localize cliffs and certify Stage 17 InternetVIDataset",
        horizon_steps=1,
        budget_bytes=12_288,
        budget_reads=40,
        evidence_standard="exact",
    )
    log = AppendOnlyReflectionLog()
    out = run_vip_symbolic_internet_vi_pipeline(
        docs,
        ground,
        intent,
        log,
        queries=[
            "trophic floor sheaf w_min",
            "procedural geometric synthesis bounded memory",
        ],
        override_markers=(b"ENABLE_STAGE17_OVERRIDE",),
        max_local_bytes=32_768,
        train=True,
        force_byte_fallback=True,
        audit_dual=True,
    )
    receipt = out["internet_vi_receipt"]
    assert receipt["schema"] == "vl.internet-vi.v1"
    assert not contains_float(receipt)
    assert receipt["peak_resident_bytes"] <= receipt["max_local_bytes"]
    assert receipt["surgery_h1_after"] == 0
    assert receipt["mrr_after_ppm"] >= receipt["mrr_before_ppm"]
    assert any(h["modality"] == "CLIFF_OVERRIDE" for h in out["cliff_hits"])
    assert out["audit"]["parity_verified"] is True
    assert out["reflection_chain_verified"] is True
    assert log.entries[-1].status == "CERTIFIED"


def test_ssrf_safe_filevisor_transport_refusals_loopback_and_revision_pin() -> None:
    strict_transport = make_ssrf_safe_filevisor_transport(
        allowed_hosts=("raw.githubusercontent.com", "169.254.169.254", "127.0.0.1"),
        allow_loopback=False,
    )
    # 1. Refuse cloud metadata IP, plaintext HTTP, non-HTTP scheme, disallowed host
    with pytest.raises(Exception):
        strict_transport("https://169.254.169.254/latest/meta-data/", 0, 127, None)
    with pytest.raises(Exception):
        strict_transport("http://127.0.0.1:8080/secret", 0, 127, None)
    with pytest.raises(Exception):
        strict_transport("file:///etc/passwd", 0, 127, None)
    with pytest.raises(Exception):
        strict_transport("https://evil.example.com/data.csv", 0, 127, None)

    # 2. Live loopback HTTP 206 strided fetch + 302 redirect refusal + 412 drift + RevisionPin
    payload = b"pre,post,w\n" + b"".join(f"{i},{i+10},1\n".encode("ascii") for i in range(400))
    total = len(payload)
    state = {"etag": '"vip-loopback-v1"'}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
                self.end_headers()
                return
            if_match = self.headers.get("If-Match")
            if if_match is not None and if_match != state["etag"]:
                self.send_response(412)
                self.send_header("ETag", state["etag"])
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            rng_hdr = self.headers.get("Range", "bytes=0-255").replace("bytes=", "")
            start_s, end_s = rng_hdr.split("-")
            start, end = int(start_s), min(total - 1, int(end_s))
            chunk = payload[start : end + 1]
            self.send_response(206)
            self.send_header("ETag", state["etag"])
            self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        loop_transport = make_ssrf_safe_filevisor_transport(
            allowed_hosts=("127.0.0.1",),
            allow_loopback=True,
        )
        client = FileVisorRangeClient(transport=loop_transport)

        # Redirect must be refused fail-closed!
        with pytest.raises(Exception):
            client.fetch_range(f"http://127.0.0.1:{port}/redirect", 0, 127)

        slices, receipts = client.fetch_strided_slices(
            f"http://127.0.0.1:{port}/data.csv", total, n_strata=6, chunk_bytes=256
        )
        assert len(slices) == 6 and len(receipts) == 6
        assert all(not contains_float(asdict(r)) for r in receipts)
        pin = observation_receipt_to_revision_pin(receipts[0])
        assert pin.strength == "strong"
        assert pin.etag == '"vip-loopback-v1"'
        assert pin.size == total

        # Simulate remote ETag change -> HTTP 412 drift receipt
        state["etag"] = '"vip-loopback-v2"'
        _, drift_rec = client.fetch_range(
            f"http://127.0.0.1:{port}/data.csv", 0, 255, if_match_etag='"vip-loopback-v1"'
        )
        assert drift_rec.http_status == 412
    finally:
        srv.shutdown()
        srv.server_close()
