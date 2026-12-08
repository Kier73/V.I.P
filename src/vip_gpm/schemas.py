"""
vip_gpm.schemas — Core Zero-Float Data Contracts & Intention/Ground Lineage
===========================================================================
Bridges `ADAPTIVE_INVARIANT_SUBSTRATE_V0_02.md` (Intention, GroundContract,
append-only ReflectionEntry) with `VL-E Stage 14` zero-float audit parity
(`procedural_safetensors.py:_contains_float`, `audit.py`) and the V.I.P
5-Gate Non-Collapse Certification Envelope.

Governing Invariants:
  1. Fitted != Certified: hypotheses remain untrusted until certified.
  2. Zero-Float Signed Receipts: all certified envelopes and VL genome certs
     encode numeric metrics strictly as integers, parts-per-million (*_ppm),
     or exact integer (num, den) pairs — never raw IEEE-754 floats.
  3. Append-Only Reflection: counterexamples open new revision entries; they
     never erase why an earlier hypothesis was accepted.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import asdict, dataclass
from typing import Any, Literal, Mapping, Sequence


def contains_float(obj: Any) -> bool:
    """Parity guard matching VL-E `procedural_safetensors.py:_contains_float`."""
    if isinstance(obj, float):
        return True
    if isinstance(obj, dict):
        return any(contains_float(k) or contains_float(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return any(contains_float(v) for v in obj)
    return False


def canonical_ascii_json(obj: Any, *, forbid_floats: bool = True) -> str:
    """Deterministic sorted-key ASCII JSON matching `vl1_codec.canonical_ascii_json`."""
    if forbid_floats and contains_float(obj):
        raise ValueError("Zero-float audit invariant violated: float detected in certified payload")
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def sha256_canonical(obj: Any, *, forbid_floats: bool = True) -> str:
    return hashlib.sha256(canonical_ascii_json(obj, forbid_floats=forbid_floats).encode("ascii")).hexdigest()


def to_ppm(value: float) -> int:
    """Convert a float into exact integer parts-per-million for zero-float receipts."""
    return int(round(value * 1_000_000))


def merkle_root(hex_hashes: Sequence[str]) -> str:
    if not hex_hashes:
        return hashlib.sha256(b"").hexdigest()
    layer = list(hex_hashes)
    while len(layer) > 1:
        if len(layer) % 2 == 1:
            layer.append(layer[-1])
        layer = [
            hashlib.sha256((layer[i] + layer[i + 1]).encode("ascii")).hexdigest()
            for i in range(0, len(layer), 2)
        ]
    return layer[0]


# ---------------------------------------------------------------------------
# 1. Intention, Ground & Append-Only Reflection (ADAPTIVE_INVARIANT_SUBSTRATE v0.02)
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class Intention:
    """Typed request declaring what distinctions matter right now on a Ground."""
    intention_id: str
    intention_rev: int
    objective: str
    horizon_steps: int
    budget_bytes: int
    budget_reads: int
    evidence_standard: Literal["exact", "conditional", "approximate"] = "approximate"

    def digest(self) -> str:
        return sha256_canonical(asdict(self), forbid_floats=True)


@dataclass(frozen=True, slots=True)
class GroundContract:
    """Versioned external domain contract (Ground version != state revision)."""
    ground_id: str
    ground_version: str
    state_revision: str
    source_uri: str
    schema_version: str = "vip.ground.v1"

    def digest(self) -> str:
        return sha256_canonical(asdict(self), forbid_floats=True)


@dataclass(frozen=True, slots=True)
class ReflectionEntry:
    """Append-only narrative lineage record preserving why prior views changed."""
    entry_seq: int
    prev_entry_digest: str
    ground_digest: str
    intention_digest: str
    status: Literal["HYPOTHESIS", "CERTIFIED", "REFUTED", "UNKNOWN"]
    summary: str
    evidence_digest: str

    def digest(self) -> str:
        return sha256_canonical(asdict(self), forbid_floats=True)


class AppendOnlyReflectionLog:
    """Append-only reflection ledger: revisions never overwrite prior entries."""

    def __init__(self) -> None:
        self._entries: list[ReflectionEntry] = []

    @property
    def entries(self) -> tuple[ReflectionEntry, ...]:
        return tuple(self._entries)

    def append(
        self,
        ground: GroundContract,
        intention: Intention,
        status: Literal["HYPOTHESIS", "CERTIFIED", "REFUTED", "UNKNOWN"],
        summary: str,
        evidence_digest: str,
    ) -> ReflectionEntry:
        prev = self._entries[-1].digest() if self._entries else "0" * 64
        entry = ReflectionEntry(
            entry_seq=len(self._entries),
            prev_entry_digest=prev,
            ground_digest=ground.digest(),
            intention_digest=intention.digest(),
            status=status,
            summary=summary,
            evidence_digest=evidence_digest,
        )
        self._entries.append(entry)
        return entry

    def verify_chain(self) -> bool:
        expected_prev = "0" * 64
        for idx, entry in enumerate(self._entries):
            if entry.entry_seq != idx or entry.prev_entry_digest != expected_prev:
                return False
            expected_prev = entry.digest()
        return True


# ---------------------------------------------------------------------------
# 2. GeometricSeed (24B FNS + Connectome Blueprint -> vl.procedural-model-genome.v1)
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class GeometricSeed:
    seed_id: str
    cx: float
    cy: float
    zoom: float
    aperture: Literal["vogel_phi", "coprime_thirds", "harmonic_tripod"] = "vogel_phi"
    spectral_gamma_ppm: int = 300_000
    target_rho_ppm: int = 950_000
    ei_row_balanced: bool = True

    @property
    def raw_24b_hex(self) -> str:
        return struct.pack(">ddd", self.cx, self.cy, self.zoom).hex()

    @property
    def seed_digest(self) -> str:
        payload = {
            "seed_id": self.seed_id,
            "raw_24b_hex": self.raw_24b_hex,
            "aperture": self.aperture,
            "spectral_gamma_ppm": self.spectral_gamma_ppm,
            "target_rho_ppm": self.target_rho_ppm,
            "ei_row_balanced": self.ei_row_balanced,
        }
        return sha256_canonical(payload, forbid_floats=True)

    def to_vl_genome_cert(
        self,
        model_id: str,
        architecture: Mapping[str, Any],
        dense_bytes_total: int,
        procedural_bytes_total: int,
        max_rel_frob_error_num: int,
        max_rel_frob_error_den: int,
        tensors: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Emits a zero-float `vl.procedural-model-genome.v1` certificate for VL-E audit.py."""
        body = {
            "schema": "vl.procedural-model-genome.v1",
            "model_id": model_id,
            "synthesis_mode": "procedural_seed",
            "seed_id": self.seed_id,
            "raw_24b_hex": self.raw_24b_hex,
            "seed_digest": self.seed_digest,
            "architecture": dict(architecture),
            "dense_bytes_total": int(dense_bytes_total),
            "procedural_bytes_total": int(procedural_bytes_total),
            "compression_ratio_num": int(dense_bytes_total),
            "compression_ratio_den": int(procedural_bytes_total),
            "max_rel_frob_error_num": int(max_rel_frob_error_num),
            "max_rel_frob_error_den": int(max_rel_frob_error_den),
            "tensors": [dict(t) for t in tensors],
        }
        if contains_float(body):
            raise ValueError("VL genome certificate must contain zero floats")
        body["genome_digest"] = sha256_canonical(body, forbid_floats=True)
        return body


# ---------------------------------------------------------------------------
# 3. FileVisor ObservationReceipt & Structural-Vision QuotientCert
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class ObservationReceipt:
    source_url: str
    http_status: Literal[206, 304, 412]
    strong_etag: str
    byte_start: int
    byte_end: int
    total_bytes: int
    payload_sha256: str
    latency_us: int
    stratum_id: int
    observed_at_utc: str

    def __post_init__(self) -> None:
        if not self.strong_etag or self.strong_etag.startswith("W/"):
            raise ValueError(f"Strong ETag required (weak ETag rejected): {self.strong_etag!r}")
        if self.byte_start < 0 or self.byte_end < self.byte_start:
            raise ValueError("Invalid byte range coordinates")

    def digest(self) -> str:
        return sha256_canonical(asdict(self), forbid_floats=True)


@dataclass(frozen=True, slots=True)
class QuotientCert:
    system_id: str
    raw_state_count: int
    quotient_state_count: int
    refinement_rounds: int
    register_width: int
    verified: bool
    block_of_digest: str
    transitions_digest: str

    def digest(self) -> str:
        return sha256_canonical(asdict(self), forbid_floats=True)


# ---------------------------------------------------------------------------
# 4. SyntheticDatasetRecord & FiveGateCertificationEnvelope (Zero-Float)
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class SyntheticDatasetRecord:
    record_id: str
    generation_epoch: int
    origin_kind: Literal["observed_anchor", "swr_bridge_interpolated", "rg_compiled", "dd_sc_synthesized"]
    state_x_ppm: tuple[int, ...]
    target_y_ppm: tuple[int, ...]
    quotient_class: str
    quotient_violation_dQ: int
    parent_merkle_root: str
    atlas_digest: str

    def __post_init__(self) -> None:
        if self.quotient_violation_dQ != 0:
            raise ValueError("Gate 4 violation: cannot emit SyntheticDatasetRecord with dQ != 0")

    def to_canonical_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["state_x_ppm"] = list(self.state_x_ppm)
        d["target_y_ppm"] = list(self.target_y_ppm)
        d["record_sha256"] = sha256_canonical(d, forbid_floats=True)
        return d


@dataclass(frozen=True, slots=True)
class FiveGateCertificationEnvelope:
    schema: str
    batch_id: str
    generation_epoch: int
    record_count: int
    gate1_residual_ppm: int
    gate1_threshold_ppm: int
    gate2_tail_ratio_ppm: int
    gate2_anchor_ratio_ppm: int
    gate3_erank_obs_ppm: int
    gate3_erank_syn_ppm: int
    gate3_delta_r_ppm: int
    gate4_quotient_cert_digest: str
    gate4_rejected_samples: int
    gate4_emitted_violations: int
    gate5_merkle_root: str
    gate5_parent_receipt_count: int

    def evaluate_gates(self) -> dict[str, bool]:
        g1 = self.gate1_residual_ppm <= self.gate1_threshold_ppm
        g2 = self.gate2_anchor_ratio_ppm > 0 and (500_000 <= self.gate2_tail_ratio_ppm <= 1_600_000)
        min_erank = ((1_000_000 - self.gate3_delta_r_ppm) * self.gate3_erank_obs_ppm) // 1_000_000
        g3 = self.gate3_erank_syn_ppm >= min_erank
        g4 = self.gate4_emitted_violations == 0
        g5 = len(self.gate5_merkle_root) == 64 and self.gate5_parent_receipt_count > 0
        return {
            "gate1_residual": g1,
            "gate2_tail_and_anchor": g2,
            "gate3_rank_floor": g3,
            "gate4_exact_quotient": g4,
            "gate5_provenance": g5,
            "all_passed": g1 and g2 and g3 and g4 and g5,
        }

    def to_certified_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["gate_results"] = self.evaluate_gates()
        payload["certification_status"] = "CERTIFIED" if payload["gate_results"]["all_passed"] else "HYPOTHESIS"
        payload["envelope_digest"] = sha256_canonical(payload, forbid_floats=True)
        return payload
