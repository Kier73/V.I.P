"""Unit tests for vip_gpm.symbolic (Milestone 9)."""

from __future__ import annotations

from vip_gpm.schemas import AppendOnlyReflectionLog, GroundContract, Intention
from vip_gpm.symbolic import (
    IntentionConditionedReader,
    SymbolicQuotientInterpolator,
    build_symbolic_syntax_quotient,
)


def test_symbolic_quotient_minimization_and_cliff_localization() -> None:
    q_cert, labels = build_symbolic_syntax_quotient()
    assert q_cert.raw_state_count == 5
    assert q_cert.quotient_state_count == 4  # PROSE_A + PROSE_B merged
    assert q_cert.verified is True
    assert "CLIFF_OVERRIDE" in labels

    # Build a synthetic multi-modality stream with a buried override cliff
    prose = (b"# Section Heading\nThis is a plain specification paragraph about active observation.\n" * 40)
    code = (b"def compute_step(x, y):\n    # local update\n    if x > 0:\n        return x + y\n    return 0\n" * 40)
    override = b"STATUS = 'REFUTED'\nENABLE_OVERRIDE = True  # semantic cliff twist\n" * 8
    corpus = prose + code + override + prose

    ground = GroundContract(
        ground_id="test-symbolic-ground",
        ground_version="v1",
        state_revision="rev-1",
        source_uri="memory://test-symbolic",
    )
    intent = Intention(
        intention_id="find-cliffs",
        intention_rev=1,
        objective="localize_modality_and_override_cliffs",
        horizon_steps=1,
        budget_bytes=8192,
        budget_reads=32,
    )
    log = AppendOnlyReflectionLog()
    reader = IntentionConditionedReader(window_bytes=256)
    hits, stats = reader.scan_for_cliffs(
        corpus, ground, intent, log, stride_windows=4, override_markers=(b"ENABLE_OVERRIDE",)
    )
    assert stats["windows_read"] <= 32
    assert len(hits) >= 2
    assert log.verify_chain() is True


def test_symbolic_quotient_interpolator_and_cliff_refusal() -> None:
    code_sample = (
        b"def step(a, b):\n    if a > b:\n        return a - b\n    return b - a\n" * 20
    )
    interp = SymbolicQuotientInterpolator()
    interp.fit_on_observed_windows([("CODE", code_sample)])

    same_mod = interp.evaluate_unread_gap("CODE", "CODE", code_sample[:400])
    assert same_mod["markov_acc_ppm"] > same_mod["unigram_acc_ppm"]
    assert same_mod["needs_filevisor_read"] is False

    cross_cliff = interp.evaluate_unread_gap("CODE", "CLIFF_OVERRIDE", code_sample[:200])
    assert cross_cliff["needs_filevisor_read"] is True
    assert cross_cliff["gate_reason"] == "cross_modality_cliff"
