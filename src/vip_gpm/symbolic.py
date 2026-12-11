"""
vip_gpm.symbolic — Intention-Conditioned Symbolic Reader & Quotient Interpolator
================================================================================
Extends V.I.P from smooth continuous dynamics into discrete symbolic byte streams
(code, Markdown, structured specs) with sharp semantic cliffs:
  1. `SymbolicQuotientTokenizer`: projects raw UTF-8 byte windows into a compact,
     exact syntax-quotient alphabet (verified via Structural-Vision's
     `minimize_future_observer`) plus bounded 12-dim structural feature vectors.
  2. `IntentionConditionedReader`: Two-pass coarse-first FileVisor-style strided
     scanner + top-K bracketed bisection (Milestone 9 pivot: prevents early local
     bisection from starving the global coarse pass) with phase-shifted revisits
     when returning to the same Ground under a new Intention.
  3. `SymbolicQuotientInterpolator`: fits a compact quotient-state transition
     model on sparse observed windows, interpolates structural syntax across unread
     gaps, and explicitly emits `NEEDS_FILEVISOR_READ` whenever an unread gap
     spans a cross-regime cliff or high-entropy boundary.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from structural_vision.quotient import FiniteObservationSystem

from .adapters.sv_bridge import BoundedSVStreamObserver, certify_finite_quotient
from .schemas import (
    AppendOnlyReflectionLog,
    GroundContract,
    Intention,
    QuotientCert,
    to_ppm,
)

PY_KEYWORDS = frozenset({
    "def", "class", "return", "if", "elif", "else", "for", "while", "import", "from",
    "try", "except", "with", "as", "assert", "raise", "True", "False", "None", "and", "or", "not",
})

SYNTAX_CLASSES = ("INDENT", "KEYWORD", "IDENT", "NUMBER", "STRING", "PUNCT", "COMMENT", "NEWLINE")
_TOK_RE = re.compile(
    r"(?P<NEWLINE>\n)"
    r"|(?P<INDENT>[ \t]+)"
    r"|(?P<COMMENT>#[^\n]*)"
    r"|(?P<STRING>\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*')"
    r"|(?P<NUMBER>\b\d+(?:\.\d+)?\b)"
    r"|(?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<PUNCT>[^\sA-Za-z0-9_])"
)


def tokenize_syntax_classes(text: str) -> List[str]:
    out: List[str] = []
    for m in _TOK_RE.finditer(text):
        kind = m.lastgroup or "PUNCT"
        if kind == "IDENT" and m.group(0) in PY_KEYWORDS:
            out.append("KEYWORD")
        else:
            out.append(kind)
    return out


def window_structural_vector(raw_bytes: bytes) -> np.ndarray:
    if not raw_bytes:
        return np.zeros(12, dtype=np.float64)
    text = raw_bytes.decode("utf-8", errors="replace")
    toks = tokenize_syntax_classes(text)
    hist = np.zeros(8, dtype=np.float64)
    if toks:
        idx_map = {c: i for i, c in enumerate(SYNTAX_CLASSES)}
        for t in toks:
            hist[idx_map[t]] += 1.0
        hist /= float(len(toks))

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    printable = float(np.mean((arr >= 32) & (arr <= 126)))
    braces = float(sum(text.count(ch) for ch in "{}[]():") / max(1, len(text)))
    md_marks = float(sum(text.count(ch) for ch in "#|*`>") / max(1, len(text)))
    counts = np.bincount(arr, minlength=256).astype(np.float64)
    probs = counts[counts > 0] / float(len(arr))
    ent = float(-np.sum(probs * np.log2(probs))) / 8.0

    return np.concatenate([hist, np.array([printable, min(1.0, braces * 5.0), min(1.0, md_marks * 5.0), ent])])


def build_symbolic_syntax_quotient() -> Tuple[QuotientCert, tuple[str, ...]]:
    states = ("PROSE_A", "PROSE_B", "CODE", "JSON", "CLIFF_OVERRIDE")
    actions = ("stay", "switch_code", "switch_json", "override")
    obs = {
        "PROSE_A": "PROSE",
        "PROSE_B": "PROSE",
        "CODE": "CODE",
        "JSON": "JSON",
        "CLIFF_OVERRIDE": "CLIFF_OVERRIDE",
    }
    trans = {}
    for s in states:
        trans[(s, "stay")] = "PROSE_A" if s in ("PROSE_A", "PROSE_B") else s
        trans[(s, "switch_code")] = "CODE"
        trans[(s, "switch_json")] = "JSON"
        trans[(s, "override")] = "CLIFF_OVERRIDE"
    sys_raw = FiniteObservationSystem(states=states, actions=actions, transitions=trans, observations=obs)
    return certify_finite_quotient("vip-symbolic-modality-v1", sys_raw)


def classify_window_modality(vec: np.ndarray, raw_bytes: bytes, override_markers: Sequence[bytes] = ()) -> str:
    for mk in override_markers:
        if mk in raw_bytes:
            return "CLIFF_OVERRIDE"
    if vec[9] > 0.32 and vec[1] < 0.03:
        return "JSON"
    if vec[1] >= 0.035 or vec[6] >= 0.03:
        return "CODE"
    return "PROSE"


@dataclass(frozen=True, slots=True)
class SymbolicCliffHit:
    byte_offset: int
    window_index: int
    modality: str
    surprise_norm_ppm: int
    reason: str


class IntentionConditionedReader:
    """
    Two-pass coarse-first byte-range reader + top-K bracketed bisection around
    highest-priority cliffs (prevents early bisection from starving global coverage).
    Supports phase-shifted revisits (`phase_offset`) when returning to the same Ground
    under a new Intention.
    """

    def __init__(self, window_bytes: int = 256) -> None:
        self.window_bytes = window_bytes

    def scan_for_cliffs(
        self,
        corpus: bytes,
        ground: GroundContract,
        intention: Intention,
        reflection_log: AppendOnlyReflectionLog,
        *,
        stride_windows: int = 8,
        phase_offset: int = 0,
        override_markers: Sequence[bytes] = (),
    ) -> Tuple[List[SymbolicCliffHit], Dict[str, int]]:
        n_win = max(1, len(corpus) // self.window_bytes)
        obs = BoundedSVStreamObserver(
            stream_id=f"{ground.ground_id}:{intention.intention_id}:r{intention.intention_rev}",
            expected_noise_std=0.06,
            state_dim=12,
            cusum_threshold=6.0,
            bin_width=0.18,
        )

        read_cache: Dict[int, Tuple[bytes, np.ndarray, str]] = {}

        def read_win(w_idx: int) -> Tuple[bytes, np.ndarray, str]:
            if w_idx not in read_cache:
                raw = corpus[w_idx * self.window_bytes : (w_idx + 1) * self.window_bytes]
                v = window_structural_vector(raw)
                m = classify_window_modality(v, raw, override_markers=override_markers)
                read_cache[w_idx] = (raw, v, m)
            return read_cache[w_idx]

        # PASS 1: Full-corpus coarse strided scan (never starved by local bisection!)
        eff_stride = max(1, min(stride_windows, max(1, n_win // max(1, int(0.65 * intention.budget_reads)))))
        coarse_indices = list(range(phase_offset % eff_stride, n_win, eff_stride))
        if coarse_indices and coarse_indices[-1] != n_win - 1 and len(coarse_indices) < intention.budget_reads:
            coarse_indices.append(n_win - 1)

        candidates: List[Tuple[float, int, int, str, str, np.ndarray, bytes]] = []
        prev_w = None
        prev_vec = None
        prev_mod = None

        for w_idx in coarse_indices:
            if len(read_cache) >= intention.budget_reads:
                break
            raw, vec, mod = read_win(w_idx)
            if prev_vec is None or prev_w is None or prev_mod is None:
                prev_w, prev_vec, prev_mod = w_idx, vec, mod
                obs.observe_residual(f"w{w_idx}", np.zeros(12))
                continue

            diff = vec - prev_vec
            sig = obs.observe_residual(f"w{w_idx}", diff)
            is_override = mod == "CLIFF_OVERRIDE"
            if is_override or (mod != prev_mod):
                priority = 10.0 if is_override else (1.0 + sig.residual_norm)
                candidates.append((priority, prev_w, w_idx, prev_mod, mod, prev_vec, raw))
            prev_w, prev_vec, prev_mod = w_idx, vec, mod

        # PASS 2: Spend remaining read budget bisecting highest-priority cliffs
        candidates.sort(key=lambda item: item[0], reverse=True)
        hits: List[SymbolicCliffHit] = []
        for priority, lo_init, hi_init, p_mod, c_mod, p_vec, raw_hi in candidates:
            lo, hi = lo_init, hi_init
            best_w = hi_init
            best_mod = c_mod
            while (hi - lo) > 1 and len(read_cache) < intention.budget_reads:
                mid = (lo + hi) // 2
                _, m_vec, m_mod = read_win(mid)
                if m_mod == "CLIFF_OVERRIDE" or m_mod != p_mod:
                    hi = mid
                    best_w = mid
                    best_mod = m_mod
                else:
                    lo = mid
            hit = SymbolicCliffHit(
                byte_offset=best_w * self.window_bytes,
                window_index=best_w,
                modality=best_mod,
                surprise_norm_ppm=to_ppm(priority),
                reason="override_cliff" if best_mod == "CLIFF_OVERRIDE" else "modality_cliff",
            )
            hits.append(hit)
            reflection_log.append(
                ground=ground,
                intention=intention,
                status="CERTIFIED",
                summary=f"Cliff localized at byte {hit.byte_offset} ({p_mod} -> {best_mod})",
                evidence_digest=hashlib.sha256(raw_hi).hexdigest(),
            )

        hits.sort(key=lambda h: h.byte_offset)
        stats = {
            "total_windows": n_win,
            "windows_read": len(read_cache),
            "bytes_read": len(read_cache) * self.window_bytes,
            "read_fraction_ppm": to_ppm(len(read_cache) / float(n_win)),
            "cliffs_localized": len(hits),
        }
        return hits, stats


class SymbolicQuotientInterpolator:
    def __init__(self, smoothing: float = 0.25) -> None:
        self.smoothing = smoothing
        self.n_cls = len(SYNTAX_CLASSES)
        self.idx_of = {c: i for i, c in enumerate(SYNTAX_CLASSES)}
        self.trans_counts: Dict[str, np.ndarray] = {}
        self.unigram: Dict[str, np.ndarray] = {}

    def fit_on_observed_windows(self, observed_windows: Sequence[Tuple[str, bytes]]) -> None:
        for mod, raw in observed_windows:
            if mod not in self.trans_counts:
                self.trans_counts[mod] = np.full((self.n_cls, self.n_cls), self.smoothing, dtype=np.float64)
                self.unigram[mod] = np.full(self.n_cls, self.smoothing, dtype=np.float64)
            toks = tokenize_syntax_classes(raw.decode("utf-8", errors="replace"))
            ids = [self.idx_of[t] for t in toks]
            for a in ids:
                self.unigram[mod][a] += 1.0
            for a, b in zip(ids[:-1], ids[1:]):
                self.trans_counts[mod][a, b] += 1.0

    def next_class_probs(self, modality: str, prev_cls: str) -> np.ndarray:
        if modality not in self.trans_counts:
            return np.full(self.n_cls, 1.0 / self.n_cls)
        row = self.trans_counts[modality][self.idx_of[prev_cls]]
        return row / np.sum(row)

    def evaluate_unread_gap(
        self,
        left_mod: str,
        right_mod: str,
        unread_bytes: bytes,
    ) -> Dict[str, int | bool | str]:
        cross_cliff = (left_mod != right_mod) or (left_mod == "CLIFF_OVERRIDE") or (right_mod == "CLIFF_OVERRIDE")
        toks = tokenize_syntax_classes(unread_bytes.decode("utf-8", errors="replace"))
        if len(toks) < 2:
            return {
                "tokens_evaluated": 0,
                "markov_acc_ppm": 0,
                "unigram_acc_ppm": 0,
                "mean_entropy_ppm": 0,
                "needs_filevisor_read": True,
                "gate_reason": "insufficient_tokens",
            }
        correct_m = 0
        correct_u = 0
        ent_sum = 0.0
        uni_best = int(np.argmax(self.unigram.get(left_mod, np.ones(self.n_cls))))
        for a, b in zip(toks[:-1], toks[1:]):
            p = self.next_class_probs(left_mod, a)
            if int(np.argmax(p)) == self.idx_of[b]:
                correct_m += 1
            if uni_best == self.idx_of[b]:
                correct_u += 1
            ent_sum += float(-np.sum(p * np.log2(np.maximum(p, 1e-12))))
        n = len(toks) - 1
        mean_ent = ent_sum / float(n)
        needs_read = cross_cliff or (mean_ent > 2.45)
        return {
            "tokens_evaluated": n,
            "markov_acc_ppm": to_ppm(correct_m / float(n)),
            "unigram_acc_ppm": to_ppm(correct_u / float(n)),
            "mean_entropy_ppm": to_ppm(mean_ent),
            "needs_filevisor_read": needs_read,
            "gate_reason": "cross_modality_cliff" if cross_cliff else ("high_entropy" if mean_ent > 2.45 else "smooth_quotient_ok"),
        }


def jensen_shannon_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Symmetric bounded Jensen-Shannon divergence (bits, in [0, 1])."""
    p_n = np.maximum(p, 0.0)
    q_n = np.maximum(q, 0.0)
    p_n = p_n / (float(np.sum(p_n)) + 1e-12)
    q_n = q_n / (float(np.sum(q_n)) + 1e-12)
    m = 0.5 * (p_n + q_n)
    kl_pm = float(np.sum(np.where(p_n > 1e-12, p_n * np.log2(np.maximum(p_n, 1e-12) / np.maximum(m, 1e-12)), 0.0)))
    kl_qm = float(np.sum(np.where(q_n > 1e-12, q_n * np.log2(np.maximum(q_n, 1e-12) / np.maximum(m, 1e-12)), 0.0)))
    return 0.5 * (kl_pm + kl_qm)


def evaluate_unread_gap_multicontext(
    left_windows: Sequence[bytes],
    right_windows: Sequence[bytes],
    *,
    override_markers: Sequence[bytes] = (),
    jsd_threshold: float = 0.072,
    l2_threshold: float = 0.28,
) -> Dict[str, int | bool | str]:
    """
    Milestone 11 multi-window cliff-refusal gate (fixes Milestone 9's 4/6 single-window
    fenced-code boundary): aggregates 3-window left/right structural profiles and flags
    `needs_filevisor_read=True` whenever majority modality disagrees OR syntax-histogram
    Jensen-Shannon divergence / structural L2 shift exceeds threshold.
    """
    if not left_windows or not right_windows:
        return {"needs_filevisor_read": True, "jsd_ppm": 1_000_000, "l2_ppm": 1_000_000, "reason": "empty_context"}

    l_vecs = [window_structural_vector(b) for b in left_windows]
    r_vecs = [window_structural_vector(b) for b in right_windows]
    l_mods = [classify_window_modality(v, b, override_markers=override_markers) for v, b in zip(l_vecs, left_windows)]
    r_mods = [classify_window_modality(v, b, override_markers=override_markers) for v, b in zip(r_vecs, right_windows)]

    has_override = ("CLIFF_OVERRIDE" in l_mods) or ("CLIFF_OVERRIDE" in r_mods)
    l_maj = max(set(l_mods), key=l_mods.count)
    r_maj = max(set(r_mods), key=r_mods.count)

    l_mean = np.mean(l_vecs, axis=0)
    r_mean = np.mean(r_vecs, axis=0)
    jsd = jensen_shannon_divergence(l_mean[:8], r_mean[:8])
    l2 = float(np.linalg.norm(l_mean - r_mean))

    needs_read = has_override or (l_maj != r_maj) or (jsd >= jsd_threshold) or (l2 >= l2_threshold)
    if has_override:
        reason = "override_cliff"
    elif l_maj != r_maj:
        reason = "cross_modality_cliff"
    elif jsd >= jsd_threshold or l2 >= l2_threshold:
        reason = "structural_jsd_cliff"
    else:
        reason = "smooth_quotient_ok"
    return {
        "needs_filevisor_read": needs_read,
        "jsd_ppm": to_ppm(jsd),
        "l2_ppm": to_ppm(l2),
        "left_majority": l_maj,
        "right_majority": r_maj,
        "reason": reason,
    }
