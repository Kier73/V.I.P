"""
vip_gpm.adapters.sv_bridge — Structural-Vision Bridge (BUG-01 Fix)
==================================================================
Fixes BUG-01 discovered in Milestone 6:
  1. Never passes unbounded monotonic `position:t` into Structural-Vision's
     `OnlineObserver` (which drowned `FeatureHasher`'s L2 unit normalization).
  2. Encodes bounded residual energy bins + normalized direction features.
  3. Adds a second-stage whitened CUSUM / magnitude confirmation gate on top
     of `StreamRoute.{INSPECT, NOVEL}` to hold false-positive triggers near 0
     even on long rare-tail streams (w_mu = 1e-3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from structural_vision.models import ObservationUnit
from structural_vision.quotient import FiniteObservationSystem, minimize_future_observer
from structural_vision.streaming import OnlineObserver, StreamRoute

from ..schemas import QuotientCert, sha256_canonical


@dataclass(frozen=True, slots=True)
class ConfirmedStreamSignal:
    sv_route: StreamRoute
    confirmed_novel: bool
    residual_norm: float
    cusum_stat: float


class BoundedSVStreamObserver:
    """Wraps Structural-Vision OnlineObserver with BUG-01 L2-norm fix + CUSUM confirmation."""

    def __init__(
        self,
        stream_id: str,
        *,
        dimension: int = 32,
        expected_noise_std: float = 0.08,
        state_dim: int = 8,
        cusum_threshold: float = 12.0,
        bin_width: float = 0.45,
    ) -> None:
        self._observer = OnlineObserver(
            dimension=dimension,
            stream_id=stream_id,
            inspect_ratio=1.6,
            novelty_ratio=2.5,
            min_observations=5,
        )
        self.expected_noise_std = expected_noise_std
        self.state_dim = state_dim
        self.cusum_threshold = cusum_threshold
        self.bin_width = bin_width
        self._cusum = 0.0

    def observe_residual(self, unit_id: str, residual_vec: np.ndarray) -> ConfirmedStreamSignal:
        r_norm = float(np.linalg.norm(residual_vec))
        energy_bin = min(5, int(r_norm / self.bin_width))
        # Bounded feature encoding only (position={} prevents unbounded t from saturating L2 norm)
        feats: Dict[str, float] = {f"r{k}": float(residual_vec[k]) for k in range(len(residual_vec))}
        feats["r_norm"] = r_norm
        feats[f"energy_bin:{energy_bin}"] = 3.0
        step = self._observer.observe(
            ObservationUnit(id=unit_id, modality="stream", kind="residual", features=feats, position={})
        )
        # Second-stage whitened chi-square CUSUM confirmation
        z_sq = float(np.sum((residual_vec / max(self.expected_noise_std, 1e-6)) ** 2))
        self._cusum = max(0.0, self._cusum + 0.5 * (z_sq - self.state_dim) - 3.0)
        confirmed = (step.route in (StreamRoute.INSPECT, StreamRoute.NOVEL)) and (self._cusum >= self.cusum_threshold)
        if confirmed:
            self._cusum = 0.0
        return ConfirmedStreamSignal(
            sv_route=step.route,
            confirmed_novel=confirmed,
            residual_norm=r_norm,
            cusum_stat=self._cusum,
        )


def certify_finite_quotient(system_id: str, source: FiniteObservationSystem) -> Tuple[QuotientCert, tuple[str, ...]]:
    """Runs Structural-Vision `minimize_future_observer` and returns a zero-float QuotientCert."""
    quot = minimize_future_observer(source)
    verified = quot.verify(source)
    if not verified:
        raise RuntimeError("FutureObservationQuotient failed replay verification")
    cert = QuotientCert(
        system_id=system_id,
        raw_state_count=len(source.states),
        quotient_state_count=quot.state_count,
        refinement_rounds=quot.refinement_rounds,
        register_width=quot.register_width,
        verified=verified,
        block_of_digest=sha256_canonical({str(k): int(v) for k, v in quot.block_of.items()}, forbid_floats=True),
        transitions_digest=sha256_canonical([[int(x) for x in row] for row in quot.transitions], forbid_floats=True),
    )
    return cert, tuple(str(o) for o in quot.observations)
