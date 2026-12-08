"""vip_gpm — Virtual Intelligence Procedural (v0.4.0)."""

__version__ = "0.4.0"

from .connectome import build_modular_fns_connectome, effective_rank, ei_balance_rows, scale_spectral_radius
from .morphogenesis import (
    WeakFormLocalRGAtlas,
    allen_cahn_morphogen_weights,
    build_certified_synthetic_dataset,
    resolve_sheaf_h1_cleavage,
)
from .schemas import (
    AppendOnlyReflectionLog,
    FiveGateCertificationEnvelope,
    GeometricSeed,
    GroundContract,
    Intention,
    ObservationReceipt,
    QuotientCert,
    ReflectionEntry,
    SyntheticDatasetRecord,
    canonical_ascii_json,
    contains_float,
    merkle_root,
    sha256_canonical,
    to_ppm,
)

__all__ = [
    "__version__",
    "AppendOnlyReflectionLog",
    "FiveGateCertificationEnvelope",
    "GeometricSeed",
    "GroundContract",
    "Intention",
    "ObservationReceipt",
    "QuotientCert",
    "ReflectionEntry",
    "SyntheticDatasetRecord",
    "WeakFormLocalRGAtlas",
    "allen_cahn_morphogen_weights",
    "build_certified_synthetic_dataset",
    "build_modular_fns_connectome",
    "canonical_ascii_json",
    "contains_float",
    "effective_rank",
    "ei_balance_rows",
    "merkle_root",
    "resolve_sheaf_h1_cleavage",
    "scale_spectral_radius",
    "sha256_canonical",
    "to_ppm",
]
