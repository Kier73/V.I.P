"""vip_gpm — Virtual Intelligence Procedural (v0.5.0)."""

__version__ = "0.5.0"

from .connectome import build_modular_fns_connectome, build_modular_fns_connectome_ppm, effective_rank, ei_balance_rows, scale_spectral_radius
from .flat_gauge_sheaf import (
    FlatGaugeSheafResult,
    NodeCompiledFlatGaugeSheaf,
    cayley_so_k,
    inv_cayley_so_k,
    skew_generators,
)
from .morphogenesis import (
    WeakFormLocalRGAtlas,
    allen_cahn_morphogen_weights,
    build_certified_synthetic_dataset,
    resolve_sheaf_h1_cleavage,
    resolve_sheaf_h1_cleavage_scaled,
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
from .symbolic import evaluate_unread_gap_multicontext, jensen_shannon_divergence

__all__ = [
    "__version__",
    "AppendOnlyReflectionLog",
    "FiveGateCertificationEnvelope",
    "FlatGaugeSheafResult",
    "GeometricSeed",
    "GroundContract",
    "Intention",
    "NodeCompiledFlatGaugeSheaf",
    "ObservationReceipt",
    "QuotientCert",
    "ReflectionEntry",
    "SyntheticDatasetRecord",
    "WeakFormLocalRGAtlas",
    "allen_cahn_morphogen_weights",
    "build_certified_synthetic_dataset",
    "build_modular_fns_connectome",
    "build_modular_fns_connectome_ppm",
    "canonical_ascii_json",
    "cayley_so_k",
    "contains_float",
    "effective_rank",
    "ei_balance_rows",
    "evaluate_unread_gap_multicontext",
    "inv_cayley_so_k",
    "jensen_shannon_divergence",
    "merkle_root",
    "resolve_sheaf_h1_cleavage",
    "resolve_sheaf_h1_cleavage_scaled",
    "scale_spectral_radius",
    "sha256_canonical",
    "skew_generators",
    "to_ppm",
]
