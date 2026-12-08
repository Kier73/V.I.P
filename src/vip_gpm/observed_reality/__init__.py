"""Observed-reality physical and living-system operators empirically verified for V.I.P."""

from .driven_dissipative_sc import DrivenDissipativeSC, DDSeed
from .immune_cs_shm import ImmuneCSSHM
from .kuramoto_plam import KuramotoPLAM
from .physarum_backbone import compile_physarum_backbone

__all__ = [
    "DDSeed",
    "DrivenDissipativeSC",
    "ImmuneCSSHM",
    "KuramotoPLAM",
    "compile_physarum_backbone",
]
