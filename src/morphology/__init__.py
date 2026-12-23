"""Finite-state morphology. ``difficulties`` is imported explicitly because it sits above the syntactic parser."""

from .fst import FSTAnalysis, GeorgianFST

__all__ = ["FSTAnalysis", "GeorgianFST"]
