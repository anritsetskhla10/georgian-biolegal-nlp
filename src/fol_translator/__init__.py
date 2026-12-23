"""Syntax-Directed Translation from Georgian to First-Order Logic (FOL)."""

from .translator import FOLNode, GeorgianFOLTranslator, parse_fol

__all__ = ["GeorgianFOLTranslator", "FOLNode", "parse_fol"]
