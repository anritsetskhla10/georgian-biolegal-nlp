"""Entailment by finite model search: ground premises ∧ ¬goal over a bounded domain and decide it with DPLL.

O(φ)/P(φ) are translated away as ∀/∃ over a non-empty set of ideal worlds (axiom D: what is obligatory is permitted).
A countermodel proves non-entailment outright; "ENTAILED" means that no countermodel exists up to the domain bound.
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from src.fol_translator.logic import FOLNode, conj, neg

ACTUAL_WORLD = 0
IDEAL_WORLDS = (1, 2)
MAX_EXTRA_ELEMENTS = 2


class Entailment(str, Enum):
    """Relation between premises and goal."""

    ENTAILED = "ENTAILED"
    REFUTED = "REFUTED"
    UNKNOWN = "UNKNOWN"
    INCONSISTENT = "INCONSISTENT"


Atom = Tuple[str, Tuple[int, ...], int]


class _Grounder:
    """Tseitin encoding of formulas grounded over a finite domain."""

    def __init__(self, constants: Sequence[str], extra: int, rigid: Set[Tuple[str, int]]) -> None:
        self.constants = {c: i for i, c in enumerate(constants)}
        self.domain = range(max(1, len(constants) + extra))
        self.rigid = rigid
        self.ids: Dict[Atom, int] = {}
        self.clauses: List[FrozenSet[int]] = []
        self.count = 0

    def fresh(self) -> int:
        self.count += 1
        return self.count

    def atom(self, symbol: str, args: Tuple[int, ...], world: int) -> int:
        key = (symbol, args, ACTUAL_WORLD if (symbol, len(args)) in self.rigid else world)
        if key not in self.ids:
            self.ids[key] = self.fresh()
        return self.ids[key]

    def literal(self, n: FOLNode, env: Dict[str, int], world: int) -> int:
        """Literal equivalent to ``n`` under the environment."""
        kind = n.node_type
        if kind == "Predicate":
            args = tuple(env[a] if a in env else self.constants[a] for a in n.args)
            return self.atom(n.symbol, args, world)
        if kind == "Not":
            return -self.literal(n.children[0], env, world)
        if kind == "Implies":
            return self.gate([-self.literal(n.children[0], env, world), self.literal(n.children[1], env, world)], False)
        if kind in ("And", "Or"):
            return self.gate([self.literal(c, env, world) for c in n.children], kind == "And")
        if kind == "Modal":
            return self.gate([self.literal(n.children[0], env, w) for w in IDEAL_WORLDS], n.symbol == "O")
        if kind == "Quantifier" and n.variable is not None:
            return self.gate([self.literal(n.children[0], {**env, n.variable: d}, world) for d in self.domain], n.symbol == "∀")
        raise ValueError(f"Unsupported formula node '{kind}'.")

    def gate(self, inputs: List[int], is_and: bool) -> int:
        if len(inputs) == 1:
            return inputs[0]
        out = self.fresh()
        sign = 1 if is_and else -1
        for lit in inputs:
            self.clauses.append(frozenset((-sign * out, sign * lit)))
        self.clauses.append(frozenset([sign * out, *(-sign * lit for lit in inputs)]))
        return out


def dpll(clauses: Sequence[FrozenSet[int]]) -> Optional[Dict[int, bool]]:
    """Satisfying assignment or None. Iterative DPLL with unit propagation over occurrence lists."""
    clauses = [c for c in clauses if not any(-lit in c for lit in c)]
    if any(not c for c in clauses):
        return None
    occurs: Dict[int, List[int]] = {}
    for i, c in enumerate(clauses):
        for lit in c:
            occurs.setdefault(lit, []).append(i)
    value: Dict[int, bool] = {}
    trail: List[int] = []
    decisions: List[Tuple[int, int, bool]] = []  # (trail length, literal, flipped)

    def true(lit: int) -> Optional[bool]:
        v = value.get(abs(lit))
        return None if v is None else v == (lit > 0)

    def assign(queue: List[int]) -> bool:
        while queue:
            lit = queue.pop()
            state = true(lit)
            if state is False:
                return False
            if state:
                continue
            value[abs(lit)] = lit > 0
            trail.append(lit)
            for i in occurs.get(-lit, ()):
                open_lit, satisfied, n_open = 0, False, 0
                for other in clauses[i]:
                    t = true(other)
                    if t:
                        satisfied = True
                        break
                    if t is None:
                        n_open += 1
                        open_lit = other
                if satisfied:
                    continue
                if n_open == 0:
                    return False
                if n_open == 1:
                    queue.append(open_lit)
        return True

    order = sorted({abs(lit) for c in clauses for lit in c}, key=lambda v: -(len(occurs.get(v, ())) + len(occurs.get(-v, ()))))
    ok = assign([next(iter(c)) for c in clauses if len(c) == 1])
    while True:
        if ok:
            var = next((v for v in order if v not in value), None)
            if var is None:
                return value
            decisions.append((len(trail), var, False))
            ok = assign([var])
            continue
        while decisions and decisions[-1][2]:
            decisions.pop()
        if not decisions:
            return None
        size, lit, _ = decisions.pop()
        while len(trail) > size:
            del value[abs(trail.pop())]
        decisions.append((size, -lit, True))
        ok = assign([-lit])


def _collect(n: FOLNode, bound: FrozenSet[str], constants: Set[str], predicates: Set[Tuple[str, int]]) -> int:
    """Gather constants and predicate symbols; returns the number of quantifiers."""
    if n.node_type == "Quantifier" and n.variable is not None:
        bound = bound | {n.variable}
    if n.node_type == "Predicate":
        predicates.add((n.symbol, len(n.args)))
        constants.update(a for a in n.args if a not in bound)
    return int(n.node_type == "Quantifier") + sum(_collect(c, bound, constants, predicates) for c in n.children)


def satisfiable(formulas: Sequence[FOLNode], rigid: Optional[Set[str]] = None) -> bool:
    """Is there a model with at most |constants| + MAX_EXTRA_ELEMENTS individuals?"""
    constants: Set[str] = set()
    predicates: Set[Tuple[str, int]] = set()
    quantifiers = sum(_collect(f, frozenset(), constants, predicates) for f in formulas)
    stable = {p for p in predicates if (p[1] == 1 if rigid is None else p[0] in rigid)}
    for extra in range(0 if constants else 1, min(MAX_EXTRA_ELEMENTS, max(1, quantifiers)) + 1):
        g = _Grounder(sorted(constants), extra, stable)
        roots = [g.literal(f, {}, ACTUAL_WORLD) for f in formulas]
        if dpll(g.clauses + [frozenset((r,)) for r in roots]) is not None:
            return True
    return False


def entails(premises: Sequence[FOLNode], goal: FOLNode, rigid: Optional[Set[str]] = None) -> Entailment:
    """Decide premises ⊨ goal. ``rigid`` lists predicates with the same extension in every world (default: unary ones)."""
    if premises and not satisfiable(list(premises), rigid):
        return Entailment.INCONSISTENT
    if not satisfiable([*premises, neg(goal)], rigid):
        return Entailment.ENTAILED
    if not satisfiable([*premises, goal], rigid):
        return Entailment.REFUTED
    return Entailment.UNKNOWN


def equivalent(a: FOLNode, b: FOLNode, rigid: Optional[Set[str]] = None) -> bool:
    """Logical equivalence up to the domain bound."""
    return not satisfiable([conj(a, neg(b))], rigid) and not satisfiable([conj(b, neg(a))], rigid)
