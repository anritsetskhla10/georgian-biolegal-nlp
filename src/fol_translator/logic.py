"""First-order formulas with the deontic operators O (obligation) and P (permission): AST, parser, normal forms."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

QUANTIFIERS = {"∀", "∃"}
MODAL_OPERATORS = {"O", "P"}
VARIABLES = ("x", "y", "z", "u", "v", "w")


@dataclass
class FOLNode:
    """node_type: Quantifier | Implies | And | Or | Not | Modal | Predicate."""

    node_type: str
    symbol: str = ""
    variable: Optional[str] = None
    args: List[str] = field(default_factory=list)
    children: List["FOLNode"] = field(default_factory=list)

    def to_formula(self) -> str:
        """Canonical Unicode notation."""
        kind = self.node_type
        if kind == "Predicate":
            return f"{self.symbol}({', '.join(self.args)})"
        if kind == "Modal":
            return f"{self.symbol}({self.children[0].to_formula()})"
        if kind == "Quantifier":
            return f"{self.symbol}{self.variable} ({self.children[0].to_formula()})"
        if kind == "Not":
            child = self.children[0]
            return f"¬({child.to_formula()})" if child.node_type in {"And", "Or", "Implies"} else f"¬{child.to_formula()}"
        parts = []
        for c in self.children:
            wrap = c.node_type == "Implies" or (kind == "And" and c.node_type == "Or") or (kind == "Or" and c.node_type == "And")
            parts.append(f"({c.to_formula()})" if wrap else c.to_formula())
        return {"And": " ∧ ", "Or": " ∨ ", "Implies": " → "}[kind].join(parts)

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"type": self.node_type}
        if self.symbol:
            d["symbol"] = self.symbol
        if self.variable:
            d["variable"] = self.variable
        if self.args:
            d["args"] = list(self.args)
        if self.children:
            d["children"] = [c.to_dict() for c in self.children]
        return d


def pred(symbol: str, *args: str) -> FOLNode:
    return FOLNode("Predicate", symbol, args=list(args))


def neg(a: FOLNode) -> FOLNode:
    """Negation with double negation removed."""
    return a.children[0] if a.node_type == "Not" else FOLNode("Not", "¬", children=[a])


def _nary(kind: str, symbol: str, parts: List[FOLNode]) -> FOLNode:
    flat: List[FOLNode] = []
    for p in parts:
        flat.extend(p.children if p.node_type == kind else [p])
    return flat[0] if len(flat) == 1 else FOLNode(kind, symbol, children=flat)


def conj(*parts: FOLNode) -> FOLNode:
    return _nary("And", "∧", list(parts))


def disj(*parts: FOLNode) -> FOLNode:
    return _nary("Or", "∨", list(parts))


def implies(a: FOLNode, b: FOLNode) -> FOLNode:
    return FOLNode("Implies", "→", children=[a, b])


def quant(symbol: str, var: str, body: FOLNode) -> FOLNode:
    return FOLNode("Quantifier", symbol, variable=var, children=[body])


def modal(symbol: str, body: FOLNode) -> FOLNode:
    return FOLNode("Modal", symbol, children=[body])


class _FOLParser:
    """Recursive descent: implication < disjunction < conjunction < unary."""

    def __init__(self, tokens: List[str]) -> None:
        self.tokens, self.pos = tokens, 0

    def peek(self, offset: int = 0) -> Optional[str]:
        i = self.pos + offset
        return self.tokens[i] if i < len(self.tokens) else None

    def consume(self, expected: Optional[str] = None) -> str:
        tok = self.peek()
        if tok is None:
            raise ValueError("Unexpected end of FOL formula.")
        if expected is not None and tok != expected:
            raise ValueError(f"Expected '{expected}', got '{tok}'.")
        self.pos += 1
        return tok

    def name(self) -> str:
        tok = self.consume()
        if not re.fullmatch(r"\w+", tok):
            raise ValueError(f"Expected an identifier, got '{tok}'.")
        return tok

    def parse(self) -> FOLNode:
        node = self.implication()
        if self.peek() is not None:
            raise ValueError(f"Unexpected trailing token '{self.peek()}'.")
        return node

    def implication(self) -> FOLNode:
        left = self.disjunction()
        if self.peek() == "→":
            self.consume()
            return implies(left, self.implication())
        return left

    def disjunction(self) -> FOLNode:
        nodes = [self.conjunction()]
        while self.peek() == "∨":
            self.consume()
            nodes.append(self.conjunction())
        return disj(*nodes)

    def conjunction(self) -> FOLNode:
        nodes = [self.unary()]
        while self.peek() == "∧":
            self.consume()
            nodes.append(self.unary())
        return conj(*nodes)

    def unary(self) -> FOLNode:
        tok = self.peek()
        if tok == "¬":
            self.consume()
            return FOLNode("Not", "¬", children=[self.unary()])
        if tok in QUANTIFIERS:
            symbol, var = self.consume(), self.name()
            return quant(symbol, var, self.unary())
        if tok == "(":
            self.consume("(")
            inner = self.implication()
            self.consume(")")
            return inner
        name = self.name()
        if name in MODAL_OPERATORS and self.peek() == "(":
            self.consume("(")
            body = self.implication()
            self.consume(")")
            return modal(name, body)
        args: List[str] = []
        self.consume("(")
        if self.peek() != ")":
            args.append(self.name())
            while self.peek() == ",":
                self.consume()
                args.append(self.name())
        self.consume(")")
        return pred(name, *args)


def parse_fol(formula: str) -> FOLNode:
    """Parse a formula string. FAILURE: malformed input -> ValueError."""
    leftovers = re.sub(r"[∀∃¬→∧∨(),\s]|\w+", "", formula)
    if leftovers:
        raise ValueError(f"Unexpected characters in FOL formula: {leftovers!r}")
    tokens = re.findall(r"[∀∃¬→∧∨(),]|[^\W]+", formula)
    if not tokens:
        raise ValueError("Empty FOL formula.")
    return _FOLParser(tokens).parse()


def rename_variables(node: FOLNode) -> FOLNode:
    """Alpha-rename bound variables to x, y, z, … in order of appearance."""
    counter = [0]

    def walk(n: FOLNode, env: Dict[str, str]) -> FOLNode:
        if n.node_type == "Quantifier" and n.variable is not None:
            i = counter[0]
            counter[0] += 1
            fresh = VARIABLES[i % len(VARIABLES)] + ("" if i < len(VARIABLES) else str(i // len(VARIABLES)))
            return quant(n.symbol, fresh, walk(n.children[0], {**env, n.variable: fresh}))
        return FOLNode(n.node_type, n.symbol, args=[env.get(a, a) for a in n.args], children=[walk(c, env) for c in n.children])

    return walk(node, {})


def normal_key(node: FOLNode) -> str:
    """Key equal for formulas that differ only in bound-variable names and in the order of ∧/∨ operands."""
    def walk(n: FOLNode, env: Dict[str, str], depth: int) -> str:
        if n.node_type == "Quantifier" and n.variable is not None:
            return f"{n.symbol}{depth}[{walk(n.children[0], {**env, n.variable: f'#{depth}'}, depth + 1)}]"
        if n.node_type == "Predicate":
            return f"{n.symbol}({','.join(env.get(a, a) for a in n.args)})"
        keys = [walk(c, env, depth) for c in n.children]
        if n.node_type in ("And", "Or"):
            keys.sort()
        return f"{n.symbol}<{';'.join(keys)}>"

    return walk(node, {}, 0)


def free_terms(node: FOLNode, bound: frozenset[str] = frozenset()) -> set[str]:
    """Terms that no quantifier binds (constants and unbound variables)."""
    if node.node_type == "Quantifier" and node.variable is not None:
        return free_terms(node.children[0], bound | {node.variable})
    out = {a for a in node.args if a not in bound}
    return out.union(*(free_terms(c, bound) for c in node.children)) if node.children else out


def _exported(node: FOLNode) -> set[str]:
    """Variables whose scope may be widened to the right without changing the meaning of ``node``."""
    if node.node_type == "Quantifier" and node.variable is not None:
        return {node.variable} | _exported(node.children[0])
    if node.node_type == "And":
        return set().union(*(_exported(c) for c in node.children))
    return _exported(node.children[1]) if node.node_type == "Implies" else set()


def _absorb(node: FOLNode, extra: FOLNode) -> FOLNode:
    """Move ``extra`` into the scope: ∃x φ ∧ ψ(x) = ∃x (φ ∧ ψ(x)); a restricted ∀ takes it into its consequent."""
    if node.node_type == "Quantifier" and node.variable is not None:
        return quant(node.symbol, node.variable, _absorb(node.children[0], extra))
    if node.node_type == "Implies":
        return implies(node.children[0], _absorb(node.children[1], extra))
    return conj(node, extra)


def extrude(node: FOLNode) -> FOLNode:
    """Widen quantifier scope over later conjuncts that mention the variable (requires distinct variable names)."""
    if node.node_type == "And":
        parts = list(node.children)
        i = 0
        while i < len(parts):
            exported = _exported(parts[i])
            j = next((k for k, p in enumerate(parts) if k != i and exported & free_terms(p)), None)
            if j is None:
                i += 1
                continue
            parts[i] = _absorb(parts[i], parts[j])
            del parts[j]
            i = 0
        if len(parts) < len(node.children):
            return extrude(conj(*parts))
        return conj(*(extrude(p) for p in parts))
    return FOLNode(node.node_type, node.symbol, node.variable, list(node.args), [extrude(c) for c in node.children])
