"""Generic nondeterministic finite-state transducer T = (Q, Sigma, Gamma, delta, q0, F).

The same arc set is walked in both directions: ``analyze`` consumes input letters and emits
output tags, ``generate`` consumes output tags and emits letters. Nothing here is Georgian-specific.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, NamedTuple, Optional, Sequence, Set, Tuple


class Arc(NamedTuple):
    """One transition: read ``inp`` ('' = epsilon), write ``out``, move to ``dst``."""

    inp: str
    out: Tuple[str, ...]
    dst: str
    segment: Optional[Tuple[str, str]]  # (kind, morph) closed by this arc


@dataclass(frozen=True)
class Transduction:
    """One accepting path."""

    surface: str
    tags: Tuple[str, ...]
    segments: Tuple[Tuple[str, str], ...]
    states: Tuple[str, ...]


class FiniteStateTransducer:
    """Letter transducer with epsilon arcs and character-class arcs (``@CLASS``)."""

    def __init__(self, start: str, classes: Optional[Dict[str, Set[str]]] = None) -> None:
        self.start = start
        self.finals: Set[str] = set()
        self.classes = classes or {}
        self._by_input: Dict[str, Dict[str, List[Arc]]] = defaultdict(lambda: defaultdict(list))
        self._by_tag: Dict[str, Dict[str, List[Arc]]] = defaultdict(lambda: defaultdict(list))
        self._named: Set[str] = {start}
        self._fresh = 0
        self.num_arcs = 0

    # ---------- construction ----------

    def add_arc(self, src: str, inp: str, out: Sequence[str], dst: str, segment: Optional[Tuple[str, str]] = None) -> None:
        arc = Arc(inp, tuple(out), dst, segment)
        self._by_input[src][inp].append(arc)
        self._by_tag[src][arc.out[0] if arc.out else ""].append(arc)
        self.num_arcs += 1

    def add_path(self, src: str, surface: str, tags: Sequence[str], dst: str, kind: str = "") -> None:
        """Add a letter-by-letter path; all tags are written on its first arc."""
        self._named.update(q for q in (src, dst) if not q.startswith("_"))
        segment = (kind, surface) if surface and kind else None
        if len(surface) <= 1:
            self.add_arc(src, surface, tags, dst, segment)
            return
        state = src
        for i, ch in enumerate(surface):
            last = i == len(surface) - 1
            if last:
                target = dst
            else:
                self._fresh += 1
                target = f"_{self._fresh}"
            self.add_arc(state, ch, tags if i == 0 else (), target, segment if last else None)
            state = target

    def set_final(self, *states: str) -> None:
        self.finals.update(states)

    @property
    def num_states(self) -> int:
        states = set(self._by_input)
        for table in self._by_input.values():
            for arcs in table.values():
                states.update(a.dst for a in arcs)
        return len(states)

    # ---------- traversal ----------

    def _step(self, state: str, ch: str) -> List[Arc]:
        table = self._by_input.get(state)
        if table is None:
            return []
        arcs = list(table.get(ch, ()))
        for name, members in self.classes.items():
            if ch in members:
                arcs.extend(table.get("@" + name, ()))
        return arcs

    def analyze(self, surface: str) -> List[Transduction]:
        """surface -> every accepted tag sequence."""
        results: List[Transduction] = []
        stack: List[Tuple[str, int, Tuple[str, ...], Tuple[Tuple[str, str], ...], Tuple[str, ...]]] = [
            (self.start, 0, (), (), (self.start,))
        ]
        while stack:
            state, pos, tags, segs, path = stack.pop()
            if pos == len(surface) and state in self.finals:
                results.append(Transduction(surface, tags, segs, path))
            arcs = [(a, pos) for a in self._by_input.get(state, {}).get("", ())]
            if pos < len(surface):
                arcs += [(a, pos + 1) for a in self._step(state, surface[pos])]
            for arc, nxt in reversed(arcs):
                stack.append((
                    arc.dst, nxt, tags + arc.out,
                    segs + (arc.segment,) if arc.segment else segs,
                    path + (arc.dst,) if arc.dst in self._named and arc.dst != path[-1] else path,
                ))
        return results

    def generate(self, tags: Sequence[str]) -> List[Transduction]:
        """tag sequence -> every surface string (character-class arcs are analysis-only)."""
        goal = tuple(tags)
        results: List[Transduction] = []
        stack: List[Tuple[str, int, str, Tuple[Tuple[str, str], ...], Tuple[str, ...]]] = [(self.start, 0, "", (), (self.start,))]
        while stack:
            state, pos, text, segs, path = stack.pop()
            if pos == len(goal) and state in self.finals:
                results.append(Transduction(text, goal, segs, path))
            table = self._by_tag.get(state, {})
            arcs = list(table.get("", ()))
            if pos < len(goal):
                arcs += table.get(goal[pos], ())
            for arc in reversed(arcs):
                width = len(arc.out)
                if arc.inp.startswith("@") or goal[pos:pos + width] != arc.out:
                    continue
                stack.append((
                    arc.dst, pos + width, text + arc.inp,
                    segs + (arc.segment,) if arc.segment else segs,
                    path + (arc.dst,) if arc.dst in self._named and arc.dst != path[-1] else path,
                ))
        return results

    # ---------- inspection ----------

    def collapsed_transitions(self) -> List[Tuple[str, str, Tuple[str, ...], str]]:
        """(source, surface, tags, target) between named states, with letter chains merged. Derived from the live arcs."""
        rows: List[Tuple[str, str, Tuple[str, ...], str]] = []
        for src in [s for s in self._by_input if s in self._named]:
            stack: List[Tuple[str, str, Tuple[str, ...]]] = [(src, "", ())]
            while stack:
                state, text, tags = stack.pop()
                for arcs in self._by_input.get(state, {}).values():
                    for arc in arcs:
                        step = (text + arc.inp, tags + arc.out)
                        if arc.dst in self._named:
                            rows.append((src, step[0], step[1], arc.dst))
                        else:
                            stack.append((arc.dst, *step))
        return rows
