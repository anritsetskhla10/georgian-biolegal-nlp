"""Transition tables and Mermaid / Graphviz diagrams read off the live transducer arcs."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Tuple

from src.morphology.fst import GeorgianFST

Row = Dict[str, str]
STATE_NOTES = {
    "q0": "start", "qC": "consonant stem", "qV": "vowel stem -ა/-ე", "qE": "-ე stem", "qO": "-ო/-უ stem", "qS": "short stem (syncope/truncation)",
    "qSE": "short -ე stem", "qSC": "short consonant stem", "qP": "plural -ებ", "qF": "final", "aC": "consonant adjective", "aSC": "adjective, adverbial", "aV": "vowel adjective",
}


def _rows(fst: GeorgianFST, mode: str) -> List[Row]:
    if mode not in ("noun", "verb"):
        raise ValueError(f"Unsupported mode '{mode}'. Use 'noun' or 'verb'.")
    transducer, start = (fst.nominal, "q0") if mode == "noun" else (fst.verbal, "v0")
    rows: List[Row] = []
    lexical: Counter[str] = Counter()
    samples: Dict[str, str] = {}
    for src, surface, tags, dst in transducer.collapsed_transitions():
        if src == start:  # lexical arcs: summarised per continuation class
            lexical[dst] += 1
            samples.setdefault(dst, surface)
        else:
            rows.append({"from": src, "input": surface or "ε", "output": " ".join(tags) or "ε", "to": dst})
    head = [{"from": start, "input": f"<{n} stems, e.g. {samples[dst]}>", "output": "<lexeme>", "to": dst} for dst, n in sorted(lexical.items())]
    return head + sorted(rows, key=lambda r: (r["from"], r["output"], r["input"]))


def get_transition_tables(fst: Optional[GeorgianFST] = None) -> Dict[str, List[Row]]:
    """Complete transition tables (lexical arcs summarised by continuation class)."""
    fst = fst or GeorgianFST()
    return {"noun_fst": _rows(fst, "noun"), "verb_fst": _rows(fst, "verb")}


def _diagram_rows(fst: GeorgianFST, mode: str) -> List[Tuple[str, str, str]]:
    """Merge parallel arcs; the verb diagram shows the transitive present and aorist only, otherwise it is unreadable."""
    merged: Dict[Tuple[str, str], List[str]] = {}
    for r in _rows(fst, mode):
        if mode == "verb" and r["from"] != "v0" and r["from"].split(":")[1] not in ("present", "aorist_ა"):
            continue
        if mode == "verb" and r["from"] == "v0" and not (r["to"] == "vF" or r["to"].split(":")[1] in ("present", "aorist_ა")):
            continue
        merged.setdefault((r["from"], r["to"]), []).append(f"{r['input']}/{r['output']}")
    return [(a, b, " | ".join(labels[:6]) + (" | …" if len(labels) > 6 else "")) for (a, b), labels in merged.items()]


def generate_fst_mermaid(mode: str = "noun", fst: Optional[GeorgianFST] = None) -> str:
    """Mermaid stateDiagram-v2 of the compiled automaton."""
    fst = fst or GeorgianFST()
    transducer = fst.nominal if mode == "noun" else fst.verbal
    rows = _diagram_rows(fst, mode)
    start = "q0" if mode == "noun" else "v0"

    def name(state: str) -> str:
        return state.replace(":", "_")

    lines = ["stateDiagram-v2", f"    [*] --> {start}"]
    lines += [f"    {name(a)} --> {name(b)}: {label.replace(':', '=')}" for a, b, label in rows]
    lines += [f"    {name(s)} --> [*]" for s in sorted(transducer.finals)]
    return "\n".join(lines)


def generate_fst_dot(mode: str = "noun", fst: Optional[GeorgianFST] = None) -> str:
    """Graphviz DOT of the compiled automaton."""
    fst = fst or GeorgianFST()
    transducer = fst.nominal if mode == "noun" else fst.verbal
    lines = [f"digraph Georgian_{mode}_FST {{", "    rankdir=LR;", "    node [shape=circle];"]
    lines += [f'    "{s}" [shape=doublecircle];' for s in sorted(transducer.finals)]
    lines += [f'    "{a}" -> "{b}" [label="{label}"];' for a, b, label in _diagram_rows(fst, mode)]
    lines.append("}")
    return "\n".join(lines)
