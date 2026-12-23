"""Dependency tree (NetworkX) and semantic role labelling on top of the syntactic parser."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx

from src.corpus.loader import CorpusLoader
from src.morphology.fst import GeorgianFST
from src.syntax.parser import SentenceParser

CORE_ROLES = ("Agent", "Patient", "Recipient", "Experiencer", "Theme", "Instrument", "Location")
COMPLEX_CORPUS_IDS = ["SCI-006", "SCI-018", "SCI-030", "LEG-007", "LEG-010", "LEG-021", "LEG-027"]


@dataclass
class SemanticRoleResult:
    """Dependency edges plus predicate-argument structure per clause; ``roles`` pools head words over all clauses."""

    sentence: str
    clauses: List[Dict[str, Any]] = field(default_factory=list)
    roles: Dict[str, List[str]] = field(default_factory=dict)
    edges: List[Dict[str, Any]] = field(default_factory=list)
    graph_stats: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DependencySemanticAnalyzer:
    """Builds a single-rooted UD-style tree and labels semantic roles from case frames."""

    def __init__(self, fst: Optional[GeorgianFST] = None, parser: Optional[SentenceParser] = None) -> None:
        self.parser = parser or SentenceParser(fst)

    def build_dependency_graph(self, sentence: str) -> Tuple[nx.DiGraph, SemanticRoleResult]:
        """Return the tree (edges head -> dependent) and the role analysis."""
        sent = self.parser.parse(sentence)
        graph = nx.DiGraph()
        edges: List[Dict[str, Any]] = []
        for tok in sent.tokens:
            graph.add_node(tok.id, form=tok.form, lemma=tok.lemma, pos=tok.upos, case=tok.tags.get("case", ""))
        for tok in sent.tokens:
            if tok.head:
                graph.add_edge(tok.head, tok.id, relation=tok.deprel)
                edges.append({"head": sent.tokens[tok.head - 1].form, "head_id": tok.head, "dependent": tok.form, "dependent_id": tok.id, "relation": tok.deprel})
        roles: Dict[str, List[str]] = {r: [] for r in CORE_ROLES}
        clauses: List[Dict[str, Any]] = []
        for clause in sent.clauses:
            structure = self.parser.arguments(sent, clause)
            phrases: Dict[str, List[str]] = {}
            for arg in structure.arguments:
                if arg.clause is not None:
                    phrases.setdefault(arg.role, []).append(f"clause {arg.clause.id}")
                    continue
                phrases.setdefault(arg.role, []).append(arg.text())
                controlled = arg.np is clause.shared_subject and clause.kind == "complement"
                if arg.np is None or arg.np.head.tags.get("pron_type") == "Rel" or (arg.np is clause.shared_subject and not controlled):
                    continue
                if controlled and arg.np.head.form in roles["Theme"]:
                    roles["Theme"].remove(arg.np.head.form)  # ექიმი ვალდებულია დაიცვას: the participant acts, it is not a theme
                for part in (arg.np, *arg.np.conjuncts):
                    if part.head.form not in roles.setdefault(arg.role, []):
                        roles[arg.role].append(part.head.form)
            if clause.relative is not None and clause.antecedent is not None:
                phrases["antecedent"] = [clause.antecedent.text()]
            clauses.append({"clause_index": clause.id, "kind": clause.kind, "parent": clause.parent, "marker": clause.marker.form if clause.marker else None,
                            "predicate": clause.anchor.form if clause.anchor else None, "predicate_lemma": clause.lemma, "series": clause.verb.tags.get("series") if clause.verb else None,
                            "negated": clause.negated, "modality": clause.modality or None, "roles": phrases})
        stats = {"num_nodes": graph.number_of_nodes(), "num_edges": graph.number_of_edges(), "num_clauses": len(clauses),
                 "depth": max(nx.shortest_path_length(graph, next(t.id for t in sent.tokens if t.head == 0)).values()) if sent.tokens else 0,
                 "is_tree": int(bool(sent.tokens) and nx.is_arborescence(graph))}
        return graph, SemanticRoleResult(sentence, clauses, roles, edges, stats)

    def analyze_sentence(self, sentence: str) -> SemanticRoleResult:
        """Role analysis of one sentence."""
        return self.build_dependency_graph(sentence)[1]

    def analyze_complex_corpus_examples(self) -> List[Dict[str, Any]]:
        """Seven complex corpus sentences: relative, causal, conditional, coordinated and temporal clauses."""
        loader = CorpusLoader()
        return [{**self.analyze_sentence(rec.text).to_dict(), "sent_id": rec.id, "genre": rec.genre} for rec in map(loader.get_by_id, COMPLEX_CORPUS_IDS) if rec is not None]
