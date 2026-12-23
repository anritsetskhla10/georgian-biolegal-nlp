"""Extractive Summarization using TextRank (PageRank) + Maximal Marginal Relevance (MMR)."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import networkx as nx
import numpy as np

from src.morphology.fst import GeorgianFST
from src.semantics_ir.retrieval import content_lemmas
from src.syntax.parser import SentenceParser


@dataclass
class SummaryResult:
    """Output of extractive TextRank + MMR summarization."""

    summary: str
    selected_sentences: List[Dict[str, Any]] = field(default_factory=list)
    total_input_sentences: int = 0
    compression_ratio: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "summary": self.summary,
            "selected_sentences": list(self.selected_sentences),
            "total_input_sentences": self.total_input_sentences,
            "compression_ratio": round(self.compression_ratio, 4),
        }


class TextRankMMRSummarizer:
    """Graph-based extractive summarizer combining TextRank centrality and MMR diversity."""

    def __init__(self, fst: Optional[GeorgianFST] = None, lambda_mmr: float = 0.7, parser: Optional[SentenceParser] = None) -> None:
        self.parser = parser or SentenceParser(fst)
        self.lambda_mmr = lambda_mmr

    @staticmethod
    def split_sentences(text: str) -> List[str]:
        parts = re.split(r"(?<=[.!?])\s+", text.strip())
        return [p.strip() for p in parts if p.strip()]

    def _sentence_terms(self, sentence: str) -> List[str]:
        return content_lemmas(self.parser.parse(sentence))

    def _build_similarity_matrix(self, sentences: List[str]) -> np.ndarray:
        """Compute pairwise TF-IDF cosine similarity matrix across sentences."""
        n = len(sentences)
        if n == 0:
            return np.zeros((0, 0), dtype=np.float64)

        sent_terms = [self._sentence_terms(s) for s in sentences]
        tfs = [Counter(t) for t in sent_terms]
        df: Counter[str] = Counter()
        for tf in tfs:
            for term in tf:
                df[term] += 1

        vocab = {term: i for i, term in enumerate(sorted(df.keys()))}
        if not vocab:
            return np.eye(n, dtype=np.float64)

        mat = np.zeros((n, len(vocab)), dtype=np.float64)
        for i, tf in enumerate(tfs):
            for term, cnt in tf.items():
                idf = math.log((n + 1.0) / (df[term] + 1.0)) + 1.0
                mat[i, vocab[term]] = (1.0 + math.log(cnt)) * idf
            norm = float(np.linalg.norm(mat[i]))
            if norm > 0.0:
                mat[i] /= norm

        sim = mat @ mat.T
        np.clip(sim, 0.0, 1.0, out=sim)
        return sim

    def summarize(
        self,
        text_or_sentences: str | List[str],
        num_sentences: int = 3,
        lambda_mmr: Optional[float] = None,
    ) -> SummaryResult:
        """Select num_sentences non-redundant salient sentences using TextRank + MMR."""
        lam = self.lambda_mmr if lambda_mmr is None else lambda_mmr
        sentences = (
            self.split_sentences(text_or_sentences)
            if isinstance(text_or_sentences, str)
            else [s.strip() for s in text_or_sentences if s.strip()]
        )
        n = len(sentences)
        if n == 0:
            return SummaryResult(summary="", selected_sentences=[], total_input_sentences=0, compression_ratio=0.0)

        k = min(max(1, num_sentences), n)
        sim_matrix = self._build_similarity_matrix(sentences)

        # Build weighted similarity graph for TextRank
        graph = nx.Graph()
        for i in range(n):
            graph.add_node(i)
        for i in range(n):
            for j in range(i + 1, n):
                w = float(sim_matrix[i, j])
                if w > 0.0:
                    graph.add_edge(i, j, weight=w)

        if graph.number_of_edges() > 0:
            pr_scores = nx.pagerank(graph, weight="weight")
        else:
            pr_scores = {i: 1.0 / n for i in range(n)}

        # Normalize TextRank scores to [0, 1]
        max_pr = max(pr_scores.values()) or 1.0
        norm_pr = {i: pr_scores[i] / max_pr for i in range(n)}

        # Greedy MMR selection
        selected_indices: List[int] = []
        mmr_scores: Dict[int, float] = {}
        remaining = list(range(n))

        while len(selected_indices) < k and remaining:
            best_idx = remaining[0]
            best_mmr = float("-inf")
            for idx in remaining:
                relevance = norm_pr[idx]
                redundancy = (
                    max(float(sim_matrix[idx, s]) for s in selected_indices)
                    if selected_indices
                    else 0.0
                )
                mmr_val = lam * relevance - (1.0 - lam) * redundancy
                if mmr_val > best_mmr:
                    best_mmr = mmr_val
                    best_idx = idx
            selected_indices.append(best_idx)
            mmr_scores[best_idx] = best_mmr
            remaining.remove(best_idx)

        # Preserve original reading order in the final summary
        selected_indices.sort()
        selected_meta = [
            {
                "index": i,
                "sentence": sentences[i],
                "textrank_score": round(norm_pr[i], 4),
                "mmr_score": round(mmr_scores[i], 4),
            }
            for i in selected_indices
        ]
        summary_text = " ".join(sentences[i] for i in selected_indices)
        full_text = " ".join(sentences)
        ratio = len(summary_text) / max(1, len(full_text))

        return SummaryResult(
            summary=summary_text,
            selected_sentences=selected_meta,
            total_input_sentences=n,
            compression_ratio=ratio,
        )
