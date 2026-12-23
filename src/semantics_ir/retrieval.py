"""Hybrid retrieval: BM25 + TF-IDF cosine + LSA embeddings (truncated SVD), fused with Reciprocal Rank Fusion."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.corpus.loader import CorpusLoader, SentenceRecord
from src.morphology.fst import GeorgianFST
from src.syntax.parser import ParsedSentence, SentenceParser

CONTENT_POS = {"NOUN", "PROPN", "VERB", "ADJ", "NUM", "X"}
STOP_LEMMAS = {"ყოფნა", "ქონა", "შეძლება"}
SIGNALS = ("bm25", "tfidf", "lsa")
RRF_WEIGHTS = {"bm25": 1.0, "tfidf": 1.0, "lsa": 0.5}  # LSA recovers paraphrases but is noisier on 120 short documents


@dataclass
class SearchResult:
    """One ranked document with the score and rank of every signal."""

    doc_id: str
    genre: str
    text: str
    rrf_score: float
    bm25_score: float
    tfidf_score: float
    lsa_score: float
    bm25_rank: int
    tfidf_rank: int
    lsa_rank: int

    def to_dict(self) -> Dict[str, Any]:
        return {k: round(v, 6) if isinstance(v, float) else v for k, v in asdict(self).items()}


def content_lemmas(sent: ParsedSentence) -> List[str]:
    """Lemmas of content words. Verbs and their verbal nouns share a lemma, so დაუნიშნა matches დანიშვნა."""
    return [t.lemma for t in sent.tokens if (t.upos in CONTENT_POS or (t.upos == "ADV" and t.lemma.endswith("ი"))) and t.lemma not in STOP_LEMMAS and len(t.lemma) > 1]


class HybridRetriever:
    """Owns the inverted index, the TF-IDF matrix and the LSA space."""

    def __init__(self, records: Optional[List[SentenceRecord]] = None, fst: Optional[GeorgianFST] = None, parser: Optional[SentenceParser] = None,
                 k1: float = 1.5, b: float = 0.75, rrf_k: int = 60, lsa_dims: int = 48) -> None:
        self.records = records if records is not None else CorpusLoader().load()
        self.parser = parser or SentenceParser(fst)
        self.k1, self.b, self.rrf_k = k1, b, rrf_k
        self.normalize_tokens = lru_cache(maxsize=2048)(self._normalize)
        self.doc_term_freqs: List[Counter[str]] = [Counter(self.normalize_tokens(r.text)) for r in self.records]
        self.doc_lengths = np.array([sum(tf.values()) for tf in self.doc_term_freqs], dtype=np.float64)
        self.avg_dl = float(self.doc_lengths.mean()) if len(self.records) else 1.0
        self.doc_freq: Counter[str] = Counter(t for tf in self.doc_term_freqs for t in tf)
        self.vocab_index = {t: i for i, t in enumerate(sorted(self.doc_freq))}
        n = len(self.records)
        self.idf_vec = np.array([math.log((n + 1.0) / (self.doc_freq[t] + 1.0)) + 1.0 for t in self.vocab_index], dtype=np.float64)
        self.tfidf_matrix = np.vstack([self._vector(tf) for tf in self.doc_term_freqs]) if n else np.zeros((0, 0))
        # LSA: A = U S V^T; a document or query q is embedded as q V_k, so cosine compares latent topics
        self.lsa_dims = min(lsa_dims, *self.tfidf_matrix.shape) if n else 0
        _, sigma, vt = np.linalg.svd(self.tfidf_matrix, full_matrices=False) if n else (None, np.zeros(0), np.zeros((0, 0)))
        self.lsa_basis = vt[:self.lsa_dims].T
        self.explained_variance = float((sigma[:self.lsa_dims] ** 2).sum() / max((sigma ** 2).sum(), 1e-12))
        self.lsa_matrix = self._unit(self.tfidf_matrix @ self.lsa_basis) if n else np.zeros((0, 0))

    def _normalize(self, text: str) -> Tuple[str, ...]:
        return tuple(content_lemmas(self.parser.parse(text)))

    @staticmethod
    def _unit(m: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(m, axis=-1, keepdims=True)
        return m / np.where(norms > 1e-12, norms, 1.0)

    def _vector(self, tf: Counter[str]) -> np.ndarray:
        vec = np.zeros(len(self.vocab_index), dtype=np.float64)
        for term, count in tf.items():
            i = self.vocab_index.get(term)
            if i is not None:
                vec[i] = (1.0 + math.log(count)) * self.idf_vec[i]
        return self._unit(vec)

    def idf(self, term: str) -> float:
        """BM25 IDF; terms absent from the collection get the maximum value."""
        df = self.doc_freq.get(term, 0)
        return math.log(1.0 + (len(self.records) - df + 0.5) / (df + 0.5))

    def embed(self, text: str) -> np.ndarray:
        """LSA embedding (unit length) of an arbitrary text."""
        return self._unit(self._vector(Counter(self.normalize_tokens(text))) @ self.lsa_basis)

    def score_bm25(self, terms: Sequence[str]) -> np.ndarray:
        """Okapi BM25 score of every document."""
        scores = np.zeros(len(self.records), dtype=np.float64)
        for term in set(terms):
            tf = np.array([d.get(term, 0) for d in self.doc_term_freqs], dtype=np.float64)
            if tf.any():
                scores += self.idf(term) * tf * (self.k1 + 1.0) / (tf + self.k1 * (1.0 - self.b + self.b * self.doc_lengths / self.avg_dl))
        return scores

    def score_tfidf_cosine(self, terms: Sequence[str]) -> np.ndarray:
        """TF-IDF cosine similarity to every document."""
        return self.tfidf_matrix @ self._vector(Counter(terms))

    def score_lsa(self, terms: Sequence[str]) -> np.ndarray:
        """Cosine similarity in the LSA embedding space."""
        return self.lsa_matrix @ self._unit(self._vector(Counter(terms)) @ self.lsa_basis)

    def search(self, query: str, top_k: int = 5, genre: Optional[str] = None, signals: Sequence[str] = SIGNALS) -> List[SearchResult]:
        """Rank documents by RRF over the chosen signals. FAILURE: no query term in the index -> empty list."""
        terms = self.normalize_tokens(query)
        if not any(t in self.vocab_index for t in terms):
            return []
        scores = {"bm25": self.score_bm25(terms), "tfidf": self.score_tfidf_cosine(terms), "lsa": self.score_lsa(terms)}
        ranks: Dict[str, np.ndarray] = {}
        for name, vec in scores.items():
            order = np.argsort(-vec, kind="stable")
            ranks[name] = np.empty(len(vec), dtype=int)
            ranks[name][order] = np.arange(1, len(vec) + 1)
        fused = sum(RRF_WEIGHTS[s] / (self.rrf_k + ranks[s]) for s in signals)
        order = sorted((i for i, r in enumerate(self.records) if genre is None or r.genre == genre), key=lambda i: (-fused[i], -scores["bm25"][i], i))
        return [SearchResult(self.records[i].id, self.records[i].genre, self.records[i].text, float(fused[i]), float(scores["bm25"][i]), float(scores["tfidf"][i]),
                             float(scores["lsa"][i]), int(ranks["bm25"][i]), int(ranks["tfidf"][i]), int(ranks["lsa"][i])) for i in order[:top_k]]
