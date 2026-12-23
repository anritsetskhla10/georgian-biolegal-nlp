"""Statistical Bigram/Trigram Language Model trained on corpus_biolegal.jsonl."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

from src.corpus.loader import CorpusLoader, SentenceRecord

BOS = "<s>"
EOS = "</s>"


class GeorgianNGramModel:
    """Interpolated Unigram + Bigram + Trigram language model with Add-k smoothing."""

    def __init__(
        self,
        records: Optional[List[SentenceRecord]] = None,
        smoothing_k: float = 0.1,
        weights: Tuple[float, float, float] = (0.15, 0.35, 0.50),
    ) -> None:
        self.smoothing_k = smoothing_k
        self.l1, self.l2, self.l3 = weights
        self.unigrams: Counter[str] = Counter()
        self.bigrams: Counter[Tuple[str, str]] = Counter()
        self.trigrams: Counter[Tuple[str, str, str]] = Counter()
        self.total_tokens: int = 0
        self.num_sentences: int = 0  # count of the BOS context
        self.vocab_size: int = 0

        if records is None:
            records = CorpusLoader().load()
        self.train(records)

    @staticmethod
    def tokenize(text: str) -> List[str]:
        return re.findall(r"[ა-ჰa-zA-Z0-9\-]+", text)

    def train(self, records: List[SentenceRecord]) -> None:
        """Estimate n-gram counts from corpus sentences."""
        self.unigrams.clear()
        self.bigrams.clear()
        self.trigrams.clear()
        self.total_tokens = 0
        self.num_sentences = 0

        for rec in records:
            words = [t.form for t in rec.tokens if t.upos != "PUNCT"]
            if not words:
                continue
            self.num_sentences += 1
            padded = [BOS, BOS] + words + [EOS]
            for w in words + [EOS]:
                self.unigrams[w] += 1
                self.total_tokens += 1
            for i in range(1, len(padded)):
                self.bigrams[(padded[i - 1], padded[i])] += 1
            for i in range(2, len(padded)):
                self.trigrams[(padded[i - 2], padded[i - 1], padded[i])] += 1

        self.vocab_size = max(1, len(self.unigrams))

    def prob_unigram(self, word: str) -> float:
        k = self.smoothing_k
        return (self.unigrams[word] + k) / (self.total_tokens + k * self.vocab_size)

    def prob_bigram(self, prev_w: str, word: str) -> float:
        k = self.smoothing_k
        denom = (self.unigrams[prev_w] if prev_w != BOS else self.num_sentences) + k * self.vocab_size
        return (self.bigrams[(prev_w, word)] + k) / max(denom, 1e-9)

    def prob_trigram(self, prev2: str, prev1: str, word: str) -> float:
        k = self.smoothing_k
        denom = self.bigrams[(prev2, prev1)] + k * self.vocab_size
        return (self.trigrams[(prev2, prev1, word)] + k) / max(denom, 1e-9)

    def interpolated_prob(self, prev2: str, prev1: str, word: str) -> float:
        """Compute linearly interpolated trigram probability P(w | prev2, prev1)."""
        p1 = self.prob_unigram(word)
        p2 = self.prob_bigram(prev1, word)
        p3 = self.prob_trigram(prev2, prev1, word)
        return self.l1 * p1 + self.l2 * p2 + self.l3 * p3

    def score_candidate_in_context(
        self,
        tokens: List[str],
        index: int,
        candidate: str,
    ) -> float:
        """Score log-probability of replacing tokens[index] with candidate in full local context."""
        padded = [BOS, BOS] + list(tokens) + [EOS]
        pos = index + 2
        padded[pos] = candidate

        # Evaluate probability over the 3 trigram windows affected by pos
        score = 0.0
        for p in range(pos, min(pos + 3, len(padded))):
            prob = self.interpolated_prob(padded[p - 2], padded[p - 1], padded[p])
            score += math.log(max(prob, 1e-12))
        return score

    def sentence_perplexity(self, text: str) -> float:
        """Compute perplexity of a Georgian sentence under the interpolated trigram model."""
        words = self.tokenize(text)
        if not words:
            return 0.0
        padded = [BOS, BOS] + words + [EOS]
        log_prob = 0.0
        n = len(words) + 1
        for i in range(2, len(padded)):
            p = self.interpolated_prob(padded[i - 2], padded[i - 1], padded[i])
            log_prob += math.log(max(p, 1e-12))
        return round(math.exp(-log_prob / n), 4)

    def stats(self) -> Dict[str, int]:
        return {
            "vocab_size": self.vocab_size,
            "total_tokens": self.total_tokens,
            "unique_bigrams": len(self.bigrams),
            "unique_trigrams": len(self.trigrams),
        }
