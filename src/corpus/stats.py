"""Corpus descriptive statistics: tokens, lemmas, POS, cases, and genres."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional

from .loader import CorpusLoader, SentenceRecord


def compute_corpus_stats(records: Optional[List[SentenceRecord]] = None) -> Dict[str, Any]:
    """Compute comprehensive linguistic statistics over the biolegal corpus."""
    if records is None:
        records = CorpusLoader().load()

    genre_counts: Counter[str] = Counter()
    genre_tokens: Counter[str] = Counter()
    pos_counts: Counter[str] = Counter()
    case_counts: Counter[str] = Counter()
    screeve_counts: Counter[str] = Counter()
    forms: List[str] = []
    lemmas: List[str] = []
    word_forms: List[str] = []

    for rec in records:
        genre_counts[rec.genre] += 1
        for tok in rec.tokens:
            forms.append(tok.form)
            pos_counts[tok.upos] += 1
            genre_tokens[rec.genre] += 1
            if tok.upos != "PUNCT":
                word_forms.append(tok.form)
                lemmas.append(tok.lemma)
            if "case" in tok.feats:
                case_counts[tok.feats["case"]] += 1
            if "screeve" in tok.feats:
                screeve_counts[tok.feats["screeve"]] += 1

    total_sentences = len(records)
    total_tokens = len(forms)
    total_words = len(word_forms)
    unique_forms = len(set(word_forms))
    unique_lemmas = len(set(lemmas))
    ttr = round(unique_forms / total_words, 4) if total_words else 0.0
    lemma_ttr = round(unique_lemmas / total_words, 4) if total_words else 0.0
    avg_sentence_len = round(total_tokens / total_sentences, 2) if total_sentences else 0.0

    genre_breakdown = {
        g: {
            "sentences": genre_counts[g],
            "tokens": genre_tokens[g],
            "avg_tokens_per_sentence": round(genre_tokens[g] / genre_counts[g], 2) if genre_counts[g] else 0.0,
            "share_percent": round(100.0 * genre_counts[g] / total_sentences, 2) if total_sentences else 0.0,
        }
        for g in sorted(genre_counts)
    }

    top_lemmas = Counter(lemmas).most_common(15)

    return {
        "total_sentences": total_sentences,
        "total_tokens": total_tokens,
        "total_word_tokens": total_words,
        "unique_word_forms": unique_forms,
        "unique_lemmas": unique_lemmas,
        "type_token_ratio": ttr,
        "lemma_type_token_ratio": lemma_ttr,
        "avg_tokens_per_sentence": avg_sentence_len,
        "genre_distribution": genre_breakdown,
        "pos_distribution": dict(pos_counts.most_common()),
        "case_distribution": dict(case_counts.most_common()),
        "screeve_distribution": dict(screeve_counts.most_common()),
        "top_lemmas": [{"lemma": lem, "count": cnt} for lem, cnt in top_lemmas],
    }
