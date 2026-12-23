"""Pure-Python algorithmic NLP evaluation metrics: P/R/F1, ROUGE-1/L, BLEU, chrF, WER, CER."""

from __future__ import annotations

import math
import re
from collections import Counter
from difflib import SequenceMatcher
from typing import Dict, Iterable, List, Sequence, Tuple


def _tokenize_words(text: str) -> List[str]:
    return re.findall(r"[ა-ჰa-zA-Z0-9]+", text.lower())


def precision_recall_f1(tp: int, fp: int, fn: int) -> Dict[str, float]:
    """Compute Precision, Recall, and F1-score from contingency counts."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def token_set_prf1(predicted: Iterable[str], reference: Iterable[str]) -> Dict[str, float]:
    """Compute token-overlap Precision, Recall, and F1 between predicted and reference sets."""
    pred_set = set(predicted)
    ref_set = set(reference)
    tp = len(pred_set & ref_set)
    fp = len(pred_set - ref_set)
    fn = len(ref_set - pred_set)
    return precision_recall_f1(tp, fp, fn)


def rouge_1(hypothesis: str, reference: str) -> Dict[str, float]:
    """Compute ROUGE-1 (unigram overlap Precision, Recall, F1)."""
    hyp_toks = _tokenize_words(hypothesis)
    ref_toks = _tokenize_words(reference)
    if not hyp_toks or not ref_toks:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    hyp_c = Counter(hyp_toks)
    ref_c = Counter(ref_toks)
    overlap = sum((hyp_c & ref_c).values())
    p = overlap / len(hyp_toks)
    r = overlap / len(ref_toks)
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}


def _lcs_length(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    m, n = len(seq_a), len(seq_b)
    if m == 0 or n == 0:
        return 0
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        ai = seq_a[i - 1]
        for j in range(1, n + 1):
            if ai == seq_b[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    return prev[n]


def rouge_l(hypothesis: str, reference: str) -> Dict[str, float]:
    """Compute ROUGE-L (Longest Common Subsequence Precision, Recall, F1)."""
    hyp_toks = _tokenize_words(hypothesis)
    ref_toks = _tokenize_words(reference)
    if not hyp_toks or not ref_toks:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    lcs = _lcs_length(hyp_toks, ref_toks)
    p = lcs / len(hyp_toks)
    r = lcs / len(ref_toks)
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}


def _ngrams(seq: Sequence[str], n: int) -> Counter[Tuple[str, ...]]:
    if len(seq) < n:
        return Counter()
    return Counter(tuple(seq[i : i + n]) for i in range(len(seq) - n + 1))


def bleu_score(hypothesis: str, reference: str, max_n: int = 4, smooth: bool = True) -> float:
    """Compute sentence/corpus BLEU score with brevity penalty and optional add-1 smoothing."""
    hyp = _tokenize_words(hypothesis)
    ref = _tokenize_words(reference)
    if not hyp or not ref:
        return 0.0

    bp = 1.0 if len(hyp) > len(ref) else math.exp(1.0 - len(ref) / len(hyp))
    eff_n = min(max_n, len(hyp), len(ref))
    if eff_n == 0:
        return 0.0

    log_prec_sum = 0.0
    for n in range(1, eff_n + 1):
        hyp_ng = _ngrams(hyp, n)
        ref_ng = _ngrams(ref, n)
        clipped = sum(min(cnt, ref_ng[ng]) for ng, cnt in hyp_ng.items())
        total = sum(hyp_ng.values())
        if smooth:
            prec = (clipped + 1.0) / (total + 1.0) if n > 1 else (clipped / total if total else 0.0)
            if prec == 0.0:
                prec = 1.0 / (total + 1.0)
        else:
            if clipped == 0 or total == 0:
                return 0.0
            prec = clipped / total
        log_prec_sum += math.log(prec) / eff_n

    return round(bp * math.exp(log_prec_sum), 4)


def chrf_score(hypothesis: str, reference: str, max_n: int = 6, beta: float = 2.0) -> float:
    """Compute character n-gram F-score (chrF, Popovic 2015) over n=1..max_n."""
    hyp_chars = list(re.sub(r"\s+", " ", hypothesis.strip().lower()))
    ref_chars = list(re.sub(r"\s+", " ", reference.strip().lower()))
    if not hyp_chars or not ref_chars:
        return 0.0

    prec_sum = 0.0
    rec_sum = 0.0
    eff_n = min(max_n, len(hyp_chars), len(ref_chars))
    for n in range(1, eff_n + 1):
        h_ng = _ngrams(hyp_chars, n)
        r_ng = _ngrams(ref_chars, n)
        overlap = sum((h_ng & r_ng).values())
        h_tot = sum(h_ng.values())
        r_tot = sum(r_ng.values())
        prec_sum += overlap / h_tot if h_tot else 0.0
        rec_sum += overlap / r_tot if r_tot else 0.0

    avg_p = prec_sum / eff_n
    avg_r = rec_sum / eff_n
    beta_sq = beta * beta
    if avg_p + avg_r == 0.0:
        return 0.0
    score = (1.0 + beta_sq) * avg_p * avg_r / (beta_sq * avg_p + avg_r)
    return round(score, 4)


def _sequence_edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            temp = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[n]


def wer(hypothesis: str, reference: str) -> float:
    """Compute Word Error Rate (WER = edit_distance(words) / len(ref_words))."""
    hyp_w = _tokenize_words(hypothesis)
    ref_w = _tokenize_words(reference)
    if not ref_w:
        return 0.0 if not hyp_w else 1.0
    return round(_sequence_edit_distance(hyp_w, ref_w) / len(ref_w), 4)


def cer(hypothesis: str, reference: str) -> float:
    """Compute Character Error Rate (CER = edit_distance(chars) / len(ref_chars))."""
    hyp_c = list(re.sub(r"\s+", "", hypothesis.strip().lower()))
    ref_c = list(re.sub(r"\s+", "", reference.strip().lower()))
    if not ref_c:
        return 0.0 if not hyp_c else 1.0
    return round(_sequence_edit_distance(hyp_c, ref_c) / len(ref_c), 4)


def corpus_bleu(hypotheses: Sequence[str], references: Sequence[str], max_n: int = 4) -> float:
    """Corpus-level BLEU-4 (Papineni et al. 2002): n-gram counts are pooled over all sentences, no smoothing."""
    if len(hypotheses) != len(references):
        raise ValueError("Hypotheses and references differ in length.")
    clipped, totals = [0] * max_n, [0] * max_n
    hyp_len = ref_len = 0
    for hyp_text, ref_text in zip(hypotheses, references):
        hyp, ref = _tokenize_words(hyp_text), _tokenize_words(ref_text)
        hyp_len += len(hyp)
        ref_len += len(ref)
        for n in range(1, max_n + 1):
            h, r = _ngrams(hyp, n), _ngrams(ref, n)
            clipped[n - 1] += sum((h & r).values())
            totals[n - 1] += sum(h.values())
    if not hyp_len or min(clipped) == 0:
        return 0.0
    brevity = 1.0 if hyp_len > ref_len else math.exp(1.0 - ref_len / hyp_len)
    return round(brevity * math.exp(sum(math.log(c / t) for c, t in zip(clipped, totals)) / max_n), 4)


def exact_match(prediction: str, gold: str) -> float:
    """1.0 if the answers are identical after lower-casing and removing punctuation."""
    return float(_tokenize_words(prediction) == _tokenize_words(gold))


def token_f1(prediction: str, gold: str) -> float:
    """SQuAD token F1; two empty answers (abstention on an unanswerable question) score 1."""
    p, g = Counter(_tokenize_words(prediction)), Counter(_tokenize_words(gold))
    if not p or not g:
        return float(not p and not g)
    common = sum((p & g).values())
    return round(2.0 * common / (sum(p.values()) + sum(g.values())), 4)


def macro_f1(predicted: Sequence[str], gold: Sequence[str]) -> float:
    """Unweighted mean of the per-class F1 over the classes present in the gold labels."""
    scores = []
    for label in sorted(set(gold)):
        tp = sum(p == g == label for p, g in zip(predicted, gold))
        scores.append(precision_recall_f1(tp, sum(p == label for p in predicted) - tp, sum(g == label for g in gold) - tp)["f1"])
    return round(sum(scores) / len(scores), 4) if scores else 0.0


def edit_set(source: str, target: str) -> set[Tuple[int, int, str]]:
    """Word-level edits turning ``source`` into ``target`` as (start, end, replacement)."""
    a, b = re.findall(r"\w+|[^\w\s]", source), re.findall(r"\w+|[^\w\s]", target)
    return {(i1, i2, " ".join(b[j1:j2])) for tag, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if tag != "equal"}
