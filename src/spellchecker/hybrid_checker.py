"""Hybrid spellchecker: rules -> edit distance + N-gram + grammaticality reranking -> agreement rules."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from src.corpus.loader import CorpusLoader
from src.morphology.fst import GeorgianFST
from src.spellchecker.levenshtein import damerau_levenshtein, edits1
from src.spellchecker.ngram_model import GeorgianNGramModel
from src.spellchecker.rules import WORD_RE, GeorgianGrammarRuleEngine

MIN_WORD, MIN_WORD_FOR_TWO_EDITS = 5, 8
RERANK_DEPTH = 6
VIOLATION_PENALTY = 3.0


@dataclass
class TokenCorrection:
    """One non-word replaced by its best candidate."""

    original: str
    corrected: str
    edit_distance: int
    candidates: List[str]
    source: str = "levenshtein_ngram"


@dataclass
class SpellcheckResult:
    original_text: str
    corrected_text: str
    rule_violations: List[Dict[str, Any]] = field(default_factory=list)
    spelling_corrections: List[Dict[str, Any]] = field(default_factory=list)
    unknown_words: List[str] = field(default_factory=list)  # left unchanged: valid-looking words outside the lexicon
    perplexity_before: float = 0.0
    perplexity_after: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {**asdict(self), "has_errors": bool(self.rule_violations or self.spelling_corrections)}


class HybridSpellchecker:
    """Rules repair systematic errors; edit distance repairs residual non-words; agreement runs last on clean words."""

    def __init__(self, corpus_loader: Optional[CorpusLoader] = None, fst: Optional[GeorgianFST] = None, rule_engine: Optional[GeorgianGrammarRuleEngine] = None,
                 ngram_model: Optional[GeorgianNGramModel] = None) -> None:
        self.fst = fst or GeorgianFST()
        self.rule_engine = rule_engine or GeorgianGrammarRuleEngine(self.fst)
        self.ngram = ngram_model or GeorgianNGramModel((corpus_loader or CorpusLoader()).load())
        self.vocabulary: Set[str] = set(self.fst.enumerate_forms())
        self._letters = {w: Counter(w) for w in self.vocabulary if len(w) >= MIN_WORD_FOR_TWO_EDITS - 2}

    def candidates(self, word: str) -> List[Tuple[str, int]]:
        """Lexicon forms within one edit, or within two edits for long words with the same first letter."""
        near = [(w, 1) for w in edits1(word) if w in self.vocabulary]
        if near or len(word) < MIN_WORD_FOR_TWO_EDITS:
            return sorted(near)
        letters = Counter(word)
        far = [w for w, c in self._letters.items() if w[0] == word[0] and abs(len(w) - len(word)) <= 2 and sum((letters - c).values()) <= 2 and sum((c - letters).values()) <= 2]
        return sorted((w, 2) for w in far if damerau_levenshtein(word, w) == 2)

    def _best(self, text: str, start: int, word: str, words: List[str], index: int) -> Optional[TokenCorrection]:
        options = self.candidates(word)
        if options and options[0][1] == 2:  # two edits are risky for rare but valid words: demand corpus context
            left, right = words[index - 1] if index else "", words[index + 1] if index + 1 < len(words) else ""
            options = [(c, d) for c, d in options if self.ngram.bigrams[(left, c)] or self.ngram.bigrams[(c, right)]]
        if not options:
            return None
        scored = sorted(((self.ngram.score_candidate_in_context(words, index, c) + 0.5 * (c[0] == word[0]) - 1.75 * d, c, d) for c, d in options), reverse=True)
        reranked = [(s - VIOLATION_PENALTY * self.rule_engine.count_violations(text[:start] + c + text[start + len(word):]), c, d) for s, c, d in scored[:RERANK_DEPTH]]
        _, best, dist = max(reranked)
        if self._loses_predicate(text, start, word, best):
            return None
        return TokenCorrection(word, best, dist, [c for _, c, _ in scored[:RERANK_DEPTH]])

    def _loses_predicate(self, text: str, start: int, word: str, replacement: str) -> bool:
        """Would the change turn the only verb-shaped word of the clause into a noun? Then it is an unknown verb, not a typo."""
        if not any(a.pos == "VERB" for a in self.fst.analyze(word)) or any(a.pos == "VERB" for a in self.fst.analyze(replacement)):
            return False
        left = max(text.rfind(ch, 0, start) for ch in ",.;:!?") + 1
        right = min((i for i in (text.find(ch, start) for ch in ",.;:!?") if i >= 0), default=len(text))
        others = [w for w in WORD_RE.findall(text[left:start] + " " + text[start + len(word):right])]
        return not any(a.pos == "VERB" or a.tags.get("copula") for w in others for a in self.fst.analyze(w))

    def check(self, text: str) -> SpellcheckResult:
        """Correct a text. FAILURE: unknown word without a close candidate -> keep it and list it in unknown_words."""
        fixed, violations = self.rule_engine.apply_orthographic(text)
        corrections: List[TokenCorrection] = []
        unknown: List[str] = []
        pos = 0
        while (m := WORD_RE.search(fixed, pos)) is not None:
            word, pos = m.group(), m.end()
            if self.fst.is_known(word) or len(word) < MIN_WORD:
                continue
            words = [w.group() for w in WORD_RE.finditer(fixed)]
            index = len(WORD_RE.findall(fixed[:m.start()]))
            choice = self._best(fixed, m.start(), word, words, index)
            if choice is None:
                unknown.append(word)
                continue
            corrections.append(choice)
            fixed = fixed[:m.start()] + choice.corrected + fixed[m.end():]
            pos = m.start() + len(choice.corrected)
        fixed, agreement = self.rule_engine.apply_syntactic(fixed)
        return SpellcheckResult(text, fixed, [v.to_dict() for v in violations + agreement], [asdict(c) for c in corrections], unknown,
                                self.ngram.sentence_perplexity(text), self.ngram.sentence_perplexity(fixed))
