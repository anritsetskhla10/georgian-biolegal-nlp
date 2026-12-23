"""Question answering over the corpus (answer spans, joint two-document reasoning, abstention) and claim verification."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np

from src.corpus.loader import DEFAULT_QA_PATH
from src.morphology.fst import GeorgianFST
from src.semantics_ir.propositions import Proposition, PropositionExtractor
from src.semantics_ir.retrieval import HybridRetriever, content_lemmas
from src.syntax.parser import Argument, Clause, ParsedSentence, SentenceParser

# interrogative -> semantic roles that can answer it (in order of preference)
INTERROGATIVE_ROLES: Dict[str, Tuple[str, ...]] = {
    "ვინ": ("Agent", "Experiencer", "Theme"), "ვის": ("Recipient", "Experiencer", "Patient", "Agent"), "ვისი": ("Genitive",), "რა": ("Patient", "Theme", "Content", "Attribute", "Agent"),
    "რამ": ("Agent",), "რას": ("Patient", "Theme"), "რის": ("Without", "Topic", "Cause", "Basis"), "რით": ("Instrument",), "რატომ": ("Cause", "Purpose"), "როდის": ("Time",),
    "სად": ("Location",), "რისთვის": ("Purpose",), "სადაც": ("Location",),
}
# question nouns that only name the answer type, and the deontic force they ask for
DEONTIC_NOUNS = {"ვალდებულება": "oblige", "უფლება": "permit", "შეზღუდვა": "forbid", "აკრძალვა": "forbid", "პასუხისმგებლობა": ""}
GENERIC_LEMMAS = {"მოქმედება", "შედეგი", "შემთხვევა", "ეკისრება", "სამართლებრივი", "ვალდებულება", "უფლება", "შეზღუდვა", "ხდება", "ახდენს", "მოქმედებს", "ვალდებული"}

ANSWERABLE_COVERAGE = 0.5  # minimum IDF-weighted share of the question that the evidence must cover
MULTI_HOP_COVERAGE = 0.8  # a single document above this covers the question alone
MULTI_HOP_GAIN = 0.08  # a second document must add at least this much coverage
LINK_WEIGHT = 0.25  # how strongly a satisfied condition or topical similarity binds two documents
CHAIN_THRESHOLD = 0.7  # share of a rule's condition another document must assert to count as an inference step
SUPPORT_THRESHOLD = 0.35
EVENT_FOCUS = {"მოქმედება", "შედეგი", "ეფექტი"}  # რა შედეგი აჩვენა X-მა? asks for the whole event
CIRCUMSTANCE_ROLES = ("Domain", "Location", "Time", "Without")  # რა შემთხვევაში?


@dataclass
class QAAnswer:
    """Answer span, the evidence sentences and the reasoning steps."""

    question: str
    answer: str
    is_multi_hop: bool
    answerable: bool = True
    evidence: List[str] = field(default_factory=list)
    supporting_ids: List[str] = field(default_factory=list)
    hops: List[Dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VerificationResult:
    """SUPPORTED | CONTRADICTED | INSUFFICIENT_EVIDENCE with the deciding evidence."""

    statement: str
    verdict: str
    evidence_id: Optional[str]
    evidence_text: str
    confidence: float
    explanation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class _Question(NamedTuple):
    lemmas: Tuple[str, ...]  # content lemmas without answer-type nouns
    interrogative: str
    focus: str  # noun modified by the interrogative determiner (რა დოკუმენტები)
    force: str  # deontic force asked for
    predicate: str
    sent: ParsedSentence


class MultiHopQAEngine:
    """Retrieves, reads and combines corpus sentences; never answers without evidence."""

    def __init__(self, retriever: Optional[HybridRetriever] = None, fst: Optional[GeorgianFST] = None, parser: Optional[SentenceParser] = None) -> None:
        self.parser = parser or (retriever.parser if retriever else SentenceParser(fst))
        self.retriever = retriever or HybridRetriever(parser=self.parser)
        self.extractor = PropositionExtractor(self.parser)
        self._docs = {r.id: r for r in self.retriever.records}
        self._index = {r.id: i for i, r in enumerate(self.retriever.records)}
        self._parsed: Dict[str, ParsedSentence] = {r.id: self.parser.parse(r.text) for r in self.retriever.records}
        self._lemmas: Dict[str, FrozenSet[str]] = {i: frozenset(t.lemma for t in s.tokens) for i, s in self._parsed.items()}
        self._facts: List[Tuple[str, Proposition]] = [(r.id, p) for r in self.retriever.records for p in self.extractor.extract(r.text)]

    @staticmethod
    def load_qa_dataset(path: Optional[Path | str] = None) -> Dict[str, Any]:
        """Load the QA development questions."""
        return json.loads(Path(path or DEFAULT_QA_PATH).read_text(encoding="utf-8"))

    # ---------- question analysis ----------

    def _analyse(self, question: str) -> _Question:
        sent = self.parser.parse(question)
        word = next((t for t in sent.tokens if t.form in INTERROGATIVE_ROLES or t.lemma in ("რამდენი", "როგორი", "რომელი")), None)
        focus = ""
        if word is not None and (word.upos == "DET" or word.lemma in ("რამდენი", "რომელი", "როგორი")):
            focus = sent.tokens[word.head - 1].lemma if word.head else ""
        if word is not None and not focus and word.form == "რა":  # რა მოქმედებას, რა შემთხვევაში
            after = next((t for t in sent.tokens[word.id:] if t.upos != "ADJ"), None)
            focus = after.lemma if after is not None and after.upos == "NOUN" else ""
        lemmas = [m for m in content_lemmas(sent) if word is None or m != word.lemma]
        force = next((DEONTIC_NOUNS[t.lemma] for t in sent.tokens if t.lemma in DEONTIC_NOUNS and DEONTIC_NOUNS[t.lemma]), "")
        kept = tuple(m for m in lemmas if m not in GENERIC_LEMMAS) or tuple(lemmas)
        asking = next((c for c in sent.clauses if word is not None and any(t.id == word.id for t in c.tokens)), sent.clauses[-1] if sent.clauses else None)
        return _Question(kept, word.form if word else "", focus, force, asking.lemma if asking else "", sent)

    def _weights(self, lemmas: Sequence[str]) -> Dict[str, float]:
        return {m: self.retriever.idf(m) for m in lemmas}

    def _covered(self, lemma: str, doc: FrozenSet[str]) -> bool:
        return lemma in doc or bool(self.extractor.antonyms.get(lemma, frozenset()) & doc and lemma not in self.retriever.doc_freq)

    def _coverage(self, weights: Dict[str, float], docs: Sequence[str]) -> float:
        total = sum(weights.values())
        union: Set[str] = set().union(*(self._lemmas[d] for d in docs))
        return sum(w for m, w in weights.items() if self._covered(m, frozenset(union))) / total if total else 0.0

    # ---------- reading ----------

    def _span(self, q: _Question, doc_id: str) -> Tuple[str, float]:
        """Best answer phrase in a document and a score for how well its clause matches the question."""
        sent = self._parsed[doc_id]
        best: Tuple[str, float] = ("", 0.0)
        asked = set(q.lemmas)
        for clause in sent.clauses:
            if clause.anchor is None:
                continue
            args = self.parser.arguments(sent, clause).arguments
            words = {t.lemma for t in clause.tokens}
            fit = len(asked & words) / max(1, len(asked)) + (0.6 if clause.lemma == q.predicate else 0.0)
            if q.force:
                span = self._deontic_span(sent, clause, q.force)
                if span and fit + 1.0 > best[1]:
                    best = (span, fit + 1.0)
                continue
            if q.focus in EVENT_FOCUS and clause.lemma != q.predicate:
                if fit + 0.1 > best[1]:
                    best = (self._event_span(sent, asked), fit + 0.1)
                continue
            roles = CIRCUMSTANCE_ROLES if q.focus == "შემთხვევა" else INTERROGATIVE_ROLES.get(q.interrogative, ("Patient", "Theme", "Agent"))
            for rank, role in enumerate(roles):
                for arg in args:
                    text = self._argument_text(arg, role, sent, asked)
                    if text and fit - 0.15 * rank + (0.5 if q.focus and q.focus in text_lemmas(arg) else 0.0) > best[1]:
                        best = (text, fit - 0.15 * rank + (0.5 if q.focus and q.focus in text_lemmas(arg) else 0.0))
        return best

    def _argument_text(self, arg: Argument, role: str, sent: ParsedSentence, asked: Set[str]) -> str:
        """Text of an argument if it can answer for ``role``; phrases already given in the question are not answers."""
        if role == "Genitive":
            nps = [arg.np] if arg.np is not None else []
            while nps:
                np = nps.pop()
                if np.head.lemma in asked and np.genitives:
                    owner = np.genitives[-1]
                    return owner.text()
                nps.extend(np.genitives)
            return ""
        if arg.role != role:
            return ""
        if arg.clause is not None:
            return " ".join(t.form for t in arg.clause.tokens if t.upos != "PUNCT" and t.form != "რომ")
        if arg.np is None or arg.np.head.tags.get("pron_type") == "Rel":
            return ""
        given = {arg.np.head.lemma} | ({arg.np.name.lemma} if arg.np.name else set())
        if given & asked and not arg.np.conjuncts and not (set(m.lemma for m in arg.np.modifiers) | {g.head.lemma for g in arg.np.genitives}) - asked:
            return ""
        return arg.np.text()

    @staticmethod
    def _event_span(sent: ParsedSentence, asked: Set[str]) -> str:
        """Predicate phrase(s) of the sentence without the participant named in the question."""
        named = {t.id for c in sent.clauses for np in c.nps if np.head.lemma in asked or (np.name and np.name.lemma in asked) for t in np.all_tokens()}
        return " ".join(t.form for c in sent.clauses if c.kind in ("main", "conj") for t in c.tokens if t.id not in named and t.upos != "PUNCT")

    @staticmethod
    def _deontic_span(sent: ParsedSentence, clause: Clause, force: str) -> str:
        if clause.modality != force:
            return ""
        content = [c for c in sent.children(clause) if c.kind == "complement"]
        if content:
            tail = [c for c in sent.clauses if c.id >= content[0].id and (c is content[0] or c.kind == "conj")]
            return " ".join(t.form for c in tail for t in c.tokens if t.upos != "PUNCT")
        return " ".join(t.form for t in clause.tokens if t.upos != "PUNCT")

    # ---------- answering ----------

    def _link(self, first: str, second: str) -> float:
        """Bridge strength of two documents: LSA similarity, or how far ``first`` satisfies the condition of ``second``."""
        a, b = self._index[first], self._index[second]
        latent = float(self.retriever.lsa_matrix[a] @ self.retriever.lsa_matrix[b])
        return max(latent, self._satisfies(first, second))

    def _satisfies(self, first: str, second: str) -> float:
        """Share of the content words of the თუ-clause of ``second`` that ``first`` asserts."""
        condition = {t.lemma for c in self._parsed[second].clauses if c.kind == "conditional" for t in c.tokens if t.upos in ("NOUN", "VERB", "ADJ")}
        return len(condition & self._lemmas[first]) / len(condition) if condition else 0.0

    def answer(self, question: str, force_multi_hop: Optional[bool] = None) -> QAAnswer:
        """Answer a question. FAILURE: evidence too weak -> answerable=False and an empty answer."""
        q = self._analyse(question)
        weights = self._weights(q.lemmas)
        hits = self.retriever.search(" ".join(t.form for t in q.sent.tokens), top_k=25)
        if not hits:
            return QAAnswer(question, "", False, answerable=False)
        fusion = {h.doc_id: 1.0 - i / len(hits) for i, h in enumerate(hits)}
        single = []
        for h in hits:
            span, fit = self._span(q, h.doc_id)
            cover = self._coverage(weights, [h.doc_id])
            single.append((cover + 0.15 * fusion[h.doc_id] + 0.25 * min(fit, 2.0), cover, h.doc_id, span))
        single.sort(key=lambda x: (-x[0], x[2]))
        score, cover, best_id, span = single[0]
        ids, total = [best_id], cover
        want_pair = force_multi_hop if force_multi_hop is not None else cover < MULTI_HOP_COVERAGE and len(weights) >= 4
        if want_pair:
            pool = [s[2] for s in single[:14]]
            pairs = []
            for i, a in enumerate(pool):
                for b in pool[i + 1:]:
                    joint = self._coverage(weights, [a, b])
                    gain = joint - max(self._coverage(weights, [a]), self._coverage(weights, [b]))
                    link = max(self._link(a, b), self._link(b, a))
                    chained = max(self._satisfies(a, b), self._satisfies(b, a)) >= CHAIN_THRESHOLD  # modus ponens: fact + rule
                    if gain >= MULTI_HOP_GAIN or (chained and gain > 0) or force_multi_hop:
                        pairs.append((joint + LINK_WEIGHT * link + 0.1 * (fusion[a] + fusion[b]), joint, a, b, link))
            if q.force:  # an obligation/right was asked for: one of the two documents must state it
                pairs = [p for p in pairs if self._span(q, p[2])[0] or self._span(q, p[3])[0]] or pairs
            if pairs:
                _, total, a, b, link = max(pairs, key=lambda p: (p[0], p[2]))
                ids = [a, b] if self._link(a, b) >= self._link(b, a) else [b, a]  # premise first, rule second
        if total < ANSWERABLE_COVERAGE or (len(ids) == 1 and not span and q.interrogative):
            return QAAnswer(question, "", False, answerable=False, confidence=round(total, 4))
        reads = {d: self._span(q, d) for d in ids}
        span = max(reads.values(), key=lambda r: r[1])[0] or self._docs[ids[-1]].text
        hops = [{"hop": n + 1, "doc_id": d, "text": self._docs[d].text, "covers": sorted(m for m in weights if m in self._lemmas[d]), "span": reads[d][0]} for n, d in enumerate(ids)]
        return QAAnswer(question, span, len(ids) > 1, True, [self._docs[d].text for d in ids], ids, hops, round(min(1.0, total), 4))

    # ---------- verification ----------

    def verify_statement(self, statement: str) -> VerificationResult:
        """Check a statement against corpus propositions. FAILURE: nothing comparable -> INSUFFICIENT_EVIDENCE."""
        claims = self.extractor.extract(statement)
        if not claims:
            return VerificationResult(statement, "INSUFFICIENT_EVIDENCE", None, "", 0.0, "The statement contains no recognisable predication.")
        outcomes = []
        for claim in claims:
            ranked = [(strength, verdict, doc_id, fact) for doc_id, fact in self._facts for verdict, strength in (self.extractor.relation(claim, fact),) if strength >= SUPPORT_THRESHOLD]
            if not ranked:
                return VerificationResult(statement, "INSUFFICIENT_EVIDENCE", None, "", 0.0, f"No corpus proposition with predicate '{claim.predicate}' and the same participants.")
            outcomes.append((max(ranked, key=lambda r: (r[0], r[2])), claim))
        (strength, verdict, doc_id, fact), claim = next((o for o in outcomes if o[0][1] == "contradicts"), min(outcomes, key=lambda o: o[0][0]))
        label = "CONTRADICTED" if verdict == "contradicts" else "SUPPORTED"
        sign = {True: "+", False: "¬"}
        explanation = f"claim {claim.force}({sign[claim.positive]}{claim.predicate}) vs {doc_id} {fact.force}({sign[fact.positive]}{fact.predicate})"
        return VerificationResult(statement, label, doc_id, self._docs[doc_id].text, round(float(np.clip(strength, 0.0, 1.0)), 4), explanation)


def text_lemmas(arg: Argument) -> Set[str]:
    """Lemmas inside an argument phrase."""
    return {t.lemma for t in arg.np.all_tokens()} if arg.np is not None else set()
