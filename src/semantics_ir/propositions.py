"""Normalised propositions (predicate, roles, polarity, deontic force) and their logical comparison."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, List, NamedTuple, Optional, Tuple

from src.syntax.parser import LEGAL_SOURCES, Argument, Clause, NounPhrase, ParsedSentence, SentenceParser

# semantic roles -> comparison slots; an inverted or passive clause fills the same slot as its active counterpart
SLOTS = {"Agent": "actor", "Experiencer": "actor", "Patient": "undergoer", "Theme": "undergoer", "Recipient": "recipient", "Without": "without", "Instrument": "instrument",
         "Location": "location", "Domain": "location", "Cause": "cause", "Time": "time", "Purpose": "purpose", "Beneficiary": "recipient", "Topic": "topic", "Attribute": "attribute"}
CORE_SLOTS = ("actor", "undergoer", "recipient", "attribute")


class Entity(NamedTuple):
    """A participant: alternative head lemmas (common noun, proper name) and restricting lemmas."""

    heads: FrozenSet[str]
    mods: FrozenSet[str]
    text: str


@dataclass(frozen=True)
class Proposition:
    """One atomic statement. force: fact | oblige | permit; ``positive`` is the polarity under that force."""

    predicate: str
    force: str
    positive: bool
    slots: Dict[str, Tuple[Entity, ...]]
    generic: bool  # law-like statement (present tense or norm) as opposed to a reported event
    text: str
    conditional: bool = False
    lemmas: FrozenSet[str] = field(default_factory=frozenset)


def entity(np: NounPhrase) -> Entity:
    """Signature of one noun phrase (conjuncts are separate entities)."""
    heads = {np.head.lemma} | ({np.name.lemma} if np.name else set())
    mods = {m.lemma for m in np.modifiers if m.upos in ("ADJ", "NUM", "NOUN")}
    for g in np.genitives:
        sub = entity(g)
        mods |= sub.heads | sub.mods
    return Entity(frozenset(heads), frozenset(mods), np.text())


def _entities(np: NounPhrase) -> Tuple[Entity, ...]:
    return tuple(entity(p) for p in (np, *np.conjuncts))


class PropositionExtractor:
    """Turns a parsed sentence into propositions; deontic matrix predicates become the force of their complement."""

    def __init__(self, parser: SentenceParser) -> None:
        self.parser = parser
        self._verb_lemmas = {e["lemma"] for pos, e in parser.fst.entries.values() if pos == "VERB"}
        self.antonyms: Dict[str, FrozenSet[str]] = {}
        for a, b in parser.fst.lexicon.get("antonyms", []):
            self.antonyms[a] = self.antonyms.get(a, frozenset()) | {b}
            self.antonyms[b] = self.antonyms.get(b, frozenset()) | {a}

    def extract(self, text: str) -> List[Proposition]:
        """All propositions of one sentence."""
        sent = self.parser.parse(text)
        out: List[Proposition] = []
        for clause in sent.clauses:
            if clause.anchor is None:
                continue
            prop = self._from_clause(sent, clause)
            if prop is not None:
                out.append(prop)
        return out

    @staticmethod
    def _force(modality: str, negated: bool) -> Tuple[str, bool]:
        """forbid(p) = oblige(not p); not permitted(p) = oblige(not p); not obliged(p) = permit(not p)."""
        if modality == "forbid":
            return ("permit", True) if negated else ("oblige", False)
        if modality == "permit":
            return ("oblige", False) if negated else ("permit", True)
        if modality == "oblige":
            return ("permit", False) if negated else ("oblige", True)
        return "fact", not negated

    def _from_clause(self, sent: ParsedSentence, clause: Clause) -> Optional[Proposition]:
        if sent.norm_content(clause) is not None:
            return None  # the complement carries the content and inherits this clause's force
        structure = self.parser.arguments(sent, clause)
        args = structure.arguments
        force, positive = self._force(clause.modality, clause.negated)
        matrix = next((c for c in sent.clauses if c.id == clause.parent), None)
        if matrix is not None and matrix.kind == "complement" and clause.kind == "conj" and clause.verb is not None and clause.verb.tags.get("screeve") == "Optative":
            matrix = next((c for c in sent.clauses if c.id == matrix.parent), None)  # ვალდებულია დაიცვას და არ გაამჟღავნოს
        if matrix is not None and matrix.modality and clause.verb is not None and clause.verb.tags.get("screeve") in ("Optative", "Pluperfect"):
            force, positive = self._force(matrix.modality, matrix.negated)
            positive = positive != clause.negated
            args = args + [a for a in self.parser.arguments(sent, matrix).arguments if a.role in ("Without", "Time", "Location")]
        predicate = clause.lemma
        slots: Dict[str, Tuple[Entity, ...]] = {}
        if any(a.np is not None and a.np.quantifier == "არცერთი" for a in args):
            positive = False  # negative concord: არცერთი … არ …
        nominal = next((a for a in args if a.np is not None and a.role in ("Theme", "Patient") and a.relation in ("subj", "obj")), None)
        deontic_nominal = clause.modality in ("forbid", "permit", "oblige") and clause.light is None and clause.modal is None and nominal is not None and nominal.np is not None
        if deontic_nominal and nominal is not None and nominal.np is not None:  # ეკრძალება დანიშვნა, დაუშვებელია ჩარევა
            predicate = nominal.np.head.lemma
            objects = nominal.np.genitives
            if objects:
                slots["undergoer"] = _entities(objects[-1])
            args = [a for a in args if a is not nominal and not (a.role == "Agent" and a.np is not None and a.np.head.lemma in LEGAL_SOURCES)]
            if nominal.np.modifiers:
                slots["manner"] = (Entity(frozenset(m.lemma for m in nominal.np.modifiers), frozenset(), nominal.np.text()),)
        if clause.predicate is not None and clause.verb is not None and clause.verb.tags.get("valency") == "cop" and clause.predicate.upos == "NOUN":
            predicate = "ყოფნა"
        for a in args:
            slot = SLOTS.get(a.role)
            if a.np is None or slot is None or self._is_relative(a):
                if a.np is not None and self._is_relative(a) and clause.antecedent is not None and slot:
                    slots[slot] = _entities(clause.antecedent)
                continue
            slots[slot] = slots.get(slot, ()) + _entities(a.np)
        screeve = clause.verb.tags.get("screeve", "Present") if clause.verb is not None else "Present"
        generic = force != "fact" or screeve in ("Present", "Future", "Optative")
        text = " ".join(t.form for t in clause.tokens if t.upos != "PUNCT")
        return Proposition(predicate, force, positive, slots, generic, text, clause.kind in ("conditional", "temporal"), frozenset(t.lemma for t in clause.tokens))

    @staticmethod
    def _is_relative(a: Argument) -> bool:
        return a.np is not None and a.np.head.tags.get("pron_type") == "Rel"

    # ---------- comparison ----------

    def relation(self, claim: Proposition, fact: Proposition) -> Tuple[str, float]:
        """('entails' | 'contradicts' | 'unrelated', strength) of ``fact`` with respect to ``claim``."""
        same = claim.predicate == fact.predicate
        opposite = fact.predicate in self.antonyms.get(claim.predicate, frozenset())
        if not same and not opposite:
            return "unrelated", 0.0
        if fact.conditional and not claim.conditional:
            return "unrelated", 0.0
        strength = 1.0
        shared_core = 0
        for slot, entities in claim.slots.items():
            if slot == "time":
                continue
            known = fact.slots.get(slot, ())
            for e in entities:
                match = self._match(e, known, fact.generic)
                if match is None:
                    return "unrelated", 0.0
                strength *= match
                shared_core += slot in CORE_SLOTS or slot in ("without", "manner")
        if not shared_core:
            return "unrelated", 0.0
        if fact.slots.get("without") and not claim.slots.get("without"):
            return "unrelated", 0.0  # the fact holds only under a condition the claim does not mention
        if "undergoer" in fact.slots and "undergoer" not in claim.slots and claim.force == "fact":
            strength *= 0.7
        fact_positive = fact.positive if same else not fact.positive
        verdict = self._judge(claim, fact, fact_positive)
        return (verdict, strength) if verdict != "unrelated" else ("unrelated", 0.0)

    @staticmethod
    def _match(claim: Entity, known: Iterable[Entity], generic: bool) -> Optional[float]:
        """How well some known participant licenses the claimed one (None = not at all)."""
        best: Optional[float] = None
        for k in known:
            if not claim.heads & k.heads and not (claim.heads & k.mods and len(claim.heads) == 1 and not claim.mods):
                continue
            extra_claim, extra_fact = claim.mods - k.mods, k.mods - claim.mods
            if extra_claim and not generic:
                continue  # a reported event about X does not establish anything about "new X"
            score = (0.6 if extra_claim else 1.0) * (0.9 ** min(len(extra_fact), 3)) * (1.0 if claim.heads & k.heads else 0.6)
            best = score if best is None else max(best, score)
        return best

    @staticmethod
    def _judge(claim: Proposition, fact: Proposition, fact_positive: bool) -> str:
        c, f = claim.force, fact.force
        if c == f:
            if claim.positive == fact_positive:
                return "entails"
            return "contradicts" if c != "permit" else "unrelated"  # permit(p) and permit(not p) are compatible
        pair = {c, f}
        if pair == {"oblige", "permit"}:
            if claim.positive != fact_positive:
                return "contradicts"  # O(p) vs P(not p)
            return "entails" if f == "oblige" else "unrelated"  # O(p) -> P(p), not conversely
        if "fact" in pair:  # descriptive present in statutes has normative reading (არ ტარდება … გარეშე)
            if claim.positive != fact_positive:
                return "contradicts" if (claim.generic and fact.generic) else "unrelated"
            return "entails" if c == "oblige" and not claim.positive and f == "fact" and fact.generic else "unrelated"
        return "unrelated"
