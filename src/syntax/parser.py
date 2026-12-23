"""Rule-based Georgian syntactic parser: disambiguation, NP chunking, clause splitting, case-frame arguments.

Word order is never consulted to decide who did what: grammatical relations come from case x valency x series.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

from src.morphology.fst import FSTAnalysis, GeorgianFST

TOKEN_RE = re.compile(r"[ა-ჰ]+(?:-[ა-ჰ]+)*|[A-Za-z]+|\d+(?:[.,]\d+)*|[^\w\s]")

SUBORDINATORS = {"თუ": "conditional", "რომ": "complement", "როდესაც": "temporal", "როცა": "temporal", "რადგან": "causal", "სანამ": "temporal"}
COORDINATORS = {"და", "ან", "მაგრამ", "ხოლო", "თუმცა"}
MODALS = {"უნდა": "oblige", "შეიძლება": "permit"}
UNIVERSAL_WORDS = {"ყველა", "თითოეული", "ნებისმიერი", "ყოველგვარი"}
TIME_NOUNS = {"დრო", "დღე", "ღამე", "წელი", "საათი", "ვადა", "ეტაპი"}
EXTENT_NOUNS = {"პროცენტი", "მილიმეტრი"}

# (noun lemma, verb lemma) -> (predicate, base/past/participle, deontic meaning of the light-verb construction)
LIGHT_VERBS: Dict[Tuple[str, str], Tuple[str, str, str]] = {
    ("ხელი", "ხელმოწერა"): ("ხელმოწერა", "sign/signed/signed", ""),
    ("უარი", "თქმა"): ("უარის თქმა", "refuse/refused/refused", ""),
    ("უფლება", "ქონა"): ("უფლების ქონა", "have the right/had the right/had the right", "permit"),
    ("ვალდებულება", "ქონა"): ("ვალდებულების ქონა", "have the obligation/had the obligation/had the obligation", "oblige"),
}
PREDICATE_MODALITY = {"ვალდებული": "oblige", "სავალდებულო": "oblige", "აკრძალული": "forbid", "დაუშვებელი": "forbid", "დასაშვები": "permit",
                      "ნებადართული": "permit", "უფლებამოსილი": "permit", "შესაძლებელი": "permit"}
# deontic only when they govern an optative clause: აუცილებელია დაიცვას, კანონი მოითხოვს, რომ დაიცვას; but თანხმობა აუცილებელია is a property
CONTENT_MODALITY = {"აუცილებელი": "oblige", "საჭირო": "oblige", "მოთხოვნა": "oblige"}
LEGAL_SOURCES = {"კანონი", "კოდექსი", "კონსტიტუცია", "კონვენცია", "რეგულაცია", "წესი", "პროტოკოლი", "ხელშეკრულება"}  # their demands bind; a patient's do not
OBJECT_CONTROL_VERBS = {"დავალდებულება", "მოთხოვნა", "აკრძალვა", "რჩევა"}  # the subject is the source, the object is the one who should act

# (valency class, series) -> {grammatical relation: case}. Series III and "indirect" verbs invert the subject.
CASE_FRAMES: Dict[Tuple[str, str], Dict[str, str]] = {
    ("tr", "I"): {"subj": "Nom", "obj": "Dat", "iobj": "Dat"}, ("tr", "II"): {"subj": "Erg", "obj": "Nom", "iobj": "Dat"}, ("tr", "III"): {"subj": "Dat", "obj": "Nom"},
    ("unerg", "I"): {"subj": "Nom", "iobj": "Dat"}, ("unerg", "II"): {"subj": "Erg", "iobj": "Dat"}, ("unerg", "III"): {"subj": "Dat"},
    ("unacc", "I"): {"subj": "Nom", "iobj": "Dat"}, ("unacc", "II"): {"subj": "Nom", "iobj": "Dat"}, ("unacc", "III"): {"subj": "Nom", "iobj": "Dat"},
    ("indir", "I"): {"subj": "Dat", "obj": "Nom"}, ("indir", "II"): {"subj": "Dat", "obj": "Nom"}, ("indir", "III"): {"subj": "Dat", "obj": "Nom"},
}


def case_frame(valency: str, series: str) -> Dict[str, str]:
    """Case frame of a verb; ditransitives share the transitive frame, unknown verbs are treated as transitive."""
    group = {"ditr": "tr", "unknown": "tr"}.get(valency, valency)
    return CASE_FRAMES.get((group, series), {"subj": "Nom", "obj": "Nom"})


@dataclass
class Token:
    """One token with its chosen analysis and dependency attachment (ids are 1-based, head 0 = root)."""

    id: int
    form: str
    analysis: Optional[FSTAnalysis] = None
    alternatives: List[FSTAnalysis] = field(default_factory=list)
    head: int = 0
    deprel: str = "dep"

    @property
    def upos(self) -> str:
        return self.analysis.pos if self.analysis else ("NUM" if self.form[0].isdigit() else ("X" if self.form.isalpha() else "PUNCT"))

    @property
    def lemma(self) -> str:
        return self.analysis.lemma if self.analysis else self.form

    @property
    def tags(self) -> Dict[str, str]:
        return self.analysis.tags if self.analysis else {}


@dataclass
class NounPhrase:
    """A nominal chunk: head noun, agreeing modifiers, genitive dependents, adposition, coordinated phrases."""

    head: Token
    modifiers: List[Token] = field(default_factory=list)
    genitives: List["NounPhrase"] = field(default_factory=list)
    conjuncts: List["NounPhrase"] = field(default_factory=list)
    adposition: Optional[Token] = None
    coordinator: Optional[Token] = None
    links: List[Token] = field(default_factory=list)  # coordinators between modifiers (სრული და გასაგები)
    name: Optional[Token] = None  # apposed proper name (ვაქცინამ ვიროგარდმა)

    @property
    def case(self) -> str:
        return self.head.tags.get("case", "")

    @property
    def number(self) -> str:
        return self.head.tags.get("number", "Sing")

    @property
    def postposition(self) -> str:
        """Governing adposition: a separate word (გარეშე) or an enclitic (-ში)."""
        return self.adposition.lemma if self.adposition else self.head.tags.get("postposition", "")

    @property
    def quantifier(self) -> str:
        return next((m.lemma for m in self.modifiers if m.upos == "DET"), "")

    @property
    def animacy(self) -> str:
        entry = self.head.analysis.entry if self.head.analysis else {}
        return "animate" if self.head.upos == "PRON" and self.head.tags.get("person") in ("1", "2") else entry.get("animacy", "unknown")

    @property
    def is_bare(self) -> bool:
        return not self.postposition

    def all_tokens(self) -> List[Token]:
        out = [self.head, *self.modifiers, *self.links] + ([self.name] if self.name else []) + ([self.adposition] if self.adposition else []) + ([self.coordinator] if self.coordinator else [])
        for sub in (*self.genitives, *self.conjuncts):
            out.extend(sub.all_tokens())
        return sorted(out, key=lambda t: t.id)

    def text(self) -> str:
        toks = self.all_tokens()
        return " ".join(t.form for t in toks).replace(" ,", ",")


@dataclass
class Clause:
    """One finite (or copular) predication."""

    id: int
    kind: str  # main | conj | conditional | temporal | causal | complement | relative
    verb: Optional[Token] = None
    predicate: Optional[Token] = None  # copular adjective/noun or the noun of a light-verb construction
    nps: List[NounPhrase] = field(default_factory=list)
    adverbs: List[Token] = field(default_factory=list)
    marker: Optional[Token] = None
    relative: Optional[NounPhrase] = None
    antecedent: Optional[NounPhrase] = None
    modal: Optional[Token] = None
    negation: Optional[Token] = None
    parent: Optional[int] = None
    shared_subject: Optional[NounPhrase] = None
    shared_person: str = ""
    tokens: List[Token] = field(default_factory=list)
    question: bool = False
    light: Optional[Tuple[str, str, str]] = None
    content_id: Optional[int] = None  # the clause that says what this norm obliges or permits
    content_force: str = ""

    @property
    def anchor(self) -> Optional[Token]:
        """Syntactic head of the clause."""
        if self.verb and self.verb.lemma == "ყოფნა" and self.predicate is not None and self.verb.tags.get("valency") == "cop":
            return self.predicate
        return self.verb or self.predicate

    @property
    def lemma(self) -> str:
        if self.light:
            return self.light[0]
        return self.anchor.lemma if self.anchor else ""

    @property
    def negated(self) -> bool:
        return self.negation is not None

    @property
    def modality(self) -> str:
        """Deontic force expressed by this clause: oblige | permit | forbid | ''."""
        if self.content_force:
            return self.content_force
        if self.modal:
            return MODALS[self.modal.lemma if self.modal.lemma in MODALS else self.modal.form]
        if self.light:
            return self.light[2]
        if self.anchor is None:
            return ""
        if self.anchor.upos in ("ADJ", "NOUN"):
            return PREDICATE_MODALITY.get(self.anchor.lemma, "")
        if self.anchor.lemma == "აკრძალვა":
            return "forbid"
        return self.anchor.analysis.entry.get("deontic", "") if self.anchor.analysis else ""

    @property
    def is_optative(self) -> bool:
        return self.verb is not None and self.verb.tags.get("screeve") in ("Optative", "Pluperfect") and self.modal is None


@dataclass
class ParsedSentence:
    text: str
    tokens: List[Token]
    clauses: List[Clause]
    vocatives: List[NounPhrase] = field(default_factory=list)

    def children(self, clause: Clause, kind: Optional[str] = None) -> List[Clause]:
        return [c for c in self.clauses if c.parent == clause.id and (kind is None or c.kind == kind)]

    def norm_content(self, clause: Clause) -> Optional[Clause]:
        """What a deontic clause obliges or permits: ვალდებულია [დაიცვას …], სავალდებულოა, [რომ კომიტეტმა დაამტკიცოს …]."""
        return next((c for c in self.clauses if c.id == clause.content_id), None)


@dataclass
class Argument:
    """A semantic argument. ``np`` is None for pro-dropped participants recovered from verb agreement."""

    role: str
    relation: str
    np: Optional[NounPhrase]
    person: str = "3Sing"
    clause: Optional[Clause] = None  # clausal arguments

    def text(self) -> str:
        return self.np.text() if self.np else PRONOUNS.get(self.person, "")


PRONOUNS = {"1Sing": "მე", "2Sing": "შენ", "1Plur": "ჩვენ", "2Plur": "თქვენ", "3Sing": "ის", "3Plur": "ისინი"}


@dataclass
class ArgumentStructure:
    predicate: str
    arguments: List[Argument]
    missing: List[str] = field(default_factory=list)  # relations required by the frame but not realised
    unlicensed: List[NounPhrase] = field(default_factory=list)  # bare-case NPs the frame does not accept

    def get(self, role: str) -> Optional[Argument]:
        return next((a for a in self.arguments if a.role == role), None)

    def relation(self, relation: str) -> Optional[Argument]:
        return next((a for a in self.arguments if a.relation == relation), None)


class _Item(NamedTuple):
    kind: str  # NP VERB PRED MODAL NEG ADV SUB REL CC COMMA STOP PART
    token: Token
    np: Optional[NounPhrase] = None


class SentenceParser:
    """Parses one Georgian sentence at a time; stateless apart from the shared FST."""

    def __init__(self, fst: Optional[GeorgianFST] = None) -> None:
        self.fst = fst or GeorgianFST()
        self.collocations: Set[Tuple[str, str]] = set()
        for phrase in self.fst.lexicon.get("collocations", {}):
            first, second = phrase.split()
            gen = next((a.lemma for a in self.fst.analyze(first) if a.tags.get("case") == "Gen" and a.pos in ("NOUN", "PROPN")), None)
            if gen:
                self.collocations.add((gen, second))

    # ---------- 1. tokens and local disambiguation ----------

    def tokenize(self, text: str) -> List[Token]:
        tokens = []
        for i, m in enumerate(TOKEN_RE.finditer(text), start=1):
            form = m.group()
            analyses = self.fst.analyze(form) if re.match(r"[ა-ჰ]", form) else []
            tokens.append(Token(i, form, analyses[0] if analyses else None, analyses))
        return tokens

    def _disambiguate(self, tokens: List[Token]) -> None:
        """Constraint rules that need only the immediate context (POS choice; case of modifiers is settled in chunking)."""
        for i in range(len(tokens) - 2):
            if [t.form for t in tokens[i:i + 3]] == ["რა", "თქმა", "უნდა"]:  # idiom "of course"
                for t in tokens[i:i + 3]:
                    t.analysis = FSTAnalysis(t.form, t.form, t.form, "PART", english_gloss="", entry={"lemma": t.form, "en": ""})
                    t.alternatives = [t.analysis]
        for i, tok in enumerate(tokens):
            if tok.upos == "PART" and tok.alternatives and not tok.alternatives[0].english_gloss:
                continue
            if len(tok.alternatives) < 2 and tok.form != "რა":
                continue
            alts = tok.alternatives
            prev = tokens[i - 1] if i else None
            nxt = tokens[i + 1] if i + 1 < len(tokens) else None
            tags_next = nxt.alternatives if nxt else []
            pos = {a.pos for a in alts}
            pick = None
            if tok.form in ("ჩვენ", "თქვენ"):  # pronoun, or the dative of the possessive before a dative noun
                dative = any(a.tags.get("case") == "Dat" and a.pos == "NOUN" for a in tags_next)
                tok.analysis = next((a for a in alts if (a.pos == "DET") == dative), alts[0])
                continue
            if tok.form == "რა" and any(a.pos in ("NOUN", "ADJ") and a.tags.get("case") == "Nom" for a in tags_next):
                base = alts[0]  # interrogative determiner: რა დოკუმენტები
                tok.analysis = FSTAnalysis(tok.form, base.stem, "რა", "DET", [], {"case": "Nom", "pron_type": "Int"}, base.state_path, "what", "lexicon", base.entry)
                tok.alternatives = [tok.analysis]
                continue
            if {"NOUN", "VERB"} <= pos:
                pick = next((a for a in alts if (a.pos == "VERB") == (not self._has_other_verb(tokens, i))), None)
                tok.analysis = pick or alts[0]
                continue
            if "ADP" in pos and len(pos) > 1:  # adposition only after a genitive/dative/nominative nominal: კვლევის დროს vs ნებისმიერ დროს
                governed = prev and any(a.tags.get("case") == "Gen" and a.pos in ("NOUN", "PROPN", "PRON") for a in prev.alternatives)
                pick = next((a for a in alts if (a.pos == "ADP") == bool(governed)), None)
            elif "ADJ" in pos and ("ADV" in pos or "NOUN" in pos):  # modifier only if an agreeing nominal follows
                adj_cases = {a.tags.get("case") for a in alts if a.pos == "ADJ"}
                follows = any(a.pos in ("NOUN", "PROPN", "ADJ") and a.tags.get("case") in adj_cases for a in tags_next)
                pick = next((a for a in alts if (a.pos == "ADJ") == follows), None)
            elif {"PRON", "DET"} <= pos:  # ეს/ის: determiner before a nominal, pronoun otherwise
                follows = any(a.pos in ("NOUN", "ADJ") for a in tags_next) and not any(a.pos == "VERB" for a in tags_next)
                pick = next((a for a in alts if (a.pos == "DET") == follows), None)
            elif all(a.pos in ("NOUN", "PROPN") for a in alts):
                cases = {a.tags.get("case") for a in alts}
                if cases == {"Dat", "Gen"} and tok.form.endswith("ს"):  # ო/უ stems: საავადმყოფოს ლიცენზია vs საავადმყოფოს აცნობა
                    governs = next((t for t in tokens[i + 1:] if t.upos not in ("ADJ", "NUM", "DET")), None)
                    genitive = governs is not None and governs.upos in ("NOUN", "PROPN", "ADP") and not (nxt is not None and nxt.form == ",")
                    takes_dative = prev is not None and any(a.pos == "VERB" and a.tags.get("valency") in ("ditr", "unerg") for a in prev.alternatives)
                    if takes_dative and tok.analysis is not None and tok.analysis.entry.get("animacy") == "organisation":
                        genitive = False  # აცნობოს სააგენტოს ...
                    tok.analysis = next(a for a in alts if a.tags["case"] == ("Gen" if genitive else "Dat"))
                    continue
                vocative_context = tok.analysis.entry.get("animacy") in ("animate", "unknown") and tok.lemma[-1] not in "ოუ" and (nxt is None or nxt.form in ",!" or any(a.tags.get("case") == "Voc" for a in tags_next)) and tok.form.endswith("ო")
                pick = next((a for a in alts if (a.tags.get("case") == "Voc") == vocative_context), None)
            elif "PART" in pos and "ADV" in pos:
                pick = alts[0]
            if pick is not None:
                tok.analysis = pick

    @staticmethod
    def _has_other_verb(tokens: List[Token], i: int) -> bool:
        """Is there an unambiguous finite verb between the nearest clause boundaries around token i?"""
        lo = next((k for k in range(i - 1, -1, -1) if tokens[k].upos == "PUNCT" or tokens[k].form in COORDINATORS | set(SUBORDINATORS)), -1)
        hi = next((k for k in range(i + 1, len(tokens)) if tokens[k].upos == "PUNCT" or tokens[k].form in COORDINATORS | set(SUBORDINATORS)), len(tokens))
        return any(k != i and tokens[k].alternatives and all(a.pos == "VERB" or a.tags.get("copula") for a in tokens[k].alternatives) for k in range(lo + 1, hi))

    # ---------- 2. noun-phrase chunking ----------

    def _chunk(self, tokens: List[Token]) -> List[_Item]:
        items: List[_Item] = []
        pend_mods: List[Token] = []
        pend_gens: List[NounPhrase] = []
        links: List[Token] = []
        pend_cc: Optional[Token] = None  # coordinator seen while modifiers/genitives are pending

        def flush() -> None:
            nonlocal pend_cc
            for np in pend_gens:
                items.append(_Item("NP", np.head, np))
            if pend_cc is not None:
                items.append(_Item("CC" if pend_cc.form != "," else "COMMA", pend_cc))
            for m in pend_mods:
                items.append(_Item("PRED" if m.upos in ("ADJ", "NUM") else "NP", m, NounPhrase(m)))
            pend_mods.clear()
            pend_gens.clear()
            links.clear()
            pend_cc = None

        for i, tok in enumerate(tokens):
            nxt = tokens[i + 1] if i + 1 < len(tokens) else None
            u = tok.upos
            if u == "ADJ" and (tok.tags.get("copula") or self._completes_copula(tokens, i)):
                flush()
                items.append(_Item("PRED", tok, NounPhrase(tok)))
            elif u in ("ADJ", "DET", "NUM") or self._is_compound_modifier(tok, nxt):
                pend_mods.append(tok)
            elif u == "ADV" and tok.form.startswith("შესა") and tok.form.endswith("ად"):  # purpose participle: უსაფრთხოების შესაფასებლად
                target = NounPhrase(tok)
                if pend_gens:
                    target.genitives, pend_gens[:] = list(pend_gens), []
                elif items and items[-1].kind == "NP" and items[-1].np and items[-1].np.case == "Gen" and items[-1].np.is_bare:
                    target.genitives = [items.pop().np]
                items.append(_Item("NP", tok, target))
            elif u in ("NOUN", "PROPN", "X") or (u == "PRON"):
                np = self._attach_modifiers(tok, pend_mods, tokens, i)
                if links and np.modifiers:
                    np.links, links[:] = list(links), []
                last = items[-1].np if items and items[-1].kind == "NP" else None
                if last is not None and not pend_gens and not np.modifiers and last.name is None and last.case == np.case and last.head.id == tok.id - 1 and "PROPN" in (u, last.head.upos) and last.is_bare:
                    if u == "PROPN":
                        last.name = tok
                    else:  # კარდიოპრო პრეპარატი: the common noun heads the phrase
                        np.name = last.head
                        np.modifiers, np.genitives = last.modifiers, last.genitives
                        items[-1] = _Item("NP", tok, np)
                    continue
                if tok.lemma == "მონაწილეობა" and last is not None and last.postposition == "ში" and not pend_gens:
                    pend_gens.append(last)  # კვლევაში მონაწილეობა: locative complement of the noun
                    items.pop()
                inherits = [g for g in pend_gens]
                if inherits and pend_cc is not None and np.case == "Gen" and inherits[-1].case == "Gen" and pend_cc.id > inherits[-1].head.id:
                    np.coordinator = pend_cc
                    inherits[-1].conjuncts.append(np)  # დაავადების, მონაცემების ან მდგომარეობის გამო
                    pend_cc = None
                    group = inherits[-1]
                    if self._governs_next(tok, tokens, i):
                        continue
                    pend_gens.clear()
                    items.append(_Item("NP", group.head, group))
                    continue
                np.genitives = inherits
                pend_gens.clear()
                if pend_cc is not None:
                    items.append(_Item("CC" if pend_cc.form != "," else "COMMA", pend_cc))
                    pend_cc = None
                if tok.tags.get("copula"):
                    items.append(_Item("PRED", tok, np))
                elif np.case == "Gen" and np.is_bare and self._governs_next(tok, tokens, i) and tok.tags.get("pron_type") != "Rel":
                    pend_gens.append(np)
                else:
                    items.append(_Item("NP", tok, np))
            elif u == "ADP":
                target = pend_gens[-1] if pend_gens else (items[-1].np if items and items[-1].kind == "NP" else None)
                if target is None:
                    flush()
                    items.append(_Item("ADV", tok))
                    continue
                target.adposition = tok
                flush()
            elif (u == "CCONJ" and tok.form in ("და", "ან") or tok.form == ",") and (pend_mods or pend_gens) and self._continues_phrase(tokens, i, pend_mods, pend_gens):
                if not pend_gens or pend_mods:
                    links.append(tok)
                else:
                    pend_cc = tok
            else:
                flush()
                items.append(self._function_item(tok, nxt))
        flush()
        return self._coordinate(items)

    @staticmethod
    def _completes_copula(tokens: List[Token], i: int) -> bool:
        """Is this deontic adjective the predicate of a preceding copula (არის ვალდებული საიდუმლოება დაიცვას), not an attribute (არის აკრძალული პრეპარატი)?"""
        if tokens[i].lemma not in PREDICATE_MODALITY and tokens[i].lemma not in CONTENT_MODALITY:
            return False
        polar = {t.id for first, second in zip(tokens[:i], tokens[1:i]) if (first.form, second.form) == ("თუ", "არა") for t in (first, second)}
        for t in reversed(tokens[:i]):
            if t.id in polar:
                continue  # არის თუ არა სავალდებულო ...?
            if t.upos == "PUNCT" or t.form in COORDINATORS or t.form in SUBORDINATORS:
                return False
            if t.upos == "VERB":
                if t.tags.get("valency") != "cop":
                    return False
                break
        else:
            return False
        nominative = False
        for t in tokens[i + 1:]:
            if t.upos == "PUNCT" or t.form in SUBORDINATORS or t.form in MODALS or t.form in COORDINATORS - {"და", "ან"}:
                break
            if t.upos == "VERB":
                if any(a.tags.get("screeve") in ("Optative", "Pluperfect") for a in t.alternatives):
                    return True  # a complement clause follows, and only a predicate can govern it
                break
            nominative = nominative or (t.upos in ("NOUN", "PROPN", "X") and t.tags.get("case") == "Nom")
        return not nominative

    @staticmethod
    def _governs_next(tok: Token, tokens: List[Token], i: int) -> bool:
        """Does a bare genitive have something to its right (noun, adposition, coordinated genitive) to depend on?"""
        for t in tokens[i + 1:]:
            if t.upos in ("NOUN", "PROPN", "ADP", "X"):
                return True
            if t.upos in ("ADJ", "DET", "NUM") and not t.tags.get("copula") or t.form in ("და", "ან", ","):
                continue
            return False
        return False

    @staticmethod
    def _continues_phrase(tokens: List[Token], i: int, mods: List[Token], gens: List[NounPhrase]) -> bool:
        """Is this coordinator inside a phrase (more modifiers / genitives follow before any verb)?"""
        for t in tokens[i + 1:]:
            if t.upos in ("ADJ", "DET", "NUM") and not t.tags.get("copula"):
                if mods and t.upos == "ADJ":
                    return True
                continue
            if t.upos in ("NOUN", "PROPN"):
                return bool(gens) and not mods and any(a.tags.get("case") == "Gen" for a in t.alternatives)
            return False
        return False

    @staticmethod
    def _is_compound_modifier(tok: Token, nxt: Optional[Token]) -> bool:
        """An uninflected ო-final noun right before another noun is a modifier: სასამართლო ექსპერტი."""
        return tok.upos == "NOUN" and tok.form == tok.lemma and tok.form.endswith("ო") and nxt is not None and nxt.upos == "NOUN" and \
            nxt.tags.get("case") in ("Nom", "Erg") and bool(nxt.analysis) and nxt.analysis.entry.get("animacy") == "animate"

    def _attach_modifiers(self, noun: Token, pending: List[Token], tokens: List[Token], i: int) -> NounPhrase:
        """Give pending modifiers to this noun if they can agree with it; otherwise leave them for the outer head."""
        np = NounPhrase(noun)
        case = noun.tags.get("case", "")
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        collocation = case == "Gen" and nxt is not None and (noun.lemma, nxt.lemma) in self.collocations
        keep: List[Token] = []
        for m in pending:
            compound = m.upos == "NOUN"
            options = [m.analysis] if compound and m.analysis else [a for a in m.alternatives if a.pos == m.upos and a.tags.get("case", case) == case]
            outer = collocation and nxt is not None and any(a.tags.get("case") == nxt.tags.get("case") for a in m.alternatives)
            if noun.upos == "PRON" or outer or (not options and m.alternatives):
                keep.append(m)
            else:
                if options:
                    m.analysis = options[0]
                np.modifiers.append(m)
        pending[:] = keep
        return np

    @staticmethod
    def _function_item(tok: Token, nxt: Optional[Token]) -> _Item:
        form = tok.form
        if form == ",":
            return _Item("COMMA", tok)
        if tok.upos == "PUNCT":
            return _Item("STOP", tok)
        if form in MODALS and tok.upos != "PART":
            return _Item("MODAL", tok)
        if tok.upos == "VERB":
            return _Item("VERB", tok)
        if form in COORDINATORS:
            return _Item("CC", tok)
        if form in SUBORDINATORS:
            return _Item("SUB", tok)
        if tok.tags.get("polarity") == "Neg":
            return _Item("NEG", tok)
        return _Item("ADV" if tok.upos == "ADV" else "PART", tok)

    @staticmethod
    def _coordinate(items: List[_Item]) -> List[_Item]:
        """Merge NP (, NP)* და NP with identical case into one coordinated phrase."""
        out: List[_Item] = []
        i = 0
        while i < len(items):
            it = items[i]
            if it.kind != "NP" or it.np is None or it.token.upos == "PRON":
                out.append(it)
                i += 1
                continue
            j, members = i, []
            while j + 2 < len(items) + 0 and items[j + 1].kind in ("CC", "COMMA") and items[j + 1].token.form in ("და", "ან", ",") and items[j + 2].kind == "NP":
                other = items[j + 2].np
                same = other is not None and other.head.upos != "PRON" and other.case == it.np.case and it.np.case != "Voc"
                if not same or (it.np.postposition and it.np.postposition != other.postposition):
                    break
                members.append((items[j + 1], other))
                j += 2
            while members and members[-1][0].kind == "COMMA":  # a bare comma list must be closed by და/ან
                members.pop()
                j -= 2
            for sep, other in members:
                other.coordinator = sep.token
                it.np.conjuncts.append(other)
            if members and members[-1][1].adposition:
                it.np.adposition, members[-1][1].adposition = members[-1][1].adposition, None
            if members and not it.np.postposition and members[-1][1].head.tags.get("postposition"):
                it.np.head.analysis.tags.setdefault("postposition", members[-1][1].head.tags["postposition"])
            out.append(it)
            i = j + 1
        return out

    # ---------- 3. clause segmentation ----------

    def _segment(self, items: List[_Item]) -> Tuple[List[Clause], List[NounPhrase]]:
        segments: List[List[_Item]] = [[]]
        for k, it in enumerate(items):
            polar = it.kind == "SUB" and it.token.form == "თუ" and k + 1 < len(items) and items[k + 1].token.form == "არა"
            if polar or (it.kind == "NEG" and it.token.form == "არა" and k and items[k - 1].token.form == "თუ"):
                segments[-1].append(_Item("PART", it.token, None))
                continue
            relative = it.kind == "NP" and it.token.tags.get("pron_type") == "Rel"
            if it.kind in ("CC", "COMMA", "STOP") or ((it.kind == "SUB" or relative) and segments[-1]):
                segments.append([])
            segments[-1].append(it)
        segments = [s for s in segments if s]

        def finite(seg: List[_Item]) -> bool:
            return any(it.kind == "VERB" or (it.kind == "PRED" and it.token.tags.get("copula")) for it in seg)

        def linker(seg: List[_Item]) -> str:
            for it in seg:
                if it.kind == "SUB" or (it.kind == "NP" and it.token.tags.get("pron_type") == "Rel"):
                    return "SUB"
                if it.kind not in ("CC", "COMMA", "STOP", "ADV"):
                    return ""
            return ""

        vocatives: List[NounPhrase] = []
        merged: List[List[_Item]] = []
        waiting: List[_Item] = []  # verbless material whose predicate comes after an embedded clause
        for n, seg in enumerate(segments):
            content = [it for it in seg if it.kind not in ("COMMA", "STOP", "CC")]
            if content and all(it.kind == "NP" and it.np and it.np.case == "Voc" for it in content):
                vocatives.extend(it.np for it in content if it.np)
                continue
            if content and content[0].token.lemma == "მადლობა" and not finite(seg):
                vocatives.extend(it.np for it in content if it.np)  # discourse formula
                continue
            if finite(seg):
                if waiting and not linker(seg):
                    seg = waiting + seg
                    waiting = []
                merged.append(seg)
                continue
            later = any(finite(s) for s in segments[n + 1:])
            nominal = any(it.kind in ("NP", "PRED", "MODAL", "ADV") for it in seg)
            starts_new = not merged or seg[0].kind in ("CC", "COMMA") or bool(waiting)
            if linker(seg):  # an embedded clause without a finite verb: treat as part of its neighbour
                (merged[-1] if merged else waiting).extend(seg)
            elif later and nominal and starts_new and not (merged and seg[0].kind == "CC" and not any(it.kind == "NP" and it.np and it.np.is_bare for it in seg)):
                waiting.extend(seg)
            elif merged:
                merged[-1].extend(seg)
            else:
                waiting.extend(seg)
        if waiting:
            if merged:
                merged[-1].extend(waiting)
            else:
                merged.append(waiting)

        clauses: List[Clause] = []
        for seg in merged:
            for part in self._split_complements(seg):
                clauses.append(self._build_clause(len(clauses), part))
        self._link_clauses(clauses)
        return clauses, vocatives

    def _split_complements(self, seg: List[_Item]) -> List[List[_Item]]:
        """Separate asyndetic complements: [ექიმი ვალდებულია] [დაიცვას საიდუმლოება]."""
        preds = [k for k, it in enumerate(seg) if it.kind == "VERB" or (it.kind == "PRED" and it.token.tags.get("copula"))]
        if len(preds) < 2:
            return [seg]
        first, second = preds[0], preds[1]
        screeve = seg[second].token.tags.get("screeve", "")
        if screeve not in ("Optative", "Pluperfect") and not any(a.tags.get("screeve") in ("Optative", "Pluperfect") for a in seg[second].token.alternatives):
            if seg[second].kind == "PRED" and seg[second].token.upos == "NOUN":  # temporal copula: უკვე ორი დღეა
                seg[second] = _Item("NP", seg[second].token, seg[second].np)
                return self._split_complements(seg)
            return [seg[:first + 1], seg[first + 1:]]
        verb = seg[second].token
        verb.alternatives = [a for a in verb.alternatives if a.tags.get("screeve") in ("Optative", "Pluperfect")]
        verb.analysis = verb.alternatives[0]
        cut = first + 1
        while seg[cut].kind == "PART":
            cut += 1  # აუცილებელია თუ არა | დაიცვას ...
        matrix = seg[first].token
        if cut < second and seg[cut].kind == "NP" and (seg[cut].token.lemma, matrix.lemma) in LIGHT_VERBS:
            cut += 1  # აქვს უფლება | მიიღოს ...
        elif matrix.tags.get("valency") == "cop":  # არის ვალდებული | დაიცვას ...
            cut = next((k + 1 for k in range(cut, second) if seg[k].kind == "PRED"), cut)
        elif matrix.upos == "VERB" and matrix.tags.get("valency") in ("tr", "ditr") and cut < second and seg[cut].kind == "NP":
            frame = case_frame(matrix.tags["valency"], matrix.tags["series"])
            if seg[cut].np and seg[cut].np.is_bare and seg[cut].np.case == frame.get("obj") and seg[cut].np.animacy != "inanimate":
                cut += 1  # ავალდებულებს კლინიკებს | გამოიყენონ ...
        return [seg[:cut], *self._split_complements(seg[cut:])]

    def _build_clause(self, cid: int, seg: List[_Item]) -> Clause:
        clause = Clause(cid, "main")
        for it in seg:
            clause.tokens.append(it.token)
            if it.np is not None:
                clause.tokens.extend(t for t in it.np.all_tokens() if t.id != it.token.id)
            if it.kind == "VERB":
                clause.verb = it.token
            elif it.kind == "PRED":
                if clause.predicate is None or it.token.tags.get("copula"):
                    clause.predicate = it.token
                    clause.nps = [n for n in clause.nps if n.head is not it.token]
                if it.np and (it.np.modifiers or it.np.genitives):
                    clause.tokens.extend(it.np.modifiers)
                if it.token.upos == "NOUN" and it.np:
                    clause.predicate_np = it.np  # type: ignore[attr-defined]
            elif it.kind == "NP" and it.np is not None:
                if it.token.tags.get("pron_type") == "Rel":
                    clause.relative = it.np
                    clause.kind = "relative"
                clause.nps.append(it.np)
            elif it.kind == "SUB":
                clause.marker = it.token
                clause.kind = SUBORDINATORS[it.token.form]
            elif it.kind == "MODAL":
                clause.modal = it.token
            elif it.kind == "NEG":
                clause.negation = it.token
            elif it.kind == "ADV":
                clause.adverbs.append(it.token)
            elif it.kind == "CC" and clause.marker is None and it is seg[0]:
                clause.marker = it.token
                clause.kind = "conj"
            elif it.kind == "PART" and it.token.form == "არა":
                clause.question = True
            elif it.kind == "STOP" and it.token.form == "?":
                clause.question = True
        clause.tokens = sorted({t.id: t for t in clause.tokens}.values(), key=lambda t: t.id)
        if clause.verb is None and clause.modal and clause.modal.form == "შეიძლება":
            clause.verb, clause.modal = clause.modal, None
        self._resolve_verb(clause)
        self._resolve_light_verb(clause)
        return clause

    @staticmethod
    def _resolve_light_verb(clause: Clause) -> None:
        if clause.verb is None:
            return
        for np in clause.nps:
            entry = LIGHT_VERBS.get((np.head.lemma, clause.verb.lemma))
            if entry and np.is_bare and np.case in ("Nom", "Dat"):
                clause.light = entry
                clause.predicate = np.head
                clause.nps = [n for n in clause.nps if n is not np] + np.genitives
                return

    def _resolve_verb(self, clause: Clause) -> None:
        """Choose the verb analysis whose case frame and agreement fit the clause best (first one wins ties)."""
        verb = clause.verb
        if verb is None or verb.upos != "VERB":
            return
        options = [a for a in verb.alternatives if a.pos == "VERB"]
        if clause.modal and clause.modal.form in MODALS:
            options = [a for a in options if a.tags["screeve"] in ("Optative", "Pluperfect")] or options
        verb.analysis = max(options, key=lambda a: (self._frame_fit(a, clause), -options.index(a)))

    @staticmethod
    def _frame_fit(a: FSTAnalysis, clause: Clause) -> float:
        frame = case_frame(a.tags["valency"], a.tags["series"])
        bare = [n for n in clause.nps if n.is_bare and n.case in ("Nom", "Erg", "Dat") and n.head.lemma not in TIME_NOUNS]
        score = 0.0
        subj = [n for n in bare if n.case == frame["subj"] and n.head.tags.get("person", "3") == "3"]
        if a.tags["person"] == "3":
            score += 1.0 if subj else 0.0
            if subj and a.tags["number"] == "Plur" and not any(n.number == "Plur" or n.conjuncts for n in subj):
                score -= 1.0
            if subj and a.tags["number"] == "Sing" and any(n.number == "Plur" and n.animacy == "animate" for n in subj):
                score -= 0.5
        elif subj and frame["subj"] == "Erg":
            score -= 2.0
        elif subj and frame["subj"] == "Nom" and a.tags["valency"] != "cop":
            score -= 1.5
        for pron in (n for n in clause.nps if n.head.upos == "PRON" and n.head.tags.get("person") in ("1", "2")):
            who = pron.head.tags["person"] + pron.head.tags["number"]
            if who in (a.tags["person"] + a.tags["number"], a.tags.get("obj_person", "") + a.tags.get("obj_number", "")):
                score += 1.5
        licensed = set(frame.values())
        score -= sum(1.0 for n in bare if n.case not in licensed and n.head.upos != "PRON")
        if a.tags["valency"] in ("tr", "ditr") and subj and all(n.animacy == "inanimate" for n in subj) and any(n.animacy == "animate" or n.head.upos == "PRON" for n in bare if n not in subj):
            score -= 0.75  # მას არ დაუნიშნავს წამალი: the animate participant is the better agent
        if "obj" in frame and a.tags["valency"] != "indir":
            score += 0.5 if any(n.case == frame["obj"] for n in bare) else -0.25
        return score

    def _link_clauses(self, clauses: List[Clause]) -> None:
        """Assign parents, clause kinds, antecedents and shared (controlled or elided) subjects."""
        mains = [c for c in clauses if c.kind in ("main", "conj")]
        for i, c in enumerate(clauses):
            prev = clauses[i - 1] if i else None
            optative = c.is_optative
            if c.kind == "relative":  # the clause may interrupt its matrix: პაციენტს, რომელსაც …, სიცხე აქვს
                before = [(n.head.id, m.id, n) for m in clauses if m is not c for n in m.nps if n.head.id < c.tokens[0].id and n.head.tags.get("pron_type") != "Rel"]
                _, c.parent, c.antecedent = max(before, key=lambda b: b[0], default=(0, prev.id if prev else None, None))
                if c.antecedent and c.antecedent.conjuncts:
                    c.antecedent = c.antecedent.conjuncts[-1]
            elif c.kind in ("conditional", "temporal", "causal", "complement"):
                later = [m for m in mains if m.id > c.id]
                earlier = [m for m in mains if m.id < c.id]
                host = (later or earlier) if c.kind == "conditional" and not earlier else (earlier[-1:] or later)
                c.parent = host[0].id if host else None
                if c.kind == "complement" and optative and host and host[0].modal is None and self._norm_force(host[0]):
                    self._govern(host[0], c)  # ვალდებულია, რომ დაიცვას
            elif optative and prev is not None and c.kind == "main" and prev.kind != "relative" and self._takes_complement(prev):
                c.kind, c.parent = "complement", prev.id
                self._govern(prev, c)
            elif c.kind == "conj" and prev is not None:
                base = next((p for p in reversed(clauses[:i]) if p.kind != "relative"), prev)
                while base.kind == "complement" and base.marker is None and not optative and base.parent is not None:
                    base = clauses[base.parent]
                c.parent = base.id
                if optative and base.kind == "complement" and base.verb and base.verb.tags.get("screeve") == "Optative":
                    if self.overt_subject(c) is None:  # … და ექიმმა დაიცვას has its own subject
                        c.shared_subject, c.shared_person = self.overt_subject(base) or base.shared_subject, base.shared_person
                else:
                    subject = self.overt_subject(base) or base.shared_subject
                    if self.overt_subject(c) is None and (c.verb is None or c.verb.tags.get("person") == "3") and subject is not None:
                        c.shared_subject = subject
            elif i and c.kind == "main":
                c.parent = next((p.id for p in clauses[:i] if p.kind == "main"), None)
                if c.parent is not None:
                    c.kind = "parataxis"

    @staticmethod
    def _takes_complement(c: Clause) -> bool:
        return bool(c.modality) or (c.anchor is not None and c.anchor.lemma in CONTENT_MODALITY) or (c.verb is not None and c.verb.lemma in ("რჩევა", "ცდა", "დავალდებულება", "შეძლება"))

    def _norm_force(self, matrix: Clause) -> str:
        """Force with which a matrix clause governs an optative clause; '' if it only advises, reports or demands (პაციენტი მოითხოვს, რომ …)."""
        if matrix.modality or matrix.anchor is None:
            return matrix.modality
        if matrix.anchor.upos == "VERB":
            source = self.overt_subject(matrix)
            if source is None or source.head.lemma not in LEGAL_SOURCES:
                return ""
        return CONTENT_MODALITY.get(matrix.anchor.lemma, "")

    def _govern(self, matrix: Clause, comp: Clause) -> None:
        """Make the obliged or entitled participant the understood subject of the complement and record the content of a norm."""
        if self.overt_subject(comp) is None:
            comp.shared_subject = self.bearer(matrix)
            if comp.verb is not None:
                comp.shared_person = comp.verb.tags["person"] + comp.verb.tags["number"]
        force = self._norm_force(matrix)
        if force and matrix.content_id is None:
            matrix.content_id, matrix.content_force = comp.id, force

    def bearer(self, matrix: Clause) -> Optional[NounPhrase]:
        """Whom the matrix clause obliges, entitles or advises; None when only the content clause can name them (სავალდებულოა, კანონი მოითხოვს)."""
        relations = self._relations(matrix)
        if matrix.verb is not None and matrix.verb.lemma in OBJECT_CONTROL_VERBS and matrix.light is None:
            return relations.get("obj") or relations.get("iobj") or next((n for n in matrix.nps if n.postposition == "გან"), None)  # მოითხოვს ექიმისგან
        if matrix.light or (matrix.verb and matrix.verb.tags.get("valency") == "indir"):
            return relations.get("subj")
        return relations.get("subj") or relations.get("iobj")

    # ---------- 4. arguments ----------

    def overt_subject(self, clause: Clause) -> Optional[NounPhrase]:
        """Subject expressed inside the clause itself, not one shared with another clause."""
        return self._relations(clause).get("subj")

    def _relations(self, clause: Clause) -> Dict[str, NounPhrase]:
        """Grammatical relations of bare-case NPs."""
        bare = [n for n in clause.nps if n.is_bare and n.case in ("Nom", "Erg", "Dat")]
        time = [n for n in bare if n.head.lemma in TIME_NOUNS and len(bare) > 1 and n.case == "Dat"]
        bare = [n for n in bare if n not in time and not n.head.tags.get("copula")]
        out: Dict[str, NounPhrase] = {}
        verb = clause.verb
        if verb is None or verb.upos != "VERB" or verb.tags.get("valency") in ("cop", "modal"):
            noms = [n for n in bare if n.case == "Nom"]
            pred_np = getattr(clause, "predicate_np", None)
            if clause.predicate is None and len(noms) > 1:
                out["subj"], out["pred"] = noms[0], noms[1]
            elif noms:
                out["subj"] = noms[0]
            if pred_np is not None:
                out["pred"] = pred_np
            dat = next((n for n in bare if n.case == "Dat"), None)
            if dat is not None:
                out["iobj"] = dat
            return out
        tags = verb.tags
        frame = case_frame(tags["valency"], tags["series"])
        pool = list(bare)

        def take(case: str, prefer: Sequence[str]) -> Optional[NounPhrase]:
            options = [n for n in pool if n.case == case]
            if not options:
                return None
            best = min(options, key=lambda n: (prefer.index(n.animacy) if n.animacy in prefer else len(prefer), pool.index(n)))
            pool.remove(best)
            return best

        def person_ok(n: NounPhrase, person: str) -> bool:
            return person == "3" or n.head.tags.get("person") == person

        first_second = [n for n in pool if n.head.upos == "PRON" and n.head.tags.get("person") in ("1", "2")]
        for n in clause.nps:
            if n.head.upos == "PRON" and n.head.tags.get("person") in ("1", "2") and n not in first_second:
                first_second.append(n)
        for n in first_second:  # 1st/2nd person pronouns are caseless: use verb agreement
            who = n.head.tags["person"] + n.head.tags["number"]
            slot = "subj" if (tags["person"] + tags["number"] == who) else ("iobj" if tags["valency"] == "ditr" else "obj")
            out.setdefault(slot, n)
            if n in pool:
                pool.remove(n)
        for n in clause.nps:
            if n.head.form == "ვინ" and tags["person"] == "3":  # caseless interrogative: always the subject
                out.setdefault("subj", n)
        dats = [n for n in pool if n.case == "Dat"]
        lone_theme = frame.get("obj") == "Dat" and len(dats) == 1 and dats[0].animacy in ("inanimate", "unknown")
        order = ["subj", "obj", "iobj"] if lone_theme else ["subj", "iobj", "obj"] if tags["valency"] == "ditr" or sum(n.case == "Dat" for n in pool) > 1 or tags["series"] == "II" else ["subj", "obj", "iobj"]
        for rel in order:
            if rel in out or rel not in frame:
                continue
            if rel == "subj" and tags["person"] in ("1", "2") and tags["valency"] not in ("cop",):
                continue  # pro-dropped speaker/addressee; 3rd person NPs cannot be the subject
            if rel in ("obj", "iobj") and tags.get("obj_person") in ("1", "2") and rel == ("iobj" if tags["valency"] == "ditr" else "obj") and tags["valency"] != "indir":
                continue
            if rel == "iobj" and tags["valency"] not in ("ditr",) and frame.get("obj") == "Dat" and sum(n.case == "Dat" for n in pool) < 2:
                continue
            if rel == "iobj" and tags["valency"] == "unacc" and "dat_role" not in verb.analysis.entry and not any(n.animacy == "animate" for n in pool if n.case == "Dat"):
                continue
            prefer = ("animate", "organisation") if rel in ("subj", "iobj") else ("inanimate", "unknown", "organisation")
            found = take(frame[rel], prefer)
            if found is not None and person_ok(found, "3"):
                out[rel] = found
        noms = [n for n in pool if n.case == "Nom"]
        if "subj" not in out and frame["subj"] == "Erg" and noms and tags["person"] == "3" and len(noms) + ("obj" in out) > 1:
            out["ungrammatical_subj"] = noms[0]  # *ექიმი წამალი დაუნიშნა: recovered for robustness, reported by the validator
            if out.get("obj") is not None and out["obj"].animacy == "animate" and noms[0].animacy != "animate":
                out["ungrammatical_subj"], out["obj"] = out["obj"], noms[0]
        return out

    def arguments(self, sent: ParsedSentence, clause: Clause) -> ArgumentStructure:
        """Map grammatical relations and postpositional phrases of a clause to semantic roles."""
        rel = self._relations(clause)
        verb = clause.verb
        entry = verb.analysis.entry if verb is not None and verb.analysis is not None else {}
        tags = verb.tags if verb is not None else {}
        valency = tags.get("valency", "cop")
        args: List[Argument] = []
        missing: List[str] = []
        roles = {"subj": "Agent", "obj": "Patient", "iobj": "Recipient", "pred": "Attribute", "ungrammatical_subj": "Agent"}
        if valency == "unacc":
            roles["subj"], roles["iobj"] = entry.get("srole", "Patient"), entry.get("dat_role", "Recipient")
        elif valency == "unerg":
            roles["iobj"] = entry.get("dat_role", "Recipient")
        elif valency == "indir":
            roles["subj"], roles["obj"] = "Experiencer", "Theme"
        elif valency in ("cop", "modal"):
            roles["subj"], roles["iobj"] = "Theme", "Recipient"
        if clause.light and clause.light[0] == "ხელმოწერა":
            roles["iobj"] = roles["obj"] = "Patient"
        if entry.get("io_patient"):
            roles["obj"] = "Theme"
        used = set()
        for relation, np in rel.items():
            args.append(Argument(roles[relation], relation, np, "3" + np.number))
            used.add(id(np))
        if "subj" not in rel and "ungrammatical_subj" not in rel and verb is not None and valency != "modal":
            person = tags.get("person", "3") + tags.get("number", "Sing")
            if clause.shared_subject is not None:
                args.insert(0, Argument(roles["subj"], "subj", clause.shared_subject, person))
            elif person[0] in "12":
                args.insert(0, Argument(roles["subj"], "subj", None, person))
            elif valency != "cop":
                missing.append("subj")
        if tags.get("obj_person") in ("1", "2") and valency != "indir":
            slot = "iobj" if valency == "ditr" or valency in ("unacc", "unerg") else "obj"
            if slot not in rel:
                args.append(Argument(roles[slot], slot, None, tags["obj_person"] + tags.get("obj_number", "Sing")))
        complements = [c for c in sent.children(clause) if c.kind == "complement"]
        if valency in ("tr", "ditr") and "obj" not in rel and not any(a.relation == "obj" for a in args) and not complements and not clause.light:
            missing.append("obj")
        for comp in complements:
            args.append(Argument("Content", "ccomp", None, "", comp))
        unlicensed: List[NounPhrase] = []
        for np in clause.nps:
            if id(np) in used:
                continue
            role = self._oblique_role(np, clause)
            if role:
                args.append(Argument(role, "obl", np, "3" + np.number))
            elif np.head.upos != "PRON" or np.case:
                unlicensed.append(np)
        return ArgumentStructure(clause.lemma, args, missing, unlicensed)

    @staticmethod
    def _oblique_role(np: NounPhrase, clause: Clause) -> str:
        """Role of a phrase licensed by its postposition or semantic case rather than by the verb."""
        lemma, pp = np.head.lemma, np.postposition
        event = lemma.endswith(("ება", "ობა", "ევა", "ვნა", "ენა", "ტვა")) and np.animacy == "inanimate"
        if np.head.tags.get("copula") or (lemma in TIME_NOUNS and np.case in ("Dat", "Nom") and pp in ("", "ში", "ზე", "განმავლობაში")):
            return "Time"
        if lemma in EXTENT_NOUNS:
            return "Extent"
        zobj = clause.verb is not None and clause.verb.analysis is not None and clause.verb.analysis.entry.get("zobj")
        if pp == "ზე" and (zobj or (clause.light and clause.light[0] == "უარის თქმა")):
            return "Patient"
        table = {"თან": "Comitative", "თვის": "Purpose" if np.animacy != "animate" else "Beneficiary", "გან": "Source", "დან": "Source", "კენ": "Goal", "მდე": "Goal", "ას": "Time",
                 "შემდეგ": "Time", "წინ": "Time", "დროს": "Time", "განმავლობაში": "Time", "გარეშე": "Without", "შესახებ": "Topic", "მიხედვით": "Basis", "საფუძველზე": "Basis",
                 "გამო": "Cause", "მეშვეობით": "Instrument", "წინააღმდეგ": "Against", "ნაცვლად": "Instead", "მიმართ": "Topic", "შორის": "Between"}
        if pp in table:
            return table[pp]
        if pp in ("ში", "ზე"):
            return "Domain" if event else "Location"
        if np.case == "Ins":
            return "Instrument"
        if np.case == "Adv" or np.head.upos == "ADV":
            return "Purpose"
        if np.case == "Dat" and clause.verb is not None and lemma in ("მხარე", "ადგილი"):
            return "Location"
        if np.case == "Gen" and clause.light:
            return "Topic"  # ამის უფლება
        return ""

    # ---------- 5. dependency attachment ----------

    def _attach(self, sent: ParsedSentence) -> None:
        """Turn NPs and clauses into a single-rooted UD-style tree."""
        def attach_np(np: NounPhrase, head: int, rel: str) -> None:
            np.head.head, np.head.deprel = head, rel
            for m in np.modifiers:
                m.head = np.head.id
                m.deprel = {"DET": "det", "NUM": "nummod", "NOUN": "compound"}.get(m.upos, "amod")
            for cc in np.links:
                nxt_mod = min((m for m in np.modifiers if m.id > cc.id), key=lambda m: m.id, default=np.head)
                cc.head, cc.deprel = nxt_mod.id, "punct" if cc.form == "," else "cc"
            if np.name:
                np.name.head, np.name.deprel = np.head.id, "appos"
            if np.adposition:
                np.adposition.head, np.adposition.deprel = np.head.id, "case"
            for g in np.genitives:
                attach_np(g, np.head.id, "nmod")
            for c in np.conjuncts:
                attach_np(c, np.head.id, "conj")
                if c.coordinator:
                    c.coordinator.head, c.coordinator.deprel = c.head.id, "cc" if c.coordinator.form != "," else "punct"

        root = next((c for c in sent.clauses if c.parent is None and c.anchor is not None), None)
        root_id = root.anchor.id if root and root.anchor else (sent.tokens[0].id if sent.tokens else 0)
        for tok in sent.tokens:
            tok.head, tok.deprel = root_id, "punct" if tok.upos == "PUNCT" else ("cc" if tok.upos == "CCONJ" else "dep")
        for clause in sent.clauses:
            anchor = clause.anchor
            if anchor is None:
                for np in clause.nps:
                    attach_np(np, root_id, "dep")
                continue
            parent = next((c.anchor for c in sent.clauses if c.id == clause.parent and c.anchor is not None), None)
            if clause.kind == "relative" and clause.antecedent is not None:
                anchor.head, anchor.deprel = clause.antecedent.head.id, "acl:relcl"
            elif parent is not None and parent.id != anchor.id:
                anchor.head = parent.id
                anchor.deprel = {"conditional": "advcl", "temporal": "advcl", "causal": "advcl", "complement": "ccomp", "conj": "conj", "relative": "acl:relcl"}.get(clause.kind, "parataxis")
            else:
                anchor.head, anchor.deprel = (0, "root") if anchor.id == root_id else (root_id, "parataxis")
            pred_np = getattr(clause, "predicate_np", None)
            if pred_np is not None:
                keep = (anchor.head, anchor.deprel)
                attach_np(pred_np, *keep)
            rel_of = {id(np): rel for rel, np in self._relations(clause).items()}
            for np in clause.nps:
                rel = rel_of.get(id(np), "")
                label = {"subj": "nsubj", "ungrammatical_subj": "nsubj", "obj": "obj", "iobj": "iobj", "pred": "xcomp"}.get(rel, "obl")
                attach_np(np, anchor.id, label)
            if clause.verb is not None and clause.verb is not anchor:
                clause.verb.head, clause.verb.deprel = anchor.id, "cop"
            if clause.predicate is not None and clause.predicate is not anchor:
                clause.predicate.head, clause.predicate.deprel = anchor.id, "compound:lvc" if clause.light else "xcomp"
            for tok, label in ((clause.modal, "aux"), (clause.negation, "advmod:neg")):
                if tok is not None and tok is not anchor:
                    tok.head, tok.deprel = anchor.id, label
            if clause.marker is not None:
                clause.marker.head, clause.marker.deprel = anchor.id, "cc" if clause.marker.upos == "CCONJ" else "mark"
            for adv in clause.adverbs:
                adv.head, adv.deprel = anchor.id, "advmod"
        for np in sent.vocatives:
            attach_np(np, root_id, "vocative")
        self._break_cycles(sent, root_id)

    @staticmethod
    def _break_cycles(sent: ParsedSentence, root_id: int) -> None:
        """FAILURE: an attachment cycle or self-loop -> re-attach that token to the root so the result is always a tree."""
        by_id = {t.id: t for t in sent.tokens}
        if root_id in by_id:
            by_id[root_id].head, by_id[root_id].deprel = 0, "root"
        for tok in sent.tokens:
            seen, cur = set(), tok
            while cur.head and cur.id not in seen:
                seen.add(cur.id)
                cur = by_id[cur.head]
            if cur.head:
                tok.head, tok.deprel = root_id, "dep"

    # ---------- public API ----------

    def parse(self, text: str) -> ParsedSentence:
        """Parse one sentence. FAILURE: no verb found -> clause with verb=None (never raises)."""
        tokens = self.tokenize(text)
        self._disambiguate(tokens)
        clauses, vocatives = self._segment(self._chunk(tokens)) if tokens else ([], [])
        sent = ParsedSentence(text, tokens, clauses, vocatives)
        if tokens:
            self._attach(sent)
        return sent
