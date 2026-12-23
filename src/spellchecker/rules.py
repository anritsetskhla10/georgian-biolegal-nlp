"""Georgian orthographic, morphological and agreement rules.

Every rule is a condition over FST analyses or the parsed clause plus an FST-generated repair; no rule lists words.
A morphological repair is accepted only if the lexicon rejects the original form and accepts the repaired one.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Optional, Tuple

from src.morphology.fst import POSTPOSITION_ENCLITICS, VOWELS, GeorgianFST
from src.syntax.parser import MODALS, Clause, NounPhrase, ParsedSentence, SentenceParser, Token, case_frame

WORD_RE = re.compile(r"[ა-ჰ]+(?:-[ა-ჰ]+)*")
EJECTIVE_PAIRS = (("პ", "ფ"), ("ტ", "თ"), ("კ", "ქ"), ("წ", "ც"), ("ჭ", "ჩ"), ("ყ", "ქ"), ("ყ", "ხ"))
MAX_PASSES = 12


@dataclass
class GrammarViolation:
    """Detected violation with its repair."""

    rule_id: str
    category: str
    description: str
    span: str
    suggestion: str
    position: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RuleDefinition:
    rule_id: str
    category: str  # orthography | morphology | agreement | government | punctuation
    description: str


class Edit(NamedTuple):
    """Replacement of token forms: {token id: new form}; ``insert_before`` adds a word."""

    forms: Dict[int, str]
    insert_before: Optional[Tuple[int, str]] = None


TokenRule = Callable[[str], Iterator[str]]
ClauseRule = Callable[[ParsedSentence, Clause], Iterator[Edit]]


class GeorgianGrammarRuleEngine:
    """Applies the rule inventory until no rule fires."""

    def __init__(self, fst: Optional[GeorgianFST] = None, parser: Optional[SentenceParser] = None) -> None:
        self.parser = parser or SentenceParser(fst)
        self.fst = self.parser.fst
        self._sync_stems = [(e["lemma"][:-1], e["sync"]) for _, e in self.fst.entries.values() if e.get("sync") and "valency" not in e]
        self.text_rules: List[Tuple[RuleDefinition, re.Pattern[str], str]] = [
            (RuleDefinition("R01", "punctuation", "Missing space after a comma, semicolon or colon"), re.compile(r"([,;:])(?=[ა-ჰ])"), r"\1 "),
            (RuleDefinition("R02", "punctuation", "Space before a punctuation mark"), re.compile(r"\s+([,.;:!?])"), r"\1"),
            (RuleDefinition("R03", "punctuation", "Repeated spaces"), re.compile(r"(?<=\S) {2,}(?=\S)"), " "),
            (RuleDefinition("R04", "orthography", "The same word written twice in a row"), re.compile(r"\b([ა-ჰ]{2,}) \1\b"), r"\1"),
        ]
        self.token_rules: List[Tuple[RuleDefinition, TokenRule]] = [
            (RuleDefinition("R06", "morphology", "Ergative of a stem in -მ keeps both consonants: ექიმ+მა"), self._erg_gemination),
            (RuleDefinition("R07", "morphology", "Ergative of a consonant stem is -მა, not -მ"), self._erg_consonant),
            (RuleDefinition("R08", "morphology", "Ergative of a vowel stem is -მ, not -მა"), self._erg_vowel),
            (RuleDefinition("R09", "morphology", "-ში attaches to the stem without dative -ს"), lambda w: self._drop_dative(w, "ში")),
            (RuleDefinition("R10", "morphology", "-ზე attaches to the stem without dative -ს"), lambda w: self._drop_dative(w, "ზე")),
            (RuleDefinition("R11", "morphology", "-თან keeps dative -ს after vowel stems and loses it after consonants"), self._comitative),
            (RuleDefinition("R12", "morphology", "-თვის governs the genitive"), lambda w: self._genitive_enclitic(w, "თვის")),
            (RuleDefinition("R13", "morphology", "-გან / -კენ govern the genitive"), lambda w: (*self._genitive_enclitic(w, "გან"), *self._genitive_enclitic(w, "კენ")).__iter__()),
            (RuleDefinition("R14", "morphology", "Syncopating stems lose their vowel before -ის, -ით, -ად, -ებ"), self._syncope),
            (RuleDefinition("R15", "morphology", "Final -ა/-ე is truncated before vowel-initial endings"), self._truncation),
            (RuleDefinition("R16", "morphology", "3rd plural of -ი present stems is -იან, not -ენ"), self._plural_i_stem),
            (RuleDefinition("R17", "orthography", "Ejective and aspirated consonants confused"), self._ejective),
            (RuleDefinition("R18", "orthography", "One of two identical adjacent vowels is missing"), self._double_vowel),
            (RuleDefinition("R19", "orthography", "Accidentally doubled letter"), self._undouble),
        ]
        self.clause_rules: List[Tuple[RuleDefinition, ClauseRule]] = [
            (RuleDefinition("R20", "agreement", "Attributive adjective takes -მა with an ergative noun"), lambda s, c: self._modifier(s, c, ("Erg",))),
            (RuleDefinition("R21", "agreement", "Attributive adjective is endingless with a dative/adverbial noun"), lambda s, c: self._modifier(s, c, ("Dat", "Adv"))),
            (RuleDefinition("R22", "agreement", "Attributive adjective takes -ი with a nominative/genitive/instrumental noun"), lambda s, c: self._modifier(s, c, ("Nom", "Gen", "Ins"))),
            (RuleDefinition("R23", "agreement", "A noun after a numeral is singular"), lambda s, c: self._quantified(s, c, "NUM")),
            (RuleDefinition("R24", "agreement", "A noun after ყველა/თითოეული/არცერთი/ნებისმიერი is singular"), lambda s, c: self._quantified(s, c, "DET")),
            (RuleDefinition("R25", "government", "უნდა requires the optative"), self._modal_optative),
            (RuleDefinition("R26", "government", "Series II transitive subject is ergative (consonant stem -მა)"), lambda s, c: self._ergative_subject(s, c, False)),
            (RuleDefinition("R27", "government", "Series II transitive subject is ergative (vowel stem -მ)"), lambda s, c: self._ergative_subject(s, c, True)),
            (RuleDefinition("R28", "government", "Series II direct object is nominative"), self._series2_object),
            (RuleDefinition("R29", "government", "Series I subject is nominative, never ergative"), self._series1_subject),
            (RuleDefinition("R30", "government", "Series I direct object is dative"), self._series1_object),
            (RuleDefinition("R31", "government", "Subject of an unaccusative verb is nominative in every series"), self._unaccusative_subject),
            (RuleDefinition("R32", "government", "Experiencer of an inversion verb is dative"), self._experiencer),
            (RuleDefinition("R33", "agreement", "Plural animate subject requires a plural verb"), self._plural_subject),
            (RuleDefinition("R34", "agreement", "Singular subject requires a singular verb"), self._singular_subject),
            (RuleDefinition("R35", "agreement", "Verb person agrees with a 1st/2nd person pronoun subject"), self._pronoun_subject),
            (RuleDefinition("R36", "agreement", "Plural dative experiencer is marked by -თ on inversion verbs"), self._experiencer_number),
            (RuleDefinition("R37", "government", "Postpositional words (გარეშე, შესახებ, მიხედვით …) govern the genitive"), self._adposition_case),
            (RuleDefinition("R38", "agreement", "არცერთი requires sentential negation"), self._negative_concord),
        ]
        self._detached = RuleDefinition("R05", "orthography", "Enclitic postposition written separately")
        self._fused = RuleDefinition("R39", "orthography", "Negative particle written together with the verb")

    def list_rules(self) -> List[Dict[str, str]]:
        """Inventory of all rules."""
        rules = [r for r, *_ in self.text_rules] + [self._detached, self._fused] + [r for r, _ in self.token_rules] + [r for r, _ in self.clause_rules]
        return [asdict(r) for r in rules]

    # ---------- driver ----------

    def apply(self, text: str) -> Tuple[str, List[GrammarViolation]]:
        """All rule levels: orthography first, then agreement and government."""
        text, first = self.apply_orthographic(text)
        text, second = self.apply_syntactic(text)
        return text, first + second

    def apply_orthographic(self, text: str) -> Tuple[str, List[GrammarViolation]]:
        """Punctuation, spelling and word-formation rules; only touches words the lexicon does not accept."""
        found: List[GrammarViolation] = []
        for rule, pattern, replacement in self.text_rules:
            while (m := pattern.search(text)) is not None:
                fixed = m.expand(replacement)
                found.append(GrammarViolation(rule.rule_id, rule.category, rule.description, m.group(), fixed, m.start()))
                text = text[:m.start()] + fixed + text[m.end():]
        text = self._join_postpositions(text, found)
        pos = 0
        while (m := WORD_RE.search(text, pos)) is not None:
            pos = m.end()
            word = m.group()
            if len(word) < 4 or self.fst.is_known(word):
                continue
            particle = next((p for p in ("არ", "ვერ") if word.startswith(p) and self.fst.is_known(word[len(p):]) and self.fst.analyze(word[len(p):])[0].pos == "VERB"), None)
            if particle:
                fixed = f"{particle} {word[len(particle):]}"
                found.append(GrammarViolation(self._fused.rule_id, self._fused.category, self._fused.description, word, fixed, m.start()))
                text = text[:m.start()] + fixed + text[m.end():]
                pos = m.start() + len(fixed)
                continue
            for rule, repair in self.token_rules:
                fixed = next((c for c in repair(word) if c != word and self.fst.is_known(c)), None)
                if fixed:
                    found.append(GrammarViolation(rule.rule_id, rule.category, rule.description, word, fixed, m.start()))
                    text = text[:m.start()] + fixed + text[m.end():]
                    pos = m.start() + len(fixed)
                    break
        return text, found

    def _join_postpositions(self, text: str, found: List[GrammarViolation]) -> str:
        """კლინიკა ში -> კლინიკაში"""
        for m in reversed(list(re.finditer(r"\b([ა-ჰ]{3,}) (ში|ზე|თვის|გან|კენ|დან)\b", text))):
            host, pp = m.groups()
            case = POSTPOSITION_ENCLITICS[pp][0]
            for a in self.fst.analyze(host):
                if a.pos != "NOUN" or a.source != "lexicon":
                    continue
                joined = self.fst.reinflect(a, case=case, postposition=pp)
                if joined:
                    found.append(GrammarViolation(self._detached.rule_id, self._detached.category, self._detached.description, m.group(), joined, m.start()))
                    text = text[:m.start()] + joined + text[m.end():]
                    break
        return text

    def count_violations(self, text: str) -> int:
        """Number of agreement/government violations in the text as it stands (used to rank spelling candidates)."""
        sent = self.parser.parse(text)
        return sum(1 for clause in sent.clauses for _, rule in self.clause_rules for _ in rule(sent, clause))

    def apply_syntactic(self, text: str) -> Tuple[str, List[GrammarViolation]]:
        """Agreement and government rules, one repair per pass so that each rule sees a consistent parse."""
        found: List[GrammarViolation] = []
        pieces = re.split(r"(?<=[.!?])(\s+)", text)
        for i in range(0, len(pieces), 2):
            for _ in range(MAX_PASSES):
                step = self._first_edit(pieces[i])
                if step is None:
                    break
                pieces[i], violation = step
                violation.position += sum(len(p) for p in pieces[:i])
                found.append(violation)
        return "".join(pieces), found

    def _first_edit(self, text: str) -> Optional[Tuple[str, GrammarViolation]]:
        sent = self.parser.parse(text)
        spans = self._token_spans(text, sent)
        for rule, check in self.clause_rules:
            for clause in sent.clauses:
                edit = next(check(sent, clause), None)
                if edit is None:
                    continue
                ids = sorted(edit.forms) or [edit.insert_before[0]] if edit.insert_before or edit.forms else []
                old = " ".join(sent.tokens[t - 1].form for t in ids)
                new = " ".join(edit.forms.get(t, sent.tokens[t - 1].form) for t in ids)
                out = text
                for t in sorted(edit.forms, reverse=True):
                    a, b = spans[t]
                    out = out[:a] + edit.forms[t] + out[b:]
                if edit.insert_before:
                    a = spans[edit.insert_before[0]][0]
                    out = out[:a] + edit.insert_before[1] + " " + out[a:]
                    new = edit.insert_before[1] + " " + new
                if out != text:
                    return out, GrammarViolation(rule.rule_id, rule.category, rule.description, old, new, spans[ids[0]][0])
        return None

    @staticmethod
    def _token_spans(text: str, sent: ParsedSentence) -> Dict[int, Tuple[int, int]]:
        spans, pos = {}, 0
        for tok in sent.tokens:
            start = text.index(tok.form, pos)
            pos = start + len(tok.form)
            spans[tok.id] = (start, pos)
        return spans

    # ---------- token-level repairs: yield candidate spellings ----------

    @staticmethod
    def _erg_gemination(w: str) -> Iterator[str]:
        if w.endswith("მა"):
            yield w[:-2] + "მმა"

    @staticmethod
    def _erg_consonant(w: str) -> Iterator[str]:
        if w.endswith("მ") and w[-2] not in VOWELS:
            yield w + "ა"

    @staticmethod
    def _erg_vowel(w: str) -> Iterator[str]:
        if w.endswith("მა") and w[-3] in VOWELS:
            yield w[:-1]

    @staticmethod
    def _drop_dative(w: str, pp: str) -> Iterator[str]:
        if w.endswith("ს" + pp):
            yield w[:-len(pp) - 1] + pp

    @staticmethod
    def _comitative(w: str) -> Iterator[str]:
        if w.endswith("სთან"):
            yield w[:-4] + "თან"
        elif w.endswith("თან"):
            yield w[:-3] + "სთან"

    def _genitive_enclitic(self, w: str, pp: str) -> Iterator[str]:
        if not w.endswith(pp):
            return
        host = w[:-len(pp)]
        for h in (host, host[:-1], host + "ი"):
            for a in self.fst.analyze(h) if h else []:
                if a.pos == "NOUN" and a.source == "lexicon":
                    form = self.fst.reinflect(a, case="Gen", postposition=pp)
                    if form:
                        yield form

    def _syncope(self, w: str) -> Iterator[str]:
        for full, short in self._sync_stems:
            if w.startswith(full):
                yield short + w[len(full):]

    @staticmethod
    def _truncation(w: str) -> Iterator[str]:
        for vowel in "აე":
            for ending in ("ის", "ით", "ებ"):
                for m in re.finditer(vowel + ending, w):
                    yield w[:m.start()] + w[m.start() + 1:]

    @staticmethod
    def _plural_i_stem(w: str) -> Iterator[str]:
        if w.endswith("ენ"):
            yield w[:-2] + "იან"

    @staticmethod
    def _ejective(w: str) -> Iterator[str]:
        pairs = [*EJECTIVE_PAIRS, *((b, a) for a, b in EJECTIVE_PAIRS)]
        for i, ch in enumerate(w):
            for a, b in pairs:
                if ch == a:
                    yield w[:i] + b + w[i + 1:]

    @staticmethod
    def _double_vowel(w: str) -> Iterator[str]:
        for i, ch in enumerate(w):
            if ch in VOWELS:
                yield w[:i] + ch + w[i:]

    @staticmethod
    def _undouble(w: str) -> Iterator[str]:
        for i in range(1, len(w)):
            if w[i] == w[i - 1]:
                yield w[:i] + w[i + 1:]

    # ---------- clause-level repairs ----------

    @staticmethod
    def _reliable(np: Optional[NounPhrase]) -> bool:
        """Trust guessed nouns only when their ending is unambiguous."""
        if np is None or np.head.analysis is None or np.head.upos not in ("NOUN", "PROPN"):
            return False
        a = np.head.analysis
        return a.source == "lexicon" or a.tags.get("number") == "Plur" or a.tags.get("case") == "Erg"

    def _recase(self, np: NounPhrase, case: str) -> Optional[Edit]:
        """Put a whole noun phrase (head, modifiers, conjuncts) into another case."""
        forms: Dict[int, str] = {}
        for part in (np, *np.conjuncts):
            if part.head.analysis is None:
                return None
            head = self.fst.reinflect(part.head.analysis, case=case)
            if head is None:
                return None
            forms[part.head.id] = head
            for m in part.modifiers:
                if m.analysis is not None and m.upos in ("ADJ", "NUM", "DET"):
                    forms[m.id] = self._agree(m, case)
            if part.name is not None and part.name.analysis is not None:
                forms[part.name.id] = self.fst.reinflect(part.name.analysis, case=case) or part.name.form
        return Edit(forms)

    def _agree(self, tok: Token, case: str) -> str:
        """Modifier form agreeing with ``case``."""
        if tok.lemma in ("ეს", "ის"):
            return {"ეს": "ეს", "ის": "ის"}[tok.lemma] if case == "Nom" else {"ეს": "ამ", "ის": "იმ"}[tok.lemma]
        return self.fst.generate_adjective(tok.lemma, case)

    def _swap_verb(self, tok: Token, **changes: str) -> Optional[Edit]:
        form = self.fst.reinflect(tok.analysis, **changes) if tok.analysis else None
        return Edit({tok.id: form}) if form and form != tok.form else None

    def _finite(self, clause: Clause, valencies: Tuple[str, ...], series: Tuple[str, ...]) -> Optional[Token]:
        v = clause.verb
        if v is None or v.upos != "VERB" or v.analysis is None or v.analysis.source != "lexicon":
            return None
        return v if v.tags.get("valency") in valencies and v.tags["series"] in series else None

    def _modifier(self, sent: ParsedSentence, clause: Clause, cases: Tuple[str, ...]) -> Iterator[Edit]:
        ids = {t.id for t in clause.tokens}
        for tok in sent.tokens:
            if tok.id not in ids or tok.upos not in ("ADJ", "NUM") or tok.analysis is None or tok.tags.get("copula"):
                continue
            head = self._modified_noun(sent, tok)
            if head is None or head.analysis is None or head.tags["case"] not in cases:
                continue
            fixed = self._agree(tok, head.tags["case"])
            if fixed != tok.form:
                yield Edit({tok.id: fixed})

    @staticmethod
    def _modified_noun(sent: ParsedSentence, adj: Token) -> Optional[Token]:
        """Noun an adjective must agree with; None when it agrees with some noun of its genitive chain (or modifies none)."""
        options = {a.tags.get("case") for a in adj.alternatives if a.pos == adj.upos}
        last: Optional[Token] = None
        for t in sent.tokens[adj.id:]:
            if t.upos in ("ADJ", "NUM", "DET") and not t.tags.get("copula"):
                continue
            if t.upos not in ("NOUN", "PROPN") or t.analysis is None:
                break
            if t.tags.get("case") in options:
                return None
            last = t
            if t.tags.get("case") != "Gen" or t.tags.get("postposition"):
                break
        predicative = adj.head and sent.tokens[adj.head - 1].upos == "VERB" and last is not None and last.id != adj.id + 1
        return None if predicative else last

    def _quantified(self, sent: ParsedSentence, clause: Clause, pos: str) -> Iterator[Edit]:
        for np in self._all_nps(clause.nps):
            quant = next((m for m in np.modifiers if m.upos == pos), None)
            if quant is None or np.number != "Plur" or np.head.analysis is None or np.head.analysis.source != "lexicon":
                continue
            if pos == "DET" and quant.lemma not in ("ყველა", "თითოეული", "არცერთი", "ნებისმიერი"):
                continue
            form = self.fst.reinflect(np.head.analysis, number="Sing")
            if form:
                yield Edit({np.head.id: form})

    def _all_nps(self, nps: List[NounPhrase]) -> Iterator[NounPhrase]:
        for np in nps:
            yield np
            yield from self._all_nps(np.genitives)
            yield from self._all_nps(np.conjuncts)

    def _modal_optative(self, sent: ParsedSentence, clause: Clause) -> Iterator[Edit]:
        v = clause.verb
        if clause.modal is None or clause.modal.form not in MODALS or v is None or v.analysis is None or v.analysis.source != "lexicon" or v.upos != "VERB":
            return
        if v.tags["screeve"] in ("Optative", "Pluperfect", "Aorist"):
            return
        edit = self._swap_verb(v, screeve="Optative")
        if edit:
            yield edit

    def _ergative_subject(self, sent: ParsedSentence, clause: Clause, vowel_stem: bool) -> Iterator[Edit]:
        v = self._finite(clause, ("tr", "ditr", "unerg"), ("II",))
        if v is None or v.tags["person"] != "3" or clause.relative is not None:
            return
        structure = self.parser.arguments(sent, clause)
        bad = structure.relation("ungrammatical_subj")
        subject = bad.np if bad else None
        obj = structure.relation("obj")
        if subject is None and "subj" in structure.missing and obj is not None and obj.np is not None and obj.np.case == "Nom" and obj.np.animacy in ("animate", "organisation"):
            dative = structure.relation("iobj")  # *ექიმი წამალს დანიშნა: both core cases are Series I cases
            if (dative is not None and dative.np is not None and dative.np.animacy == "inanimate") or v.tags["valency"] == "unerg":
                subject = obj.np
        if subject is None and "subj" in structure.missing and obj is not None and obj.np is not None and structure.relation("ccomp") is not None:
            subject = obj.np  # *კვლევა დაამტკიცა, რომ ...: the clause is the object, so the nominative must be the subject
        if subject is None and v.tags["valency"] == "unerg" and "subj" in structure.missing:
            subject = next((n for n in structure.unlicensed if n.case == "Nom"), None)
        if subject is None or not self._reliable(subject) or (subject.head.lemma[-1] in "აეოუ") != vowel_stem:
            return
        edit = self._recase(subject, "Erg")
        if edit:
            yield edit

    def _series2_object(self, sent: ParsedSentence, clause: Clause) -> Iterator[Edit]:
        v = self._finite(clause, ("tr", "ditr"), ("II",))
        if v is None or clause.light:
            return
        structure = self.parser.arguments(sent, clause)
        subj, dative = structure.relation("subj"), structure.relation("iobj")
        if "obj" not in structure.missing or subj is None or dative is None or dative.np is None or v.analysis is None or v.analysis.entry.get("io_patient"):
            return
        if dative.np.animacy == "inanimate" and self._reliable(dative.np):
            edit = self._recase(dative.np, "Nom")
            if edit:
                yield edit

    def _series1_subject(self, sent: ParsedSentence, clause: Clause) -> Iterator[Edit]:
        v = self._finite(clause, ("tr", "ditr", "unerg"), ("I",))
        if v is None:
            return
        for np in self.parser.arguments(sent, clause).unlicensed:
            if np.case == "Erg" and self._reliable(np):
                edit = self._recase(np, "Nom")
                if edit:
                    yield edit

    def _series1_object(self, sent: ParsedSentence, clause: Clause) -> Iterator[Edit]:
        v = self._finite(clause, ("tr", "ditr"), ("I",))
        if v is None or clause.light:
            return
        structure = self.parser.arguments(sent, clause)
        if "obj" not in structure.missing:
            return
        for np in structure.unlicensed:
            if np.case == "Nom" and np.is_bare and self._reliable(np):
                edit = self._recase(np, "Dat")
                if edit:
                    yield edit

    def _unaccusative_subject(self, sent: ParsedSentence, clause: Clause) -> Iterator[Edit]:
        v = self._finite(clause, ("unacc",), ("I", "II"))
        if v is None:
            return
        structure = self.parser.arguments(sent, clause)
        for np in structure.unlicensed:
            if np.case == "Erg" and "subj" in structure.missing and self._reliable(np):
                edit = self._recase(np, "Nom")
                if edit:
                    yield edit

    def _experiencer(self, sent: ParsedSentence, clause: Clause) -> Iterator[Edit]:
        v = self._finite(clause, ("indir",), ("I", "II", "III"))
        if v is None or v.tags["person"] != "3":
            return
        structure = self.parser.arguments(sent, clause)
        if "subj" not in structure.missing:
            return
        theme = structure.relation("obj")
        pool = [n for n in structure.unlicensed if n.case in ("Nom", "Erg") and n.is_bare]
        if theme is not None and theme.np is not None and theme.np.animacy in ("animate", "organisation"):
            pool.insert(0, theme.np)
        for np in pool:
            if np.animacy in ("animate", "organisation") and self._reliable(np):
                edit = self._recase(np, "Dat")
                if edit:
                    yield edit
                return

    def _subject_np(self, sent: ParsedSentence, clause: Clause) -> Optional[NounPhrase]:
        arg = self.parser.arguments(sent, clause).relation("subj")
        return arg.np if arg is not None and arg.np is not None and arg.np is not clause.shared_subject else None

    def _plural_subject(self, sent: ParsedSentence, clause: Clause) -> Iterator[Edit]:
        v = clause.verb
        if v is None or v.upos != "VERB" or v.analysis is None or v.tags.get("valency") in ("indir", "modal", "cop") or v.tags["series"] == "III" or v.tags["person"] != "3":
            return
        np = self._subject_np(sent, clause)
        if np is None or np.number != "Plur" or np.animacy != "animate" or np.quantifier in ("ყველა", "არცერთი") or not self._reliable(np):
            return
        if any(a.tags.get("number") == "Plur" and a.tags.get("person") == "3" for a in v.alternatives):
            return
        edit = self._swap_verb(v, number="Plur")
        if edit:
            yield edit

    def _singular_subject(self, sent: ParsedSentence, clause: Clause) -> Iterator[Edit]:
        v = self._finite(clause, ("tr", "ditr", "unerg", "unacc"), ("I", "II"))
        if v is None or v.tags["person"] != "3" or v.tags["number"] != "Plur":
            return
        np = self._subject_np(sent, clause)
        if np is None or np.number != "Sing" or np.conjuncts or np.head.upos == "PRON" or np.head.analysis is None or np.head.analysis.source != "lexicon":
            return
        if any(a.tags.get("number") == "Sing" and a.tags.get("person") == "3" for a in v.alternatives):
            return
        edit = self._swap_verb(v, number="Sing")
        if edit:
            yield edit

    def _pronoun_subject(self, sent: ParsedSentence, clause: Clause) -> Iterator[Edit]:
        v = self._finite(clause, ("tr", "ditr", "unerg", "unacc"), ("I", "II"))
        if v is None:
            return
        pron = next((n.head for n in clause.nps if n.head.upos == "PRON" and n.head.tags.get("person") in ("1", "2") and n.is_bare), None)
        if pron is None:
            return
        person, number = pron.tags["person"], pron.tags["number"]
        for a in v.alternatives:
            if (a.tags.get("person"), a.tags.get("number")) == (person, number) or a.tags.get("obj_person") == person:
                return
        rivals = [n for n in clause.nps if n.head is not pron and n.is_bare and n.case == case_frame(v.tags["valency"], v.tags["series"])["subj"] and n.animacy in ("animate", "organisation")]
        edit = None if rivals else self._swap_verb(v, person=person, number=number, obj_person="3")
        if edit:
            yield edit

    def _experiencer_number(self, sent: ParsedSentence, clause: Clause) -> Iterator[Edit]:
        v = self._finite(clause, ("indir",), ("I",))
        np = self._subject_np(sent, clause) if v is not None else None
        if v is None or np is None or np.number != "Plur" or np.animacy != "animate" or v.tags["number"] != "Sing" or v.tags["person"] != "3" or not self._reliable(np):
            return
        edit = self._swap_verb(v, number="Plur")
        if edit:
            yield edit

    def _adposition_case(self, sent: ParsedSentence, clause: Clause) -> Iterator[Edit]:
        for np in clause.nps:
            if np.adposition is None or np.adposition.lemma in ("შორის",) or np.case in ("Gen", "") or not self._reliable(np):
                continue
            edit = self._recase(np, "Gen")
            if edit:
                yield edit

    def _negative_concord(self, sent: ParsedSentence, clause: Clause) -> Iterator[Edit]:
        if clause.negation is not None or clause.verb is None or clause.verb.upos != "VERB":
            return
        if any(np.quantifier == "არცერთი" for np in clause.nps):
            yield Edit({}, (clause.verb.id, "არ"))
