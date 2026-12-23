"""Syntax-directed translation of Georgian sentences into first-order logic with deontic operators.

Each production of the grammar below carries a semantic action (Montague style): an NP denotes a quantifier with a
restrictor, a clause denotes a formula in which every NP owns its variable. The parser supplies the derivation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from src.fol_translator.logic import FOLNode, conj, disj, extrude, free_terms, implies, modal, neg, normal_key, parse_fol, pred, quant, rename_variables
from src.morphology.fst import GeorgianFST
from src.syntax.parser import OBJECT_CONTROL_VERBS, UNIVERSAL_WORDS, Argument, Clause, NounPhrase, ParsedSentence, SentenceParser, Token

__all__ = ["FOLNode", "FOLTranslationError", "GeorgianFOLTranslator", "PRODUCTIONS", "normal_key", "parse_fol"]

# production id -> (syntactic rule, semantic action)
PRODUCTIONS: Dict[str, Tuple[str, str]] = {
    "NP_UNIV": ("NP → ყველა|თითოეული|ნებისმიერი N'", "NP.sem = λQ. ∀x (N'(x) → Q(x))"),
    "NP_NEG": ("NP → არცერთი N'  (S has არ)", "NP.sem = λQ. ¬∃x (N'(x) ∧ Q(x))"),
    "NP_EXIST": ("NP → N'", "NP.sem = λQ. ∃x (N'(x) ∧ Q(x))"),
    "NP_GENERIC": ("NP → N'  (subject of a norm)", "NP.sem = λQ. ∀x (N'(x) → Q(x))"),
    "NP_NAME": ("NP → PROPN", "NP.sem = λQ. Q(name)"),
    "NP_ANAPHOR": ("NP → N'  (N already introduced)", "NP.sem = λQ. Q(x_i)"),
    "N_MOD": ("N' → ADJ N'", "N'.sem = λx. N(x) ∧ ADJ(x)"),
    "N_GEN": ("N' → NP[Gen] N'", "N'.sem = λx. N(x) ∧ ∃y (NP(y) ∧ Of(x, y))"),
    "N_REL": ("N' → N' , რომელიც S", "N'.sem = λx. N(x) ∧ S(x)"),
    "NP_CONJ": ("NP → NP და|ან NP", "NP.sem = λQ. NP1(Q) ∧|∨ NP2(Q)"),
    "S_VERB": ("S → NP* V", "S.sem = NP1(λx. NP2(λy. V(x, y)))"),
    "S_COP": ("S → NP N|ADJ არის|-ა", "S.sem = NP(λx. Pred(x))"),
    "S_EXIST": ("S → არსებობს NP", "S.sem = ∃x N'(x)"),
    "S_NEG": ("S → NP არ VP", "S.sem = NP(λx. ¬VP(x));  ყველა … არ: ¬∀"),
    "S_OBL": ("S → NP ვალდებულია|უნდა S[opt]", "S.sem = NP(λx. O(S(x)))"),
    "S_PERM": ("S → NP აქვს უფლება|შეუძლია S[opt]", "S.sem = NP(λx. P(S(x)))"),
    "S_IMPERS": ("S → სავალდებულოა|აუცილებელია|დასაშვებია|დაუშვებელია|კანონი მოითხოვს (რომ) S[NP opt]", "S.sem = NP(λx. O|P|O¬ (S(x)));  NP_NEG: O(¬∃x S(x))"),
    "S_FORBID": ("S → NP დაუშვებელია|აკრძალულია PP*", "S.sem = ∀x (N'(x) ∧ PP(x) → ¬Permitted(x))"),
    "S_FORBID_AG": ("S → NP[Dat] ეკრძალება NP[action]", "S.sem = NP(λx. O(¬action(x)))"),
    "S_COND": ("S → თუ S1 , (მაშინ) S2", "S.sem = ∀x̄ (S1(x̄) → S2(x̄))"),
    "S_CONJ": ("S → S და|ან|მაგრამ S", "S.sem = S1 ∧|∨ S2"),
    "PP_WITHOUT": ("PP → NP[Gen] გარეშე", "PP.sem = λx. ¬∃y (NP(y) ∧ With(x, y))"),
    "PP_REL": ("PP → NP + postposition", "PP.sem = λx. ∃y (NP(y) ∧ Rel(x, y))"),
    "S_COMP": ("S → NP V , რომ S", "S.sem = NP(λx. V(x) ∧ S)"),
}
OBLIQUE_SYMBOLS = {"Location": "In", "Domain": "In", "Instrument": "Using", "Purpose": "For", "Beneficiary": "For", "Topic": "About", "Cause": "DueTo", "Basis": "BasedOn", "Source": "From",
                   "Goal": "To", "Comitative": "With", "Time": "During", "Instead": "InsteadOf", "Against": "Against", "Between": "Between"}
PERSON_CONSTANTS = {"1Sing": "speaker", "2Sing": "addressee", "1Plur": "speakers", "2Plur": "addressees"}


class FOLTranslationError(ValueError):
    """The sentence has no predication the grammar can translate."""


@dataclass
class _Ref:
    """Discourse referent: a term and the noun lemma that introduced it."""

    term: str
    lemma: str
    symbol: str
    source: int  # id of the noun phrase, so that a phrase used twice (distributed subject) keeps one referent


Body = Callable[[str], FOLNode]


class GeorgianFOLTranslator:
    """Translates one sentence at a time; the derivation trace lists the productions used."""

    def __init__(self, fst: Optional[GeorgianFST] = None, parser: Optional[SentenceParser] = None) -> None:
        self.parser = parser or SentenceParser(fst)
        self._verb_gloss = {e["lemma"]: e["en"] for pos, e in reversed(self.parser.fst.entries.values()) if pos == "VERB" and e["valency"] in ("tr", "ditr")}
        self._trace: List[str] = []
        self._refs: List[_Ref] = []
        self._counter = 0
        self._sorts: Set[str] = set()

    # ---------- symbols ----------

    @staticmethod
    def _pascal(gloss: str) -> str:
        return "".join(w[:1].upper() + w[1:] for w in re.split(r"[^A-Za-z0-9]+", gloss) if w)

    def _symbol(self, tok: Token) -> str:
        """Predicate symbol of a noun/adjective: its English gloss, or a transliteration for unknown words."""
        gloss = tok.analysis.entry.get("en", "") if tok.analysis else ""
        symbol = self._pascal(gloss) or self._transliterate(tok.lemma)
        self._sorts.add(symbol)
        return symbol

    @staticmethod
    def _transliterate(word: str) -> str:
        table = dict(zip("აბგდევზთიკლმნოპჟრსტუფქღყშჩცძწჭხჯჰ", "a b g d e v z t i k l m n o p zh r s t u p k gh q sh ch ts dz ts ch kh j h".split()))
        return "".join(table.get(ch, "") for ch in word).capitalize() or "Entity"

    def _verb_symbol(self, clause: Clause) -> str:
        if clause.light:
            return self._pascal(clause.light[1].split("/")[0])
        entry = clause.verb.analysis.entry if clause.verb and clause.verb.analysis else {}
        base = entry.get("en", "")
        if base.startswith("be ") and entry.get("en_part") and entry["lemma"] in self._verb_gloss:
            base = self._verb_gloss[entry["lemma"]]  # passive ტარდება shares the symbol of ატარებს
        return self._pascal(base) or self._transliterate(clause.verb.lemma if clause.verb else "")

    def _fresh(self) -> str:
        self._counter += 1
        return f"t{self._counter}"

    def _use(self, production: str) -> None:
        self._trace.append(production)

    # ---------- noun phrases ----------

    def _restrictor(self, np: NounPhrase, term: str) -> FOLNode:
        parts = [pred(self._symbol(np.head), term)]
        for m in np.modifiers:
            if m.upos in ("ADJ", "NOUN"):
                self._use("N_MOD")
                parts.append(pred(self._symbol(m), term))
        for g in np.genitives:
            self._use("N_GEN")
            relation = "In" if g.postposition else "Of"
            parts.append(self._apply(g, lambda t: pred(relation, term, t)))
        relative = self._relatives.get(id(np))
        if relative is not None:
            self._use("N_REL")
            parts.append(self._clause(relative, {id(relative.relative): term}))
        return conj(*parts)

    def _apply(self, np: NounPhrase, body: Body, generic: bool = False) -> FOLNode:
        """NP.sem(body): bind the phrase's variable around ``body``."""
        if np.conjuncts:
            self._use("NP_CONJ")
            members = [NounPhrase(np.head, np.modifiers, np.genitives, name=np.name), *np.conjuncts]
            joiner = disj if any(c.coordinator is not None and c.coordinator.form == "ან" for c in np.conjuncts) else conj
            return joiner(*(self._apply(m, body, generic) for m in members))
        if np.head.upos == "PROPN" or np.name is not None or self._unknown_name(np):
            name = np.name if np.name is not None else np.head
            self._use("NP_NAME")
            term = self._pascal(name.analysis.entry.get("en", "") if name.analysis else "") or self._transliterate(name.lemma)
            sort = [pred(self._symbol(np.head), term)] if np.name is not None else []
            return conj(*sort, body(term))
        if np.head.upos == "PRON":
            person = np.head.tags.get("person", "3") + np.head.tags.get("number", "Sing")
            return body(PERSON_CONSTANTS.get(person, self._refs[-1].term if self._refs else "it"))
        adjectives = {self._symbol(m) for m in np.modifiers if m.upos == "ADJ"}
        known = next((r for r in reversed(self._refs) if r.source == id(np) or (r.lemma == np.head.lemma and not np.genitives and adjectives <= self._introduced[r.term])), None)
        if known is not None and np.quantifier not in UNIVERSAL_WORDS and np.quantifier != "არცერთი":
            self._use("NP_ANAPHOR")  # a phrase that adds a new restriction (the main group vs the control group) is a new referent
            return body(known.term)
        term = self._fresh()
        self._refs.append(_Ref(term, np.head.lemma, self._symbol(np.head), id(np)))
        self._introduced[term] = adjectives
        restrictor = self._restrictor(np, term)
        inner = body(term)
        if np.quantifier == "არცერთი":
            self._use("NP_NEG")
            return neg(quant("∃", term, conj(restrictor, inner)))
        if np.quantifier in UNIVERSAL_WORDS or generic:
            self._use("NP_UNIV" if np.quantifier in UNIVERSAL_WORDS else "NP_GENERIC")
            return quant("∀", term, implies(restrictor, inner))
        self._use("NP_EXIST")
        return quant("∃", term, conj(restrictor, inner))

    @staticmethod
    def _unknown_name(np: NounPhrase) -> bool:
        """Mkhedruli has no capitals: a bare out-of-vocabulary noun (ივანე) is read as a proper name."""
        return np.head.analysis is not None and np.head.analysis.source == "guesser" and np.is_bare and not np.quantifier and not np.modifiers and not np.genitives and np.head.tags.get("number") == "Sing"

    # ---------- clauses ----------

    def _obliques(self, args: List[Argument], term: str) -> List[FOLNode]:
        out = []
        for a in args:
            if a.relation != "obl" or a.np is None:
                continue
            if a.role == "Without":
                self._use("PP_WITHOUT")
                out.append(neg(self._apply(a.np, lambda t: pred("With", term, t))))
            elif a.role in OBLIQUE_SYMBOLS:
                self._use("PP_REL")
                symbol = {"შემდეგ": "After", "წინ": "Before"}.get(a.np.postposition, OBLIQUE_SYMBOLS[a.role])
                out.append(self._apply(a.np, lambda t, s=symbol: pred(s, term, t)))  # type: ignore[misc]
        return out

    def _clause(self, clause: Clause, bound: Optional[Dict[int, str]] = None, subject: Optional[str] = None) -> FOLNode:
        """S.sem of one clause. ``bound`` maps relative pronouns to terms, ``subject`` is a controlled subject."""
        sent, bound = self._sent, dict(bound or {})
        structure = self.parser.arguments(sent, clause)
        args = structure.arguments
        complements = [c for c in sent.children(clause) if c.kind == "complement"]
        force = clause.modality
        content = sent.norm_content(clause)
        if content is not None:
            return self._modal_clause(clause, args, content, bound, subject)
        if force == "forbid" or (force == "permit" and clause.anchor is not None and clause.anchor.upos == "ADJ") or (force == "oblige" and clause.anchor is not None and clause.anchor.lemma == "დავალება"):
            return self._deontic_nominal(clause, args, force)
        core = [a for a in args if a.relation in ("subj", "obj", "iobj", "ungrammatical_subj") and (a.np is not None or a.person[:1] in "12")]
        predicate_np = next((a.np for a in args if a.relation == "pred" and a.np is not None), None)
        exist = clause.verb is not None and clause.verb.lemma == "არსებობა"
        negated = clause.negated
        modal_kind = clause.modality if clause.modal is not None else ""
        sentential_negation = negated and modal_kind != "oblige" and any(a.np is not None and a.np.quantifier in UNIVERSAL_WORDS for a in core if a.relation == "subj")
        concord = negated and any(a.np is not None and a.np.quantifier == "არცერთი" for a in core)
        inner_negation = negated and not sentential_negation and not concord and not exist
        order = {"subj": 0, "ungrammatical_subj": 0, "iobj": 1, "obj": 2}
        core.sort(key=lambda a: order[a.relation])

        def operators(formula: FOLNode) -> FOLNode:
            """Negation and უნდა / შეიძლება take scope under the subject and over everything else."""
            if inner_negation:
                self._use("S_NEG")
            if modal_kind == "oblige":  # არ უნდა p = O(¬p);  არცერთი … არ უნდა p = ¬∃x P(p)
                self._use("S_OBL")
                return modal("P", formula) if concord else modal("O", neg(formula) if inner_negation else formula)
            if modal_kind == "permit":  # არ შეიძლება p = ¬P(p)
                self._use("S_PERM")
                formula = modal("P", formula)
            return neg(formula) if inner_negation else formula

        def nest(rest: List[Argument], terms: Dict[str, str]) -> FOLNode:
            if "scoped" not in terms and (not rest or rest[0].relation not in ("subj", "ungrammatical_subj")):
                return operators(nest(rest, {**terms, "scoped": ""}))
            if not rest:
                return self._predicate(clause, args, terms, predicate_np, exist)
            a, tail = rest[0], rest[1:]
            if a.np is None:
                return nest(tail, {**terms, a.relation: PERSON_CONSTANTS[a.person]})
            if id(a.np) in bound:
                return nest(tail, {**terms, a.relation: bound[id(a.np)]})
            if a.relation == "subj" and subject is not None:
                return nest(tail, {**terms, a.relation: subject})
            generic = a.relation == "subj" and force == "oblige" and self._scope == "main"
            return self._apply(a.np, lambda t: nest(tail, {**terms, a.relation: t}), generic)

        formula = nest(core, {})
        if sentential_negation or (exist and negated):
            self._use("S_NEG")
            formula = neg(formula)
        for comp in complements:
            self._use("S_COMP")
            reported = self._clause(comp)
            for c in sent.children(comp, "conj"):
                self._use("S_CONJ")
                reported = (disj if c.marker is not None and c.marker.form == "ან" else conj)(reported, self._clause(c))
            formula = conj(formula, reported)
        return formula

    def _predicate(self, clause: Clause, args: List[Argument], terms: Dict[str, str], predicate_np: Optional[NounPhrase], exist: bool) -> FOLNode:
        """Innermost formula once every participant has a term."""
        subject = terms.get("subj") or terms.get("ungrammatical_subj") or terms.get("obj") or ""
        ordered = [terms[r] for r in ("subj", "ungrammatical_subj", "obj", "iobj") if r in terms]
        if exist:
            self._use("S_EXIST")
            extra = self._obliques(args, subject)
            return conj(*extra) if extra else pred("Exists", subject)
        copular = clause.verb is None or clause.verb.tags.get("valency") == "cop"
        if copular and (clause.predicate is not None or predicate_np is not None):
            self._use("S_COP")
            if predicate_np is not None and predicate_np.head.upos == "NOUN":
                core = self._restrictor(predicate_np, subject)
            elif clause.predicate is not None:
                core = pred(self._symbol(clause.predicate), subject)
            else:
                core = self._restrictor(predicate_np, subject) if predicate_np else pred("Entity", subject)
        else:
            self._use("S_VERB")
            core = pred(self._verb_symbol(clause), *ordered)
        return conj(core, *self._obliques(args, subject)) if subject else core

    def _modal_clause(self, clause: Clause, args: List[Argument], comp: Clause, bound: Dict[int, str], subject: Optional[str]) -> FOLNode:
        """ვალდებულია / აქვს უფლება / შეუძლია / სავალდებულოა + optative clause (and its coordinated clauses)."""
        source_verb = clause.verb is not None and clause.verb.lemma in OBJECT_CONTROL_VERBS  # კანონი ავალდებულებს ექიმს: the law is not the bearer
        controller = next((a for a in args if a.relation in (("obj", "iobj") if source_verb else ("subj", "iobj"))), None)
        if controller is None and source_verb:  # მოითხოვს ექიმისგან
            controller = next((a for a in args if a.np is not None and a.np is self.parser.bearer(clause)), None)
            args = [a for a in args if a is not controller]
        siblings = self._sent.children(comp, "conj")
        disjunctive = any(c.marker is not None and c.marker.form == "ან" for c in siblings)
        first, others = [comp], []
        for c in siblings:
            if disjunctive or self.parser.overt_subject(c) is None:
                (others[-1] if others else first).append(c)
            else:
                others.append([c])  # … და ექიმმა დაიცვას: a second norm with its own bearer
        formula = self._norm(clause, args, first, controller, bound, subject, disjunctive)
        return conj(formula, *(self._norm(clause, args, content, None, bound, None, disjunctive) for content in others))

    def _norm(self, clause: Clause, args: List[Argument], content: List[Clause], controller: Optional[Argument], bound: Dict[int, str], subject: Optional[str], disjunctive: bool) -> FOLNode:
        """NP(λx. O(S(x))). The bearer is the matrix participant or, for an impersonal predicate, the subject of the content clause."""
        operator = {"oblige": "O", "permit": "P", "forbid": "F"}[clause.modality]
        own = self.parser.overt_subject(content[0]) if controller is None and subject is None else None
        bearer = controller.np if controller is not None else own
        negative_bearer = controller is not None and bearer is not None and bearer.quantifier == "არცერთი"

        def body(term: str, narrow: bool = False) -> FOLNode:
            """``narrow``: every content clause binds its own subject under the operator."""
            shared = [not narrow and (self.parser.overt_subject(c) is None or self.parser.overt_subject(c) is own) for c in content]
            parts = [self._clause(c, subject=term if s else None) for c, s in zip(content, shared)]
            joined = disj(*parts) if disjunctive else conj(*parts)
            conditions = self._obliques(args, term)
            self._use("S_IMPERS" if own is not None else "S_OBL" if operator == "O" else "S_PERM")
            core = modal("O", neg(joined)) if operator == "F" else modal(operator, joined)
            return conj(neg(core) if clause.negated and not negative_bearer else core, *conditions)

        if subject is not None or (controller is None and own is None):
            return body(subject or "it")
        if own is not None and (own.quantifier == "არცერთი" or (clause.negated and own.quantifier in UNIVERSAL_WORDS)):
            return body("it", narrow=True)  # სავალდებულოა არცერთმა … არ: O(¬∃x …);  არ არის სავალდებულო ყველამ: ¬O(∀x …)
        if bearer is None:
            return body(PERSON_CONSTANTS[controller.person] if controller is not None else "it")
        if id(bearer) in bound:
            return body(bound[id(bearer)])
        return self._apply(bearer, body, generic=self._scope == "main")

    def _deontic_nominal(self, clause: Clause, args: List[Argument], force: str) -> FOLNode:
        """X დაუშვებელია (Y-ის გარეშე); ექიმს ეკრძალება X; კანონი კრძალავს X-ს."""
        action = next((a.np for a in args if a.role in ("Theme", "Patient") and a.np is not None and a.relation in ("subj", "obj")), None)
        if action is None:
            raise FOLTranslationError("Deontic predicate without an action or object.")
        agent = next((a.np for a in args if a.relation == "iobj" and a.role == "Agent" and a.np is not None), None)
        if agent is not None:
            self._use("S_FORBID_AG" if force == "forbid" else "S_OBL")
            symbol = self._pascal(self._verb_gloss.get(action.head.lemma, "")) or self._symbol(action.head)

            def act(term: str) -> FOLNode:
                inner = self._apply(action.genitives[-1], lambda t: conj(pred(symbol, term, t), *self._obliques(args, t))) if action.genitives else pred(symbol, term)
                return modal("O", neg(inner) if force == "forbid" else inner)

            return self._apply(agent, act, generic=self._scope == "main")
        self._use("S_FORBID")
        term = self._fresh()
        self._refs.append(_Ref(term, action.head.lemma, self._symbol(action.head), id(action)))
        self._introduced[term] = set()
        condition = conj(self._restrictor(action, term), *self._obliques(args, term))
        permitted = pred("Permitted", term)
        return quant("∀", term, implies(condition, neg(permitted) if (force == "forbid") != clause.negated else permitted))

    # ---------- sentence ----------

    def _close(self, node: FOLNode) -> Tuple[List[str], FOLNode]:
        """Pull the leading existentials of an antecedent out as universally quantified variables."""
        if node.node_type == "Quantifier" and node.symbol == "∃" and node.variable is not None:
            inner_vars, body = self._close(node.children[0])
            return [node.variable, *inner_vars], body
        if node.node_type == "And":
            variables: List[str] = []
            parts = []
            for c in node.children:
                inner, body = self._close(c)
                variables += inner
                parts.append(body)
            return variables, conj(*parts)
        return [], node

    def _sentence(self, sent: ParsedSentence) -> FOLNode:
        conditions = [c for c in sent.clauses if c.kind == "conditional" and c.anchor is not None]
        tops = [c for c in sent.clauses if c.kind in ("main", "conj", "parataxis") and c.anchor is not None and not self._inside_complement(sent, c)]
        if not tops and not conditions:
            raise FOLTranslationError("No finite predicate found.")
        variables: List[str] = []
        antecedents: List[FOLNode] = []
        for c in conditions:
            self._use("S_COND")
            self._scope = "antecedent"
            inner, body = self._close(self._clause(c))
            variables += inner
            antecedents.append(body)
        self._scope = "consequent" if conditions else "main"
        formula: Optional[FOLNode] = None
        for c in tops:
            part = self._clause(c)
            if formula is None:
                formula = part
            else:
                self._use("S_CONJ")
                formula = (disj if c.marker is not None and c.marker.form == "ან" else conj)(formula, part)
        if formula is None:
            raise FOLTranslationError("A conditional clause without a consequent.")
        if conditions:
            formula = implies(conj(*antecedents), formula)
            for v in reversed(variables):
                formula = quant("∀", v, formula)
        return formula

    @staticmethod
    def _inside_complement(sent: ParsedSentence, clause: Clause) -> bool:
        parent = next((c for c in sent.clauses if c.id == clause.parent), None)
        return clause.kind == "conj" and parent is not None and parent.kind == "complement"

    def to_ast(self, sentence: str) -> FOLNode:
        """Formula of a sentence. FAILURE: no translatable predication -> FOLTranslationError."""
        sent = self.parser.parse(sentence)
        self._sent, self._scope = sent, "main"
        self._trace, self._refs, self._counter = [], [], 0
        self._introduced: Dict[str, Set[str]] = {}
        self._relatives: Dict[int, Clause] = {id(c.antecedent): c for c in sent.clauses if c.kind == "relative" and c.antecedent is not None and c.relative is not None}
        return rename_variables(self._bind(self._simplify(self._sentence(sent))))

    def _bind(self, node: FOLNode) -> FOLNode:
        """Every discourse referent must be bound: widen the scope of its quantifier, else introduce it again."""
        node = extrude(node)
        for term in sorted(free_terms(node)):
            ref = next((r for r in self._refs if r.term == term), None)
            if ref is not None:  # FAILURE: antecedent locked under a negation -> a new existential of the same sort
                node = quant("∃", term, conj(pred(ref.symbol, term), node))
        return node

    def _simplify(self, node: FOLNode) -> FOLNode:
        """Drop the dummy Exists(x) conjunct introduced by არსებობს."""
        if node.node_type == "And":
            parts = [self._simplify(c) for c in node.children if not (c.node_type == "Predicate" and c.symbol == "Exists")]
            return conj(*parts)
        children = [self._simplify(c) for c in node.children]
        return FOLNode(node.node_type, node.symbol, node.variable, list(node.args), children)

    def translate(self, sentence: str) -> Dict[str, Any]:
        """Formula, AST and derivation trace of a Georgian sentence."""
        ast = self.to_ast(sentence)
        formula = ast.to_formula()
        used = list(dict.fromkeys(self._trace))
        return {
            "sentence": sentence, "rule_applied": used[-1] if used else "", "fol_formula": formula, "ast": ast.to_dict(),
            "derivation": [{"production": p, "syntax": PRODUCTIONS[p][0], "semantics": PRODUCTIONS[p][1]} for p in used],
            "parser_verified": normal_key(parse_fol(formula)) == normal_key(ast) and not any(re.fullmatch(r"t\d+", t) for t in free_terms(ast)),
        }

    def lexical_axioms(self) -> List[FOLNode]:
        """∀x∀y ¬(V1(x, y) ∧ V2(x, y)) for every antonymous verb pair of the lexicon."""
        out = []
        for a, b in self.parser.fst.lexicon.get("antonyms", []):
            if a in self._verb_gloss and b in self._verb_gloss:
                va, vb = (self._pascal(self._verb_gloss[v]) for v in (a, b))
                out.append(quant("∀", "x", quant("∀", "y", neg(conj(pred(va, "x", "y"), pred(vb, "x", "y"))))))
        return out

    def demonstrate_structures(self) -> List[Dict[str, Any]]:
        """Worked translations of the core structures."""
        return [self.translate(s) for s in (
            "ყველა პაციენტს აქვს უფლება მიიღოს სრული ინფორმაცია.",
            "ყველა ექიმი ვალდებულია დაიცვას სამედიცინო საიდუმლოება და არ გაამჟღავნოს პერსონალური მონაცემები.",
            "არსებობს ბიოლოგიური პრეპარატი, რომელიც ეფექტურად მკურნალობს მძიმე დაავადებას.",
            "არცერთი კლინიკური კვლევა არ ტარდება დამოუკიდებელი ეთიკის კომიტეტის ნებართვის გარეშე.",
            "თუ პრეპარატი იწვევს მძიმე გვერდით რეაქციას, მაშინ ექიმი ვალდებულია აცნობოს ფარმაკოვიგილანსის სააგენტოს.",
            "სამედიცინო ჩარევა დაუშვებელია პაციენტის წერილობითი ინფორმირებული თანხმობის გარეშე.",
            "ექიმს ეკრძალება ექსპერიმენტული მედიკამენტის დანიშვნა.",
        )]
