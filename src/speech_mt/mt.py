"""Transfer-based machine translation between Georgian and English.

KA -> EN: parse -> predicate-argument structure -> English clause (SVO order, articles, prepositions, tense, agreement).
EN -> KA: controlled-English grammar -> argument structure -> case frame -> FST generation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.morphology.fst import GeorgianFST
from src.speech_mt.english import MASS_NOUNS, OBJECT_PRONOUNS, SUBJECT_PRONOUNS, THIRD, Agreement, adverb, article, comparative, conjugate, gerund, third_person
from src.syntax.parser import Argument, Clause, NounPhrase, ParsedSentence, SentenceParser, Token, case_frame

PREPOSITIONS = {"ში": "in", "ზე": "on", "თან": "with", "თვის": "for", "გან": "from", "დან": "from", "მდე": "until", "ას": "during", "ისას": "during", "გარეშე": "without", "შესახებ": "about", "მიხედვით": "according to",
                "შემდეგ": "after", "გამო": "because of", "ნაცვლად": "instead of", "შორის": "between", "განმავლობაში": "during", "საფუძველზე": "on the basis of", "მიერ": "by", "წინ": "before",
                "წინააღმდეგ": "against", "მიმართ": "towards", "შედეგად": "as a result of", "დროს": "during", "კენ": "towards", "ვით": "like"}
ROLE_PREPOSITIONS = {"Instrument": "with", "Location": "in", "Time": "", "Extent": "by", "Attribute": "as", "Goal": "to", "Source": "from", "Purpose": "for"}
CONJUNCTIONS = {"და": "and", "ან": "or", "მაგრამ": "but", "ხოლო": "while", "თუმცა": "however"}
SUBORDINATORS_EN = {"თუ": "if", "როდესაც": "when", "როცა": "when", "რადგან": "because", "სანამ": "before", "რომ": "that"}
MIDDLE_ADVERBS = {"immediately", "already", "also", "often", "always", "only", "still", "significantly", "effectively", "accurately", "continuously", "necessarily"}
GOVERNED = {("უარის თქმა", "ზე"): "", ("მითითება", "ზე"): "", ("დახმარება", "ში"): "with", ("ხელმოწერა", "ზე"): "to", ("გაგზავნა", "ში"): "to", ("წარდგენა", "ში"): "to"}
NOUN_PREPOSITIONS = {("ეტაპი", "ზე"): "at", ("მოთხოვნა", ""): "at", ("სასამართლო", "ში"): "in"}
COMPOUND_BLOCKERS = {"article", "copy", "form", "part", "violation", "effect", "increase"}  # take an of-phrase instead of noun compounding
DOUBLE_OBJECT = {"prescribe", "give", "send", "offer", "pay", "ask"}
DETERMINER_QUANTIFIERS = {"every", "each", "no", "some", "any", "both", "my", "your", "their", "our", "this", "that", "what", "which", "another"}


class TranslationError(ValueError):
    """The English input is outside the controlled grammar."""


class GeorgianToEnglishMT:
    """Clause-level transfer from the parser's argument structure."""

    def __init__(self, fst: Optional[GeorgianFST] = None, parser: Optional[SentenceParser] = None) -> None:
        self.parser = parser or SentenceParser(fst)
        lexicon = self.parser.fst.lexicon
        self.collocations: Dict[Tuple[str, str], str] = {tuple(k.split(" ")): v for k, v in lexicon["collocations"].items()}  # type: ignore[misc]
        self._adverb_glosses = set(lexicon["adverbs"].values())
        self._verbs: Dict[str, str] = {}
        for v in lexicon["verbs"]:
            if v["valency"] in ("tr", "ditr", "unerg"):
                self._verbs.setdefault(v["lemma"], v["en"])

    # ---------- words and noun phrases ----------

    def _gloss(self, tok: Token) -> str:
        entry = tok.analysis.entry if tok.analysis else {}
        if entry.get("en"):
            return str(entry["en"])
        self._unknown.append(tok.form)
        return self._romanise(tok.lemma) if tok.upos != "NUM" else tok.form

    @staticmethod
    def _romanise(word: str) -> str:
        """National romanisation. FAILURE: no gloss -> recover with the romanised lemma, reported in unknown_words."""
        table = dict(zip("აბგდევზთიკლმნოპჟრსტუფქღყშჩცძწჭხჯჰ", "a b g d e v z t i k' l m n o p' zh r s t' u p k gh q' sh ch ts dz ts' ch' kh j h".split()))
        return "".join(table.get(ch, ch) for ch in word)

    def _adverb(self, tok: Token) -> str:
        gloss = self._gloss(tok)
        return gloss if gloss in self._adverb_glosses or " " in gloss else adverb(gloss)

    def _purpose(self, tok: Token) -> str:
        """Future participle in the adverbial case: შესაფასებლად -> to evaluate (verb found by its shared stem)."""
        stem = tok.lemma.replace("სა", "", 1)
        best = max(self._verbs, key=lambda v: next((i for i, (a, b) in enumerate(zip(v, stem)) if a != b), min(len(v), len(stem))))
        return f"to {self._verbs[best]}" if best[:4] == stem[:4] else f"for {self._gloss(tok)}"

    def _noun(self, np: NounPhrase) -> str:
        entry = np.head.analysis.entry if np.head.analysis else {}
        return str(entry.get("en_pl") or self._gloss(np.head)) if np.number == "Plur" and entry.get("en") else self._gloss(np.head)

    def _np(self, np: NounPhrase, context: str) -> str:
        """English noun phrase. context: subj | obj | obl | pred | exist | cond (indefinite antecedent)."""
        first = self._simple_np(np, context)
        if not np.conjuncts:
            return first
        parts = [first] + [self._simple_np(c, context) for c in np.conjuncts]
        joiner = "or" if any(c.coordinator is not None and c.coordinator.form == "ან" for c in np.conjuncts) else "and"
        return f"{', '.join(parts[:-1])} {joiner} {parts[-1]}"

    def _simple_np(self, np: NounPhrase, context: str) -> str:
        head = np.head
        if head.upos == "PRON":
            if head.tags.get("person"):
                table = SUBJECT_PRONOUNS if context in ("subj", "cond") else OBJECT_PRONOUNS
                return table[head.tags["person"] + head.tags.get("number", "Sing")]
            return self._gloss(head)
        if head.upos == "PROPN":
            return self._gloss(head)
        words: List[str] = []
        determiner, post = "", ""
        noun = self._noun(np)
        modifiers = list(np.modifiers)
        genitives = list(np.genitives)
        for m in list(modifiers):
            fixed = self.collocations.get((m.lemma, head.lemma))
            if fixed:
                noun = self._pluralise(fixed, noun, np)
                modifiers.remove(m)
        if genitives and not genitives[-1].modifiers and not genitives[-1].genitives:
            fixed = self.collocations.get((genitives[-1].head.form, head.lemma))
            if fixed:
                noun = self._pluralise(fixed, noun, np)
                genitives.pop()
        numeral = False
        having = any(m.lemma == "მქონე" for m in modifiers)  # დაავადების მქონე პაციენტი: a patient with a disease
        modifiers = [m for m in modifiers if m.lemma != "მქონე"]
        linked = [self._gloss(m) for m in modifiers if m.upos == "ADJ"] if np.links else []
        for m in modifiers:
            gloss = self._gloss(m)
            if gloss in linked and len(linked) > 1:  # სამოქალაქო, ადმინისტრაციულ ან სისხლისსამართლებრივ
                if gloss == linked[0]:
                    joiner = "or" if any(t.form == "ან" for t in np.links) else "and"
                    words.append(f"{', '.join(linked[:-1])} {joiner} {linked[-1]}")
                continue
            if gloss == "other" and np.number == "Sing":
                gloss = "another"
            if gloss == "own":
                determiner = "their own"
                continue
            if m.upos == "DET" and gloss in DETERMINER_QUANTIFIERS:
                if gloss == "every" and np.number == "Plur":
                    gloss = "all"
                determiner = {"this": "these", "that": "those"}.get(gloss, gloss) if np.number == "Plur" else gloss
            else:
                numeral = numeral or (m.upos == "NUM" and not gloss.endswith(("st", "nd", "rd", "th")))
                words.append(gloss)
        if numeral and "one" not in words and noun == self._gloss(head):
            entry = head.analysis.entry if head.analysis else {}
            noun = str(entry.get("en_pl", noun))
        for g in genitives:
            if having:
                post += f" with {self._np(g, 'subj' if g.number == 'Plur' else 'cond')}"
                continue
            simple = not g.modifiers and not g.genitives and not g.conjuncts and g.number == "Sing"
            if g.postposition:  # კლინიკაში მომუშავე: locative attribute
                post += f" {self._pp(g)}"
            elif g.head.upos in ("PROPN", "PRON") and simple:
                post += f" of {self._np(g, 'obl')}"
            elif simple and g.animacy != "animate" and not post and noun not in COMPOUND_BLOCKERS and not any(m.upos == "NUM" or m.lemma.startswith("მე") for m in modifiers):
                words.append(self._gloss(g.head))  # სისხლის ანალიზი -> blood analysis
            else:
                post += f" of {self._np(g, 'obl')}"
        if determiner == "both" and head.analysis is not None:
            noun = str(head.analysis.entry.get("en_pl", noun))
        phrase = " ".join([*words, noun])
        if np.name is not None:
            phrase = f"{phrase} {self._gloss(np.name)}"
        relative = self._relatives.get(id(np))
        if relative is not None:
            post += self._relative_clause(relative, np)
        core = noun.split(" ")[-1]
        if not determiner and not numeral:
            if np.number == "Plur" or core in MASS_NOUNS or head.upos != "NOUN":
                determiner = "the" if post.startswith(" of") and np.number != "Plur" and context != "exist" else ""
            elif context in ("pred", "exist", "cond"):
                determiner = article(phrase)
            elif context == "obj" and modifiers and not post and np.name is None:
                determiner = article(phrase)
            else:
                determiner = "the"
        return " ".join(w for w in (determiner, phrase) if w) + post

    @staticmethod
    def _pluralise(fixed: str, noun: str, np: NounPhrase) -> str:
        if np.number != "Plur" or fixed.split(" ")[-1] in MASS_NOUNS:
            return fixed
        return " ".join([*fixed.split(" ")[:-1], noun if noun[:3] == fixed.split(" ")[-1][:3] else fixed.split(" ")[-1] + "s"])

    def _pp(self, np: NounPhrase, role: str = "", verb: str = "") -> str:
        post = np.postposition
        if role == "Purpose" and np.head.upos == "ADV":
            objects = " and ".join(self._np(g, "obj") for g in np.genitives)
            return f"{self._purpose(np.head)} {objects}".strip()
        prep = PREPOSITIONS.get(post, ROLE_PREPOSITIONS.get(role, "of" if np.case == "Gen" else "in"))
        prep = NOUN_PREPOSITIONS.get((np.head.lemma, post), GOVERNED.get((verb, post), prep))
        if (verb, post) in GOVERNED and (np.head.lemma, post) not in NOUN_PREPOSITIONS:
            return f"{prep} {self._np(np, 'obl')}".strip()
        if role == "Domain" and post == "ზე":
            prep = "to"
        if post == "ში" and np.head.lemma in ("პროცენტი",):
            prep = "in"
        return f"{prep} {self._np(np, 'obl')}".strip()

    # ---------- clauses ----------

    @staticmethod
    def _agreement(np: Optional[NounPhrase], person: str) -> Agreement:
        if np is None:
            return Agreement(person[0], "Plur" if person == "3Sing" else person[1:])  # singular they takes a plural verb
        if np.head.upos == "PRON" and np.head.tags.get("person"):
            p, n = np.head.tags["person"], np.head.tags.get("number", "Sing")
            return Agreement(p, "Plur" if (p, n) == ("3", "Sing") else n)
        plural = (np.number == "Plur" or np.quantifier == "ორივე") and np.head.analysis is not None and np.head.analysis.entry.get("en") not in ("data", "information")
        return Agreement("3", "Plur" if np.conjuncts or plural else "Sing")

    def _forms(self, clause: Clause) -> Tuple[str, str, str]:
        if clause.light:
            base, past, part = clause.light[1].split("/")
            return base, past, part
        entry = clause.verb.analysis.entry if clause.verb and clause.verb.analysis else {}
        if entry.get("en"):
            return str(entry["en"]), str(entry["en_past"]), str(entry["en_part"])
        word = self._gloss(clause.verb) if clause.verb else "be"
        return word, word, word

    def _clause(self, clause: Clause, subject_known: bool = False, infinitive: bool = False, skip: Optional[NounPhrase] = None) -> str:
        """English clause. ``subject_known`` omits the subject, ``infinitive`` drops tense, ``skip`` is the relativised NP."""
        sent = self._sent
        args = self.parser.arguments(sent, clause).arguments
        by_relation: Dict[str, Argument] = {}
        for a in args:
            by_relation.setdefault({"ungrammatical_subj": "subj"}.get(a.relation, a.relation), a)
        subj, obj, iobj = by_relation.get("subj"), by_relation.get("obj"), by_relation.get("iobj")
        obliques = [a for a in args if a.relation == "obl" and a.np is not None and a.np is not skip]
        context = "cond" if clause.kind == "conditional" else "subj"
        complements = [c for c in sent.children(clause) if c.kind == "complement"]
        screeve = clause.verb.tags.get("screeve", "Present") if clause.verb else "Present"
        copular = clause.verb is None or (clause.verb.tags.get("valency") == "cop" and clause.light is None)
        negated = clause.negated and not any(a.np is not None and (a.np.quantifier == "არცერთი" or self._is_negative(a.np)) for a in args)
        modal = {"უნდა": "must", "შეიძლება": "may"}.get(clause.modal.form if clause.modal else "", "")
        if clause.negation is not None and clause.negation.form == "ვერ" and not modal:
            modal = "could" if screeve in ("Aorist", "Imperfect") else "can"
        exist = clause.verb is not None and clause.verb.lemma == "არსებობა"
        if clause.kind in ("conditional", "temporal") and screeve in ("Future", "Optative", "Conditional"):
            screeve = "Aorist" if screeve == "Conditional" else "Present"  # English keeps the present after if/before/when

        content = sent.norm_content(clause)
        action = subj.np if subj is not None else None
        if clause.verb is not None and clause.verb.tags.get("valency") == "unacc" and clause.modality in ("forbid", "oblige") and iobj is not None and (action is not None or content is not None):
            return self._deontic_dative(clause, iobj, action, negated, obliques)
        bearer = self.parser.bearer(clause) if content is not None else None
        addressee = next((a for a in obliques if a.np is bearer), None)  # მოითხოვს ექიმისგან, რომ დაიცვას: requires the doctor to protect
        obliques = [a for a in obliques if a is not addressee]

        forms = ("be", "was", "been") if copular or exist else self._forms(clause)
        who = by_relation.get("obj") if exist and subj is None else subj
        agr = self._agreement(who.np if who else (clause.shared_subject if clause.shared_subject else None), who.person if who else (clause.shared_person or "3Sing"))
        if who is None and clause.shared_subject is None and (clause.question or not subject_known):
            agr = THIRD
        unknown = clause.verb is not None and clause.verb.analysis is not None and not clause.verb.analysis.entry.get("en") and not clause.light and not copular
        aux, main = ("not" if negated else "", forms[0]) if infinitive else conjugate(forms, screeve, agr, negated, modal)

        if unknown:
            main = forms[0]  # a romanised foreign word takes no English ending
        tail: List[str] = []
        used_np = who.np if exist and who else None
        if copular:
            if clause.predicate is not None and clause.predicate.upos != "NOUN":
                gloss = self._gloss(clause.predicate)
                tail.append(comparative(gloss) if any(a.lemma == "უფრო" for a in clause.adverbs) else gloss)
            pred_np = next((a.np for a in args if a.relation == "pred" and a.np is not None), None)
            if pred_np is not None and pred_np.head is not clause.predicate or (clause.predicate is not None and clause.predicate.upos == "NOUN" and pred_np is not None):
                tail.append(self._np(pred_np, "pred"))
            if iobj is not None and iobj.np is not None and iobj.np is not skip:
                tail.append(f"for {self._np(iobj.np, 'obl')}")
        else:
            objects = []
            o = self._participant(obj, "obj", skip, used_np)
            i = self._participant(iobj, "obl", skip, used_np)
            entry = clause.verb.analysis.entry if clause.verb and clause.verb.analysis else {}
            if i and o and forms[0] in DOUBLE_OBJECT and len(i.split()) <= 3:
                objects = [i, o]
            elif i and o and entry.get("io_patient"):
                objects = [i, f"of {o}"]
            elif i and (o or clause.light) and not entry.get("io_patient"):
                prep = "" if clause.light and clause.light[0] == "ხელმოწერა" else str(entry.get("en_prep", "to")) + " "
                objects = [o, prep + i] if o else [prep + i]
            else:
                objects = [o or i]
            tail.extend(x for x in objects if x)
        for c in complements:
            if c.marker is not None and c is not content:
                tail.append(f"that {self._with_conjuncts(c, self._clause(c))}")
            else:
                if addressee is not None and addressee.np is not None:
                    tail.append(self._np(addressee.np, "obl"))
                tail.append(self._content(clause, c))
        adverbs = [self._adverb(a) for a in clause.adverbs if a.lemma != "მაშინ" and not (copular and a.lemma == "უფრო")]
        before = [a for a in adverbs if a in MIDDLE_ADVERBS]
        after = [a for a in adverbs if a not in MIDDLE_ADVERBS]
        ordered = [self._pp(a.np, a.role, clause.lemma) for a in obliques if a.np is not None]
        direct = [self._pp(a.np, a.role, clause.lemma) for a in obliques if a.np is not None and (clause.lemma, a.np.postposition) in GOVERNED and (a.np.head.lemma, a.np.postposition) not in NOUN_PREPOSITIONS]
        ordered = direct + [p for p in ordered if p not in direct]
        verb_group = " ".join(w for w in ([aux, *before, main] if aux else [*before, main]) if w)
        if infinitive and negated:
            verb_group = f"not to {' '.join([*before, main])}"
        subject = ""
        if exist:
            noun = self._np(used_np, "exist") if used_np is not None else ""
            be = conjugate(("be", "was", "been"), screeve, agr, False, modal)[0] or "is"
            body = f"there {be} {'no ' + re.sub('^(an?|the) ', '', noun) if negated else noun}"
            return " ".join([body, *ordered])
        if not subject_known and not infinitive:
            subject = self._subject(who, clause, context, skip)
        text = " ".join(w for w in (subject, verb_group, *tail, *after, *ordered) if w)
        return text.replace("to not to", "not to")

    def _content(self, matrix: Clause, first: Clause) -> str:
        """What a norm or advice asks for: to approve X | for the committee to approve X | requires that X approve | prohibits X from approving."""
        verb = matrix.verb.lemma if matrix.verb is not None and matrix.anchor is matrix.verb and matrix.light is None else ""
        source_verb = verb == "აკრძალვა" or (verb == "მოთხოვნა" and self.parser.bearer(matrix) is None)
        style = "to" if not source_verb else "that" if verb == "მოთხოვნა" and self.parser.overt_subject(first) is not None else "gerund"
        parts = []
        for c in (first, *self._sent.children(first, "conj")):
            infinitive = self._clause(c, subject_known=True, infinitive=True)
            denial, action = ("not ", infinitive[len("not to "):]) if infinitive.startswith("not to ") else ("", infinitive)
            own = self.parser.overt_subject(c)
            if own is not None and (own.quantifier == "არცერთი" or self._is_negative(own)):
                text = f"that {self._np(own, 'subj')} {denial}{action}"
            elif style == "that":
                text = (f"that {self._np(own, 'subj')} " if own is not None else "") + denial + action
            elif style == "gerund":
                text = (f"{self._np(own, 'obl')} from " if own is not None else "") + denial + gerund(action)
            else:
                text = (f"for {self._np(own, 'obl')} " if own is not None else "") + denial + ("to " if own is not None or c is first or denial else "") + action
            joiner = "" if c is first else (CONJUNCTIONS.get(c.marker.form, "and") if c.marker else "and") + " "
            parts.append(joiner + text)
        return " ".join(parts)

    @staticmethod
    def _is_negative(np: NounPhrase) -> bool:
        return np.head.lemma in ("არავინ", "არაფერი")

    def _participant(self, arg: Optional[Argument], context: str, skip: Optional[NounPhrase], used: Optional[NounPhrase]) -> str:
        if arg is None or arg.clause is not None or (arg.np is not None and (arg.np is skip or arg.np is used)):
            return ""
        if arg.np is None:
            return OBJECT_PRONOUNS[arg.person] if arg.person[0] in "12" else ""
        return self._np(arg.np, context)

    def _subject(self, who: Optional[Argument], clause: Clause, context: str, skip: Optional[NounPhrase]) -> str:
        if who is not None and who.np is not None and who.np is not skip:
            return self._np(who.np, context)
        if who is not None and who.np is not None:
            return ""
        person = who.person if who is not None else clause.shared_person
        return SUBJECT_PRONOUNS.get(person, "it") if person else "it"

    def _deontic_dative(self, clause: Clause, holder: Argument, action: Optional[NounPhrase], negated: bool, obliques: List[Argument]) -> str:
        """ექიმს ეკრძალება X-ის დანიშვნა | დანიშნოს X -> The doctor is prohibited from prescribing X."""
        who = self._np(holder.np, "subj") if holder.np is not None else SUBJECT_PRONOUNS[holder.person]
        be = conjugate(("be", "was", "been"), clause.verb.tags.get("screeve", "Present") if clause.verb else "Present", self._agreement(holder.np, holder.person), negated)[0]
        places = [self._pp(a.np, a.role) for a in obliques if a.np is not None]
        if action is None:
            content = self._sent.norm_content(clause)
            asked = self._content(clause, content) if content is not None else ""
            return " ".join(w for w in (who, be, "prohibited from" if clause.modality == "forbid" else "required", asked, *places) if w)
        verb = self._verbs.get(action.head.lemma, "")
        target = self._np(action.genitives[-1], "obj") if action.genitives else ""
        if not verb:
            verb, target = "do", self._np(action, "obj")
        link = f"prohibited from {gerund(verb)}" if clause.modality == "forbid" else f"required to {verb}"
        return " ".join(w for w in (who, be, link, target, *places) if w)

    def _relative_clause(self, clause: Clause, antecedent: NounPhrase) -> str:
        """Relative clause with its pronoun moved to the front."""
        pronoun = clause.relative
        args = self.parser.arguments(self._sent, clause).arguments
        arg = next((a for a in args if a.np is pronoun), None)
        who = "who" if antecedent.animacy == "animate" else "that"
        if arg is None or arg.relation in ("subj", "ungrammatical_subj"):
            clause.shared_person = "3" + antecedent.number
            agr_text = self._clause(clause, subject_known=True, skip=pronoun)
            return f" {who} {self._with_conjuncts(clause, agr_text)}"
        if arg.relation == "obl" and pronoun is not None:
            prep = PREPOSITIONS.get(pronoun.postposition, "in")
            return f" {prep} which {self._clause(clause, skip=pronoun)}"
        return f" {who} {self._clause(clause, skip=pronoun)}"

    def _with_conjuncts(self, clause: Clause, text: str) -> str:
        for c in self._sent.children(clause, "conj"):
            joiner = CONJUNCTIONS.get(c.marker.form, "and") if c.marker else "and"
            shares = c.shared_subject is not None or (clause.kind == "relative" and self.parser.arguments(self._sent, c).relation("subj") is None)
            text += f" {joiner} {self._clause(c, subject_known=True)}" if shares else f", {joiner} {self._clause(c)}"
        return text

    # ---------- sentences ----------

    def _question(self, clause: Clause) -> str:
        """Wh- and yes/no questions with do-support."""
        args = self.parser.arguments(self._sent, clause).arguments
        wh = next((a for a in args if a.np is not None and (a.np.head.lemma in ("ვინ", "რა") or a.np.quantifier in ("რა", "რომელი"))), None)
        if clause.verb is not None and clause.verb.lemma == "არსებობა" and wh is None:
            _, be, rest = self._clause(clause).split(" ", 2)
            return f"{be} there {rest}"
        adverb = next((self._gloss(a) for a in clause.adverbs if a.lemma in ("როდის", "სად", "რატომ", "როგორ")), "")
        subj = next((a for a in args if a.relation == "subj"), None)
        body = self._clause(clause, subject_known=True, skip=wh.np if wh else None)
        if wh is not None and wh is subj:
            return f"{self._np(wh.np, 'subj') if wh.np else ''} {body}"
        lead = adverb or (self._np(wh.np, "obj") if wh is not None and wh.np is not None else "")
        body = " ".join(w for w in body.split(" ") if w != adverb)
        subject = self._subject(subj, clause, "subj", None)
        agr = self._agreement(subj.np, subj.person) if subj else THIRD
        first, _, rest = body.partition(" ")
        if first not in ("is", "are", "was", "were", "am", "will", "must", "may", "has", "have", "can", "could", "do", "does", "did", "would"):
            forms = self._forms(clause)
            screeve = clause.verb.tags.get("screeve", "Present") if clause.verb else "Present"
            _, flat = conjugate(forms, screeve, agr)
            rest = forms[0] + body[len(flat):] if body.startswith(flat) else body
            first = "did" if screeve in ("Aorist", "Imperfect") else ("does" if agr == THIRD else "do")
        return " ".join(w for w in (lead, first, subject, rest) if w)

    def _sentence(self, text: str) -> str:
        sent = self.parser.parse(text)
        self._sent: ParsedSentence = sent
        self._relatives: Dict[int, Clause] = {id(c.antecedent): c for c in sent.clauses if c.kind == "relative" and c.antecedent is not None}
        for tok in sent.tokens:
            if tok.upos != "PUNCT":
                self._alignments.append({"source": tok.form, "target": str((tok.analysis.entry if tok.analysis else {}).get("en", "")), "type": tok.upos})
        out = ""
        for clause in sent.clauses:
            parent = next((c for c in sent.clauses if c.id == clause.parent), None)
            if clause.kind in ("relative", "complement") or (clause.kind == "conj" and parent is not None and parent.kind in ("relative", "complement")) or clause.anchor is None:
                continue
            if clause.kind == "main" and text.strip().endswith("?"):
                piece = self._question(clause)
            else:
                shares = clause.kind == "conj" and clause.shared_subject is not None
                piece = self._clause(clause, subject_known=shares)
            marker = clause.marker.form if clause.marker else ""
            if clause.kind in ("conditional", "temporal", "causal"):
                piece = f"{SUBORDINATORS_EN.get(marker, 'when')} {piece}"
                out += (", " if out and clause.kind == "conditional" else " " if out else "") + piece
            elif clause.kind == "conj":
                joiner = CONJUNCTIONS.get(marker, "and")
                out += f" {joiner} {piece}" if clause.shared_subject is not None else f", {joiner} {piece}"
            else:
                then = "then " if any(t.form == "მაშინ" for t in clause.tokens) and out else ""
                out += (", " if out else "") + then + piece
        if any(t.form == "დიახ" for t in sent.tokens):
            out = f"yes, {out}"
        elif "რა თქმა უნდა" in sent.text:
            out = f"of course, {out}"
        address = ", ".join(self._pp(v) if v.postposition else self._gloss(v.head) for v in sent.vocatives).replace(", for", " for")
        if address:
            out = f"{address}, {out}" if out else address
        if not out:  # FAILURE: no predicate -> translate the noun phrases of the fragment
            out = " ".join(self._np(np, "obl") for c in sent.clauses for np in c.nps) or " ".join(self._gloss(t) for t in sent.tokens if t.upos != "PUNCT")
        end = text.strip()[-1:] if text.strip()[-1:] in ".!?" else ""
        out = re.sub(r"\s+", " ", out).strip()
        out = out.replace("able to to ", "able to ")
        out = re.sub(r"\b(am|is|are) not able to( to)?\b", "cannot", out)
        out = re.sub(r"\b(?:am|is|are) able to(?: to)?\b", "can", out)
        return (out[:1].upper() + out[1:] + end) if out else ""

    def translate(self, text: str) -> Dict[str, Any]:
        """Translate Georgian text; words without a gloss are romanised and listed."""
        self._unknown: List[str] = []
        self._alignments: List[Dict[str, str]] = []
        parts = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
        english = " ".join(filter(None, (self._sentence(p) for p in parts)))
        return {"source_ka": text, "translation_en": english, "alignments": self._alignments, "unknown_words": sorted(set(self._unknown))}


# ---------- English -> Georgian ----------

ENGLISH_PREPOSITIONS = {"in": "ში", "on": "ზე", "with": "თან", "for": "თვის", "from": "დან", "without": "გარეშე", "about": "შესახებ", "after": "შემდეგ"}
FREE_POSTPOSITIONS = {"გარეშე", "შესახებ", "შემდეგ"}
ENGLISH_DETERMINERS = {"the": "", "a": "", "an": "", "every": "ყველა", "all": "ყველა", "each": "თითოეული", "no": "არცერთი", "this": "ეს", "that": "ის", "some": "ზოგიერთი", "any": "ნებისმიერი"}
OBLIQUE_DETERMINERS = {"ეს": "ამ", "ის": "იმ"}


@dataclass
class _EnglishNP:
    head: Dict[str, Any]
    number: str = "Sing"
    determiner: str = ""
    adjectives: List[str] = field(default_factory=list)
    genitive: Optional["_EnglishNP"] = None


class EnglishToGeorgianMT:
    """Grammar: S -> NP (Aux not?)? V NP? (to NP)? PP*  |  NP be (not)? ADJ PP*;  NP -> Det? ADJ* N+ (of NP)?"""

    def __init__(self, fst: Optional[GeorgianFST] = None) -> None:
        self.fst = fst or GeorgianFST()
        lex = self.fst.lexicon
        self._nouns: Dict[str, Tuple[Dict[str, Any], str]] = {}
        for n in lex["nouns"]:
            self._nouns.setdefault(n["en"].lower(), (n, "Sing"))
            if n.get("en_pl") and n["en_pl"] != n["en"]:
                self._nouns.setdefault(n["en_pl"].lower(), (n, "Plur"))
        self._adjectives: Dict[str, str] = {}
        for a in lex["adjectives"]:
            self._adjectives.setdefault(a["en"].lower(), a["lemma"])
        self._verbs: Dict[str, Tuple[Dict[str, Any], str]] = {}
        for v in [*lex["verbs"], *lex["irregular_verbs"]]:
            if v["valency"] in ("tr", "ditr", "unerg", "unacc") and not v["en"].startswith("be ") and v["lemma"] != "ყოფნა":
                for form, tense in ((v["en"], "Base"), (third_person(v["en"]), "Present"), (v["en_past"], "Aorist")):
                    self._verbs.setdefault(form.lower(), (v, tense))
        self._phrases = sorted(((en.lower(), ka.split(" ")) for ka, en in lex["collocations"].items()), key=lambda p: -len(p[0].split()))

    def _parse_np(self, words: List[str], i: int) -> Tuple[Optional[_EnglishNP], int]:
        """Longest noun phrase starting at ``i``."""
        start, determiner = i, ""
        if i < len(words) and words[i] in ENGLISH_DETERMINERS:
            determiner, i = ENGLISH_DETERMINERS[words[i]], i + 1
        adjectives: List[str] = []
        nouns: List[Tuple[Dict[str, Any], str]] = []
        while i < len(words):
            phrase = next(((en, ka) for en, ka in self._phrases if words[i:i + len(en.split())] == en.split()), None)
            if phrase is not None:
                first, second = phrase[1]
                noun = next((n for n in self.fst.lexicon["nouns"] if n["lemma"] == second), None)
                if noun is None:
                    break
                modifier = next((n for n in self.fst.lexicon["nouns"] if self._in_case(n["lemma"], "Gen") == first), None)
                if modifier is not None:
                    nouns.append((modifier, "Sing"))
                else:
                    adjectives.append(first)
                nouns.append((noun, "Sing"))
                i += len(phrase[0].split())
            elif words[i] in self._nouns and not (nouns and words[i] in self._verbs and not self._noun_follows(words, i)):
                nouns.append(self._nouns[words[i]])
                i += 1
            elif words[i] in self._adjectives and not nouns:
                adjectives.append(self._adjectives[words[i]])
                i += 1
            else:
                break
        if not nouns:
            return None, start
        entry, number = nouns[-1]
        np = _EnglishNP(entry, "Sing" if determiner in ("ყველა", "არცერთი", "თითოეული") else number, determiner, adjectives)
        for noun, _ in nouns[:-1]:
            np.genitive = _EnglishNP(noun, genitive=np.genitive)
        if i < len(words) and words[i] == "of":
            inner, j = self._parse_np(words, i + 1)
            if inner is not None:
                deepest = np
                while deepest.genitive is not None:
                    deepest = deepest.genitive
                deepest.genitive, i = inner, j
        return np, i

    def _noun_follows(self, words: List[str], i: int) -> bool:
        return not any(w in self._verbs or w in ("is", "are", "was", "were", "must", "will") for w in words[i + 1:]) and i + 1 < len(words) and words[i + 1] not in ENGLISH_DETERMINERS

    def _in_case(self, lemma: str, case: str) -> str:
        try:
            return self.fst.generate_noun(lemma, case=case)
        except ValueError:
            return ""

    def _render(self, np: _EnglishNP, case: str, postposition: str = "") -> str:
        """Georgian noun phrase: every agreeing modifier in the case of the head, genitives in front."""
        out = [self._render(np.genitive, "Gen")] if np.genitive is not None else []
        if np.determiner:
            out.insert(0, np.determiner if case == "Nom" else OBLIQUE_DETERMINERS.get(np.determiner, self.fst.generate_adjective(np.determiner, case) if np.determiner in ("არცერთი", "თითოეული", "ზოგიერთი", "ნებისმიერი") else np.determiner))
        free = postposition in FREE_POSTPOSITIONS
        governed = "Gen" if free or postposition in ("თვის", "დან") else ("Dat" if postposition else case)
        out += [self.fst.generate_adjective(a, governed) for a in np.adjectives]
        out.append(self.fst.generate_noun(np.head["lemma"], case=governed, number=np.number, postposition=postposition if postposition and not free else None))
        return " ".join(out + ([postposition] if free else []))

    def translate(self, text: str) -> Dict[str, Any]:
        """Translate one controlled-English sentence. FAILURE: unknown word or structure -> TranslationError."""
        words = re.findall(r"[a-z]+(?:-[a-z]+)?", text.lower())
        subject, i = self._parse_np(words, 0)
        if subject is None:
            raise TranslationError(f"No known subject noun phrase at the start of: {text!r}")
        aux = ""
        if i < len(words) and words[i] in ("must", "will", "does", "do", "did", "is", "are", "was", "were", "may"):
            aux, i = words[i], i + 1
        negated = i < len(words) and words[i] == "not"
        i += negated
        if aux in ("is", "are", "was", "were"):
            return self._copular(text, subject, words, i, negated, aux)
        if i >= len(words) or words[i] not in self._verbs:
            raise TranslationError(f"No known verb after the subject in: {text!r}")
        verb, tense = self._verbs[words[i]]
        i += 1
        screeve = {"must": "Optative", "may": "Optative", "will": "Future", "did": "Aorist"}.get(aux, "Aorist" if tense == "Aorist" else "Present")
        objects: List[_EnglishNP] = []
        recipient: Optional[_EnglishNP] = None
        obliques: List[str] = []
        while i < len(words):
            if words[i] in ("to", *ENGLISH_PREPOSITIONS):
                np, j = self._parse_np(words, i + 1)
                if np is None:
                    raise TranslationError(f"Unknown noun phrase after '{words[i]}'.")
                if words[i] == "to":
                    recipient = np
                else:
                    obliques.append(self._render(np, "Dat", ENGLISH_PREPOSITIONS[words[i]]))
            else:
                np, j = self._parse_np(words, i)
                if np is None:
                    raise TranslationError(f"Word outside the lexicon or grammar: '{words[i]}'.")
                objects.append(np)
            i = j
        if len(objects) == 2 and recipient is None:
            recipient = objects.pop(0)
        series = "I" if screeve in ("Present", "Future") else "II"
        valency = "tr" if verb["valency"] == "ditr" else verb["valency"]
        frame = case_frame(valency, series)
        number = "Plur" if subject.number == "Plur" and subject.head.get("animacy") == "animate" else "Sing"
        form = self.fst.generate_verb(verb["lemma"], screeve=screeve, person="3", number=number, valency=verb["valency"], applicative=recipient is not None and verb["valency"] == "tr")
        parts = [self._render(subject, frame["subj"])]
        if recipient is not None:
            parts.append(self._render(recipient, "Dat"))
        parts += obliques + [self._render(o, frame.get("obj", "Dat")) for o in objects]
        if negated or subject.determiner == "არცერთი":
            parts.append("არ")
        parts += [{"must": "უნდა", "may": "შეიძლება"}[aux]] if aux in ("must", "may") else []
        return {"source_en": text, "translation_ka": " ".join([*parts, form]) + ".", "screeve": screeve, "case_frame": frame}

    def _copular(self, text: str, subject: _EnglishNP, words: List[str], i: int, negated: bool, aux: str) -> Dict[str, Any]:
        if i >= len(words) or words[i] not in self._adjectives:
            raise TranslationError(f"Only adjectival predicates are supported after '{aux}'.")
        adjective = self._adjectives[words[i]]
        i += 1
        obliques = []
        while i < len(words):
            np, j = self._parse_np(words, i + 1) if words[i] in ENGLISH_PREPOSITIONS else (None, i)
            if np is None:
                raise TranslationError(f"Word outside the lexicon or grammar: '{words[i]}'.")
            obliques.append(self._render(np, "Dat", ENGLISH_PREPOSITIONS[words[i]]))
            i = j
        stem = adjective[:-1] if adjective.endswith("ი") else adjective
        past = aux in ("was", "were")
        negated = negated or subject.determiner == "არცერთი"
        predicate = [("არ " if negated else "") + f"იყო {adjective}"] if past else ([f"არ არის {adjective}"] if negated else [f"{adjective if adjective.endswith('ი') else stem}ა"])
        return {"source_en": text, "translation_ka": " ".join([self._render(subject, "Nom"), *obliques, *predicate]) + ".", "screeve": "Aorist" if past else "Present", "case_frame": {"subj": "Nom"}}
