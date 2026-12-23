"""Four core Georgian difficulties solved on top of the FST and the syntactic parser.

1. Polypersonal verbs       - person markers, preverb, version and screeve read from the FST path
2. Split ergativity         - case frame (valency x series) checked against the clause
3. Homonymy                 - ambiguous forms (FST lattice) and ambiguous lexemes (context lemmas)
4. Free word order          - arguments resolved from case, never from position
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Set

from src.morphology.fst import PREFIX_SLOTS, FSTAnalysis, GeorgianFST
from src.syntax.parser import ParsedSentence, SentenceParser, case_frame

CASE_NAMES = {"Nom": "Nominative (-ი/∅)", "Erg": "Ergative (-მა/-მ)", "Dat": "Dative (-ს)"}


@dataclass
class PolypersonalAnalysis:
    """Subject/object agreement read from a finite Georgian verb."""

    verb: str
    preverb: Optional[str]
    subject_marker: Optional[str]
    object_marker: Optional[str]
    subject_person: str
    subject_number: str
    object_person: Optional[str]
    object_number: Optional[str]
    screeve: str
    series: str
    valency: str
    valid_agreement: bool
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PolypersonalVerbHandler:
    """Decomposes a verb form with the FST; no word list is involved."""

    def __init__(self, fst: Optional[GeorgianFST] = None) -> None:
        self.fst = fst or GeorgianFST()

    def analyze_verb(self, verb: str) -> PolypersonalAnalysis:
        """Best analysis of a verb form. FAILURE: not a verb -> valid_agreement=False with an explanatory note."""
        options = self.analyze_all(verb)
        if options:
            return options[0]
        return PolypersonalAnalysis(verb, None, None, None, "", "", None, None, "", "", "", False, "The FST accepts no finite-verb path for this form.")

    def analyze_all(self, verb: str) -> List[PolypersonalAnalysis]:
        """Every person/number reading of an ambiguous form (გაწვდით = მე/ჩვენ/ის -> თქვენ)."""
        return [self._decompose(verb, a) for a in self.fst.analyze(verb) if a.pos == "VERB"]

    @staticmethod
    def _decompose(verb: str, a: FSTAnalysis) -> PolypersonalAnalysis:
        prefixes = [x[:-1] for x in a.affixes if x.endswith("-") and x[:-1] != a.tags.get("preverb", "")]
        endings = [x for x in a.affixes if x.startswith("-")]
        prefix = prefixes[0] if prefixes else ""
        object_prefixes = {letters for name, (letters, *_rest) in PREFIX_SLOTS.items() if name.startswith("O")}
        object_marker = prefix + "-" if prefix in object_prefixes else None
        subject_marker = "ვ-" if prefix == "ვ" else (endings[-1] if endings else None)
        notes = {"I": "Series I: nominative subject, dative object", "II": "Series II: ergative subject, nominative object", "III": "Series III: dative subject (inversion)"}[a.tags["series"]]
        if a.tags["valency"] == "indir":
            notes = "Indirect verb: dative experiencer controls the object-series prefixes"
        if a.source == "guesser":
            notes += "; stem not in the lexicon (guessed)"
        return PolypersonalAnalysis(verb, a.tags.get("preverb"), subject_marker, object_marker, a.tags["person"], a.tags["number"], a.tags.get("obj_person"),
                                    a.tags.get("obj_number"), a.tags["screeve"], a.tags["series"], a.tags["valency"], True, notes)


class ErgativeConstructionValidator:
    """Checks the case of every core argument against the verb's case frame."""

    def __init__(self, fst: Optional[GeorgianFST] = None, parser: Optional[SentenceParser] = None) -> None:
        self.parser = parser or SentenceParser(fst)

    def validate(self, sentence: str) -> Dict[str, Any]:
        """Validate each clause; the sentence is valid when no clause violates its frame."""
        sent = self.parser.parse(sentence)
        reports = [r for r in (self._check(sent, c) for c in sent.clauses) if r]
        if not reports:
            return {"sentence": sentence, "is_valid": True, "series": "Unknown", "verb": None, "clauses": [], "violations": [], "message": "No finite verb with a case frame detected."}
        violations = [v for r in reports for v in r["violations"]]
        main = next((r for r in reports if r["violations"]), reports[0])
        message = "; ".join(violations) if violations else f"Series {main['series']} ({main['screeve']}) of '{main['verb']}' requires {main['expected']}: satisfied."
        return {"sentence": sentence, "is_valid": not violations, "series": main["series"], "screeve": main["screeve"], "verb": main["verb"],
                "clauses": reports, "violations": violations, "message": message}

    def _check(self, sent: ParsedSentence, clause: Any) -> Optional[Dict[str, Any]]:
        verb = clause.verb
        if verb is None or verb.upos != "VERB" or verb.tags.get("valency") in (None, "cop", "modal"):
            return None
        frame = case_frame(verb.tags["valency"], verb.tags["series"])
        structure = self.parser.arguments(sent, clause)
        violations: List[str] = []
        bad = structure.relation("ungrammatical_subj")
        strays = [n for n in structure.unlicensed if n.case in ("Nom", "Erg", "Dat") and n.is_bare]
        if bad is not None and bad.np is not None:
            violations.append(f"'{bad.np.text()}' is {CASE_NAMES['Nom']} but a Series II transitive subject must be {CASE_NAMES['Erg']}")
        for np in strays:
            if np.case not in frame.values():
                violations.append(f"'{np.text()}' is {CASE_NAMES[np.case]}, which Series {verb.tags['series']} of '{verb.form}' does not license (subject must be {CASE_NAMES[frame['subj']]})")
        core = {a.relation: a.np.text() for a in structure.arguments if a.np is not None and a.relation in ("subj", "obj", "iobj")}
        return {"verb": verb.form, "screeve": verb.tags["screeve"], "series": verb.tags["series"], "valency": verb.tags["valency"],
                "expected": ", ".join(f"{k}={v}" for k, v in frame.items() if k in ("subj", "obj")), "arguments": core, "violations": violations}


class MorphologicalHomonymWSD:
    """Homonymy at two levels: competing FST analyses of one form, and competing senses of one lexeme."""

    # sense -> (gloss, context lemmas). Evidence is counted over lemmas, so inflection does not matter.
    SENSES: Dict[str, Dict[str, tuple[str, Set[str]]]] = {
        "მხარე": {
            "legal_party": ("party to a dispute or contract", {"სასამართლო", "დავა", "სამართლებრივი", "ხელშეკრულება", "იურისტი", "ორივე", "კანონი", "დოკუმენტი", "მოსამართლე", "ვალდებული", "წარდგენა", "მოთხოვნა", "შეთანხმება"}),
            "anatomical_side": ("side of the body", {"მარჯვენა", "მარცხენა", "ტკივილი", "ექიმი", "გული", "მუცელი", "ტემპერატურა", "სიმპტომი", "ფილტვი", "ქონა"}),
        },
        "თავი": {
            "legal_chapter": ("chapter of a statute", {"კანონი", "კოდექსი", "მუხლი", "მესამე", "მეორე", "პირველი", "რეგულირება", "ნორმა", "დოკუმენტი", "განსაზღვრა"}),
            "anatomical_head": ("head; reflexive 'self'", {"ტკივილი", "ტვინი", "ტომოგრაფია", "ალერგია", "ექიმი", "ცუდი", "გრძნობა", "სიმპტომი", "პაციენტი", "თავბრუსხვევა"}),
        },
        "წელი": {
            "lumbar_waist": ("lower back", {"ტკივილი", "მწვავე", "ქირურგი", "ტომოგრაფია", "ექიმი", "კუნთი", "აღნიშვნა"}),
            "calendar_year": ("year", {"განმავლობაში", "არქივი", "კანონი", "ვადა", "შენახვა", "ჩანაწერი", "განსაზღვრული", "ყოველი", "ბოლო"}),
        },
        "ძალა": {
            "legal_force": ("legal force, validity", {"სამართლებრივი", "იურიდიული", "კანონი", "თანხმობა", "საიდუმლოება", "შენარჩუნება", "რეგულირება", "ხელშეკრულება"}),
            "physical_strength": ("physical strength", {"კუნთი", "ფიზიკური", "რეაბილიტაცია", "პაციენტი", "ხელი", "დაქვეითება"}),
        },
        "ბარი": {
            "pressure_unit": ("bar, unit of pressure", {"წნევა", "საზომი", "ხელსაწყო", "მილიმეტრი", "ერთეული", "მაჩვენებელი", "დაფიქსირება"}),
            "spade_or_bar": ("spade / bar", {"მიწა", "რესტორანი", "სასმელი", "ქუჩა", "ქალაქი"}),
        },
    }
    # inflection-class evidence: the "year" lexeme syncopates (წლის), the "lower back" lexeme does not (წელის)
    STEM_EVIDENCE = {"წლ": "calendar_year", "წელის": "lumbar_waist", "წელით": "lumbar_waist"}

    def __init__(self, fst: Optional[GeorgianFST] = None, parser: Optional[SentenceParser] = None) -> None:
        self.parser = parser or SentenceParser(fst)

    def disambiguate(self, sentence: str, target_word: Optional[str] = None) -> List[Dict[str, Any]]:
        """Choose a sense for every known homonymous lexeme in the sentence."""
        sent = self.parser.parse(sentence)
        results: List[Dict[str, Any]] = []
        for tok in sent.tokens:
            if tok.upos != "NOUN" or tok.lemma not in self.SENSES or (target_word and target_word not in (tok.form, tok.lemma)):
                continue
            senses = self.SENSES[tok.lemma]
            context = [t for t in sent.tokens if t.id != tok.id and t.analysis is not None]
            neighbours = {tok.head} | {t.id for t in sent.tokens if t.head == tok.id}
            scores: Dict[str, float] = {}
            cues: Dict[str, List[str]] = {}
            for sense, (_, lemmas) in senses.items():
                hits = [t for t in context if t.lemma in lemmas]
                cues[sense] = [t.form for t in hits]
                scores[sense] = sum(2.0 if t.id in neighbours else 1.0 for t in hits)  # syntactic neighbours count double
            for prefix, sense in self.STEM_EVIDENCE.items():
                if tok.form.startswith(prefix) and sense in scores:
                    scores[sense] += 3.0
                    cues[sense].append(f"stem {prefix}-")
            best = max(scores, key=lambda s: scores[s])
            total = sum(scores.values())
            results.append({"token": tok.form, "lemma": tok.lemma, "selected_sense": best, "gloss": senses[best][0], "pos": "NOUN", "scores": scores,
                            "matched_context_cues": cues[best], "confidence": round((scores[best] + 0.5) / (total + 0.5 * len(senses)), 2)})
        return results

    def resolve_forms(self, sentence: str) -> List[Dict[str, Any]]:
        """Forms with several FST analyses (ზრდის = noun/verb, გასცეს = aorist/optative) and the one chosen in context."""
        out = []
        for tok in self.parser.parse(sentence).tokens:
            readings = [{"lemma": a.lemma, "pos": a.pos, **a.tags} for a in self.parser.fst.analyze(tok.form)] if tok.analysis else []
            if len(readings) > 1 and tok.analysis is not None:
                out.append({"token": tok.form, "readings": readings, "selected": {"lemma": tok.analysis.lemma, "pos": tok.analysis.pos, **tok.analysis.tags}})
        return out


class FreeWordOrderRoleResolver:
    """Subject / direct object / indirect object of the main clause, independent of linear order."""

    def __init__(self, fst: Optional[GeorgianFST] = None, parser: Optional[SentenceParser] = None) -> None:
        self.parser = parser or SentenceParser(fst)

    def resolve(self, sentence: str) -> Dict[str, Any]:
        """Resolve grammatical arguments; missing ones are None."""
        sent = self.parser.parse(sentence)
        clause = next((c for c in sent.clauses if c.parent is None and c.verb is not None), sent.clauses[0] if sent.clauses else None)
        relations: Dict[str, Any] = {}
        if clause is not None:
            relations = {a.relation: a.np for a in self.parser.arguments(sent, clause).arguments if a.np is not None}
        subject = relations.get("subj") or relations.get("ungrammatical_subj")
        slots = {"S": subject, "O": relations.get("obj"), "I": relations.get("iobj")}
        order = [(np.head.id, tag) for tag, np in slots.items() if np is not None]
        if clause is not None and clause.verb is not None:
            order.append((clause.verb.id, "V"))
        return {"sentence": sentence, "verb": clause.verb.form if clause and clause.verb else None, "series": clause.verb.tags.get("series") if clause and clause.verb else None,
                "linear_order": "".join(tag for _, tag in sorted(order)) or "UNKNOWN", "subject": subject.head.form if subject else None,
                "direct_object": slots["O"].head.form if slots["O"] else None, "indirect_object": slots["I"].head.form if slots["I"] else None}


def demonstrate_all_difficulties() -> Dict[str, Any]:
    """Worked examples for the four difficulties."""
    fst = GeorgianFST()
    parser = SentenceParser(fst)
    poly, erg = PolypersonalVerbHandler(fst), ErgativeConstructionValidator(parser=parser)
    wsd, order = MorphologicalHomonymWSD(parser=parser), FreeWordOrderRoleResolver(parser=parser)
    return {
        "1_polypersonal_verbs": [poly.analyze_verb(v).to_dict() for v in ("ვმკურნალობ", "გაწვდით", "დამინიშნა", "სჭირდება", "მოგვაწვდის", "დაუმტკიცებია")],
        "2_ergative_constructions": [erg.validate(s) for s in ("ექიმმა პაციენტს წამალი დაუნიშნა.", "ექიმი წამალი დაუნიშნა.", "ექიმმა ნიშნავს წამალს.", "კომიტეტს დაუმტკიცებია პროტოკოლი.")],
        "3_homonym_wsd": [wsd.disambiguate(s) for s in (
            "სამართლებრივ დავაში ორივე მხარე ვალდებულია წარადგინოს დოკუმენტები.", "ექიმო, მარჯვენა მხარეს მაქვს ძლიერი ტკივილი.",
            "კანონის მესამე თავი არეგულირებს ინფორმირებული თანხმობის ფორმას.", "პრეპარატმა შეიძლება გამოიწვიოს თავის ტკივილი.")]
        + [wsd.resolve_forms("ორი პრეპარატის კომბინაცია ზრდის ტოქსიკურობას.")],
        "4_free_word_order": [order.resolve(s) for s in (
            "ექიმმა პაციენტს პრეპარატი დაუნიშნა.", "პრეპარატი დაუნიშნა ექიმმა პაციენტს.", "პაციენტს პრეპარატი ექიმმა დაუნიშნა.", "დაუნიშნა ექიმმა პრეპარატი პაციენტს.")],
    }
