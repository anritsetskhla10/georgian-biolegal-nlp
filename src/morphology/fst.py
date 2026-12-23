"""Georgian morphology compiled into finite-state transducers (nouns, adjectives, polypersonal verbs).

Analysis:  surface -> lemma + affixes + tags.   Synthesis: lemma + tags -> surface.
Both directions traverse the arcs of the same ``FiniteStateTransducer``; there is no form table.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from src.corpus.loader import load_lexicon
from src.morphology.transducer import FiniteStateTransducer, Transduction

GEORGIAN_CASES = ("Nom", "Erg", "Dat", "Gen", "Ins", "Adv", "Voc")
SCREEVES = ("Present", "Future", "Imperfect", "Conditional", "Aorist", "Optative", "Perfect")
SERIES = {"Present": "I", "Future": "I", "Imperfect": "I", "Conditional": "I", "Aorist": "II", "Optative": "II", "Perfect": "III", "Pluperfect": "III"}
VOWELS = "აეიოუ"
LETTERS = {chr(c) for c in range(ord("ა"), ord("ჰ") + 1)}

# Postposition -> (governed case, English)
POSTPOSITION_ENCLITICS: Dict[str, Tuple[str, str]] = {
    "ში": ("Dat", "in"), "ზე": ("Dat", "on"), "თან": ("Dat", "with"), "თვის": ("Gen", "for"), "გან": ("Gen", "from"),
    "კენ": ("Gen", "toward"), "ას": ("Gen", "during"), "დან": ("Ins", "from"), "მდე": ("Adv", "until"),
}

OBLIQUE_DETERMINERS = {"ამ": "ეს", "იმ": "ის"}
PERSONS = ("1Sing", "2Sing", "3Sing", "1Plur", "2Plur", "3Plur")
# Endings in PERSONS order, by conjugation type
ENDINGS: Dict[str, Tuple[str, ...]] = {
    "present": ("", "", "ს", "თ", "თ", "ენ"), "present_i": ("", "", "ს", "თ", "თ", "ან"), "present_passive": ("ი", "ი", "ა", "ით", "ით", "იან"),
    "imperfect": ("დი", "დი", "და", "დით", "დით", "დნენ"), "imperfect_passive": ("ოდი", "ოდი", "ოდა", "ოდით", "ოდით", "ოდნენ"),
    "aorist_ა": ("ე", "ე", "ა", "ეთ", "ეთ", "ეს"), "aorist_ო": ("ე", "ე", "ო", "ეთ", "ეთ", "ეს"), "aorist_d": ("ი", "ი", "ა", "ით", "ით", "ნენ"),
    "optative_ო": ("ო", "ო", "ოს", "ოთ", "ოთ", "ონ"), "optative_ა": ("ა", "ა", "ას", "ათ", "ათ", "ან"), "optative_ე": ("ე", "ე", "ეს", "ეთ", "ეთ", "ენ"),
    "optative_d": ("ე", "ე", "ეს", "ეთ", "ეთ", "ნენ"),
}
# Person-prefix slot: name -> (letters, allowed subjects, object person, object numbers)
PREFIX_SLOTS: Dict[str, Tuple[str, Tuple[str, ...], str, Tuple[str, ...]]] = {
    "S1": ("ვ", ("1Sing", "1Plur"), "3", ("",)),
    "S23": ("", ("2Sing", "3Sing", "2Plur", "3Plur"), "3", ("",)),
    "O1": ("მ", ("2Sing", "3Sing", "2Plur", "3Plur"), "1", ("Sing",)),
    "O1P": ("გვ", ("2Sing", "3Sing", "2Plur", "3Plur"), "1", ("Plur",)),
    "O2": ("გ", ("1Sing", "3Sing", "1Plur", "3Plur"), "2", ("Sing", "Plur")),
}


@dataclass
class FSTAnalysis:
    """Single morphological analysis."""

    surface: str
    stem: str
    lemma: str
    pos: str
    affixes: List[str] = field(default_factory=list)
    tags: Dict[str, str] = field(default_factory=dict)
    state_path: List[str] = field(default_factory=list)
    english_gloss: str = ""
    source: str = "lexicon"  # lexicon | guesser
    entry: Dict[str, Any] = field(default_factory=dict, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {"surface": self.surface, "stem": self.stem, "lemma": self.lemma, "pos": self.pos, "affixes": list(self.affixes),
                "tags": dict(self.tags), "state_path": list(self.state_path), "english_gloss": self.english_gloss, "source": self.source}


def _add_plural_t(ending: str) -> str:
    """Object-plural -თ: replaces final -ს (გიცავ-თ), otherwise follows the ending (დაგინიშნა-თ)."""
    return ending[:-1] + "თ" if ending.endswith("ს") else (ending if ending.endswith(("თ", "ნ")) or ending == "ეს" else ending + "თ")


GUESSED_PREVERBS = ("გადა", "გადმო", "წარმო", "ჩამო", "შემო", "წამო", "გამო", "მიმო", "და", "გა", "შე", "ჩა", "მი", "მო", "აღ", "წა", "გან", "წარ")


class GeorgianFST:
    """Bidirectional Georgian morphological transducer built from data/lexicon.json."""

    def __init__(self, lexicon: Optional[Dict[str, Any]] = None) -> None:
        self.lexicon = lexicon if lexicon is not None else load_lexicon()
        self.entries: Dict[str, Tuple[str, Dict[str, Any]]] = {}  # key -> (pos, entry)
        self._by_lemma: Dict[Tuple[str, str], List[str]] = {}
        self._invariant: Dict[str, List[Tuple[str, str, str, Dict[str, str]]]] = {}
        self.nominal = FiniteStateTransducer("q0")
        self.verbal = FiniteStateTransducer("v0")
        self.guesser = FiniteStateTransducer("g0", {"L": LETTERS, "C": LETTERS - set(VOWELS)})
        self._nominal_endings(self.nominal)
        self._adjective_endings(self.nominal)
        self._verb_endings()
        self._compile_lexicon()
        self._compile_guesser()
        self.analyze_cached = lru_cache(maxsize=20000)(self._analyze)

    # ---------- grammar: nominal continuation classes ----------

    @staticmethod
    def _nominal_endings(t: FiniteStateTransducer) -> None:
        """States: qC (consonant stem), qV (ა/ე stem), qO (ო/უ stem), qE (ე stem), qS/qSE (short stem: syncope/truncation), qP (plural)."""
        def num(tag: str, case: str) -> Tuple[str, str]:
            return (tag, "+" + case)

        for state, tag in (("qC", "+Sg"), ("qP", "+Pl")):
            t.add_path(state, "ი", num(tag, "Nom"), "qNOM", "case")
            t.add_path(state, "მა", num(tag, "Erg"), "qERG", "case")
            t.add_path(state, "ს", num(tag, "Dat"), "qDAT", "case")
            t.add_path(state, "ო", num(tag, "Voc"), "qF", "case")
            for pp in ("ში", "ზე", "თან"):
                t.add_path(state, pp, num(tag, "Dat") + ("+PP:" + pp,), "qF", "postposition")
        for state in ("qV", "qO"):
            t.add_path(state, "", num("+Sg", "Nom"), "qNOM")
            t.add_path(state, "მ", num("+Sg", "Erg"), "qERG", "case")
            t.add_path(state, "ს", num("+Sg", "Dat"), "qDAT", "case")
            t.add_path(state, "დ", num("+Sg", "Adv"), "qF", "case")
            t.add_path(state, "", num("+Sg", "Voc"), "qF")
            t.add_path(state, "მდე", num("+Sg", "Adv") + ("+PP:მდე",), "qF", "postposition")
            for pp in ("ში", "ზე"):
                t.add_path(state, pp, num("+Sg", "Dat") + ("+PP:" + pp,), "qF", "postposition")
            t.add_path(state, "სთან", num("+Sg", "Dat") + ("+PP:თან",), "qF", "postposition")
        t.add_path("qO", "ს", num("+Sg", "Gen"), "qGEN", "case")
        t.add_path("qO", "თი", num("+Sg", "Ins"), "qINS", "case")
        t.add_path("qO", "დან", num("+Sg", "Ins") + ("+PP:დან",), "qF", "postposition")
        t.add_path("qO", "ებ", (), "qP", "plural")
        # qS serves consonant stems (possibly syncopated) and truncated ა/ე stems; qSC adds -ად for consonant stems
        for state, tag in (("qSE", "+Sg"), ("qP", "+Pl")):
            t.add_path(state, "ის", num(tag, "Gen"), "qGEN", "case")
            t.add_path(state, "ით", num(tag, "Ins"), "qINS", "case")
            t.add_path(state, "იდან", num(tag, "Ins") + ("+PP:დან",), "qF", "postposition")
        t.add_path("qS", "", (), "qSE")
        t.add_path("qS", "ებ", (), "qP", "plural")
        t.add_path("qE", "", (), "qV")
        t.add_path("qE", "ებ", (), "qP", "plural")
        t.add_path("qSC", "", (), "qS")
        for state, tag in (("qSC", "+Sg"), ("qP", "+Pl")):
            t.add_path(state, "ად", num(tag, "Adv"), "qF", "case")
            t.add_path(state, "ამდე", num(tag, "Adv") + ("+PP:მდე",), "qF", "postposition")
        for pp in ("თვის", "გან", "კენ", "ას"):
            t.add_path("qGEN", pp, ("+PP:" + pp,), "qF", "postposition")
        for state in ("qDAT", "qGEN", "qINS"):
            t.add_path(state, "ა", ("+Emph",), "qF", "emphatic")
            t.add_path(state, "აც", ("+Too",), "qF", "particle")
        t.add_path("qGEN", "აა", ("+Cop",), "qF", "copula")
        t.add_path("qNOM", "ა", ("+Cop",), "qF", "copula")
        for state in ("qNOM", "qERG"):
            t.add_path(state, "ც", ("+Too",), "qF", "particle")
        t.set_final("qF", "qNOM", "qERG", "qDAT", "qGEN", "qINS")

    @staticmethod
    def _adjective_endings(t: FiniteStateTransducer) -> None:
        """aC: consonant-stem adjectives agree by -ი / -მა / zero; aV: vowel-stem adjectives never inflect."""
        for case, end in (("Nom", "ი"), ("Gen", "ი"), ("Ins", "ი"), ("Erg", "მა"), ("Dat", ""), ("Adv", ""), ("Voc", "ო")):
            t.add_path("aC", end, ("+" + case,), "qF", "case")
        for case in GEORGIAN_CASES:
            t.add_path("aV", "", ("+" + case,), "qF")
        t.add_path("aC", "ია", ("+Nom", "+Cop"), "qF", "copula")
        t.add_path("aV", "ა", ("+Nom", "+Cop"), "qF", "copula")
        t.add_path("aSC", "ად", ("+Adverb",), "qF", "adverbial")
        t.add_path("aV", "დ", ("+Adverb",), "qF", "adverbial")

    def _compile_noun(self, t: FiniteStateTransducer, key: str, entry: Dict[str, Any]) -> None:
        lemma = entry["lemma"]
        tag = (key,)
        if lemma[-1] in "აე":  # ე-stems truncate in Gen/Ins but keep the vowel in the plural (მოქალაქეები)
            t.add_path("q0", lemma, tag, "qV" if lemma[-1] == "ა" else "qE", "stem")
            t.add_path("q0", lemma[:-1], tag, "qS" if lemma[-1] == "ა" else "qSE", "stem")
        elif lemma[-1] in "ოუ":
            t.add_path("q0", lemma, tag, "qO", "stem")
        else:
            stem = lemma[:-1] if lemma.endswith("ი") else lemma
            t.add_path("q0", stem, tag, "qC", "stem")
            t.add_path("q0", entry.get("sync", stem), tag, "qSC", "stem")

    def _compile_adjective(self, key: str, entry: Dict[str, Any]) -> None:
        lemma, t = entry["lemma"], self.nominal
        if lemma.endswith("ი"):
            t.add_path("q0", lemma[:-1], (key,), "aC", "stem")
            sync = entry.get("sync") or (lemma[:-4] + "ოვნ" if lemma.endswith("ოვანი") else lemma[:-1])
            t.add_path("q0", sync, (key,), "aSC", "stem")
        else:
            t.add_path("q0", lemma, (key,), "aV", "stem")

    # ---------- grammar: verbs ----------

    def _verb_endings(self) -> None:
        """Ending states e:{conjugation}:{slot}; the slot fixes which subject/object combinations are legal."""
        for conj, table in ENDINGS.items():
            for slot, (_, subjects, obj_person, obj_numbers) in PREFIX_SLOTS.items():
                state = f"e:{conj}:{slot}"
                for subj in subjects:
                    ending = table[PERSONS.index(subj)]
                    for onum in obj_numbers:
                        surface = _add_plural_t(ending) if slot == "O2" and onum == "Plur" else ending
                        self.verbal.add_path(state, surface, ("+S" + subj, f"+O{obj_person}{onum}"), "vF", "person")
        self.verbal.set_final("vF")

    def _conjugation(self, v: Dict[str, Any], screeve: str) -> str:
        passive = v["valency"] == "unacc" and not (v.get("lemma") == "არსებობა")
        if screeve in ("Present", "Future"):
            return "present_passive" if passive else ("present_i" if v["present"].endswith("ი") else "present")
        if screeve in ("Imperfect", "Conditional"):
            return "imperfect_passive" if passive else "imperfect"
        weak = passive and v.get("aorcls", "d") == "d"
        if screeve == "Aorist":
            return "aorist_d" if weak else "aorist_" + ("ო" if passive else v.get("aor3", "ა"))
        return "optative_d" if weak else "optative_" + v.get("opt", "ო")

    def _verb_stem_variants(self, v: Dict[str, Any], idx: int) -> List[Tuple[str, Dict[str, str]]]:
        """(valency tag, slot -> stem incl. version vowel). Applicative: უ- for 3rd, ი- for 1st/2nd person recipients."""
        base = v["present"] if idx == 0 else v["aorist"]
        variants: List[Tuple[str, Dict[str, str]]] = []
        if base:
            alt = v["v12"].split()[idx] if "v12" in v else base
            slots = {s: (alt if s.startswith("O") else base) for s in PREFIX_SLOTS}
            if v["valency"] in ("unacc", "unerg") and "dat_role" not in v:
                slots = {s: slots[s] for s in ("S1", "S23")}
            variants.append(("base", slots))
        if v.get("appl") and v["appl"][idx]:
            root = v["appl"][idx]
            variants.append(("appl", {s: ("ი" if s.startswith("O") else "უ") + root for s in PREFIX_SLOTS}))
        return variants

    def _compile_verb(self, key: str, v: Dict[str, Any]) -> None:
        t = self.verbal
        pv = v["preverb"]
        for screeve in ("Present", "Future", "Imperfect", "Conditional", "Aorist", "Optative"):
            idx = 1 if screeve in ("Aorist", "Optative") else 0
            fixed = v.get("pres_pv", False)
            if screeve in ("Future", "Conditional") and (not pv or fixed):
                continue
            with_pv = bool(pv) and (idx == 1 or fixed or screeve in ("Future", "Conditional"))
            conj = self._conjugation(v, screeve)
            for kind, slots in self._verb_stem_variants(v, idx):
                for slot, stem in slots.items():
                    if screeve == "Optative" and "opt_stem" in v and kind == "base":
                        stem = v["opt_stem"]
                    preverb = v.get("pv12", pv) if slot.startswith("O") else pv
                    self._verb_path(t, (key, "+" + screeve, "+" + kind), [
                        ("preverb", preverb if with_pv else ""), ("person", PREFIX_SLOTS[slot][0]), ("stem", stem)], f"e:{conj}:{slot}")
        if v.get("perfect"):  # Series III inversion: the logical subject is dative and marked by the object prefixes
            for subj, prefix, version in (("1Sing", "მ", "ი"), ("2Sing", "გ", "ი"), ("3Sing", "", "უ"), ("1Plur", "გვ", "ი"), ("2Plur", "გ", "ი"), ("3Plur", "", "უ")):
                stem = v["perfect"]
                if subj in ("2Plur", "3Plur"):
                    stem = _add_plural_t(stem)
                self._verb_path(t, (key, "+Perfect", "+base", "+S" + subj, "+O3"), [("preverb", pv), ("person", prefix), ("stem", version + stem)], "vF")

    @staticmethod
    def _verb_path(t: FiniteStateTransducer, tags: Sequence[str], pieces: Sequence[Tuple[str, str]], dst: str) -> None:
        pieces = [p for p in pieces if p[1]]
        state = "v0"
        for i, (kind, text) in enumerate(pieces):
            if i == len(pieces) - 1:
                target = dst
            else:
                t._fresh += 1
                target = f"_{t._fresh}"
            t.add_path(state, text, tags if i == 0 else (), target, kind)
            state = target

    # ---------- lexicon ----------

    def _register(self, prefix: str, pos: str, entry: Dict[str, Any]) -> str:
        key = f"{prefix}{len(self.entries)}"
        self.entries[key] = (pos, entry)
        self._by_lemma.setdefault((entry["lemma"], pos), []).append(key)
        return key

    def _compile_lexicon(self) -> None:
        lex = self.lexicon
        for n in lex["nouns"]:
            self._compile_noun(self.nominal, self._register("N", "PROPN" if n.get("proper") else "NOUN", n), n)
        for a in lex["adjectives"]:
            self._compile_adjective(self._register("A", "ADJ", a), a)
        for pos, table in (("DET", lex["determiners"]), ("NUM", lex["numerals"])):
            for form, en in table.items():
                if form in OBLIQUE_DETERMINERS or form in OBLIQUE_DETERMINERS.values():
                    oblique = form in OBLIQUE_DETERMINERS
                    entry = {"lemma": OBLIQUE_DETERMINERS.get(form, form), "en": en}
                    key = self._register("D", pos, entry)
                    for case in GEORGIAN_CASES[1:] if oblique else ("Nom",):
                        self.nominal.add_path("q0", form, (key, "+" + case), "qF", "stem")
                    continue
                entry = {"lemma": form, "en": en}
                self._compile_adjective(self._register("D", pos, entry), entry)
        for v in lex["verbs"]:
            self._compile_verb(self._register("V", "VERB", v), v)
        for v in lex["irregular_verbs"]:
            key = self._register("V", "VERB", v)
            for screeve, forms in v["forms"].items():
                for subj, form in zip(PERSONS, forms.split()):
                    if form != "-":
                        self.verbal.add_path("v0", form, (key, "+" + screeve, "+base", "+S" + subj, "+O3"), "vF", "stem")
        for item in lex["invariant"]:
            self._invariant.setdefault(item["form"], []).append((item["lemma"], item["pos"], item["en"], item["tags"]))
        for form, en in lex["adverbs"].items():
            self._invariant.setdefault(form, []).append((form, "ADV", en, {}))

    def _compile_guesser(self) -> None:
        """Open-class guesser: any stem of 3+ letters followed by the regular nominal endings, plus typical verb shapes."""
        g = self.guesser
        self._nominal_endings(g)
        g.add_arc("g0", "@L", ("N?",), "g1")
        g.add_arc("g1", "@L", (), "g2")
        g.add_arc("g2", "@L", (), "g2")
        g.add_arc("g2", "@C", (), "gC")
        g.add_arc("gC", "", (), "qC")
        g.add_arc("gC", "", (), "qSC")
        g.add_arc("g2", "ი", (), "qS")
        g.add_arc("g2", "ა", (), "qV")
        g.add_arc("g2", "ე", (), "qE")
        for v in "ოუ":
            g.add_arc("g2", v, (), "qO")
        self._adjective_endings(g)
        g.add_arc("g0", "@L", ("A?",), "k1")
        g.add_arc("k1", "@L", (), "k2")
        g.add_arc("k2", "@L", (), "k2")
        for suffix in ("ურ", "ულ", "ივ", "იან", "ოვან", "ობით"):
            for state in ("aC", "aSC"):
                g.add_path("k2", suffix, (), state, "derivation")
        g.add_arc("g0", "@L", ("V?",), "h1")
        g.add_arc("h1", "@L", (), "h2")
        g.add_arc("h2", "@L", (), "h2")
        for ending, tags in (("ებს", ("+Present", "+S3Sing")), ("ობს", ("+Present", "+S3Sing")), ("ავს", ("+Present", "+S3Sing")), ("ებენ", ("+Present", "+S3Plur")),
                             ("ობენ", ("+Present", "+S3Plur")), ("ავენ", ("+Present", "+S3Plur")), ("დება", ("+Present", "+S3Sing")), ("დებიან", ("+Present", "+S3Plur")),
                             ("ებდა", ("+Imperfect", "+S3Sing")), ("ობდა", ("+Imperfect", "+S3Sing")), ("დნენ", ("+Aorist", "+S3Plur"))):
            g.add_path("h2", ending, tags, "gF", "person")
        # preverb + stem + ending: perfective forms (გაუზომა, გაუკეთდა, მიეწოდება); verbal nouns share the shape, so the noun reading is kept
        for preverb in GUESSED_PREVERBS:
            g.add_path("g0", preverb, ("V?",), "p0", "preverb")
        g.add_arc("p0", "@L", (), "p1")
        g.add_arc("p1", "@L", (), "p2")
        g.add_arc("p2", "@L", (), "p2")
        for ending, tags in (("ა", ("+Aorist", "+S3Sing", "tr")), ("ეს", ("+Aorist", "+S3Plur", "tr")), ("და", ("+Aorist", "+S3Sing", "unacc")), ("დნენ", ("+Aorist", "+S3Plur", "unacc")),
                             ("ება", ("+Future", "+S3Sing", "unacc")), ("ებათ", ("+Future", "+S3Sing", "unacc")), ("ებიან", ("+Future", "+S3Plur", "unacc")),
                             ("ებს", ("+Future", "+S3Sing", "tr")), ("ავს", ("+Future", "+S3Sing", "tr")), ("ებენ", ("+Future", "+S3Plur", "tr")), ("ავენ", ("+Future", "+S3Plur", "tr")),
                             ("ოს", ("+Optative", "+S3Sing", "tr")), ("ონ", ("+Optative", "+S3Plur", "tr"))):
            g.add_path("p2", ending, tags, "gF", "person")
        g.set_final("gF")

    # ---------- public API ----------

    def _decode_nominal(self, tr: Transduction, pos: str, entry: Dict[str, Any], source: str) -> FSTAnalysis:
        tags: Dict[str, str] = {}
        for tag in tr.tags[1:]:
            if tag in ("+Sg", "+Pl"):
                tags["number"] = "Sing" if tag == "+Sg" else "Plur"
            elif tag[1:] in GEORGIAN_CASES:
                tags["case"] = tag[1:]
            elif tag.startswith("+PP:"):
                tags["postposition"] = tag[4:]
            elif tag == "+Cop":
                tags["copula"] = "Pres"
            elif tag == "+Adverb":
                pos = "ADV"
            elif tag == "+Too":
                tags["particle"] = "ც"
        stem = next((s for k, s in tr.segments if k == "stem"), entry["lemma"])
        gloss = entry.get("en_pl") if tags.get("number") == "Plur" else entry.get("en")
        affixes = ["-" + s for k, s in tr.segments if k != "stem"]
        return FSTAnalysis(tr.surface, stem, entry["lemma"], pos, affixes, tags, list(tr.states), gloss or "", source, entry)

    def _decode_verb(self, tr: Transduction, entry: Dict[str, Any]) -> FSTAnalysis:
        _, screeve, kind, subj, obj = (t.lstrip("+") for t in tr.tags)
        valency = "ditr" if kind == "appl" else entry["valency"]
        tags = {"screeve": screeve, "series": SERIES[screeve], "person": subj[1], "number": subj[2:], "valency": valency}
        if valency in ("tr", "ditr", "indir") or "dat_role" in entry:
            tags["obj_person"] = obj[1]
            if obj[2:]:
                tags["obj_number"] = obj[2:]
        stem = next((s for k, s in tr.segments if k == "stem"), tr.surface)
        affixes = [s + "-" if k in ("preverb",) or (k == "person" and i < len(tr.segments) - 1 and not self._after_stem(tr, i)) else "-" + s
                   for i, (k, s) in enumerate(tr.segments) if k != "stem"]
        preverb = next((s for k, s in tr.segments if k == "preverb"), "")
        if preverb:
            tags["preverb"] = preverb
        return FSTAnalysis(tr.surface, stem, entry["lemma"], "VERB", affixes, tags, list(tr.states), entry["en"], "lexicon", entry)

    @staticmethod
    def _after_stem(tr: Transduction, i: int) -> bool:
        return any(k == "stem" for k, _ in tr.segments[:i])

    def _analyze(self, word: str) -> Tuple[FSTAnalysis, ...]:
        found: List[FSTAnalysis] = []
        for lemma, pos, en, tags in self._invariant.get(word, ()):
            found.append(FSTAnalysis(word, word, lemma, pos, [], dict(tags), ["q0", "qF"], en, "lexicon", {"lemma": lemma, "en": en}))
        for tr in self.nominal.analyze(word):
            pos, entry = self.entries[tr.tags[0]]
            found.append(self._decode_nominal(tr, pos, entry, "lexicon"))
        for tr in self.verbal.analyze(word):
            found.append(self._decode_verb(tr, self.entries[tr.tags[0]][1]))
        if not found:
            found = self._guess(word)
        unique: Dict[Tuple[Any, ...], FSTAnalysis] = {}
        for a in found:
            unique.setdefault((a.lemma, a.pos, a.entry.get("en"), tuple(sorted(a.tags.items()))), a)
        return tuple(unique.values())

    def _guess(self, word: str) -> List[FSTAnalysis]:
        """FAILURE: out-of-vocabulary word -> recover with source='guesser' (never raise)."""
        out: List[FSTAnalysis] = []
        for tr in self.guesser.analyze(word):
            if tr.tags[0] == "V?":
                screeve, subj = tr.tags[1][1:], tr.tags[2][2:]
                tags = {"screeve": screeve, "series": SERIES[screeve], "person": subj[0], "number": subj[1:], "valency": tr.tags[3] if len(tr.tags) > 3 else "unknown"}
                out.append(FSTAnalysis(word, word, word, "VERB", [], tags, list(tr.states), "", "guesser", {"lemma": word, "en": "", "valency": tags["valency"]}))
                continue
            if tr.tags[0] == "A?":
                ending = "".join(seg for k, seg in tr.segments if k != "derivation")
                stem = word[: len(word) - len(ending)] if ending else word
                out.append(self._decode_nominal(tr, "ADJ", {"lemma": stem + "ი", "en": ""}, "guesser"))
                out[-1].stem = stem
                continue
            suffix = "".join(s for _, s in tr.segments)
            stem = word[: len(word) - len(suffix)] if suffix else word
            if tr.states[-2:] and "qV" in tr.states or "qO" in tr.states:
                lemma = stem
            elif stem.endswith(("ებ", "ობ", "ევ", "ი", "ავ")) and "qC" not in tr.states and not suffix.startswith("ებ"):
                lemma = stem + "ა"
            else:
                lemma = stem + "ი"
            entry = {"lemma": lemma, "en": "", "animacy": "unknown"}
            a = self._decode_nominal(tr, "NOUN", entry, "guesser")
            a.stem = stem
            out.append(a)
        # prefer the analysis that explains the most affix material; drop vocatives unless nothing else fits
        perfective = [a for a in out if a.pos == "VERB" and a.tags["valency"] != "unknown"]
        if perfective:  # preverbal reading beats the bare present shape; და-forms are passives, not actives in -ა
            keep = [a for a in perfective if a.tags["valency"] == "unacc"] or perfective
            out = [a for a in out if a.pos != "VERB"] + keep
        out.sort(key=lambda a: (a.pos != "VERB", a.pos != "ADJ", a.tags.get("case") == "Voc", -sum(len(x) for x in a.affixes)))
        if not out:
            out = [FSTAnalysis(word, word, word, "X", [], {}, ["g0"], "", "guesser", {"lemma": word, "en": ""})]
        return out

    def analyze(self, surface_form: str) -> List[FSTAnalysis]:
        """All analyses of a word, lexical ones first; unknown words go through the guesser."""
        word = surface_form.strip(".,!?;:\"'()„“”")
        return list(self.analyze_cached(word)) if word else []

    def is_known(self, word: str) -> bool:
        """True when the word is accepted by the lexicon transducers (not only by the guesser)."""
        analyses = self.analyze(word)
        return bool(analyses) and analyses[0].source == "lexicon"

    def _noun_key(self, stem_or_lemma: str) -> Optional[str]:
        for key, (pos, e) in self.entries.items():
            if pos in ("NOUN", "PROPN") and stem_or_lemma in (e["lemma"], e["lemma"][:-1] if e["lemma"].endswith("ი") else "", e.get("sync")):
                return key
        return None

    def generate_noun(self, stem_or_lemma: str, case: str = "Nom", number: str = "Sing", postposition: Optional[str] = None) -> str:
        """Synthesize a noun form. FAILURE: illegal tag -> ValueError."""
        if case not in GEORGIAN_CASES:
            raise ValueError(f"Unsupported Georgian case '{case}'. Expected one of {GEORGIAN_CASES}.")
        if number not in ("Sing", "Plur"):
            raise ValueError(f"Unsupported number '{number}'. Expected 'Sing' or 'Plur'.")
        if postposition and postposition not in POSTPOSITION_ENCLITICS:
            raise ValueError(f"Unsupported postposition '{postposition}'.")
        key, transducer = self._noun_key(stem_or_lemma), self.nominal
        if key is None:  # OOV: compile a one-word transducer with the same grammar
            lemma = stem_or_lemma if stem_or_lemma[-1] in VOWELS else stem_or_lemma + "ი"
            key, transducer = "N?", FiniteStateTransducer("q0")
            self._nominal_endings(transducer)
            self._compile_noun(transducer, key, {"lemma": lemma})
        if postposition:
            case = POSTPOSITION_ENCLITICS[postposition][0]
        tags = [key, "+Sg" if number == "Sing" else "+Pl", "+" + case] + (["+PP:" + postposition] if postposition else [])
        results = transducer.generate(tags)
        if not results:
            raise ValueError(f"No form for {stem_or_lemma} with {tags[1:]}.")
        return results[0].surface

    def generate_adjective(self, lemma: str, case: str) -> str:
        """Attributive adjective form agreeing with a noun in ``case``."""
        if lemma.endswith("ი"):
            return lemma[:-1] + {"Nom": "ი", "Gen": "ი", "Ins": "ი", "Erg": "მა", "Voc": "ო"}.get(case, "")
        return lemma

    def generate_verb(self, stem_or_lemma: str, screeve: str = "Present", person: str = "3", number: str = "Sing", obj_person: str = "3",
                      obj_number: str = "", applicative: bool = False, valency: Optional[str] = None) -> str:
        """Synthesize a finite verb. FAILURE: gap in the paradigm or illegal person pair -> ValueError."""
        if screeve not in SERIES:
            raise ValueError(f"Unsupported screeve '{screeve}'. Expected one of {tuple(SERIES)}.")
        if obj_person in ("1", "2") and not obj_number:
            obj_number = "Sing"
        obj = f"+O{obj_person}{obj_number if obj_person != '3' else ''}"
        for key, (pos, v) in self.entries.items():
            if pos != "VERB" or stem_or_lemma not in (v["lemma"], v.get("present"), v.get("aorist")) or (valency and v["valency"] != valency):
                continue
            results = self.verbal.generate([key, "+" + screeve, "+appl" if applicative else "+base", f"+S{person}{number}", obj])
            if results:
                return results[0].surface
        raise ValueError(f"No {screeve} form for '{stem_or_lemma}' with subject {person}{number} and object {obj_person}{obj_number}.")

    def reinflect(self, analysis: FSTAnalysis, **changes: str) -> Optional[str]:
        """Regenerate an analysed word with some tags changed; None when the paradigm has no such cell."""
        tags = {**analysis.tags, **changes}
        for key, (pos, entry) in self.entries.items():
            if entry is not analysis.entry:
                continue
            if pos in ("NOUN", "PROPN"):
                want = [key, "+Sg" if tags["number"] == "Sing" else "+Pl", "+" + tags["case"]] + (["+PP:" + tags["postposition"]] if tags.get("postposition") else [])
                res = self.nominal.generate(want)
            elif pos == "VERB":
                obj = "+O3" if tags.get("obj_person", "3") == "3" else f"+O{tags['obj_person']}{tags.get('obj_number', 'Sing')}"
                kind = "+appl" if tags["valency"] == "ditr" and entry["valency"] != "ditr" else "+base"
                res = self.verbal.generate([key, "+" + tags["screeve"], kind, f"+S{tags['person']}{tags['number']}", obj])
            else:
                return self.generate_adjective(entry["lemma"], tags["case"])
            return res[0].surface if res else None
        if analysis.pos == "NOUN":
            return self.generate_noun(analysis.lemma, tags["case"], tags["number"], tags.get("postposition"))
        if analysis.pos == "VERB" and analysis.source == "guesser" and set(changes) == {"number"} and tags["screeve"] == "Present":
            w = analysis.surface  # regular -ებ/-ობ/-ავ presents only
            if changes["number"] == "Plur" and w.endswith("ს"):
                return w[:-1] + "ენ"
        return None

    def generate(self, stem: str, pos: str = "NOUN", tags: Optional[Dict[str, str]] = None) -> str:
        """Unified synthesis entry point."""
        tags = tags or {}
        if pos.upper() == "NOUN":
            return self.generate_noun(stem, tags.get("case", "Nom"), tags.get("number", "Sing"), tags.get("postposition"))
        if pos.upper() == "ADJ":
            return self.generate_adjective(stem, tags.get("case", "Nom"))
        if pos.upper() == "VERB":
            return self.generate_verb(stem, tags.get("screeve", "Present"), str(tags.get("person", "3")), tags.get("number", "Sing"), str(tags.get("obj_person", "3")),
                                      tags.get("obj_number", ""), tags.get("applicative", "") in ("true", "True", "1"), tags.get("valency"))
        raise ValueError(f"Unsupported POS '{pos}'. Use 'NOUN', 'ADJ' or 'VERB'.")

    def enumerate_forms(self) -> Iterable[str]:
        """Every form the lexicon transducers can produce (used as the spellchecker vocabulary)."""
        for t in (self.nominal, self.verbal):
            seen = set()
            stack = [(t.start, "")]
            while stack:
                state, text = stack.pop()
                if (state, text) in seen:
                    continue
                seen.add((state, text))
                if state in t.finals:
                    yield text
                for ch, arcs in t._by_input.get(state, {}).items():
                    stack.extend((a.dst, text + ch) for a in arcs)
        yield from self._invariant

    def get_all_known_forms(self) -> List[str]:
        return sorted(set(self.enumerate_forms()))
