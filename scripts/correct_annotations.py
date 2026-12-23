"""One-off, reproducible correction of the first annotation pass of data/corpus_biolegal.jsonl.

Lemmas, modifier agreement and verb person features are pre-filled from the FST; every token where the FST is
ambiguous is decided by the MANUAL table. Run:  python -m scripts.correct_annotations [--write]
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from src.corpus.loader import DEFAULT_CORPUS_PATH
from src.morphology.fst import FSTAnalysis, GeorgianFST

MODIFIERS = {"ADJ", "DET", "NUM"}
TENSE = {"Present": "Pres", "Future": "Fut", "Imperfect": "Past", "Conditional": "Past", "Aorist": "Past", "Optative": "Pres", "Perfect": "Past", "Pluperfect": "Past"}

# (sentence id, form) -> feature changes decided by reading the sentence; key "upos"/"lemma" change those columns
MANUAL: Dict[Tuple[str, str], Dict[str, str]] = {
    ("SCI-017", "იმუნოთერაპიამ"): {"case": "Erg"},
    ("DLG-019", "მზად"): {"upos": "ADV"},
    ("LEG-021", "წერილობით"): {"upos": "ADJ", "lemma": "წერილობითი", "case": "Dat"},
    ("DLG-020", "სამუშაო"): {"upos": "ADJ", "case": "Dat"},
    ("SCI-041", "ხელსაწყო"): {"case": "Nom"},
    ("DLG-006", "ეს"): {"upos": "PRON"},
    ("DLG-011", "დროს"): {"upos": "ADP", "lemma": "დროს"},
    ("SCI-014", "პლაცებოს"): {"case": "Gen"},
    ("SCI-035", "ორგანოს"): {"case": "Gen"},
    ("LEG-018", "საავადმყოფოს"): {"case": "Gen"},
    ("LEG-038", "ორგანოს"): {"case": "Gen"},
    ("DLG-028", "ღრუს"): {"case": "Gen"},
    ("DLG-001", "რა"): {"upos": "DET"},
    ("DLG-029", "რა"): {"upos": "DET"},
    ("LEG-025", "ნებაყოფლობითი"): {"case": "Nom"},
    ("LEG-005", "დამოუკიდებელი"): {"case": "Gen"},
    ("DLG-026", "დამოუკიდებელი"): {"case": "Nom"},
    ("DLG-014", "მოვითხოვთ"): {"screeve": "Present"},
    ("LEG-037", "გადაცემა"): {"case": "Nom"},
    ("DLG-011", "პროგრამა"): {"case": "Nom"},
    ("DLG-012", "თქმა"): {"case": "Nom"},
    ("DLG-020", "დაგიკავშირდებით"): {"obj_number": "Plur"},
}


def _head_case(tokens: List[Dict[str, Any]], i: int, cases: set[str]) -> Optional[str]:
    """Case of the nearest following noun whose case is compatible with the modifier's form."""
    for tok in tokens[i + 1:]:
        if tok["upos"] in ("NOUN", "PROPN") and tok["feats"].get("case") in cases:
            return tok["feats"]["case"]
        if tok["upos"] in ("VERB", "PUNCT", "SCONJ", "ADP") and tok["form"] != ",":
            return None
    return None


def correct(rows: List[Dict[str, Any]], fst: GeorgianFST) -> Tuple[Counter, List[str]]:
    """Correct rows in place; returns (change counts, tokens that still need a manual decision)."""
    changes: Counter = Counter()
    pending: List[str] = []

    def put(tok: Dict[str, Any], field: str, value: str) -> None:
        store = tok if field in ("upos", "lemma") else tok["feats"]
        if store.get(field) != value:
            changes[field] += 1
            store[field] = value

    for row in rows:
        toks = row["tokens"]
        manual = {t["id"]: MANUAL.get((row["id"], t["form"]), {}) for t in toks}
        analyses: Dict[int, List[FSTAnalysis]] = {t["id"]: fst.analyze(t["form"]) if t["upos"] != "PUNCT" else [] for t in toks}
        for t in toks:  # pass 1: POS, lemma, noun case
            for k, v in manual[t["id"]].items():
                put(t, k, v)
            an = analyses[t["id"]]
            if t["upos"] == "NOUN" and an and all(a.pos != "NOUN" for a in an):
                put(t, "upos", an[0].pos)
            if t["upos"] == "ADV" and an and all(a.pos == "ADJ" for a in an):
                put(t, "upos", "ADJ")
            if t["upos"] in ("ADV", "ADP"):
                t["feats"].pop("case", None)
                t["feats"].pop("number", None)
            same = [a for a in an if a.pos == t["upos"]]
            if t["upos"] in ("NOUN", "PROPN"):
                match = [a for a in same if a.tags["case"] == t["feats"].get("case") and a.tags["number"] == t["feats"].get("number", "Sing")]
                if not match and same:
                    options = {(a.tags["case"], a.tags["number"]) for a in same}
                    if len(options) == 1:
                        put(t, "case", same[0].tags["case"])
                        put(t, "number", same[0].tags["number"])
                        match = same
                    else:
                        pending.append(f"{row['id']} {t['form']} case? {options}")
                if match:
                    put(t, "lemma", match[0].lemma)
                    for feat in ("postposition", "copula"):
                        if feat in match[0].tags:
                            put(t, feat, match[0].tags[feat])
                    if "copula" in match[0].tags:
                        for k in ("tense", "screeve", "person"):
                            t["feats"].pop(k, None)
        for i, t in enumerate(toks):  # pass 2: modifier agreement
            same = [a for a in analyses[t["id"]] if a.pos == t["upos"]]
            if t["upos"] in MODIFIERS and same:
                put(t, "lemma", same[0].lemma)
                if "copula" in same[0].tags:
                    put(t, "case", "Nom")
                    put(t, "copula", "Pres")
                    continue
                cases = {a.tags["case"] for a in same if "case" in a.tags}
                if t["feats"].get("case") in ("Obl", "Voc", None) or manual[t["id"]].get("case") is None:
                    case = _head_case(toks, i, cases) or ("Nom" if "Nom" in cases else None)
                    if case:
                        put(t, "case", case)
                    elif cases:
                        pending.append(f"{row['id']} {t['form']} agreement? {cases}")
                t["feats"].pop("number", None)
        for t in toks:  # pass 3: verbs
            if t["upos"] != "VERB":
                continue
            f = t["feats"]
            same = [a for a in analyses[t["id"]] if a.pos == "VERB" and a.tags["screeve"] == f.get("screeve")]
            if not same:
                verbal = [a for a in analyses[t["id"]] if a.pos == "VERB"]
                if not verbal:  # predicative adjective with an enclitic copula (აკრძალულია)
                    if all(a.pos == "ADJ" for a in analyses[t["id"]]):
                        put(t, "upos", "ADJ")
                        put(t, "lemma", analyses[t["id"]][0].lemma)
                        t["feats"] = {**f, "case": "Nom", "copula": "Pres"}
                    else:
                        pending.append(f"{row['id']} {t['form']} not a verb {[a.pos for a in analyses[t['id']]]}")
                    continue
                options = {(a.lemma, a.tags["screeve"]) for a in verbal}
                if len({s for _, s in options}) == 1:
                    put(t, "screeve", next(iter(options))[1])
                    same = verbal
                else:
                    pending.append(f"{row['id']} {t['form']} {f} screeve? {options}")
                    continue
            exact = [a for a in same if a.tags["person"] == f.get("person") and a.tags["number"] == f.get("number")] or same
            keys = {(a.lemma, a.tags["person"], a.tags["number"], a.tags.get("obj_person", "-"), a.tags.get("obj_number", "-")) for a in exact}
            if len(keys) > 1 and "obj_number" not in manual[t["id"]]:
                pending.append(f"{row['id']} {t['form']} {f.get('person')}{f.get('number')} verb? {sorted(keys)} was {t['lemma']}")
            a = exact[0]
            put(t, "lemma", a.lemma)
            put(t, "tense", TENSE[a.tags["screeve"]])
            for k in ("person", "number", "obj_person", "obj_number"):
                if k in a.tags:
                    put(t, k, manual[t["id"]].get(k, a.tags[k]))
    return changes, pending


if __name__ == "__main__":
    data = [json.loads(line) for line in DEFAULT_CORPUS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    counts, todo = correct(data, GeorgianFST())
    print(dict(counts))
    print("\n".join(todo) or "nothing pending")
    if "--write" in sys.argv:
        DEFAULT_CORPUS_PATH.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data), encoding="utf-8", newline="\n")
