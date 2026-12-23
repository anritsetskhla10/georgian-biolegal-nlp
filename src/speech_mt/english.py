"""English morphology used by both translation directions: verb conjugation, articles, plurals."""

from __future__ import annotations

from typing import NamedTuple, Tuple

MASS_NOUNS = {
    "data", "information", "safety", "diagnostics", "blood", "ethics", "bioethics", "health", "monitoring", "statistics", "genetics", "pharmacokinetics", "dizziness", "dignity", "evidence",
    "advice", "equipment", "diabetes", "consent", "confidentiality", "liability", "compensation", "documentation", "protection", "efficacy", "treatment", "immunotherapy", "chemotherapy", "surgery",
    "toxicity", "immunity", "pain", "pressure", "rehabilitation", "pharmacovigilance", "justice", "circulation", "development", "growth", "sensitivity", "transplantation", "processing", "regulation",
    "discrimination", "insurance", "death", "negligence", "time", "morality", "work", "nutrition", "sleep", "insulin", "sugar", "life", "participation", "accuracy", "screening", "assistance", "disclosure",
}
SUBJECT_PRONOUNS = {"1Sing": "I", "2Sing": "you", "3Sing": "they", "1Plur": "we", "2Plur": "you", "3Plur": "they"}
OBJECT_PRONOUNS = {"1Sing": "me", "2Sing": "you", "3Sing": "them", "1Plur": "us", "2Plur": "you", "3Plur": "them"}


class Agreement(NamedTuple):
    """Subject agreement: person "1" | "2" | "3", number "Sing" | "Plur"."""

    person: str
    number: str


THIRD = Agreement("3", "Sing")


def third_person(base: str) -> str:
    """reduce -> reduces, notify -> notifies; only the first word of a phrase inflects."""
    head, _, rest = base.partition(" ")
    if head == "have":
        out = "has"
    elif head.endswith(("s", "x", "z", "ch", "sh", "o")):
        out = head + "es"
    elif head.endswith("y") and head[-2:-1] not in "aeiou":
        out = head[:-1] + "ies"
    else:
        out = head + "s"
    return f"{out} {rest}".strip()


def gerund(base: str) -> str:
    """prescribe -> prescribing."""
    head, _, rest = base.partition(" ")
    if head.endswith("e") and not head.endswith("ee") and head != "be":
        head = head[:-1]
    elif head in ("stop", "submit", "begin", "befall"):
        head += {"stop": "p", "submit": "t", "begin": "n"}.get(head, "")
    return f"{head}ing {rest}".strip()


def adverb(adjective: str) -> str:
    """effective -> effectively, necessary -> necessarily, automatic -> automatically."""
    if adjective in ("fast", "early", "daily", "weekly", "timely"):
        return adjective
    if adjective.endswith("y"):
        return adjective[:-1] + "ily"
    if adjective.endswith("ic"):
        return adjective + "ally"
    return adjective[:-1] + "y" if adjective.endswith("le") else adjective + "ly"


def comparative(adjective: str) -> str:
    """low -> lower, effective -> more effective."""
    if sum(ch in "aeiou" for ch in adjective) > 1 and not adjective.endswith("y"):
        return f"more {adjective}"
    return adjective[:-1] + "ier" if adjective.endswith("y") else adjective + ("r" if adjective.endswith("e") else "er")


def article(noun_phrase: str) -> str:
    """Indefinite article by spelling, with the usual exceptions."""
    word = noun_phrase.split(" ")[0].lower()
    if word.startswith(("uni", "use", "eu")) or not word:
        return "a"
    return "an" if word[0] in "aeiou" or word.startswith("hour") else "a"


def conjugate(forms: Tuple[str, str, str], screeve: str, agr: Agreement, negated: bool = False, modal: str = "") -> Tuple[str, str]:
    """(auxiliary part, main part) of the finite verb group; ``negated`` puts "not" after the auxiliary."""
    base, past, part = forms
    singular = agr.number == "Sing" and agr.person == "3"
    neg = " not" if negated else ""
    if modal:
        return ("cannot" if modal == "can" and negated else modal + neg), base
    if screeve == "Future":
        return "will" + neg, base
    if screeve in ("Conditional", "FutureSubjunctive"):
        return "would" + neg, base
    if screeve in ("Optative", "Subjunctive"):
        return "should" + neg, base
    if screeve in ("Perfect", "Pluperfect"):
        has = "had" if screeve == "Pluperfect" else ("has" if singular else "have")
        return has + neg, part if not base.startswith("be ") or part.startswith("been") else part
    past_tense = screeve in ("Aorist", "Imperfect")
    if base == "be" or base.startswith("be "):
        rest = base[3:]
        if past_tense:
            return ("were" if agr.number == "Plur" or agr.person == "2" else "was") + neg, rest
        return ("am" if agr == ("1", "Sing") else "is" if singular else "are") + neg, rest
    if negated:
        return ("did" if past_tense else "does" if singular else "do") + neg, base
    if past_tense:
        return "", past
    return "", third_person(base) if singular else base
