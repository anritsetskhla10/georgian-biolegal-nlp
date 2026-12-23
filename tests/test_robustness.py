"""Negative cases, invariants and regressions: what the system must refuse, preserve or not break."""

from __future__ import annotations

import re
import socket
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import app, pipeline
from scripts.demo import choose_port
from src.evaluation import benchmark
from src.evaluation.metrics import corpus_bleu, edit_set, macro_f1, token_f1
from src.fol_translator.inference import Entailment, dpll, entails, equivalent
from src.fol_translator.translator import FOLTranslationError, normal_key, parse_fol
from src.morphology.fst import GEORGIAN_CASES
from src.speech_mt.acoustic import AcousticFeatureExtractor
from src.speech_mt.asr import DTWRecognizer
from src.speech_mt.g2p import GEORGIAN_TO_IPA
from src.speech_mt.mt import TranslationError
from src.speech_mt.synth import VOICES, add_noise, split_ipa

client = TestClient(app)
ROOT = Path(__file__).resolve().parents[1]


# ---------- morphology ----------


@pytest.mark.parametrize("lemma", ["ექიმი", "კლინიკა", "სასამართლო", "წამალი", "უფლება", "მხარე"])
@pytest.mark.parametrize("number", ["Sing", "Plur"])
def test_noun_generation_and_analysis_are_inverse(lemma: str, number: str) -> None:
    for case in GEORGIAN_CASES:
        form = pipeline.fst.generate_noun(lemma, case=case, number=number)
        assert any(a.lemma == lemma and a.tags["case"] == case and a.tags["number"] == number for a in pipeline.fst.analyze(form)), form


def test_case_government_by_series() -> None:
    """Ergative belongs to series II only; series III inverts subject and object marking."""
    resolve = pipeline.parser
    for text, subject_case in (("ექიმი ნიშნავს წამალს.", "Nom"), ("ექიმმა დანიშნა წამალი.", "Erg"), ("ექიმს დაუნიშნავს წამალი.", "Dat")):
        sent = resolve.parse(text)
        subject = resolve.arguments(sent, sent.clauses[0]).relation("subj")
        assert subject is not None and subject.np is not None
        assert subject.np.head.lemma == "ექიმი" and subject.np.case == subject_case


def test_generation_rejects_unknown_tags_and_verbs() -> None:
    with pytest.raises(ValueError):
        pipeline.fst.generate_noun("ექიმი", case="Locative")
    with pytest.raises(ValueError):
        pipeline.fst.generate_verb("ზზზ")
    assert pipeline.fst.generate_noun("ბლიკტორი", case="Erg") == "ბლიკტორმა"  # regular paradigm for unknown nouns


def test_unknown_word_is_marked_as_guess() -> None:
    assert not pipeline.fst.is_known("ბლიკტორმა")
    assert all(a.source == "guesser" for a in pipeline.fst.analyze("ბლიკტორმა"))


# ---------- spellchecker ----------


def test_spellchecker_leaves_the_corpus_untouched() -> None:
    changed = [r.id for r in pipeline.records if pipeline.checker.check(r.text).corrected_text != r.text]
    assert changed == []


def test_spellchecker_does_not_invent_corrections_for_unknown_words() -> None:
    result = pipeline.checker.check("ექიმმა ხელნაწერებს შეხედა.")
    assert "ხელნაწერებს" in result.corrected_text


# ---------- syntax ----------


@pytest.mark.parametrize("text", ["", "?", "...", "ექიმი", "hello world", "123", "და და და", "თუ", "რომელმაც რომელიც", "ა" * 300])
def test_every_module_survives_degenerate_input(text: str) -> None:
    pipeline.parser.parse(text)
    pipeline.checker.check(text)
    pipeline.semantics.analyze_sentence(text)
    pipeline.retriever.search(text)
    pipeline.qa.answer(text)
    pipeline.qa.verify_statement(text)
    pipeline.mt.translate(text)


def test_word_order_does_not_change_roles() -> None:
    words = ("ექიმმა", "პაციენტს", "პრეპარატი", "დაუნიშნა")
    from itertools import permutations

    for order in permutations(words):
        roles = pipeline.semantics.analyze_sentence(" ".join(order) + ".").roles
        assert (roles["Agent"], roles["Recipient"], roles["Patient"]) == (["ექიმმა"], ["პაციენტს"], ["პრეპარატი"]), order


# ---------- retrieval and question answering ----------


def test_search_without_known_terms_returns_nothing() -> None:
    assert pipeline.retriever.search("ქვანტური კომპიუტერი") == []


@pytest.mark.parametrize("question", ["ვინ აღმოაჩინა პენიცილინი?", "სად ცხოვრობს მოსამართლე?"])
def test_unanswerable_questions_are_refused(question: str) -> None:
    answer = pipeline.qa.answer(question)
    assert not answer.answerable and answer.answer == "" and answer.supporting_ids == []


def test_no_dataset_specific_rules_in_the_qa_engine() -> None:
    """Regression: the first version hard-coded document pairs for the test questions."""
    source = (ROOT / "src" / "semantics_ir" / "qa_engine.py").read_text(encoding="utf-8")
    assert not any(record.id in source for record in pipeline.records)


@pytest.mark.parametrize(("statement", "verdict"), [
    ("კარდიოპრო ამცირებს არტერიულ წნევას.", "SUPPORTED"), ("კარდიოპრო არ ამცირებს არტერიულ წნევას.", "CONTRADICTED"),
    ("სამედიცინო ჩარევა დასაშვებია თანხმობის გარეშე.", "CONTRADICTED"), ("კარდიოპრო იწვევს ინფექციას.", "INSUFFICIENT_EVIDENCE"),
    ("ექიმი არის ვალდებული დაიცვას სამედიცინო საიდუმლოება.", "SUPPORTED"), ("ექიმი არ არის ვალდებული დაიცვას სამედიცინო საიდუმლოება.", "CONTRADICTED"),
    ("სავალდებულოა, რომ ექიმმა დაიცვას სამედიცინო საიდუმლოება.", "SUPPORTED"), ("დასაშვებია ექიმმა გაამჟღავნოს პაციენტის პერსონალური მონაცემები.", "CONTRADICTED"),
    ("კანონი მოითხოვს, რომ ექიმმა დაიცვას სამედიცინო საიდუმლოება.", "SUPPORTED"), ("კანონი არ მოითხოვს, რომ ექიმმა დაიცვას სამედიცინო საიდუმლოება.", "CONTRADICTED"),
    ("აუცილებელია ექიმმა დაიცვას სამედიცინო საიდუმლოება.", "SUPPORTED")])
def test_verdict_depends_on_polarity_and_modality(statement: str, verdict: str) -> None:
    assert pipeline.qa.verify_statement(statement).verdict == verdict


# ---------- logic ----------


def test_formula_parser_rejects_malformed_input() -> None:
    for bad in ("", "∀x (P(x)", "P(x) Q(x)", "∧ P(x)", "P(x", "P(x) & Q(x)", "∀ (P(x))"):
        with pytest.raises(ValueError):
            parse_fol(bad)


def test_formula_comparison_ignores_names_and_order_only() -> None:
    a = parse_fol("∀x (Doctor(x) → ∃y (Patient(y) ∧ Treat(x, y)))")
    assert normal_key(a) == normal_key(parse_fol("∀u (Doctor(u) → ∃v (Treat(u, v) ∧ Patient(v)))"))
    assert normal_key(a) != normal_key(parse_fol("∀x (Doctor(x) → ∃y (Patient(y) ∧ Treat(y, x)))"))
    assert not equivalent(a, parse_fol("∃y (Patient(y) ∧ ∀x (Doctor(x) → Treat(x, y)))"))


@pytest.mark.parametrize(("premises", "goal", "verdict"), [
    (["∀x (F(x) → G(x))", "F(a)"], "G(a)", Entailment.ENTAILED), (["∀x (F(x) → G(x))", "G(a)"], "F(a)", Entailment.UNKNOWN), (["∀x (F(x) → G(x))", "F(a)"], "¬G(a)", Entailment.REFUTED),
    (["F(a)", "¬F(a)"], "G(a)", Entailment.INCONSISTENT), (["O(F(a))"], "F(a)", Entailment.UNKNOWN), (["O(R(a, b))"], "P(R(a, b))", Entailment.ENTAILED), (["O(¬R(a, b))"], "P(R(a, b))", Entailment.REFUTED)])
def test_entailment(premises: list[str], goal: str, verdict: Entailment) -> None:
    rigid = None if "R(" in goal else set()
    assert entails([parse_fol(p) for p in premises], parse_fol(goal), rigid) == verdict


def test_dpll_agrees_with_truth_tables() -> None:
    rng = np.random.default_rng(0)
    for _ in range(150):
        clauses = [frozenset(int(v) * int(s) for v, s in zip(rng.integers(1, 6, 3), rng.choice([-1, 1], 3))) for _ in range(int(rng.integers(3, 26)))]
        brute = any(all(any((bits >> (abs(lit) - 1) & 1) == (lit > 0) for lit in c) for c in clauses) for bits in range(32))
        model = dpll(clauses)
        assert (model is not None) == brute
        if model is not None:
            assert all(any(model.get(abs(lit), True) == (lit > 0) for lit in c) for c in clauses if not any(-lit in c for lit in c))


def test_untranslatable_text_raises() -> None:
    with pytest.raises(FOLTranslationError):
        pipeline.fol.translate("კომიტეტი")


def test_no_formula_contains_an_unbound_variable() -> None:
    """Regression: a subject shared by two clauses used to leave its quantifier's scope."""
    for record in pipeline.records:
        assert pipeline.fol.translate(record.text)["parser_verified"], record.id
    formula = pipeline.fol.translate("კლინიკამ შეამოწმა პროტოკოლი და დაადგინა დარღვევა.")["fol_formula"]
    assert formula == "∃x (Clinic(x) ∧ ∃y (Protocol(y) ∧ Verify(x, y)) ∧ ∃z (Violation(z) ∧ Establish(x, z)))"


def test_relative_clause_may_interrupt_the_main_clause() -> None:
    formula = pipeline.fol.translate("ექთანმა, რომელმაც დოზა შეამოწმა, წამალი დანიშნა.")["fol_formula"]
    assert "Verify(x, y)" in formula and "Prescribe(x, z)" in formula


@pytest.mark.parametrize(("separate", "enclitic"), [
    ("ექიმი არის ვალდებული დაიცვას საიდუმლოება.", "ექიმი ვალდებულია დაიცვას საიდუმლოება."),
    ("ყველა ექიმი არის ვალდებული სამედიცინო საიდუმლოება დაიცვას.", "ყველა ექიმი ვალდებულია სამედიცინო საიდუმლოება დაიცვას."),
    ("ექიმი არის ვალდებული პაციენტს აცნობოს დიაგნოზი.", "ექიმი ვალდებულია პაციენტს აცნობოს დიაგნოზი."),
    ("ექიმი არის კანონით ვალდებული დაიცვას საიდუმლოება.", "ექიმი კანონით ვალდებულია დაიცვას საიდუმლოება."),
    ("კლინიკა არის უფლებამოსილი შეაჩეროს კვლევა.", "კლინიკა უფლებამოსილია შეაჩეროს კვლევა."),
    ("ექიმი არის ვალდებული დაიცვას საიდუმლოება და აცნობოს პაციენტს.", "ექიმი ვალდებულია დაიცვას საიდუმლოება და აცნობოს პაციენტს."),
    ("თუ პრეპარატი იწვევს ინფექციას, ექიმი არის ვალდებული შეაჩეროს მკურნალობა.", "თუ პრეპარატი იწვევს ინფექციას, ექიმი ვალდებულია შეაჩეროს მკურნალობა."),
    ("სამედიცინო ჩარევა არის დაუშვებელი პაციენტის თანხმობის გარეშე.", "სამედიცინო ჩარევა დაუშვებელია პაციენტის თანხმობის გარეშე.")])
def test_separate_copula_means_the_same_as_the_enclitic(separate: str, enclitic: str) -> None:
    """Regression: in არის ვალდებული the adjective was cut off from its copula, while ვალდებულია was parsed correctly."""
    first, second = (parse_fol(pipeline.fol.translate(text)["fol_formula"]) for text in (separate, enclitic))
    assert normal_key(first) == normal_key(second)
    assert pipeline.semantics.analyze_sentence(separate).roles == pipeline.semantics.analyze_sentence(enclitic).roles
    assert pipeline.mt.translate(separate)["translation_en"] == pipeline.mt.translate(enclitic)["translation_en"]


def test_negated_separate_copula_negates_the_obligation() -> None:
    formula = pipeline.fol.translate("ექიმი არ არის ვალდებული დაიცვას საიდუმლოება.")["fol_formula"]
    assert formula == "∀x (Doctor(x) → ¬O(∃y (Confidentiality(y) ∧ Protect(x, y))))"


@pytest.mark.parametrize("text", ["ეს არის აკრძალული პრეპარატი.", "ეს არის სავალდებულო პროცედურა და ექიმმა უნდა დაიცვას წესი."])
def test_deontic_adjective_before_a_predicate_noun_stays_attributive(text: str) -> None:
    adjective = pipeline.parser.parse(text).tokens[2]
    assert (adjective.deprel, adjective.head) == ("amod", 4)


@pytest.mark.parametrize(("text", "formula", "english"), [
    ("სავალდებულოა კომიტეტმა დაამტკიცოს კვლევა.", "∀x (Committee(x) → O(∃y (Study(y) ∧ Approve(x, y))))", "It is mandatory for the committee to approve the study."),
    ("სავალდებულოა, რომ კომიტეტმა დაამტკიცოს კვლევა.", "∀x (Committee(x) → O(∃y (Study(y) ∧ Approve(x, y))))", "It is mandatory for the committee to approve the study."),
    ("დაუშვებელია ექიმმა გაამჟღავნოს დიაგნოზი.", "∀x (Doctor(x) → O(¬∃y (Diagnosis(y) ∧ Disclose(x, y))))", "It is impermissible for the doctor to disclose the diagnosis."),
    ("დასაშვებია კლინიკამ შეაჩეროს კვლევა.", "∀x (Clinic(x) → P(∃y (Study(y) ∧ Halt(x, y))))", "It is permissible for the clinic to halt the study."),
    ("სავალდებულოა არცერთმა ექიმმა არ გაამჟღავნოს დიაგნოზი.", "O(¬∃x (Doctor(x) ∧ ∃y (Diagnosis(y) ∧ Disclose(x, y))))", "It is mandatory that no doctor disclose the diagnosis."),
    ("არ არის სავალდებულო კომიტეტმა დაამტკიცოს კვლევა.", "∀x (Committee(x) → ¬O(∃y (Study(y) ∧ Approve(x, y))))", "It is not mandatory for the committee to approve the study."),
    ("არ არის სავალდებულო ყველა ექიმმა დაიცვას წესი.", "¬O(∀x (Doctor(x) → ∃y (Rule(y) ∧ Protect(x, y))))", "It is not mandatory for every doctor to protect the rule."),
    ("სავალდებულოა ექიმმა დაიცვას საიდუმლოება და აცნობოს პაციენტს.", "∀x (Doctor(x) → O(∃y (Confidentiality(y) ∧ Protect(x, y)) ∧ ∃z (Patient(z) ∧ Notify(x, z))))",
     "It is mandatory for the doctor to protect confidentiality and notify the patient."),
    ("სავალდებულოა პაციენტმა მიიღოს ინფორმაცია და ექიმმა დაიცვას საიდუმლოება.",
     "∀x (Patient(x) → O(∃y (Information(y) ∧ Receive(x, y)))) ∧ ∀z (Doctor(z) → O(∃u (Confidentiality(u) ∧ Protect(z, u))))",
     "It is mandatory for the patient to receive information and for the doctor to protect confidentiality.")])
def test_impersonal_norm_keeps_the_subject_of_its_content_clause(text: str, formula: str, english: str) -> None:
    """Regression: the committee was replaced by "it" in the formula and left out of the translation."""
    result = pipeline.fol.translate(text)
    assert normal_key(parse_fol(result["fol_formula"])) == normal_key(parse_fol(formula)), result["fol_formula"]
    assert result["parser_verified"]
    assert pipeline.mt.translate(text)["translation_en"] == english


@pytest.mark.parametrize(("with_that", "without"), [
    ("ექიმი ვალდებულია, რომ დაიცვას საიდუმლოება.", "ექიმი ვალდებულია დაიცვას საიდუმლოება."),
    ("პაციენტს აქვს უფლება, რომ მიიღოს ინფორმაცია.", "პაციენტს აქვს უფლება მიიღოს ინფორმაცია.")])
def test_the_conjunction_does_not_change_a_norm(with_that: str, without: str) -> None:
    """Regression: with რომ the content of the norm was asserted as a fact."""
    assert pipeline.fol.translate(with_that)["fol_formula"] == pipeline.fol.translate(without)["fol_formula"]
    assert pipeline.mt.translate(with_that)["translation_en"] == pipeline.mt.translate(without)["translation_en"]


def test_reported_facts_are_not_norms() -> None:
    formula = pipeline.fol.translate("კვლევამ დაადასტურა, რომ პრეპარატი ამცირებს რისკს.")["fol_formula"]
    assert "Reduce(" in formula and "O(" not in formula and "P(" not in formula


@pytest.mark.parametrize(("text", "formula", "english"), [
    ("აუცილებელია კომიტეტმა დაამტკიცოს კვლევა.", "∀x (Committee(x) → O(∃y (Study(y) ∧ Approve(x, y))))", "It is necessary for the committee to approve the study."),
    ("აუცილებელია, რომ კომიტეტმა დაამტკიცოს კვლევა.", "∀x (Committee(x) → O(∃y (Study(y) ∧ Approve(x, y))))", "It is necessary for the committee to approve the study."),
    ("არ არის აუცილებელი კომიტეტმა დაამტკიცოს კვლევა.", "∀x (Committee(x) → ¬O(∃y (Study(y) ∧ Approve(x, y))))", "It is not necessary for the committee to approve the study."),
    ("კანონი მოითხოვს, რომ ექიმმა დაიცვას საიდუმლოება.", "∀x (Doctor(x) → O(∃y (Confidentiality(y) ∧ Protect(x, y))))", "The law requires that the doctor protect confidentiality."),
    ("კანონი მოითხოვს ექიმმა დაიცვას საიდუმლოება.", "∀x (Doctor(x) → O(∃y (Confidentiality(y) ∧ Protect(x, y))))", "The law requires that the doctor protect confidentiality."),
    ("კანონი მოითხოვს, რომ ექიმმა დაიცვას საიდუმლოება და აცნობოს პაციენტს.", "∀x (Doctor(x) → O(∃y (Confidentiality(y) ∧ Protect(x, y)) ∧ ∃z (Patient(z) ∧ Notify(x, z))))",
     "The law requires that the doctor protect confidentiality and notify the patient."),
    ("კანონი მოითხოვს, რომ ექიმმა არ გაამჟღავნოს დიაგნოზი.", "∀x (Doctor(x) → O(¬∃y (Diagnosis(y) ∧ Disclose(x, y))))", "The law requires that the doctor not disclose the diagnosis."),
    ("კანონი არ მოითხოვს, რომ კომიტეტმა დაამტკიცოს კვლევა.", "∀x (Committee(x) → ¬O(∃y (Study(y) ∧ Approve(x, y))))", "The law does not require that the committee approve the study."),
    ("კანონი კრძალავს, რომ ექიმმა გაამჟღავნოს დიაგნოზი.", "∀x (Doctor(x) → O(¬∃y (Diagnosis(y) ∧ Disclose(x, y))))", "The law prohibits the doctor from disclosing the diagnosis."),
    ("კანონი ავალდებულებს ექიმს, რომ დაიცვას საიდუმლოება.", "∀x (Doctor(x) → O(∃y (Confidentiality(y) ∧ Protect(x, y))))", "The law obligates the doctor to protect confidentiality."),
    ("კანონი მოითხოვს ექიმისგან, რომ დაიცვას საიდუმლოება.", "∀x (Doctor(x) → O(∃y (Confidentiality(y) ∧ Protect(x, y))))", "The law requires the doctor to protect confidentiality."),
    ("ექიმს ეკრძალება გაამჟღავნოს დიაგნოზი.", "∀x (Doctor(x) → O(¬∃y (Diagnosis(y) ∧ Disclose(x, y))))", "The doctor is prohibited from disclosing the diagnosis."),
    ("აუცილებელია თუ არა კომიტეტმა დაამტკიცოს კვლევა?", "∀x (Committee(x) → O(∃y (Study(y) ∧ Approve(x, y))))", "Is it necessary for the committee to approve the study?")])
def test_necessity_and_legal_requirements_are_obligations(text: str, formula: str, english: str) -> None:
    """Regression: the required action was asserted as a fact, without O()."""
    result = pipeline.fol.translate(text)
    assert normal_key(parse_fol(result["fol_formula"])) == normal_key(parse_fol(formula)), result["fol_formula"]
    assert result["parser_verified"]
    assert pipeline.mt.translate(text)["translation_en"] == english


@pytest.mark.parametrize("text", ["პაციენტის თანხმობა აუცილებელია.", "კანონი მოითხოვს პაციენტის თანხმობას.", "პაციენტი მოითხოვს, რომ ექიმმა შეაჩეროს მკურნალობა."])
def test_properties_and_personal_demands_are_not_obligations(text: str) -> None:
    assert "O(" not in pipeline.fol.translate(text)["fol_formula"]


def test_advice_is_addressed_to_the_object() -> None:
    """Regression: the adviser, not the patient, was the understood subject of the advised action."""
    formula = pipeline.fol.translate("ექიმი ურჩევს პაციენტს დაიცვას წესი.")["fol_formula"]
    assert "Advise(x, y)" in formula and "Protect(y, z)" in formula


def test_every_coordinated_part_of_a_reported_clause_is_kept() -> None:
    """Regression: the part after და was silently dropped from the formula and the translation."""
    text = "კვლევამ აჩვენა, რომ პრეპარატი უსაფრთხოა და ამცირებს რისკს."
    formula = pipeline.fol.translate(text)["fol_formula"]
    assert "Safe(y)" in formula and "Reduce(y, z)" in formula
    assert pipeline.mt.translate(text)["translation_en"] == "The study showed that the drug is safe and reduces the risk."


def test_polar_question_about_an_impersonal_norm() -> None:
    text = "არის თუ არა სავალდებულო კომიტეტმა დაამტკიცოს კვლევა?"
    assert pipeline.fol.translate(text)["fol_formula"] == "∀x (Committee(x) → O(∃y (Study(y) ∧ Approve(x, y))))"
    assert pipeline.mt.translate(text)["translation_en"] == "Is it mandatory for the committee to approve the study?"


def test_impersonal_norm_applies_to_an_individual() -> None:
    premises = [pipeline.fol.to_ast(s) for s in ("სავალდებულოა ექიმმა დაიცვას საიდუმლოება.", "ივანე არის ექიმი.")]
    assert entails(premises, pipeline.fol.to_ast("ივანე ვალდებულია დაიცვას საიდუმლოება.")) == Entailment.ENTAILED


def test_unknown_verbs_are_recognised_by_shape() -> None:
    roles = pipeline.semantics.analyze_sentence("ექთანმა ბავშვს ტემპერატურა გაუზომა.").roles
    assert (roles["Agent"], roles["Recipient"], roles["Patient"]) == (["ექთანმა"], ["ბავშვს"], ["ტემპერატურა"])
    assert pipeline.checker.check("დაავადება გართულდება.").corrected_text == "დაავადება გართულდება."


def test_negation_scope() -> None:
    assert pipeline.fol.translate("ყველა პრეპარატი არ არის უსაფრთხო.")["fol_formula"].startswith("¬∀")
    assert pipeline.fol.translate("არცერთი კლინიკა არ აჩერებს მკურნალობას.")["fol_formula"].startswith("¬∃")


# ---------- translation ----------


def test_translation_marks_unknown_words() -> None:
    assert pipeline.mt.translate("ექიმმა ბლიკტორი დანიშნა.")["unknown_words"] == ["ბლიკტორი"]


def test_english_outside_the_grammar_is_refused() -> None:
    with pytest.raises(TranslationError):
        pipeline.mt_reverse.translate("The dragon ate the moon.")


def test_english_to_georgian_uses_the_right_case_frame() -> None:
    assert pipeline.mt_reverse.translate("The doctor prescribed the medicine to the patient.")["translation_ka"] == "ექიმმა პაციენტს წამალი დაუნიშნა."
    assert pipeline.mt_reverse.translate("The doctor verifies the diagnosis.")["translation_ka"] == "ექიმი დიაგნოზს ამოწმებს."


# ---------- speech ----------


def test_every_letter_can_be_synthesised() -> None:
    for letter, ipa in GEORGIAN_TO_IPA.items():
        assert split_ipa(ipa) == [ipa], letter
    assert np.abs(pipeline.synthesizer.synthesize("".join(GEORGIAN_TO_IPA))).max() <= 1.0


def test_recognition_of_an_unseen_voice() -> None:
    recognizer = DTWRecognizer()
    for word in ("ექიმმა", "პაციენტს", "წამალი", "დაუნიშნა", "კლინიკა", "კანონი"):
        for voice in ("A", "B"):
            recognizer.enroll(word, pipeline.synthesizer.synthesize(word, VOICES[voice]))
    text = "ექიმმა პაციენტს წამალი დაუნიშნა"
    signal = pipeline.synthesizer.synthesize(text, VOICES["C"])
    assert recognizer.recognize(signal).text == text
    assert recognizer.recognize(add_noise(signal, 20.0)).text == text


def test_audio_errors() -> None:
    with pytest.raises(RuntimeError):
        DTWRecognizer().recognize(np.zeros(16000))
    with pytest.raises(ValueError):
        DTWRecognizer().enroll("ექიმი", np.zeros(100))
    with pytest.raises(ValueError):
        AcousticFeatureExtractor().extract_from_array(np.zeros(0), 16000)
    with pytest.raises(ValueError):
        pipeline.synthesizer.synthesize("hello")


# ---------- metrics and evaluation data ----------


def test_metric_edge_cases() -> None:
    assert token_f1("", "") == 1.0 and token_f1("ექიმი", "") == 0.0
    assert corpus_bleu(["a b c d e"], ["a b c d e"]) == 1.0 and corpus_bleu(["x y z"], ["a b c"]) == 0.0
    assert macro_f1(["A", "A"], ["A", "B"]) == pytest.approx(1 / 3, abs=1e-3)
    assert edit_set("ა ბ გ", "ა დ გ") == {(1, 2, "დ")}


def test_held_out_set_is_frozen_and_disjoint_from_the_corpus() -> None:
    held = benchmark.load_eval_set("heldout")
    corpus = {r.text for r in pipeline.records}
    sentences = [c["text"] for c in held["roles"] + held["fol"]] + [c["ka"] for c in held["translation"]] + [c["gold"] for c in held["spelling"]]
    assert corpus.isdisjoint(sentences)
    dev = benchmark.load_eval_set("dev")
    for part, field in benchmark.ITEM_KEYS.items():
        assert {c[field] for c in dev[part]}.isdisjoint(c[field] for c in held[part]), part
    assert len(held["excluded_overlap"]) == 4  # leaked items stay in the frozen file but are not scored


def test_held_out_sentences_are_not_used_in_code_or_tests() -> None:
    held = benchmark.load_eval_set("heldout")
    sentences = [c["text"] for c in held["roles"] + held["fol"]] + [c["ka"] for c in held["translation"]] + [c["input"] for c in held["spelling"]]
    for folder in ("src", "api", "tests", "scripts"):
        for path in (ROOT / folder).rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            assert not [s for s in sentences if s in source], path


def test_benchmark_part_runs() -> None:
    held = benchmark.load_eval_set("heldout")
    assert benchmark.evaluate_spelling(pipeline, held["spelling"])["f1"] >= 0.9
    assert benchmark.evaluate_fol(pipeline, held["fol"])["exact"] >= 0.9


# ---------- API ----------


@pytest.mark.parametrize(("path", "payload"), [
    ("/fol/translate", {"text": "კომიტეტი"}), ("/spellcheck", {"text": ""}), ("/spellcheck", {"text": "ა" * 5000}), ("/spellcheck", {}), ("/search", {"query": "ექიმი", "genre": "poetry"}),
    ("/morphology/generate", {"stem": "ექიმი", "tags": {"case": "Foo"}}), ("/morphology/generate", {"stem": "ექიმი", "pos": "ADV"}), ("/mt/translate", {"text": "The dragon ate the moon.", "direction": "en-ka"}),
    ("/speech/synthesize", {"text": "hello"}), ("/search", {"query": "ექიმი", "top_k": 0})])
def test_invalid_requests_get_422(path: str, payload: dict[str, object]) -> None:
    response = client.post(path, json=payload)
    assert response.status_code == 422 and response.json()["detail"]


def test_other_api_errors() -> None:
    assert client.post("/summarize", json={}).status_code == 400
    assert client.post("/speech/features", content=b"not a wav").status_code == 422
    assert client.get("/morphology/visualize", params={"mode": "adverb"}).status_code == 422


def test_speech_can_be_played_by_get() -> None:
    """The audio player on /docs loads its source with GET, so GET must return the same WAV as POST."""
    query = {"text": "ექიმი", "voice": "B"}
    played = client.get("/speech/synthesize", params=query)
    assert played.status_code == 200 and played.headers["content-type"] == "audio/wav"
    assert played.content == client.post("/speech/synthesize", json=query).content
    assert client.get("/speech/synthesize", params={"text": "hello"}).status_code == 422


def test_demo_page_is_self_contained() -> None:
    """The demo must work in an exam room without internet: no address outside this server."""
    page = client.get("/")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert not re.findall(r"""(?:src|href)=["'](?:https?:)?//|@import|url\((?!#)""", page.text)
    known = {route.path for route in client.app.routes}
    called = set(re.findall(r'api\("(?:GET|POST)", "([^"]+)"', page.text))
    assert len(called) == 14 and called <= known


def test_demo_launcher_skips_a_port_used_by_another_program() -> None:
    with socket.socket() as foreign, socket.socket() as probe:
        for s in (foreign, probe):
            s.bind(("127.0.0.1", 0))
        busy, free = foreign.getsockname()[1], probe.getsockname()[1]
        probe.close()
        assert choose_port([busy, free]) == (free, False)
        with pytest.raises(RuntimeError):
            choose_port([busy])


def test_concurrent_translations_do_not_mix() -> None:
    """The translators keep per-call state; the API must serialise them."""
    texts = [r.text for r in pipeline.records[:24]]
    expected = [client.post("/fol/translate", json={"text": t}).json()["fol_formula"] for t in texts]
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda t: client.post("/fol/translate", json={"text": t}).json()["fol_formula"], texts))
    assert got == expected
