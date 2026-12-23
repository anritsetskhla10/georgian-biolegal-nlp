"""Comprehensive pytest unit & integration suite for georgian-biolegal-nlp."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.corpus.conllu import corpus_to_conllu
from src.corpus.loader import CorpusLoader
from src.corpus.stats import compute_corpus_stats
from src.evaluation.metrics import (
    bleu_score,
    cer,
    chrf_score,
    precision_recall_f1,
    rouge_1,
    rouge_l,
    wer,
)
from src.fol_translator.translator import GeorgianFOLTranslator, parse_fol
from src.morphology.difficulties import (
    ErgativeConstructionValidator,
    FreeWordOrderRoleResolver,
    MorphologicalHomonymWSD,
    PolypersonalVerbHandler,
    demonstrate_all_difficulties,
)
from src.morphology.fst import GeorgianFST
from src.morphology.visualize import generate_fst_dot, generate_fst_mermaid, get_transition_tables
from src.semantics_ir.dependency import DependencySemanticAnalyzer
from src.semantics_ir.qa_engine import MultiHopQAEngine
from src.semantics_ir.retrieval import HybridRetriever
from src.semantics_ir.summarizer import TextRankMMRSummarizer
from src.speech_mt.acoustic import AcousticFeatureExtractor
from src.speech_mt.g2p import GeorgianG2P
from src.speech_mt.mt import GeorgianToEnglishMT
from src.spellchecker.hybrid_checker import HybridSpellchecker
from src.spellchecker.levenshtein import damerau_levenshtein, generate_candidates
from src.spellchecker.ngram_model import GeorgianNGramModel
from src.spellchecker.rules import GeorgianGrammarRuleEngine
from src.syntax.parser import SentenceParser

client = TestClient(app)


# ===================== Stage 1: Corpus & Linguistic Difficulties =====================


def test_corpus_size_and_genres() -> None:
    loader = CorpusLoader()
    records = loader.load()
    assert len(records) == 120
    assert len(loader.filter_by_genre("scientific")) == 45
    assert len(loader.filter_by_genre("legal")) == 45
    assert len(loader.filter_by_genre("dialogue")) == 30
    for rec in records:
        assert rec.id and rec.text and len(rec.tokens) >= 3
        for tok in rec.tokens:
            assert tok.form and tok.lemma and tok.upos


def test_conllu_export_and_stats(tmp_path: Path) -> None:
    loader = CorpusLoader()
    out_file = tmp_path / "biolegal.conllu"
    conllu = corpus_to_conllu(loader.load(), SentenceParser(), out_file)
    assert out_file.read_text(encoding="utf-8") == conllu
    for block in conllu.strip().split("\n\n"):
        rows = [line.split("\t") for line in block.split("\n") if not line.startswith("#")]
        assert all(len(row) == 10 for row in rows)
        assert [row[7] for row in rows].count("root") == 1
        assert all(0 <= int(row[6]) <= len(rows) and row[6] != row[0] for row in rows)
    assert "# sent_id = SCI-001" in conllu
    assert "# sent_id = LEG-001" in conllu
    assert "# sent_id = DLG-001" in conllu

    stats = compute_corpus_stats(loader.load())
    assert stats["total_sentences"] == 120
    assert stats["total_tokens"] > 1000
    assert stats["unique_lemmas"] > 150
    assert set(stats["genre_distribution"].keys()) == {"scientific", "legal", "dialogue"}


def test_four_georgian_difficulties() -> None:
    poly = PolypersonalVerbHandler()
    p1 = poly.analyze_verb("გაწვდით")
    assert p1.object_marker == "გ-"
    assert p1.subject_person == "1"
    assert p1.object_person == "2"

    p2 = poly.analyze_verb("ვმკურნალობ")
    assert p2.subject_marker == "ვ-"
    assert p2.subject_person == "1"

    erg = ErgativeConstructionValidator()
    good = erg.validate("ექიმმა პაციენტს წამალი დაუნიშნა.")
    bad = erg.validate("ექიმი წამალი დაუნიშნა.")
    assert good["is_valid"] is True
    assert bad["is_valid"] is False

    wsd = MorphologicalHomonymWSD()
    legal_sense = wsd.disambiguate("სამართლებრივ დავაში ორივე მხარე ვალდებულია წარადგინოს დოკუმენტები.")
    med_sense = wsd.disambiguate("ექიმო, მარჯვენა მხარეს მაქვს ძლიერი ტკივილი.")
    assert legal_sense[0]["selected_sense"] == "legal_party"
    assert med_sense[0]["selected_sense"] == "anatomical_side"

    fwo = FreeWordOrderRoleResolver()
    r1 = fwo.resolve("ექიმმა პაციენტს პრეპარატი დაუნიშნა.")
    r2 = fwo.resolve("პრეპარატი დაუნიშნა ექიმმა პაციენტს.")
    assert r1["subject"] == "ექიმმა" and r2["subject"] == "ექიმმა"
    assert r1["direct_object"] == "პრეპარატი" and r2["direct_object"] == "პრეპარატი"
    assert r1["indirect_object"] == "პაციენტს" and r2["indirect_object"] == "პაციენტს"
    assert r1["linear_order"] != r2["linear_order"]

    demo = demonstrate_all_difficulties()
    assert len(demo) == 4


# ===================== Stage 2: GeorgianFST & Hybrid Spellchecker =====================


def test_fst_noun_declension_and_verb_conjugation() -> None:
    fst = GeorgianFST()
    # Consonant stem across all 7 cases
    assert fst.generate_noun("ექიმ", case="Nom", number="Sing") == "ექიმი"
    assert fst.generate_noun("ექიმ", case="Erg", number="Sing") == "ექიმმა"
    assert fst.generate_noun("ექიმ", case="Dat", number="Sing") == "ექიმს"
    assert fst.generate_noun("ექიმ", case="Gen", number="Sing") == "ექიმის"
    assert fst.generate_noun("ექიმ", case="Ins", number="Sing") == "ექიმით"
    assert fst.generate_noun("ექიმ", case="Adv", number="Sing") == "ექიმად"
    assert fst.generate_noun("ექიმ", case="Voc", number="Sing") == "ექიმო"
    assert fst.generate_noun("ექიმ", case="Erg", number="Plur") == "ექიმებმა"
    # Vowel-final stem with postposition
    assert fst.generate_noun("კლინიკა", case="Dat", number="Sing", postposition="ში") == "კლინიკაში"
    # Syncopating stem
    assert fst.generate_noun("წამალ", case="Gen", number="Sing") == "წამლის"
    # Verb generation & analysis
    v_pres = fst.generate_verb("იცავ", screeve="Present", person="3", number="Sing")
    assert v_pres == "იცავს"
    v_aor = fst.generate_verb("ამტკიც", screeve="Aorist", person="3", number="Sing")
    assert v_aor == "დაამტკიცა"

    an = fst.analyze("ექიმებმა")
    assert any(a.lemma == "ექიმი" and a.tags["case"] == "Erg" and a.tags["number"] == "Plur" for a in an)


def test_fst_visualization() -> None:
    mermaid = generate_fst_mermaid("noun")
    dot = generate_fst_dot("verb")
    tables = get_transition_tables()
    assert "stateDiagram-v2" in mermaid and "qF" in mermaid
    assert "digraph Georgian_verb_FST" in dot
    assert len(tables["noun_fst"]) >= 10 and len(tables["verb_fst"]) >= 8


def test_spellchecker_components_and_hybrid() -> None:
    # Damerau-Levenshtein transposition = 1 edit
    assert damerau_levenshtein("თანმხობა", "თანხმობა") == 1
    assert damerau_levenshtein("ექიმი", "ექიმი") == 0
    cands = generate_candidates("თანმხობა", ["თანხმობა", "პაციენტი", "ექიმი"], max_distance=2)
    assert cands[0] == ("თანხმობა", 1)

    engine = GeorgianGrammarRuleEngine()
    assert len(engine.list_rules()) >= 25

    lm = GeorgianNGramModel()
    assert lm.stats()["vocab_size"] > 100
    assert lm.sentence_perplexity("ყველა ექიმი ვალდებულია დაიცვას სამედიცინო საიდუმლოება.") > 0

    checker = HybridSpellchecker()
    res1 = checker.check("ექიმა პაციენტს წამალი დაუნიშნა.")
    assert "ექიმმა" in res1.corrected_text
    res2 = checker.check("კლინიკასში ჩატარდა კვლევა.")
    assert "კლინიკაში" in res2.corrected_text
    res3 = checker.check("ექიმები იცავს სამედიცინო საიდუმლოებას.")
    assert "იცავენ" in res3.corrected_text


# ===================== Stage 3: Dependency/SRL, Hybrid IR, Summarizer, Multi-Hop QA =====================


def test_dependency_and_semantic_roles() -> None:
    analyzer = DependencySemanticAnalyzer()
    examples = analyzer.analyze_complex_corpus_examples()
    assert len(examples) >= 5
    for ex in examples:
        assert ex["graph_stats"]["num_nodes"] >= 3
        assert ex["graph_stats"]["num_edges"] >= 2

    res = analyzer.analyze_sentence("ლაბორატორიამ სისხლის ანალიზით დაადგინა დიაგნოზი კლინიკაში.")
    assert "ლაბორატორიამ" in res.roles["Agent"]
    assert "ანალიზით" in res.roles["Instrument"]
    assert "კლინიკაში" in res.roles["Location"]


def test_hybrid_ir_and_summarizer() -> None:
    retriever = HybridRetriever()
    hits = retriever.search("ინფორმირებული თანხმობა სამედიცინო ჩარევა", top_k=5)
    assert len(hits) == 5
    assert any(h.doc_id == "LEG-003" for h in hits[:3])

    summarizer = TextRankMMRSummarizer()
    loader = CorpusLoader()
    sents = [r.text for r in loader.filter_by_genre("legal")[:10]]
    summary = summarizer.summarize(sents, num_sentences=3)
    assert len(summary.selected_sentences) == 3
    assert 0.0 < summary.compression_ratio < 1.0


def test_multihop_qa_and_verifier() -> None:
    qa = MultiHopQAEngine()
    ds = qa.load_qa_dataset()
    assert len(ds["questions"]) == 12
    assert sum(1 for q in ds["questions"] if q["type"] == "multi_hop") >= 5

    # Single-hop check
    ans1 = qa.answer("რა მოქმედებას ახდენს პრეპარატი კარდიოპრო?")
    assert "SCI-002" in ans1.supporting_ids

    # Multi-hop check (clinical + legal)
    ans2 = qa.answer(
        "თუ პაციენტს იმუნოვექსის მიღებისას განუვითარდა მძიმე გვერდითი რეაქცია, რა სამართლებრივი ვალდებულება აქვს ექიმს?"
    )
    assert ans2.is_multi_hop is True
    assert len(ans2.supporting_ids) == 2
    assert "SCI-004" in ans2.supporting_ids
    assert "LEG-004" in ans2.supporting_ids

    # Verification check
    v_ok = qa.verify_statement("ყველა ექიმი ვალდებულია დაიცვას სამედიცინო საიდუმლოება.")
    v_bad = qa.verify_statement("კლინიკური კვლევა ტარდება ეთიკის კომიტეტის ნებართვის გარეშე.")
    assert v_ok.verdict == "SUPPORTED"
    assert v_bad.verdict == "CONTRADICTED"


# ===================== Stage 4: FOL, G2P, Acoustic Features, MT =====================


def test_fol_translator_and_parser() -> None:
    tr = GeorgianFOLTranslator()
    demos = tr.demonstrate_structures()
    assert len(demos) >= 5
    formulas = [d["fol_formula"] for d in demos]
    assert any("∀" in f and "→" in f for f in formulas)
    assert any("∃" in f and "∧" in f for f in formulas)
    assert any("¬∃" in f for f in formulas)
    assert all(d["parser_verified"] for d in demos)

    ast = parse_fol("∀x (Patient(x) → HasRightTo(x, InformedConsent))")
    assert ast.node_type == "Quantifier"
    assert ast.to_formula() == "∀x (Patient(x) → HasRightTo(x, InformedConsent))"


def test_g2p_acoustic_and_mt() -> None:
    g2p = GeorgianG2P()
    res = g2p.convert_text("კლინიკური პრეპარატი წამალი ჭრილობა ყელი")
    # Ejectives preserved with ʼ
    assert "kʼ" in res["ipa"]
    assert "pʼ" in res["ipa"]
    assert "tʼ" in res["ipa"]
    assert "tsʼ" in res["ipa"]
    assert "tʃʼ" in res["ipa"]
    assert "qʼ" in res["ipa"]
    assert res["total_syllables"] >= 10

    acoustic = AcousticFeatureExtractor()
    wav_dir = Path(__file__).resolve().parents[1] / "data" / "audio_samples"
    wavs = sorted(wav_dir.glob("*.wav"))
    assert len(wavs) >= 2
    feats = acoustic.extract_file(wavs[0])
    assert feats["sample_rate"] == 16000
    assert feats["mfcc_shape"][0] == 13
    assert feats["spectrogram_shape"][0] > 0

    mt = GeorgianToEnglishMT()
    tr = mt.translate("ეთიკის კომიტეტმა დაამტკიცა კლინიკური კვლევის პროტოკოლი.")
    assert "ethics committee" in tr["translation_en"].lower()
    assert "approved" in tr["translation_en"].lower()


# ===================== Stage 5: Metrics, Benchmark & FastAPI Endpoints =====================


def test_evaluation_metrics() -> None:
    prf = precision_recall_f1(8, 2, 2)
    assert prf["precision"] == 0.8 and prf["recall"] == 0.8 and prf["f1"] == 0.8
    assert rouge_1("the doctor prescribed drug", "the doctor prescribed drug")["f1"] == 1.0
    assert rouge_l("the doctor prescribed drug", "the doctor prescribed drug")["f1"] == 1.0
    assert bleu_score("the doctor prescribed drug", "the doctor prescribed drug") == 1.0
    assert chrf_score("the doctor prescribed drug", "the doctor prescribed drug") == 1.0
    assert wer("a b c", "a b c") == 0.0
    assert wer("a x c", "a b c") == pytest.approx(1 / 3, abs=1e-3)
    assert cer("ექიმი", "ექიმა") == pytest.approx(0.2, abs=1e-3)


def test_fastapi_endpoints() -> None:
    assert client.get("/health").status_code == 200
    assert client.get("/corpus/stats").json()["total_sentences"] == 120

    r_an = client.post("/morphology/analyze", json={"word": "ექიმმა"})
    assert r_an.status_code == 200
    assert len(r_an.json()["analyses"]) >= 1

    r_gen = client.post("/morphology/generate", json={"stem": "ექიმ", "pos": "NOUN", "tags": {"case": "Erg", "number": "Sing"}})
    assert r_gen.status_code == 200 and r_gen.json()["surface"] == "ექიმმა"

    r_sp = client.post("/spellcheck", json={"text": "ექიმა პაციენტს წამალი დაუნიშნა."})
    assert r_sp.status_code == 200 and "ექიმმა" in r_sp.json()["corrected_text"]

    r_srl = client.post("/semantics/roles", json={"text": "ექიმმა პაციენტს წამალი დაუნიშნა კლინიკაში."})
    assert r_srl.status_code == 200 and "roles" in r_srl.json()

    r_ir = client.post("/search", json={"query": "ინფორმირებული თანხმობა", "top_k": 3})
    assert r_ir.status_code == 200 and len(r_ir.json()["results"]) == 3

    r_sum = client.post(
        "/summarize",
        json={
            "text": "ექიმმა პაციენტს პრეპარატი დაუნიშნა. კანონი იცავს პაციენტის უფლებებს. კვლევამ დაადასტურა უსაფრთხოება.",
            "num_sentences": 2,
        },
    )
    assert r_sum.status_code == 200 and len(r_sum.json()["selected_sentences"]) == 2

    r_qa = client.post("/qa", json={"question": "რა მოქმედებას ახდენს პრეპარატი კარდიოპრო?"})
    assert r_qa.status_code == 200 and "SCI-002" in r_qa.json()["supporting_ids"]

    r_fol = client.post("/fol/translate", json={"text": "ყველა პაციენტს აქვს უფლება მიიღოს სრული ინფორმაცია."})
    assert r_fol.status_code == 200 and "∀" in r_fol.json()["fol_formula"]

    r_g2p = client.post("/speech/g2p", json={"text": "პაციენტი"})
    assert r_g2p.status_code == 200 and "pʼ" in r_g2p.json()["ipa"]

    r_mt = client.post("/mt/translate", json={"text": "ყველა ექიმი ვალდებულია დაიცვას სამედიცინო საიდუმლოება."})
    assert r_mt.status_code == 200 and "confidentiality" in r_mt.json()["translation_en"].lower()

    r_ent = client.post("/fol/entails", json={"premises": ["ყველა ვაქცინა უსაფრთხოა.", "ვიროგარდი არის ვაქცინა."], "goal": "ვიროგარდი უსაფრთხოა."})
    assert r_ent.status_code == 200 and r_ent.json()["verdict"] == "ENTAILED"

    r_en = client.post("/mt/translate", json={"text": "The vaccine is safe.", "direction": "en-ka"})
    assert r_en.status_code == 200 and r_en.json()["translation_ka"] == "ვაქცინა უსაფრთხოა."

    r_tts = client.post("/speech/synthesize", json={"text": "ექიმი", "voice": "B"})
    assert r_tts.status_code == 200 and r_tts.content[:4] == b"RIFF"
    r_feats = client.post("/speech/features", content=r_tts.content)
    assert r_feats.status_code == 200 and r_feats.json()["mfcc_shape"][0] == 13

    assert client.get("/morphology/difficulties").status_code == 200
    assert client.get("/corpus/conllu", params={"genre": "legal"}).text.count("# sent_id") == 45
