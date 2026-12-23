"""Evaluation of every module on development data, on the frozen held-out set, and by internal sanity checks.

Development numbers are optimistic by construction: rules and thresholds were tuned on that data.
Run: python -m src.evaluation.benchmark [--save report/benchmark_results.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from random import Random
from typing import Any, Dict, List, Sequence

from src.corpus.loader import DEFAULT_DATA_DIR, DEFAULT_QA_PATH, load_lexicon
from src.corpus.stats import compute_corpus_stats
from src.evaluation.metrics import (
    cer, chrf_score, corpus_bleu, edit_set, exact_match, macro_f1, precision_recall_f1, rouge_1, rouge_l, token_f1, wer,
)
from src.fol_translator.inference import entails, equivalent
from src.fol_translator.translator import FOLTranslationError, normal_key, parse_fol
from src.morphology.difficulties import FreeWordOrderRoleResolver
from src.morphology.fst import GEORGIAN_CASES
from src.pipeline import Pipeline
from src.semantics_ir.retrieval import SIGNALS
from src.speech_mt.acoustic import AcousticFeatureExtractor
from src.speech_mt.asr import DTWRecognizer
from src.speech_mt.synth import VOICES, FormantSynthesizer, add_noise

EVAL_DIR = DEFAULT_DATA_DIR / "eval"
ITEM_KEYS = {"spelling": "input", "questions": "question", "claims": "statement", "translation": "ka"}  # field that identifies an item
SCORED_ROLES = ("Agent", "Patient", "Recipient", "Experiencer", "Theme", "Instrument", "Location")
ABLATION = (("bm25",), ("tfidf",), ("lsa",), ("bm25", "tfidf"), SIGNALS)
ASR_CONDITIONS = {"clean": None, "snr20": 20.0, "snr10": 10.0}


def load_eval_set(name: str) -> Dict[str, Any]:
    """Load dev or heldout. Held-out items that were also used in development are left out of the evaluation.

    FAILURE: the frozen held-out file was changed -> ValueError.
    """
    path = EVAL_DIR / f"{name}.json"
    raw = path.read_bytes()
    checksum = path.with_suffix(".sha256")
    if checksum.exists() and checksum.read_text(encoding="utf-8").split()[0] != hashlib.sha256(raw).hexdigest():
        raise ValueError(f"{path.name} does not match its recorded SHA-256; the held-out set must stay frozen.")
    data: Dict[str, Any] = json.loads(raw.decode("utf-8"))
    if name != "heldout":
        return data
    dev = load_eval_set("dev")
    tuned = json.loads(DEFAULT_QA_PATH.read_text(encoding="utf-8"))
    seen = {str(c[f]) for part, f in ITEM_KEYS.items() for c in dev.get(part, [])} | {q["question"] for q in tuned["questions"]} | {c["statement"] for c in tuned["verification_cases"]}
    excluded = [c[f] for part, f in ITEM_KEYS.items() for c in data[part] if c[f] in seen]
    for part, f in ITEM_KEYS.items():
        data[part] = [c for c in data[part] if c[f] not in seen]
    return {**data, "excluded_overlap": excluded}


def _mean(values: Sequence[float]) -> float:
    return round(float(sum(values)) / len(values), 4) if values else 0.0


# ---------- module evaluations ----------


def evaluate_spelling(p: Pipeline, cases: List[Dict[str, str]]) -> Dict[str, Any]:
    """Correction P/R/F1 over word edits plus sentence accuracy; clean sentences measure false alarms."""
    tp = fp = fn = exact = 0
    errors = []
    for case in cases:
        output = p.checker.check(case["input"]).corrected_text
        gold, made = edit_set(case["input"], case["gold"]), edit_set(case["input"], output)
        tp, fp, fn = tp + len(gold & made), fp + len(made - gold), fn + len(gold - made)
        exact += output == case["gold"]
        if output != case["gold"]:
            errors.append({**case, "output": output})
    clean = [c for c in cases if c["input"] == c["gold"]]
    return {**precision_recall_f1(tp, fp, fn), "sentence_accuracy": round(exact / len(cases), 4), "cases": len(cases), "clean_cases": len(clean), "errors": errors}


def evaluate_roles(p: Pipeline, cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Information extraction: (role, head word) pairs."""
    tp = fp = fn = 0
    errors = []
    for case in cases:
        gold = {(r, w) for r, words in case["gold"].items() for w in words}
        made = {(r, w) for r, words in p.semantics.analyze_sentence(case["text"]).roles.items() if r in SCORED_ROLES for w in words}
        tp, fp, fn = tp + len(gold & made), fp + len(made - gold), fn + len(gold - made)
        if gold != made:
            errors.append({"text": case["text"], "missed": sorted(map(list, gold - made)), "spurious": sorted(map(list, made - gold))})
    return {**precision_recall_f1(tp, fp, fn), "cases": len(cases), "errors": errors}


def evaluate_word_order(p: Pipeline, cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Every permutation must yield the same grammatical relations."""
    resolver = FreeWordOrderRoleResolver(parser=p.parser)
    keys = ("subject", "direct_object", "indirect_object")
    results = [all(resolver.resolve(v)[k] == case[k] for k in keys) for case in cases for v in case["variants"]]
    return {"accuracy": _mean(results), "variants": len(results)}


def evaluate_polypersonal(p: Pipeline, cases: List[Dict[str, str]]) -> Dict[str, Any]:
    """Subject, object, preverb and screeve of a verb form; ``any`` accepts every reading of an ambiguous form."""
    first = anywhere = 0
    errors = []
    for case in cases:
        fits = []
        for a in p.fst.analyze(case["verb"]):
            t = a.tags
            obj = t.get("obj_person", "")
            fits.append(t.get("person", "") + t.get("number", "") == case["subject"] and case["object"] in (obj, obj + t.get("obj_number", ""))
                        and t.get("preverb", "") == (case["preverb"] or "") and t.get("screeve") == case["screeve"])
        first += bool(fits and fits[0])
        anywhere += any(fits)
        if not any(fits):
            errors.append(case["verb"])
    return {"first_reading_accuracy": round(first / len(cases), 4), "any_reading_accuracy": round(anywhere / len(cases), 4), "cases": len(cases), "errors": errors}


def evaluate_questions(p: Pipeline, cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Evidence P/R/F1, answer EM and F1 (where an answer is annotated), abstention accuracy."""
    tp = fp = fn = 0
    em: List[float] = []
    f1: List[float] = []
    abstention = []
    errors = []
    for case in cases:
        answer = p.qa.answer(case["question"])
        gold, made = set(case["supporting_ids"]), set(answer.supporting_ids)
        tp, fp, fn = tp + len(gold & made), fp + len(made - gold), fn + len(gold - made)
        abstention.append(answer.answerable == bool(gold))
        if "answer" in case:
            em.append(exact_match(answer.answer, case["answer"]) if gold else float(not answer.answerable))
            f1.append(token_f1(answer.answer, case["answer"]))
        if gold != made or (em and "answer" in case and em[-1] == 0.0):
            errors.append({"question": case["question"], "gold": sorted(gold), "predicted": sorted(made), "gold_answer": case.get("answer", ""), "answer": answer.answer})
    out: Dict[str, Any] = {"evidence": precision_recall_f1(tp, fp, fn), "answerability_accuracy": _mean(abstention), "cases": len(cases), "errors": errors}
    return {**out, "exact_match": _mean(em), "token_f1": _mean(f1)} if em else out


def evaluate_retrieval(p: Pipeline, cases: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """Recall@5 and MRR of each signal and of the fusion."""
    out = {}
    answerable = [c for c in cases if c["supporting_ids"]]
    for signals in ABLATION:
        recall, reciprocal = [], []
        for case in answerable:
            ranked = [h.doc_id for h in p.retriever.search(case["question"], top_k=len(p.records), signals=signals)]
            ranks = [ranked.index(g) + 1 if g in ranked else len(p.records) for g in case["supporting_ids"]]
            recall.append(sum(r <= 5 for r in ranks) / len(ranks))
            reciprocal.append(1.0 / min(ranks))
        out["+".join(signals)] = {"recall_at_5": _mean(recall), "mrr": _mean(reciprocal)}
    return out


def evaluate_claims(p: Pipeline, cases: List[Dict[str, str]]) -> Dict[str, Any]:
    """Three-way verification."""
    made = [p.qa.verify_statement(c["statement"]).verdict for c in cases]
    gold = [c["verdict"] for c in cases]
    return {"accuracy": _mean([m == g for m, g in zip(made, gold)]), "macro_f1": macro_f1(made, gold), "cases": len(cases), "majority_baseline": round(Counter(gold).most_common(1)[0][1] / len(gold), 4),
            "errors": [{**c, "predicted": m} for c, m in zip(cases, made) if m != c["verdict"]]}


def evaluate_fol(p: Pipeline, cases: List[Dict[str, str]]) -> Dict[str, Any]:
    """Identity up to variable names and ∧-order, and logical equivalence with the gold formula."""
    same = equal = 0
    errors = []
    for case in cases:
        gold = parse_fol(case["gold"])
        try:
            made = p.fol.to_ast(case["text"])
        except FOLTranslationError as exc:  # FAILURE: untranslatable -> counted as an error
            errors.append({**case, "output": str(exc)})
            continue
        identical = normal_key(made) == normal_key(gold)
        logical = identical or equivalent(made, gold)
        same, equal = same + identical, equal + logical
        if not logical:
            errors.append({**case, "output": made.to_formula()})
    return {"exact": round(same / len(cases), 4), "logically_equivalent": round(equal / len(cases), 4), "cases": len(cases), "errors": errors}


def evaluate_entailment(p: Pipeline, cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Georgian premises and goal -> FOL -> model search."""
    axioms = p.fol.lexical_axioms()
    made = [entails([*(p.fol.to_ast(s) for s in c["premises"]), *axioms], p.fol.to_ast(c["goal"])).value for c in cases]
    return {"accuracy": _mean([m == c["gold"] for m, c in zip(made, cases)]), "cases": len(cases), "errors": [{**c, "predicted": m} for c, m in zip(cases, made) if m != c["gold"]]}


def evaluate_translation(p: Pipeline, cases: List[Dict[str, str]]) -> Dict[str, Any]:
    """Corpus BLEU-4 and mean chrF against one reference per sentence."""
    made = [p.mt.translate(c["ka"])["translation_en"] for c in cases]
    return {"bleu": corpus_bleu(made, [c["en"] for c in cases]), "chrf": _mean([chrf_score(m, c["en"]) for m, c in zip(made, cases)]), "cases": len(cases),
            "samples": [{"source": c["ka"], "output": m, "reference": c["en"]} for m, c in zip(made, cases)]}


def evaluate_summaries(p: Pipeline, cases: List[Dict[str, Any]], sentences: int = 3) -> Dict[str, Any]:
    """ROUGE against abstractive references; the lead baseline takes the first sentences."""
    scores: Dict[str, List[float]] = {"rouge1": [], "rougeL": [], "lead_rouge1": [], "lead_rougeL": []}
    for case in cases:
        texts = [rec.text for rec in map(p.loader.get_by_id, case["sentence_ids"]) if rec is not None]
        for prefix, summary in (("", p.summarizer.summarize(texts, num_sentences=sentences).summary), ("lead_", " ".join(texts[:sentences]))):
            scores[prefix + "rouge1"].append(rouge_1(summary, case["reference"])["f1"])
            scores[prefix + "rougeL"].append(rouge_l(summary, case["reference"])["f1"])
    return {**{k: _mean(v) for k, v in scores.items()}, "cases": len(cases)}


def evaluate_asr(p: Pipeline, sentences: List[str], distractors: int = 40) -> Dict[str, Any]:
    """Synthetic speech: templates from voices A and B, test utterances from the unseen voice C, three noise levels."""
    synth, recognizer = FormantSynthesizer(), DTWRecognizer()
    texts = [" ".join(t.form for t in p.parser.tokenize(s) if t.form.isalpha()) for s in sentences]
    vocabulary = {w for t in texts for w in t.split()}
    frequent = Counter(t.form for r in p.records for t in r.tokens if t.upos != "PUNCT" and t.form.isalpha())
    ranked = [w for w, _ in sorted(frequent.items(), key=lambda x: (-x[1], x[0])) if w not in vocabulary and len(w) > 1]
    vocabulary |= set(ranked[:distractors])
    for word in sorted(vocabulary):
        for voice in ("A", "B"):
            recognizer.enroll(word, synth.synthesize(word, VOICES[voice]))
    out: Dict[str, Any] = {"vocabulary": len(vocabulary), "sentences": len(texts), "speech": "synthetic", "test_voice": "C"}
    clean = {t: synth.synthesize(t, VOICES["C"]) for t in texts}
    words, chars = sum(len(t.split()) for t in texts), sum(len(t.replace(" ", "")) for t in texts)
    for name, snr in ASR_CONDITIONS.items():
        made = {t: recognizer.recognize(clean[t] if snr is None else add_noise(clean[t], snr)).text for t in texts}
        out[name] = {"wer": round(sum(wer(m, t) * len(t.split()) for t, m in made.items()) / words, 4), "cer": round(sum(cer(m, t) * len(t.replace(" ", "")) for t, m in made.items()) / chars, 4)}
    return out


def evaluate_recordings(directory: Path) -> Dict[str, Any]:
    """Real recordings, if the user has added any (see data/recordings/README.md)."""
    enroll, tests = sorted((directory / "enroll").glob("*.wav")), sorted((directory / "test").glob("*.wav"))
    if not enroll or not tests:
        return {"available": False}
    recognizer, extractor = DTWRecognizer(), AcousticFeatureExtractor()
    for path in enroll:
        signal, rate = extractor.load_wav(path)
        if rate != recognizer.sample_rate:
            raise ValueError(f"{path.name}: expected {recognizer.sample_rate} Hz, got {rate} Hz.")
        recognizer.enroll(path.stem.split("_")[0], signal)
    pairs = [(recognizer.recognize(extractor.load_wav(path)[0]).text, path.with_suffix(".txt").read_text(encoding="utf-8").strip()) for path in tests]
    return {"available": True, "utterances": len(pairs), "wer": _mean([wer(h, r) for h, r in pairs]), "cer": _mean([cer(h, r) for h, r in pairs])}


def out_of_vocabulary(p: Pipeline, texts: Sequence[str]) -> Dict[str, Any]:
    """Share of running words that the lexicon-based FST does not recognise."""
    words = [t.form for s in texts for t in p.parser.tokenize(s) if t.form.isalpha()]
    unknown = [w for w in words if not p.fst.is_known(w)]
    return {"tokens": len(words), "oov_rate": round(len(unknown) / max(1, len(words)), 4), "oov_words": sorted(set(unknown))}


def open_vocabulary(p: Pipeline) -> Dict[str, Any]:
    """Coverage on unrestricted sentences: unknown words, clauses with a recognised predicate, sentences translatable to logic."""
    texts: List[str] = json.loads((EVAL_DIR / "open_probe.json").read_text(encoding="utf-8"))["sentences"]
    clauses = [c for t in texts for c in p.parser.parse(t).clauses]
    translated = 0
    for text in texts:
        try:
            p.fol.translate(text)
            translated += 1
        except FOLTranslationError:  # FAILURE: outside the grammar -> counted as not covered
            continue
    return {**out_of_vocabulary(p, texts), "sentences": len(texts), "clauses_with_predicate": round(sum(c.verb is not None for c in clauses) / len(clauses), 4), "fol_coverage": round(translated / len(texts), 4)}


def lexicon_stress(fractions: Sequence[float] = (0.1, 0.3), seeds: Sequence[int] = (1, 2, 3)) -> List[Dict[str, Any]]:
    """Held-out quality after deleting a random share of nouns, adjectives and verbs.

    The lexicon happens to cover every held-out word, so the plain held-out numbers hide out-of-vocabulary errors;
    this experiment shows how the system degrades on text it has no entries for.
    """
    data, lexicon = load_eval_set("heldout"), load_lexicon()
    out = []
    for fraction in fractions:
        runs = []
        for seed in seeds:
            rng = Random(seed)
            reduced = {**lexicon, **{k: [e for e in lexicon[k] if rng.random() >= fraction] for k in ("nouns", "adjectives", "verbs")}}
            p = Pipeline(reduced)
            texts = [c["gold"] for c in data["spelling"]] + [c["text"] for c in data["roles"]]
            runs.append({"oov_rate": out_of_vocabulary(p, texts)["oov_rate"], "spelling_f1": evaluate_spelling(p, data["spelling"])["f1"], "roles_f1": evaluate_roles(p, data["roles"])["f1"],
                         "qa_evidence_f1": evaluate_questions(p, data["questions"])["evidence"]["f1"], "claims_accuracy": evaluate_claims(p, data["claims"])["accuracy"]})
        out.append({"removed": fraction, "seeds": len(seeds), **{k: _mean([r[k] for r in runs]) for k in runs[0]}})
    return out


# ---------- sanity checks (consistency, not quality) ----------


def sanity_checks(p: Pipeline) -> Dict[str, Any]:
    """Properties the system must satisfy by construction; high values say nothing about generalisation."""
    total = ok = 0
    for lemma in ("ექიმი", "პაციენტი", "კლინიკა", "მხარე", "სასამართლო", "წამალი", "უფლება"):
        for number in ("Sing", "Plur"):
            for case in GEORGIAN_CASES:
                form = p.fst.generate_noun(lemma, case=case, number=number)
                total += 1
                ok += any(a.lemma == lemma and a.tags.get("case") == case and a.tags.get("number") == number for a in p.fst.analyze(form))
    pos = case_hits = case_total = lemma_hits = tokens = trees = false_alarms = fol = 0
    for rec in p.records:
        parsed = p.parser.parse(rec.text)
        for gold, tok in zip(rec.tokens, parsed.tokens):
            if gold.upos == "PUNCT":
                continue
            tokens += 1
            pos += gold.upos == tok.upos
            lemma_hits += gold.lemma == tok.lemma
            if "case" in gold.feats:
                case_total += 1
                case_hits += gold.feats["case"] == tok.tags.get("case")
        trees += p.semantics.analyze_sentence(rec.text).graph_stats["is_tree"]
        false_alarms += p.checker.check(rec.text).corrected_text != rec.text
        fol += p.fol.translate(rec.text)["parser_verified"]
    n = len(p.records)
    return {
        "fst_roundtrip": round(ok / total, 4), "fst_forms_tested": total, "fst_states": p.fst.nominal.num_states + p.fst.verbal.num_states, "fst_arcs": p.fst.nominal.num_arcs + p.fst.verbal.num_arcs,
        "corpus_pos_agreement": round(pos / tokens, 4), "corpus_case_agreement": round(case_hits / case_total, 4), "corpus_lemma_agreement": round(lemma_hits / tokens, 4),
        "dependency_trees_valid": round(trees / n, 4), "spellchecker_false_alarms_on_corpus": round(false_alarms / n, 4), "fol_reparse_rate": round(fol / n, 4),
    }


# ---------- entry points ----------


def evaluate_set(p: Pipeline, name: str) -> Dict[str, Any]:
    """All metrics available for one evaluation file."""
    data = load_eval_set(name)
    out: Dict[str, Any] = {}
    steps = {"spelling": evaluate_spelling, "roles": evaluate_roles, "word_order": evaluate_word_order, "polypersonal": evaluate_polypersonal, "questions": evaluate_questions,
             "claims": evaluate_claims, "fol": evaluate_fol, "entailment": evaluate_entailment, "translation": evaluate_translation, "summaries": evaluate_summaries}
    for key, step in steps.items():
        if data.get(key):
            out[key] = step(p, data[key])
    if name == "dev":
        multi = p.qa.load_qa_dataset()["questions"]
        out["qa_dataset"] = evaluate_questions(p, multi)
        out["qa_multi_hop"] = evaluate_questions(p, [q for q in multi if q["type"] == "multi_hop"])
        out["retrieval"] = evaluate_retrieval(p, multi + data["questions"])
    else:
        out["excluded_overlap"] = data["excluded_overlap"]
        out["retrieval"] = evaluate_retrieval(p, data["questions"])
        out["oov"] = out_of_vocabulary(p, [c["gold"] for c in data["spelling"]] + [c["text"] for c in data["roles"] + data["fol"]] + [c["ka"] for c in data["translation"]])
    out["asr"] = evaluate_asr(p, data.get("asr") or [c["ka"] for c in data["translation"]])
    return out


def run_full_benchmark() -> Dict[str, Any]:
    """Corpus statistics, sanity checks, development and held-out results."""
    p = Pipeline()
    stats = compute_corpus_stats(p.records)
    return {
        "corpus": {k: stats[k] for k in ("total_sentences", "total_tokens", "unique_lemmas", "type_token_ratio")},
        "sanity": sanity_checks(p), "development": evaluate_set(p, "dev"), "heldout": evaluate_set(p, "heldout"), "lexicon_stress": lexicon_stress(), "open_vocabulary": open_vocabulary(p),
        "recordings": evaluate_recordings(DEFAULT_DATA_DIR / "recordings"),
    }


def format_benchmark_table(results: Dict[str, Any]) -> str:
    """Markdown table, development next to held-out."""
    dev, held = results["development"], results["heldout"]

    def cell(block: Dict[str, Any], *paths: str) -> str:
        values = []
        for path in paths:
            node: Any = block
            for part in path.split("."):
                node = node.get(part) if isinstance(node, dict) else None
            if node is None:
                return "–"
            values.append(f"{node:.3f}")
        return " / ".join(values)

    rows = [
        ("Spellchecker", "edit P / R / F1", ("spelling.precision", "spelling.recall", "spelling.f1")), ("Spellchecker", "sentence accuracy", ("spelling.sentence_accuracy",)),
        ("Semantic roles (IE)", "P / R / F1", ("roles.precision", "roles.recall", "roles.f1")), ("Free word order", "accuracy", ("word_order.accuracy",)),
        ("Polypersonal verbs", "first / any reading", ("polypersonal.first_reading_accuracy", "polypersonal.any_reading_accuracy")),
        ("Retrieval BM25+TF-IDF+LSA", "Recall@5 / MRR", ("retrieval.bm25+tfidf+lsa.recall_at_5", "retrieval.bm25+tfidf+lsa.mrr")),
        ("QA evidence", "P / R / F1", ("questions.evidence.precision", "questions.evidence.recall", "questions.evidence.f1")), ("QA answers", "EM / token F1", ("questions.exact_match", "questions.token_f1")),
        ("QA multi-hop evidence", "P / R / F1", ("qa_multi_hop.evidence.precision", "qa_multi_hop.evidence.recall", "qa_multi_hop.evidence.f1")),
        ("Claim verification", "accuracy / macro-F1", ("claims.accuracy", "claims.macro_f1")), ("FOL translation", "exact / equivalent", ("fol.exact", "fol.logically_equivalent")),
        ("Entailment", "accuracy", ("entailment.accuracy",)), ("Summarisation", "ROUGE-1 / ROUGE-L", ("summaries.rouge1", "summaries.rougeL")), ("  lead baseline", "ROUGE-1 / ROUGE-L", ("summaries.lead_rouge1", "summaries.lead_rougeL")),
        ("MT KA→EN", "BLEU / chrF", ("translation.bleu", "translation.chrf")), ("ASR synthetic, clean", "WER / CER", ("asr.clean.wer", "asr.clean.cer")),
        ("ASR synthetic, 20 dB", "WER / CER", ("asr.snr20.wer", "asr.snr20.cer")), ("ASR synthetic, 10 dB", "WER / CER", ("asr.snr10.wer", "asr.snr10.cer")),
    ]
    lines = ["| Module | Metric | Development | Held-out |", "|---|---|---|---|"]
    lines += [f"| {name} | {metric} | {cell(dev, *paths)} | {cell(held, *paths)} |" for name, metric, paths in rows]
    if results["recordings"].get("available"):
        lines.append(f"| ASR real recordings | WER / CER | – | {results['recordings']['wer']:.3f} / {results['recordings']['cer']:.3f} |")
    lines += ["", "| Lexicon removed | OOV | Spelling F1 | Roles F1 | QA evidence F1 | Claims accuracy |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['removed']:.0%} | {r['oov_rate']:.3f} | {r['spelling_f1']:.3f} | {r['roles_f1']:.3f} | {r['qa_evidence_f1']:.3f} | {r['claims_accuracy']:.3f} |" for r in results["lexicon_stress"]]
    probe = results["open_vocabulary"]
    lines += ["", f"Unrestricted sentences ({probe['sentences']}): OOV {probe['oov_rate']:.3f}, clauses with a predicate {probe['clauses_with_predicate']:.3f}, FOL coverage {probe['fol_coverage']:.3f}"]
    return "\n".join(lines)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--save", type=Path, help="write the full JSON results to this file")
    cli.add_argument("--only", choices=("dev", "heldout", "sanity"), help="evaluate one part only")
    args = cli.parse_args()
    if args.only:
        p = Pipeline()
        results: Dict[str, Any] = sanity_checks(p) if args.only == "sanity" else evaluate_set(p, args.only)
        print(json.dumps(results, ensure_ascii=False, indent=1))
    else:
        results = run_full_benchmark()
        print(format_benchmark_table(results))
        print(json.dumps(results["sanity"], ensure_ascii=False, indent=1))
    if args.save:
        args.save.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
