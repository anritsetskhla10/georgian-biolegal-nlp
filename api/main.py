"""FastAPI service over the Georgian biolegal NLP pipeline. Domain errors become 4xx responses, never 500."""

from __future__ import annotations

import io
import threading
import wave
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from src.corpus.conllu import corpus_to_conllu
from src.corpus.stats import compute_corpus_stats
from src.evaluation.benchmark import run_full_benchmark
from src.fol_translator.inference import entails
from src.morphology.difficulties import demonstrate_all_difficulties
from src.morphology.visualize import generate_fst_mermaid, get_transition_tables
from src.pipeline import Pipeline
from src.speech_mt.acoustic import AcousticFeatureExtractor
from src.speech_mt.synth import SAMPLE_RATE, VOICES

MAX_TEXT = 2000
MAX_AUDIO_BYTES = 5_000_000
DEMO_PAGE = Path(__file__).with_name("demo.html")

app = FastAPI(
    title="Georgian Biolegal NLP Pipeline",
    description="Rule-based, finite-state, statistical and logical NLP for Georgian biomedical and medical-law texts. No LLM APIs.",
    version="2.0.0",
)
pipeline = Pipeline()
_translators = threading.Lock()  # pipeline.fol and pipeline.mt keep per-call state; endpoints run in a thread pool
_benchmark_lock = threading.Lock()


@app.exception_handler(ValueError)
def domain_error(_: Request, exc: ValueError) -> JSONResponse:
    """FAILURE: input outside the grammar, lexicon or format -> 422 with the reason."""
    return JSONResponse(status_code=422, content={"detail": str(exc)})


# ---------- schemas ----------

Genre = Literal["scientific", "legal", "dialogue"]


class AnalyzeRequest(BaseModel):
    word: str = Field(min_length=1, max_length=100, examples=["პაციენტებისთვის"])


class GenerateRequest(BaseModel):
    stem: str = Field(min_length=1, max_length=100, examples=["ექიმი"])
    pos: Literal["NOUN", "ADJ", "VERB"] = "NOUN"
    tags: Dict[str, str] = Field(default_factory=lambda: {"case": "Erg", "number": "Sing"})


class TextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=MAX_TEXT, examples=["ინფორმირებული თანხმობა"])
    top_k: int = Field(default=5, ge=1, le=30)
    genre: Optional[Genre] = None


class SummarizeRequest(BaseModel):
    text: Optional[str] = Field(default=None, max_length=20 * MAX_TEXT)
    sentences: Optional[List[str]] = Field(default=None, max_length=200)
    num_sentences: int = Field(default=3, ge=1, le=20)
    lambda_mmr: float = Field(default=0.7, ge=0.0, le=1.0)


class QARequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_TEXT, examples=["რა გვერდით რეაქციას იწვევს პრეპარატი იმუნოვექსი?"])
    force_multi_hop: Optional[bool] = None
    verify_statement: bool = False


class EntailmentRequest(BaseModel):
    premises: List[str] = Field(min_length=1, max_length=10, examples=[["ყველა ვაქცინა უსაფრთხოა.", "ვიროგარდი არის ვაქცინა."]])
    goal: str = Field(min_length=1, max_length=MAX_TEXT, examples=["ვიროგარდი უსაფრთხოა."])
    use_lexical_axioms: bool = True


class TranslateRequest(TextRequest):
    direction: Literal["ka-en", "en-ka"] = "ka-en"


class SpeechRequest(TextRequest):
    text: str = Field(min_length=1, max_length=300)
    voice: Literal["A", "B", "C"] = "A"


class HealthResponse(BaseModel):
    status: str
    service: str
    corpus_sentences: int
    llm_apis_used: bool


class AnalysisResponse(BaseModel):
    surface: str
    known: bool
    analyses: List[Dict[str, Any]]


class GenerateResponse(BaseModel):
    stem: str
    pos: str
    tags: Dict[str, str]
    surface: str


class SpellcheckResponse(BaseModel):
    original_text: str
    corrected_text: str
    has_errors: bool
    rule_violations: List[Dict[str, Any]]
    spelling_corrections: List[Dict[str, Any]]
    unknown_words: List[str]
    perplexity_before: float
    perplexity_after: float


class RolesResponse(BaseModel):
    sentence: str
    clauses: List[Dict[str, Any]]
    roles: Dict[str, List[str]]
    edges: List[Dict[str, Any]]
    graph_stats: Dict[str, int]


class SearchHit(BaseModel):
    doc_id: str
    genre: str
    text: str
    rrf_score: float
    bm25_score: float
    tfidf_score: float
    lsa_score: float
    bm25_rank: int
    tfidf_rank: int
    lsa_rank: int


class SearchResponse(BaseModel):
    query: str
    genre: Optional[str]
    results: List[SearchHit]


class SummaryResponse(BaseModel):
    summary: str
    selected_sentences: List[Dict[str, Any]]
    total_input_sentences: int
    compression_ratio: float


class FOLResponse(BaseModel):
    sentence: str
    rule_applied: str
    fol_formula: str
    ast: Dict[str, Any]
    derivation: List[Dict[str, str]]
    parser_verified: bool


class EntailmentResponse(BaseModel):
    premises: List[str]
    goal: str
    premise_formulas: List[str]
    goal_formula: str
    verdict: Literal["ENTAILED", "REFUTED", "UNKNOWN", "INCONSISTENT"]


class G2PResponse(BaseModel):
    model_config = ConfigDict(extra="allow")
    text: str
    ipa: str


# ---------- endpoints ----------


@app.get("/", include_in_schema=False)
def demo_page() -> FileResponse:
    """Georgian demo page: every module with ready examples. Self-contained, needs no internet."""
    return FileResponse(DEMO_PAGE, media_type="text/html", headers={"Cache-Control": "no-cache"})


@app.get("/health", tags=["System"], response_model=HealthResponse)
def health() -> Dict[str, Any]:
    """Liveness and corpus size."""
    return {"status": "ok", "service": "georgian-biolegal-nlp", "corpus_sentences": len(pipeline.records), "llm_apis_used": False}


@app.get("/corpus/stats", tags=["Corpus"])
def corpus_stats() -> Dict[str, Any]:
    """Token, lemma, POS, case, screeve and genre statistics."""
    return compute_corpus_stats(pipeline.records)


@app.get("/corpus/conllu", tags=["Corpus"], response_class=PlainTextResponse)
def corpus_conllu(genre: Optional[Genre] = None) -> str:
    """Corpus in CoNLL-U; heads and relations are automatic."""
    return corpus_to_conllu([r for r in pipeline.records if genre in (None, r.genre)], pipeline.parser)


@app.post("/morphology/analyze", tags=["Morphology"], response_model=AnalysisResponse)
def morphology_analyze(req: AnalyzeRequest) -> Dict[str, Any]:
    """All finite-state analyses; ``known`` is false for guessed words."""
    return {"surface": req.word, "known": pipeline.fst.is_known(req.word), "analyses": [a.to_dict() for a in pipeline.fst.analyze(req.word)]}


@app.post("/morphology/generate", tags=["Morphology"], response_model=GenerateResponse)
def morphology_generate(req: GenerateRequest) -> Dict[str, Any]:
    """Inflected form for a lemma and tags."""
    return {"stem": req.stem, "pos": req.pos, "tags": req.tags, "surface": pipeline.fst.generate(req.stem, pos=req.pos, tags=req.tags)}


@app.get("/morphology/visualize", tags=["Morphology"])
def morphology_visualize(mode: Literal["noun", "verb"] = "noun") -> Dict[str, Any]:
    """Transition tables and Mermaid state diagram read from the live transducers."""
    return {"mode": mode, "mermaid": generate_fst_mermaid(mode=mode, fst=pipeline.fst), "transition_tables": get_transition_tables(pipeline.fst)}


@app.get("/morphology/difficulties", tags=["Morphology"])
def morphology_difficulties() -> Dict[str, Any]:
    """Worked examples of the four Georgian difficulties."""
    return demonstrate_all_difficulties()


@app.post("/spellcheck", tags=["Spellchecker"], response_model=SpellcheckResponse)
def spellcheck(req: TextRequest) -> Dict[str, Any]:
    """Rules, edit distance, trigram model and agreement."""
    return pipeline.checker.check(req.text).to_dict()


@app.post("/semantics/roles", tags=["Semantics & IR"], response_model=RolesResponse)
def semantic_roles(req: TextRequest) -> Dict[str, Any]:
    """Dependency tree and semantic roles."""
    return pipeline.semantics.analyze_sentence(req.text).to_dict()


@app.post("/search", tags=["Semantics & IR"], response_model=SearchResponse)
def hybrid_search(req: SearchRequest) -> Dict[str, Any]:
    """BM25 + TF-IDF + LSA embeddings fused by reciprocal rank."""
    return {"query": req.query, "genre": req.genre, "results": [r.to_dict() for r in pipeline.retriever.search(req.query, top_k=req.top_k, genre=req.genre)]}


@app.post("/summarize", tags=["Semantics & IR"], response_model=SummaryResponse)
def summarize(req: SummarizeRequest) -> Dict[str, Any]:
    """Extractive TextRank + MMR."""
    payload = req.sentences if req.sentences is not None else req.text
    if not payload:
        raise HTTPException(status_code=400, detail="Provide either 'text' or 'sentences'.")
    return pipeline.summarizer.summarize(payload, num_sentences=req.num_sentences, lambda_mmr=req.lambda_mmr).to_dict()


@app.post("/qa", tags=["Semantics & IR"])
def question_answering(req: QARequest) -> Dict[str, Any]:
    """Answer a question (or abstain), or verify a statement."""
    if req.verify_statement:
        return pipeline.qa.verify_statement(req.question).to_dict()
    return pipeline.qa.answer(req.question, force_multi_hop=req.force_multi_hop).to_dict()


@app.post("/fol/translate", tags=["Logic"], response_model=FOLResponse)
def fol_translate(req: TextRequest) -> Dict[str, Any]:
    """Georgian sentence to first-order logic with the derivation trace."""
    with _translators:
        return pipeline.fol.translate(req.text)


@app.post("/fol/entails", tags=["Logic"], response_model=EntailmentResponse)
def fol_entails(req: EntailmentRequest) -> Dict[str, Any]:
    """Does the goal follow from the premises (finite model search)?"""
    with _translators:
        premises, goal = [pipeline.fol.to_ast(p) for p in req.premises], pipeline.fol.to_ast(req.goal)
        axioms = pipeline.fol.lexical_axioms() if req.use_lexical_axioms else []
    return {"premises": req.premises, "goal": req.goal, "premise_formulas": [p.to_formula() for p in premises], "goal_formula": goal.to_formula(), "verdict": entails([*premises, *axioms], goal).value}


@app.post("/mt/translate", tags=["Speech & MT"])
def mt_translate(req: TranslateRequest) -> Dict[str, Any]:
    """Transfer-based translation; EN→KA accepts controlled English only."""
    if req.direction == "en-ka":
        return pipeline.mt_reverse.translate(req.text)
    with _translators:
        return pipeline.mt.translate(req.text)


@app.post("/speech/g2p", tags=["Speech & MT"], response_model=G2PResponse)
def speech_g2p(req: TextRequest) -> Dict[str, Any]:
    """IPA transcription and syllables."""
    return pipeline.g2p.convert_text(req.text)


@app.post("/speech/synthesize", tags=["Speech & MT"], response_class=Response, responses={200: {"content": {"audio/wav": {}}}})
def speech_synthesize(req: SpeechRequest) -> Response:
    """Formant synthesis, 16 kHz mono WAV."""
    signal = pipeline.synthesizer.synthesize(req.text, VOICES[req.voice])
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes((np.clip(signal, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
    return Response(buffer.getvalue(), media_type="audio/wav")


@app.get("/speech/synthesize", tags=["Speech & MT"], response_class=Response, responses={200: {"content": {"audio/wav": {}}}})
def speech_play(req: Annotated[SpeechRequest, Query()]) -> Response:
    """Same WAV as POST. Use this one to listen on /docs: its audio player loads the address with GET."""
    return speech_synthesize(req)


@app.post("/speech/features", tags=["Speech & MT"])
async def speech_features(request: Request) -> Dict[str, Any]:
    """MFCC and spectrogram summary of a WAV sent as the raw request body."""
    body = await request.body()
    if len(body) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="The recording is larger than 5 MB.")
    extractor = AcousticFeatureExtractor()
    try:
        signal, rate = extractor.load_wav(io.BytesIO(body))
    except (wave.Error, EOFError) as exc:
        raise HTTPException(status_code=422, detail=f"Not a readable WAV file: {exc}") from exc
    return extractor.extract_from_array(signal, rate)


@lru_cache(maxsize=1)
def _benchmark() -> Dict[str, Any]:
    return run_full_benchmark()


@app.get("/evaluate/benchmark", tags=["Evaluation"])
def evaluate_benchmark() -> Dict[str, Any]:
    """Full evaluation; computed once per process (about 20 seconds), then cached."""
    with _benchmark_lock:
        return _benchmark()
