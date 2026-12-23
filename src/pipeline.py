"""Composition root: builds every module once on one shared FST and parser."""

from __future__ import annotations

from typing import Any, Dict, Optional

from src.corpus.loader import CorpusLoader
from src.fol_translator.translator import GeorgianFOLTranslator
from src.morphology.fst import GeorgianFST
from src.semantics_ir.dependency import DependencySemanticAnalyzer
from src.semantics_ir.qa_engine import MultiHopQAEngine
from src.semantics_ir.retrieval import HybridRetriever
from src.semantics_ir.summarizer import TextRankMMRSummarizer
from src.speech_mt.g2p import GeorgianG2P
from src.speech_mt.mt import EnglishToGeorgianMT, GeorgianToEnglishMT
from src.speech_mt.synth import FormantSynthesizer
from src.spellchecker.hybrid_checker import HybridSpellchecker
from src.syntax.parser import SentenceParser


class Pipeline:
    """Read-only after construction, except ``fol`` and ``mt``, which keep per-call state and must not run concurrently."""

    def __init__(self, lexicon: Optional[Dict[str, Any]] = None) -> None:
        self.loader = CorpusLoader()
        self.records = self.loader.load()
        self.fst = GeorgianFST(lexicon)
        self.parser = SentenceParser(self.fst)
        self.checker = HybridSpellchecker(corpus_loader=self.loader, fst=self.fst)
        self.retriever = HybridRetriever(self.records, parser=self.parser)
        self.qa = MultiHopQAEngine(self.retriever, parser=self.parser)
        self.summarizer = TextRankMMRSummarizer(parser=self.parser)
        self.semantics = DependencySemanticAnalyzer(parser=self.parser)
        self.fol = GeorgianFOLTranslator(parser=self.parser)
        self.mt = GeorgianToEnglishMT(parser=self.parser)
        self.mt_reverse = EnglishToGeorgianMT(self.fst)
        self.g2p = GeorgianG2P()
        self.synthesizer = FormantSynthesizer(self.g2p)
