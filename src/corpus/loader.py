"""Corpus loader for the annotated JSONL corpus."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DEFAULT_CORPUS_PATH = DEFAULT_DATA_DIR / "corpus_biolegal.jsonl"
DEFAULT_LEXICON_PATH = DEFAULT_DATA_DIR / "lexicon.json"
DEFAULT_QA_PATH = DEFAULT_DATA_DIR / "qa_dataset.json"
CONLLU_FEATURES = {"pron_type": "PronType", "num_type": "NumType", "obj_person": "Person[obj]", "obj_number": "Number[obj]"}


@dataclass
class TokenAnnotation:
    """Single morphologically annotated Georgian token."""

    id: int
    form: str
    lemma: str
    upos: str
    feats: Dict[str, str] = field(default_factory=dict)

    def to_conllu_feats(self) -> str:
        """Format morphological features into standard CoNLL-U Key=Val|... string."""
        if not self.feats:
            return "_"
        parts = sorted(f"{CONLLU_FEATURES.get(k, k.title().replace('_', ''))}={v}" for k, v in self.feats.items())
        return "|".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "form": self.form,
            "lemma": self.lemma,
            "upos": self.upos,
            "feats": dict(self.feats),
        }


@dataclass
class SentenceRecord:
    """Annotated sentence entry from corpus_biolegal.jsonl."""

    id: str
    genre: str
    text: str
    tokens: List[TokenAnnotation]

    def to_conllu(self, heads: Optional[Sequence[Tuple[int, str]]] = None) -> str:
        """10-column CoNLL-U block. The corpus has no manual syntax: without ``heads`` HEAD and DEPREL stay empty."""
        lines = [f"# sent_id = {self.id}", f"# genre = {self.genre}", f"# text = {self.text}"]
        if heads is not None:
            lines.append("# syntax = automatic")
        for i, tok in enumerate(self.tokens):
            head, relation = heads[i] if heads is not None else ("_", "_")
            space = "SpaceAfter=No" if i + 1 < len(self.tokens) and self.tokens[i + 1].upos == "PUNCT" else "_"
            lines.append("\t".join([str(tok.id), tok.form, tok.lemma, tok.upos, "_", tok.to_conllu_feats(), str(head), relation, "_", space]))
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "genre": self.genre,
            "text": self.text,
            "tokens": [t.to_dict() for t in self.tokens],
        }


class CorpusLoader:
    """Loads and filters the Georgian biolegal JSONL corpus."""

    def __init__(self, corpus_path: Optional[Path | str] = None) -> None:
        self.corpus_path = Path(corpus_path) if corpus_path else DEFAULT_CORPUS_PATH
        self._records: Optional[List[SentenceRecord]] = None

    def load(self, force_reload: bool = False) -> List[SentenceRecord]:
        """Load all annotated sentences from JSONL with UTF-8 encoding."""
        if self._records is not None and not force_reload:
            return self._records
        records: List[SentenceRecord] = []
        with self.corpus_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                tokens = [
                    TokenAnnotation(
                        id=int(t["id"]),
                        form=str(t["form"]),
                        lemma=str(t["lemma"]),
                        upos=str(t["upos"]),
                        feats=dict(t.get("feats", {})),
                    )
                    for t in raw.get("tokens", [])
                ]
                records.append(
                    SentenceRecord(
                        id=str(raw["id"]),
                        genre=str(raw["genre"]),
                        text=str(raw["text"]),
                        tokens=tokens,
                    )
                )
        self._records = records
        return records

    def filter_by_genre(self, genre: str) -> List[SentenceRecord]:
        """Return sentences matching the specified genre."""
        return [r for r in self.load() if r.genre == genre]

    def get_by_id(self, sent_id: str) -> Optional[SentenceRecord]:
        """Lookup a sentence by its ID (e.g. 'SCI-001')."""
        for rec in self.load():
            if rec.id == sent_id:
                return rec
        return None


def load_lexicon(lexicon_path: Optional[Path | str] = None) -> Dict[str, Any]:
    """Load data/lexicon.json with UTF-8 encoding."""
    path = Path(lexicon_path) if lexicon_path else DEFAULT_LEXICON_PATH
    return json.loads(path.read_text(encoding="utf-8"))
