"""CoNLL-U export: annotated lemmas, tags and features from the corpus; heads and relations from the parser.

Run: python -m src.corpus.conllu
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from src.corpus.loader import DEFAULT_DATA_DIR, CorpusLoader, SentenceRecord
from src.syntax.parser import SentenceParser

CONLLU_PATH = DEFAULT_DATA_DIR / "corpus_biolegal.conllu"


def predicted_heads(record: SentenceRecord, parser: SentenceParser) -> List[Tuple[int, str]]:
    """(head, relation) per token. FAILURE: tokenisation differs from the annotation -> ValueError."""
    tokens = parser.parse(record.text).tokens
    if [t.form for t in tokens] != [t.form for t in record.tokens]:
        raise ValueError(f"{record.id}: the parser tokenises the sentence differently from the annotation.")
    return [(t.head, t.deprel) for t in tokens]


def corpus_to_conllu(records: Sequence[SentenceRecord], parser: SentenceParser, output_path: Optional[Path | str] = None) -> str:
    """CoNLL-U text; written to ``output_path`` when given."""
    text = "\n\n".join(r.to_conllu(predicted_heads(r, parser)) for r in records) + "\n\n"
    if output_path is not None:
        Path(output_path).write_text(text, encoding="utf-8", newline="\n")
    return text


if __name__ == "__main__":
    corpus_to_conllu(CorpusLoader().load(), SentenceParser(), CONLLU_PATH)
    print(CONLLU_PATH)
