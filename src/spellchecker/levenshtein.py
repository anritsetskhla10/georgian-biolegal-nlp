"""Damerau-Levenshtein edit distance and lexical candidate generator for Georgian."""

from __future__ import annotations

from typing import Iterable, List, Set, Tuple

ALPHABET = "".join(chr(c) for c in range(ord("ა"), ord("ჰ") + 1))


def damerau_levenshtein(source: str, target: str) -> int:
    """Compute true Damerau-Levenshtein distance (insert, delete, substitute, transpose)."""
    if source == target:
        return 0
    len_s, len_t = len(source), len(target)
    if len_s == 0:
        return len_t
    if len_t == 0:
        return len_s

    max_dist = len_s + len_t
    # Matrix of size (len_s + 2) x (len_t + 2)
    d = [[0] * (len_t + 2) for _ in range(len_s + 2)]
    d[0][0] = max_dist
    for i in range(len_s + 1):
        d[i + 1][0] = max_dist
        d[i + 1][1] = i
    for j in range(len_t + 1):
        d[0][j + 1] = max_dist
        d[1][j + 1] = j

    char_last_row: dict[str, int] = {}
    for i in range(1, len_s + 1):
        db = 0
        for j in range(1, len_t + 1):
            i1 = char_last_row.get(target[j - 1], 0)
            j1 = db
            cost = 0 if source[i - 1] == target[j - 1] else 1
            if cost == 0:
                db = j
            d[i + 1][j + 1] = min(
                d[i][j] + cost,                             # substitution
                d[i + 1][j] + 1,                            # insertion
                d[i][j + 1] + 1,                            # deletion
                d[i1][j1] + (i - i1 - 1) + 1 + (j - j1 - 1),  # transposition
            )
        char_last_row[source[i - 1]] = i

    return d[len_s + 1][len_t + 1]


def generate_candidates(
    word: str,
    vocabulary: Iterable[str],
    max_distance: int = 2,
    top_k: int = 8,
) -> List[Tuple[str, int]]:
    """Return up to top_k vocabulary candidates within max_distance Damerau-Levenshtein edits."""
    w_len = len(word)
    scored: List[Tuple[str, int]] = []
    for cand in vocabulary:
        if abs(len(cand) - w_len) > max_distance:
            continue
        dist = damerau_levenshtein(word, cand)
        if 0 < dist <= max_distance:
            scored.append((cand, dist))
    scored.sort(key=lambda item: (item[1], abs(len(item[0]) - w_len), item[0]))
    return scored[:top_k]


def edits1(word: str) -> Set[str]:
    """All strings one insertion, deletion, substitution or adjacent transposition away."""
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    out = {a + b[1:] for a, b in splits if b}
    out |= {a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1}
    out |= {a + c + b[1:] for a, b in splits if b for c in ALPHABET}
    out |= {a + c + b for a, b in splits for c in ALPHABET}
    out.discard(word)
    return out
