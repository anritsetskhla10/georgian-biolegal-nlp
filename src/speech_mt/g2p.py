"""Georgian Grapheme-to-Phoneme (IPA) conversion and rule-based syllabification for TTS.

Georgian has a nearly 1-to-1 phonemic orthography (33 Mkhedruli letters), including
three-way stop/affricate contrasts (voiced, voiceless aspirated, glottalized ejective).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

GEORGIAN_VOWELS = {"ა", "ე", "ი", "ო", "უ"}

# Complete 33-letter Georgian Mkhedruli -> IPA phonemic table (preserving ejectives ʼ)
GEORGIAN_TO_IPA: Dict[str, str] = {
    "ა": "ɑ",
    "ბ": "b",
    "გ": "ɡ",
    "დ": "d",
    "ე": "ɛ",
    "ვ": "v",
    "ზ": "z",
    "თ": "tʰ",
    "ი": "i",
    "კ": "kʼ",   # velar ejective
    "ლ": "l",
    "მ": "m",
    "ნ": "n",
    "ო": "ɔ",
    "პ": "pʼ",   # bilabial ejective
    "ჟ": "ʒ",
    "რ": "r",
    "ს": "s",
    "ტ": "tʼ",   # alveolar ejective
    "უ": "u",
    "ფ": "pʰ",
    "ქ": "kʰ",
    "ღ": "ʁ",
    "ყ": "qʼ",   # uvular ejective
    "შ": "ʃ",
    "ჩ": "tʃʰ",
    "ც": "tsʰ",
    "ძ": "dz",
    "წ": "tsʼ",  # alveolar affricate ejective
    "ჭ": "tʃʼ",  # postalveolar affricate ejective
    "ხ": "χ",
    "ჯ": "dʒ",
    "ჰ": "h",
}

EJECTIVE_LETTERS = {"კ", "პ", "ტ", "წ", "ჭ", "ყ"}

# Georgian harmonic onset clusters (should stay together in syllable onset)
HARMONIC_CLUSTERS = {
    "ბგ", "ბღ", "დგ", "დღ", "ძგ", "ძღ", "ჯგ", "ჯღ",
    "ფქ", "ფხ", "თქ", "თხ", "ცქ", "ცხ", "ჩქ", "ჩხ",
    "პკ", "პყ", "ტკ", "ტყ", "წკ", "წყ", "ჭკ", "ჭყ",
    "პრ", "კრ", "ტრ", "ბრ", "გრ", "დრ", "ფრ", "ქრ", "თრ", "მკ", "კვ", "თვ", "სტ", "სპ", "პლ", "კლ",
}


class GeorgianG2P:
    """Grapheme-to-Phoneme (IPA) and TTS syllabification engine for Georgian."""

    def word_to_ipa(self, word: str) -> str:
        """Convert a single Georgian word to broad/narrow IPA transcription."""
        return "".join(GEORGIAN_TO_IPA.get(ch, ch) for ch in word)

    def syllabify_word(self, word: str) -> List[str]:
        """Split a Georgian word into phonological syllables using vowel nuclei + onset maximization."""
        clean = re.sub(r"[^ა-ჰ]", "", word)
        if not clean:
            return []

        vowel_positions = [i for i, ch in enumerate(clean) if ch in GEORGIAN_VOWELS]
        if len(vowel_positions) <= 1:
            return [clean]

        syllables: List[str] = []
        start = 0
        for idx in range(len(vowel_positions) - 1):
            v1 = vowel_positions[idx]
            v2 = vowel_positions[idx + 1]
            inter_consonants = clean[v1 + 1 : v2]
            n_cons = len(inter_consonants)

            if n_cons == 0:
                # Adjacent vowels split between them (e.g. პა-ცი-ენ-ტი)
                split_at = v1 + 1
            elif n_cons == 1:
                # Single consonant joins next syllable onset (V-CV)
                split_at = v1 + 1
            elif n_cons == 2:
                # Keep harmonic/valid Georgian onset clusters together
                if inter_consonants in HARMONIC_CLUSTERS:
                    split_at = v1 + 1
                else:
                    split_at = v1 + 2
            else:
                # For 3+ consonant clusters, preserve trailing harmonic pair as onset if valid
                if inter_consonants[-2:] in HARMONIC_CLUSTERS:
                    split_at = v2 - 2
                else:
                    split_at = v2 - 1

            syllables.append(clean[start:split_at])
            start = split_at

        syllables.append(clean[start:])
        return syllables

    def analyze_word(self, word: str) -> Dict[str, Any]:
        """Return full G2P, syllabification, ejective inventory, and TTS stress info."""
        syllables = self.syllabify_word(word)
        ipa_syllables = [self.word_to_ipa(s) for s in syllables]
        # Primary stress in Georgian is typically on the first syllable (or antepenult for 4+ syl)
        stress_idx = 0 if len(syllables) <= 3 else max(0, len(syllables) - 3)
        if ipa_syllables:
            stressed = list(ipa_syllables)
            stressed[stress_idx] = "ˈ" + stressed[stress_idx]
            ipa_stressed = ".".join(stressed)
        else:
            ipa_stressed = self.word_to_ipa(word)

        ejectives = [ch for ch in word if ch in EJECTIVE_LETTERS]
        return {
            "word": word,
            "ipa": self.word_to_ipa(word),
            "ipa_syllabified": f"/{ipa_stressed}/",
            "syllables": syllables,
            "hyphenated": "-".join(syllables),
            "syllable_count": len(syllables),
            "ejectives": ejectives,
            "ejective_count": len(ejectives),
        }

    def convert_text(self, text: str) -> Dict[str, Any]:
        """Convert a full Georgian sentence into IPA phonemes and TTS syllables."""
        words = re.findall(r"[ა-ჰ]+", text)
        word_analyses = [self.analyze_word(w) for w in words]
        ipa_sentence = " ".join(w["ipa"] for w in word_analyses)
        tts_phonemic = " ".join(w["ipa_syllabified"].strip("/") for w in word_analyses)
        hyphenated_text = " ".join(w["hyphenated"] for w in word_analyses)

        return {
            "text": text,
            "ipa": f"/{ipa_sentence}/",
            "tts_phonemic": f"/{tts_phonemic}/",
            "hyphenated": hyphenated_text,
            "total_syllables": sum(w["syllable_count"] for w in word_analyses),
            "total_ejectives": sum(w["ejective_count"] for w in word_analyses),
            "words": word_analyses,
        }


def text_to_ipa(text: str) -> str:
    """Convenience helper returning the IPA string for Georgian text."""
    return GeorgianG2P().convert_text(text)["ipa"]
