"""Rule-based Georgian text-to-speech: G2P phonemes -> parameter tracks -> source-filter (formant) synthesis."""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, NamedTuple, Sequence, Tuple

import numpy as np
from scipy.signal import lfilter

from src.speech_mt.g2p import GeorgianG2P

SAMPLE_RATE = 16000
FRAME = 80  # 5 ms


@dataclass(frozen=True)
class Voice:
    """Speaker: pitch, vocal-tract scale (formants), speaking rate, breathiness, random seed."""

    name: str
    f0: float
    tract: float = 1.0
    rate: float = 1.0
    breath: float = 0.02
    seed: int = 0


VOICES: Dict[str, Voice] = {
    "A": Voice("A", 118.0, 1.00, 1.00, 0.02, 1),
    "B": Voice("B", 152.0, 1.06, 1.12, 0.04, 2),
    "C": Voice("C", 205.0, 1.14, 0.90, 0.05, 3),
}


class _Segment(NamedTuple):
    """Constant acoustic targets: duration (ms), voicing, noise level, noise centre (Hz), formants (Hz)."""

    ms: float
    voiced: float
    noise: float
    centre: float
    formants: Tuple[float, float, float]


VOWELS: Dict[str, Tuple[float, float, float]] = {"ɑ": (730, 1250, 2500), "ɛ": (520, 1800, 2550), "i": (300, 2250, 2950), "ɔ": (490, 900, 2450), "u": (320, 750, 2350)}
SONORANTS: Dict[str, Tuple[float, float, float]] = {"m": (260, 1000, 2200), "n": (270, 1550, 2550), "l": (360, 1150, 2750), "r": (430, 1350, 1850), "v": (300, 950, 2250)}
PLACE: Dict[str, Tuple[float, Tuple[float, float, float]]] = {  # burst centre, formant locus
    "p": (900, (350, 900, 2200)), "t": (4000, (350, 1700, 2600)), "k": (2000, (350, 1950, 2300)), "q": (1250, (500, 1150, 2400)), "ts": (5200, (350, 1700, 2600)), "tʃ": (2900, (320, 1900, 2500)),
}
FRICATIVES: Dict[str, Tuple[float, float]] = {"s": (5500, 0.0), "z": (5200, 0.6), "ʃ": (2800, 0.0), "ʒ": (2700, 0.6), "χ": (1400, 0.0), "ʁ": (1300, 0.6), "h": (900, 0.0)}
VOICED_STOPS = {"b": "p", "d": "t", "ɡ": "k", "dz": "ts", "dʒ": "tʃ"}
PHONEMES = sorted([*VOWELS, *SONORANTS, *FRICATIVES, *VOICED_STOPS, *(p + s for p in PLACE for s in ("ʰ", "ʼ"))], key=len, reverse=True)
NEUTRAL = (500.0, 1500.0, 2500.0)


def phoneme_segments(phoneme: str) -> List[_Segment]:
    """Acoustic events of a phoneme. The three-way Georgian contrast is realised in the release phase:
    voiced = voice bar, aspirated = long noisy release, ejective = burst followed by a silent glottal lag."""
    if phoneme in VOWELS:
        return [_Segment(95, 1.0, 0.0, 0, VOWELS[phoneme])]
    if phoneme in SONORANTS:
        return [_Segment(60, 0.55, 0.02 if phoneme == "v" else 0.0, 1200, SONORANTS[phoneme])]
    if phoneme in FRICATIVES:
        centre, voiced = FRICATIVES[phoneme]
        return [_Segment(80, voiced * 0.5, 0.35, centre, (400, 1500, 2500))]
    if phoneme in VOICED_STOPS:
        place = VOICED_STOPS[phoneme]
        centre, locus = PLACE[place]
        return [_Segment(45, 0.18, 0.0, 0, (200, locus[1], locus[2])), _Segment(35 if len(place) > 1 else 10, 0.4, 0.4, centre, locus)]
    place, release = phoneme[:-1], phoneme[-1]
    if place not in PLACE or release not in "ʰʼ":
        raise ValueError(f"No synthesis rule for phoneme '{phoneme}'.")
    centre, locus = PLACE[place]
    friction = [_Segment(45, 0.0, 0.5, centre, locus)] if len(place) > 1 else [_Segment(12, 0.0, 0.7, centre, locus)]
    tail = [_Segment(38, 0.0, 0.22, 1500, NEUTRAL)] if release == "ʰ" else [_Segment(30, 0.0, 0.0, 0, locus)]
    return [_Segment(50, 0.0, 0.0, 0, locus), *friction, *tail]


def split_ipa(ipa: str) -> List[str]:
    """Greedy longest-match split of an IPA string into phonemes. FAILURE: unknown symbol -> ValueError."""
    out, i = [], 0
    while i < len(ipa):
        match = next((p for p in PHONEMES if ipa.startswith(p, i)), None)
        if match is None:
            raise ValueError(f"Unknown IPA symbol at '{ipa[i:]}'.")
        out.append(match)
        i += len(match)
    return out


class FormantSynthesizer:
    """Deterministic for a given voice; owns no state between calls."""

    def __init__(self, g2p: GeorgianG2P | None = None, sample_rate: int = SAMPLE_RATE) -> None:
        self.g2p = g2p or GeorgianG2P()
        self.sample_rate = sample_rate

    def synthesize(self, text: str, voice: Voice = VOICES["A"], pause_ms: float = 90.0) -> np.ndarray:
        """Waveform in [-1, 1]. FAILURE: no Georgian word in the text -> ValueError."""
        words = [w["ipa"] for w in self.g2p.convert_text(text)["words"]]
        if not words:
            raise ValueError("The text contains no Georgian words to synthesise.")
        silence = _Segment(pause_ms, 0.0, 0.0, 0, NEUTRAL)
        segments: List[_Segment] = [silence]
        trill: List[bool] = [False]
        for word in words:
            for phoneme in split_ipa(word):
                events = phoneme_segments(phoneme)
                segments += events
                trill += [phoneme == "r"] * len(events)
            segments.append(silence)
            trill.append(False)
        return self._render(segments, trill, voice)

    def _render(self, segments: Sequence[_Segment], trill: Sequence[bool], voice: Voice) -> np.ndarray:
        rng = np.random.default_rng(voice.seed)
        counts = [max(1, int(round(s.ms / voice.rate / 5.0))) for s in segments]
        rows = np.repeat(np.array([[s.voiced, s.noise, s.centre or 1500.0, *s.formants] for s in segments], dtype=np.float64), counts, axis=0)
        rolled = np.repeat(np.array(trill), counts)
        kernel = np.hanning(9)[1:-1] / np.hanning(9)[1:-1].sum()
        smooth = lambda col, k: np.convolve(np.pad(col, len(k) // 2, mode="edge"), k, mode="valid")  # noqa: E731
        for c in (3, 4, 5):
            rows[:, c] = smooth(rows[:, c], kernel) * voice.tract  # coarticulation
        rows[:, 0] = smooth(rows[:, 0], np.array([0.25, 0.5, 0.25]))
        n = len(rows)
        rows[rolled, 0] *= 0.55 + 0.45 * np.sin(2 * np.pi * 27.0 * np.arange(n)[rolled] * 0.005)
        f0 = voice.f0 * np.linspace(1.12, 0.88, n) * (1.0 + 0.01 * rng.standard_normal(n))
        phase = np.cumsum(np.repeat(f0, FRAME) / self.sample_rate)
        pulses = np.diff(np.floor(phase), prepend=0.0)
        source = lfilter([1.0], [1.0, -0.94], pulses) + voice.breath * rng.standard_normal(n * FRAME)  # -12 dB/oct glottal tilt
        hiss = rng.standard_normal(n * FRAME)
        gains = np.repeat(rows[:, 0], FRAME)
        voiced = source * gains
        states = [np.zeros(2) for _ in range(5)]
        out = np.empty(n * FRAME)
        for i in range(n):
            block = slice(i * FRAME, (i + 1) * FRAME)
            y = voiced[block]
            for k, (freq, width) in enumerate(((rows[i, 3], 70.0), (rows[i, 4], 100.0), (rows[i, 5], 150.0), (3500.0 * voice.tract, 250.0))):
                b, a = self._resonator(freq, width)
                y, states[k] = lfilter(b, a, y, zi=states[k])
            b, a = self._resonator(min(rows[i, 2] * voice.tract, 7200.0), 900.0)
            z, states[4] = lfilter(b, a, hiss[block] * rows[i, 1], zi=states[4])
            out[block] = y + 0.35 * z
        out = np.append(out[0], out[1:] - 0.6 * out[:-1])  # lip radiation
        return 0.85 * out / max(float(np.max(np.abs(out))), 1e-9)

    def _resonator(self, freq: float, width: float) -> Tuple[List[float], List[float]]:
        """Klatt digital resonator with unity gain at DC."""
        r = float(np.exp(-np.pi * width / self.sample_rate))
        a1 = -2.0 * r * float(np.cos(2.0 * np.pi * freq / self.sample_rate))
        return [1.0 + a1 + r * r], [1.0, a1, r * r]


def add_noise(signal: np.ndarray, snr_db: float, seed: int = 0) -> np.ndarray:
    """White Gaussian noise at the requested signal-to-noise ratio."""
    power = float(np.mean(signal ** 2)) / 10.0 ** (snr_db / 10.0)
    return signal + np.random.default_rng(seed).standard_normal(len(signal)) * np.sqrt(power)


def save_wav(path: Path | str, signal: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Write mono 16-bit PCM."""
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes((np.clip(signal, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
