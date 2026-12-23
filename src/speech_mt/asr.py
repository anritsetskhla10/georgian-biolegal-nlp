"""Template-based connected-word recognition: MFCC + cepstral mean normalisation + one-stage dynamic time warping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.speech_mt.acoustic import AcousticFeatureExtractor

SILENCE = "<sil>"
NOISE_QUANTILE = 0.08  # share of frames taken as background
SUBTRACTION = 1.0
FLOOR = 1e-5  # -50 dB below the loudest mel energies (chosen on data/eval/dev.json)


@dataclass(frozen=True)
class Recognition:
    """Recognised words, average cost per frame and the frame span of every word."""

    words: Tuple[str, ...]
    cost: float
    spans: Tuple[Tuple[str, int, int], ...]

    @property
    def text(self) -> str:
        return " ".join(self.words)


class DTWRecognizer:
    """One-stage DP (Ney 1984): all word templates compete in a single alignment, so no prior word segmentation is needed.

    D(t, i) = d(t, i) + min(D(t-1, i), D(t-1, i-1), D(t-1, i-2)); a template start may follow the best template end.
    """

    def __init__(self, extractor: Optional[AcousticFeatureExtractor] = None, sample_rate: int = 16000, word_penalty: float = 6.0) -> None:
        self.extractor = extractor or AcousticFeatureExtractor()
        self.sample_rate = sample_rate
        self.word_penalty = word_penalty
        self._templates: List[Tuple[str, np.ndarray]] = []

    @property
    def vocabulary(self) -> List[str]:
        return sorted({w for w, _ in self._templates if w != SILENCE})

    def features(self, signal: np.ndarray) -> np.ndarray:
        """Frames x (normalised cepstra + deltas + log energy). FAILURE: shorter than one window -> ValueError."""
        if len(signal) < self.extractor.n_fft:
            raise ValueError("The signal is shorter than one analysis window.")
        mel = self.extractor.mel_energies(signal, self.sample_rate)
        loudness = mel.sum(axis=0)
        quiet = mel[:, loudness <= np.quantile(loudness, NOISE_QUANTILE)].mean(axis=1, keepdims=True)
        mel = np.maximum(mel - SUBTRACTION * quiet, FLOOR * np.quantile(mel, 0.98))  # spectral subtraction, common floor
        cepstra = self.extractor.cepstra_from_mel(mel).T
        energy = cepstra[:, :1] / np.sqrt(self.extractor.n_mels)
        energy = np.maximum(energy - energy.max(), -8.0)
        speech = energy[:, 0] > -5.0
        shape = cepstra[:, 1:] - cepstra[speech if speech.any() else slice(None), 1:].mean(axis=0)
        shape = shape * (1.0 + 11.0 * np.sin(np.pi * np.arange(1, shape.shape[1] + 1) / 22.0)) / 12.0  # sinusoidal liftering
        shape = np.where(energy > -6.0, shape, 0.0)  # cepstra of silent frames carry no information
        static = np.hstack([shape, energy * 0.5])
        padded = np.pad(static, ((2, 2), (0, 0)), mode="edge")
        delta = (2.0 * (padded[4:] - padded[:-4]) + (padded[3:-1] - padded[1:-3])) / 10.0
        return np.hstack([static, 2.0 * delta])

    def enroll(self, word: str, signal: np.ndarray) -> None:
        """Store one template; leading and trailing silence is trimmed. FAILURE: silent recording -> ValueError."""
        feats = self.features(signal)
        energy = feats[:, self.extractor.n_mfcc - 1] / 0.5
        active = np.flatnonzero(energy > -4.5)
        if len(active) < 4:
            raise ValueError(f"No speech found in the recording of '{word}'.")
        self._templates.append((word, feats[active[0]:active[-1] + 1]))
        if not any(w == SILENCE for w, _ in self._templates):
            quiet = np.zeros((1, feats.shape[1]))
            quiet[0, self.extractor.n_mfcc - 1] = -4.0
            self._templates.append((SILENCE, quiet))

    def recognize(self, signal: np.ndarray) -> Recognition:
        """Best word sequence. FAILURE: nothing enrolled -> RuntimeError."""
        if not self._templates:
            raise RuntimeError("Enroll at least one word before recognition.")
        frames = self.features(signal)
        bank = np.vstack([t for _, t in self._templates])
        lengths = np.array([len(t) for _, t in self._templates])
        ends = np.cumsum(lengths) - 1
        starts = ends - lengths + 1
        owner = np.repeat(np.arange(len(lengths)), lengths)
        position = np.arange(len(bank)) - starts[owner]
        penalty = np.array([0.0 if w == SILENCE else self.word_penalty for w, _ in self._templates])
        distance = np.sqrt(np.maximum((frames ** 2).sum(1)[:, None] + (bank ** 2).sum(1)[None] - 2.0 * frames @ bank.T, 0.0))
        size, inf = len(bank), np.inf
        cost = np.full(size, inf)
        cost[starts] = distance[0, starts] + penalty
        entry = np.zeros(size, dtype=int)  # input frame at which the current word was entered
        best_end = np.full(len(frames), inf)
        end_word = np.zeros(len(frames), dtype=int)
        end_entry = np.zeros(len(frames), dtype=int)

        def close(t: int) -> None:
            k = int(np.argmin(cost[ends]))
            best_end[t], end_word[t], end_entry[t] = cost[ends[k]], k, entry[ends[k]]

        close(0)
        for t in range(1, len(frames)):
            one = np.where(position >= 1, np.roll(cost, 1), inf)
            two = np.where(position >= 2, np.roll(cost, 2), inf)
            options = np.vstack([cost, one, two])
            choice = np.argmin(options, axis=0)
            new = options[choice, np.arange(size)]
            new_entry = entry[(np.arange(size) - choice) % size]
            fresh = best_end[t - 1] + penalty
            take = fresh < new[starts]
            new[starts[take]] = fresh[take]
            new_entry[starts[take]] = t
            cost, entry = new + distance[t], new_entry
            close(t)
        spans: List[Tuple[str, int, int]] = []
        t = len(frames) - 1
        while t >= 0:
            word, begin = self._templates[end_word[t]][0], int(end_entry[t])
            if word != SILENCE:
                spans.append((word, begin, t))
            t = begin - 1
        spans.reverse()
        return Recognition(tuple(w for w, _, _ in spans), float(best_end[-1] / len(frames)), tuple(spans))


def enroll_vocabulary(recognizer: DTWRecognizer, recordings: Dict[str, Sequence[np.ndarray]]) -> None:
    """Enroll every recording of every word."""
    for word, signals in recordings.items():
        for signal in signals:
            recognizer.enroll(word, signal)
