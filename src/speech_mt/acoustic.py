"""Acoustic feature extraction (spectrogram + MFCC) with NumPy/SciPy."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any, BinaryIO, Dict, Tuple

import numpy as np
from scipy.fft import dct
from scipy.signal import stft

PRE_EMPHASIS = 0.97

def hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


class AcousticFeatureExtractor:
    """Extracts STFT spectrogram, Mel-filterbank energies, MFCCs, and spectral stats from WAV files."""

    def __init__(
        self,
        n_fft: int = 512,
        hop_length: int = 160,
        n_mels: int = 26,
        n_mfcc: int = 13,
    ) -> None:
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.n_mfcc = n_mfcc

    @staticmethod
    def load_wav(path: Path | str | BinaryIO) -> Tuple[np.ndarray, int]:
        """Load a 16-bit PCM WAV file as mono float64 in [-1, 1]. FAILURE: other sample width or no samples -> ValueError."""
        name = Path(path).name if isinstance(path, (str, Path)) else "recording"
        with wave.open(str(path) if isinstance(path, Path) else path, "rb") as wf:
            sr = wf.getframerate()
            n_channels = wf.getnchannels()
            if wf.getsampwidth() != 2:
                raise ValueError(f"{name}: expected 16-bit PCM, got {8 * wf.getsampwidth()}-bit.")
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
            if n_frames == 0:
                raise ValueError(f"{name}: the file has no samples.")
            samples = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
            if n_channels > 1:
                samples = samples.reshape(-1, n_channels).mean(axis=1)
        return samples, sr

    def _mel_filterbank(self, sample_rate: int) -> np.ndarray:
        """Build triangular Mel filterbank matrix of shape (n_mels, n_fft // 2 + 1)."""
        n_bins = self.n_fft // 2 + 1
        low_mel = float(hz_to_mel(0.0))
        high_mel = float(hz_to_mel(sample_rate / 2.0))
        mel_points = np.linspace(low_mel, high_mel, self.n_mels + 2)
        hz_points = mel_to_hz(mel_points)
        bin_points = np.floor((self.n_fft + 1) * hz_points / sample_rate).astype(int)

        fbank = np.zeros((self.n_mels, n_bins), dtype=np.float64)
        for m in range(1, self.n_mels + 1):
            left, center, right = bin_points[m - 1], bin_points[m], bin_points[m + 1]
            if center > left:
                for k in range(left, min(center, n_bins)):
                    fbank[m - 1, k] = (k - left) / (center - left)
            if right > center:
                for k in range(center, min(right, n_bins)):
                    fbank[m - 1, k] = (right - k) / (right - center)
        return fbank

    def spectrum(self, signal: np.ndarray, sample_rate: int) -> Tuple[np.ndarray, np.ndarray]:
        """(frequencies, |STFT|) of the pre-emphasised signal y[t] = x[t] - 0.97 x[t-1]. FAILURE: empty signal -> ValueError."""
        if len(signal) == 0:
            raise ValueError("Cannot analyse an empty signal.")
        emphasized = np.append(signal[0], signal[1:] - PRE_EMPHASIS * signal[:-1])
        if len(emphasized) < self.n_fft:
            emphasized = np.pad(emphasized, (0, self.n_fft - len(emphasized)))
        freqs, _, zxx = stft(emphasized, fs=sample_rate, nperseg=self.n_fft, noverlap=self.n_fft - self.hop_length, window="hann")
        return freqs, np.abs(zxx)

    def _cepstra(self, magnitude: np.ndarray, sample_rate: int) -> np.ndarray:
        return self.cepstra_from_mel(self._mel_filterbank(sample_rate) @ magnitude ** 2)

    def mel_energies(self, signal: np.ndarray, sample_rate: int) -> np.ndarray:
        """Mel filterbank energies (n_mels x frames)."""
        return self._mel_filterbank(sample_rate) @ self.spectrum(signal, sample_rate)[1] ** 2

    def cepstra_from_mel(self, energies: np.ndarray) -> np.ndarray:
        """DCT-II of the log mel energies, first n_mfcc coefficients."""
        return dct(np.log(np.maximum(energies, 1e-10)), type=2, axis=0, norm="ortho")[: self.n_mfcc, :]

    def mfcc(self, signal: np.ndarray, sample_rate: int) -> np.ndarray:
        """MFCC matrix (n_mfcc x frames)."""
        return self._cepstra(self.spectrum(signal, sample_rate)[1], sample_rate)

    def extract_from_array(self, signal: np.ndarray, sample_rate: int) -> Dict[str, Any]:
        """Spectrogram and MFCC summary, RMS energy, zero-crossing rate and spectral centroid."""
        freqs, magnitude = self.spectrum(signal, sample_rate)
        log_spec = 10.0 * np.log10(np.maximum(magnitude ** 2, 1e-10))
        mfccs = self._cepstra(magnitude, sample_rate)
        backend = "scipy_numpy"

        rms = float(np.sqrt(np.mean(signal ** 2))) if len(signal) else 0.0
        zcr = float(np.mean(np.abs(np.diff(np.signbit(signal))))) if len(signal) > 1 else 0.0
        mag_sum = np.sum(magnitude, axis=0) + 1e-10
        spectral_centroid = float(np.mean(np.sum(freqs[:, None] * magnitude, axis=0) / mag_sum))

        return {
            "backend": backend,
            "sample_rate": int(sample_rate),
            "duration_sec": round(len(signal) / max(1, sample_rate), 4),
            "num_samples": int(len(signal)),
            "spectrogram_shape": [int(log_spec.shape[0]), int(log_spec.shape[1])],
            "mfcc_shape": [int(mfccs.shape[0]), int(mfccs.shape[1])],
            "mfcc_mean": [round(float(x), 4) for x in np.mean(mfccs, axis=1)],
            "mfcc_std": [round(float(x), 4) for x in np.std(mfccs, axis=1)],
            "rms_energy": round(rms, 6),
            "zero_crossing_rate": round(zcr, 6),
            "spectral_centroid_hz": round(spectral_centroid, 2),
        }

    def extract_file(self, wav_path: Path | str) -> Dict[str, Any]:
        """Load a WAV file and extract its acoustic spectrogram + MFCC feature summary."""
        path = Path(wav_path)
        signal, sr = self.load_wav(path)
        feats = self.extract_from_array(signal, sr)
        feats["file"] = path.name
        return feats


def extract_wav_features(wav_path: Path | str) -> Dict[str, Any]:
    """Convenience function to extract MFCC and spectrogram features from a WAV file."""
    return AcousticFeatureExtractor().extract_file(wav_path)
