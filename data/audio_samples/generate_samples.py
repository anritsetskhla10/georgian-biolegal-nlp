"""Regenerate the two demonstration WAV files with the project's own formant synthesiser.

Run from the project root: python -m data.audio_samples.generate_samples
"""

from __future__ import annotations

from pathlib import Path

from src.speech_mt.synth import VOICES, FormantSynthesizer, save_wav

SAMPLES = {
    "sample_clinical_ka.wav": ("ექიმმა პაციენტს ახალი პრეპარატი დაუნიშნა", "A"),
    "sample_legal_ka.wav": ("ყველა პაციენტს აქვს ინფორმირებული თანხმობის უფლება", "B"),
}

if __name__ == "__main__":
    synthesizer = FormantSynthesizer()
    for name, (text, voice) in SAMPLES.items():
        signal = synthesizer.synthesize(text, VOICES[voice])
        save_wav(Path(__file__).resolve().parent / name, signal)
        print(f"{name}: {len(signal) / synthesizer.sample_rate:.2f} s, voice {voice}: {text}")
