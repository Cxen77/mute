"""Score separated voices against the clean recordings they were mixed from.

Usage: python tests/evaluate.py samples/<name> <pipeline output folder>

SI-SDR: how close the output is to the clean voice, in dB (higher is better).
Improvement: SI-SDR of the output minus SI-SDR of the untouched mix.
Other voices: level of the other speakers relative to the wanted one, in dB (lower is better).
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import soundfile as sf


def si_sdr(estimate: np.ndarray, reference: np.ndarray) -> float:
    estimate, reference = estimate - estimate.mean(), reference - reference.mean()
    target = reference * (estimate @ reference) / (reference @ reference)
    return float(10 * np.log10((target @ target) / (np.sum((estimate - target) ** 2) + 1e-12)))


def other_voices_db(estimate: np.ndarray, voices: np.ndarray, wanted: int) -> float:
    weights = np.linalg.lstsq(voices.T, estimate, rcond=None)[0]
    power = weights ** 2 * np.sum(voices ** 2, axis=1)
    return float(10 * np.log10((power.sum() - power[wanted]) / power[wanted] + 1e-12))


def lag_samples(a: np.ndarray, b: np.ndarray) -> int:
    size = 2 * len(a)
    correlation = np.fft.irfft(np.fft.rfft(a, size) * np.conj(np.fft.rfft(b, size)), size)
    lag = int(np.argmax(correlation))
    return lag - size if lag > size // 2 else lag


def score(clean_folder: Path, out: Path) -> list[dict]:
    clean = [sf.read(p, dtype="float32")[0].astype(np.float64) for p in sorted(clean_folder.glob("clean*.wav"))]
    mix = sf.read(out / "mix.wav", dtype="float32")[0].astype(np.float64)
    tracks = [sf.read(out / f"person{i}.wav", dtype="float32")[0].astype(np.float64)
              for i in range(1, len(clean) + 1)]
    n = min(len(mix), *map(len, clean))
    voices = np.stack([c[:n] for c in clean])
    lag = lag_samples(mix[:n], voices.sum(axis=0))
    if lag:
        print(f"note: extracted mix is offset by {lag} samples")
    rows = []
    for i, track in enumerate(tracks):
        before, after = si_sdr(mix[:n], voices[i]), si_sdr(track[:n], voices[i])
        rows.append({"person": i + 1, "mix": before, "output": after, "improvement": after - before,
                     "others": other_voices_db(track[:n], voices, i),
                     "best_match": int(np.argmax([si_sdr(track[:n], v) for v in voices])) + 1})
    return rows


if __name__ == "__main__":
    print("person  SI-SDR mix  SI-SDR output  improvement  other voices  best match")
    for r in score(Path(sys.argv[1]), Path(sys.argv[2])):
        print(f"{r['person']:>6}  {r['mix']:>7.1f} dB  {r['output']:>10.1f} dB  {r['improvement']:>8.1f} dB"
              f"  {r['others']:>9.1f} dB  person {r['best_match']}")
