"""Shared bench for the accuracy experiments: clips, listening conditions, FALCON passes and scoring.

Run one experiment:  python research/bench.py e02_second_pass   (one process per condition, results merged)
Every experiment calls `Bench.measure(label, method)`; `Bench.save(name)` writes research/results/<name>.json with
the SI-SDR improvement of every single voice, so any table in RESEARCH.md can be rebuilt from the files.

Clips      TUNE is used to choose settings. CHECK is only used at the end, with the settings already fixed.
Conditions clean:  the plain mix, taken from the video (so after AAC coding)
           room:   artificial echo (0.35 s decay) on every voice plus low-frequency noise at -15 dB
           hidden: one more voice at -5 dB, of somebody the camera does not see
           loud:   (E07 only) an unseen voice at 0 dB and low-frequency noise at -5 dB
           turns:  (E07 only) 3 s blocks: everybody, only person 1, everybody, only person 2, ...; silent mouths rest
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from evaluate import si_sdr  # noqa: E402
from mute.separate import FRAME, GUARD, HOP, WINDOW, Separator, join, window_starts  # noqa: E402

TUNE = ["two_people", "three_takes_staggered_man", "three_takes_staggered_woman",
        "three_takes_same_man", "three_takes_same_woman"]
CHECK = ["check_two_people", "check_two_men", "check_three_people", "check_three_takes_staggered"]
CONDITIONS = ["clean", "room", "hidden"]
# The unseen voice comes from a clip with another speaker of the same group (tuning or check).
HIDDEN = {"two_people": "three_takes_same_woman", "check_two_people": "check_three_takes_staggered",
          "check_two_men": "check_two_people", "check_three_people": "check_two_people",
          "check_three_takes_staggered": "check_two_people"}
RESULTS = Path(__file__).parent / "results"


@dataclass
class Clip:
    name: str
    condition: str
    mix: np.ndarray      # (samples,)
    mouths: np.ndarray   # (people, frames, 96, 96)
    clean: np.ndarray    # (people, samples)
    view: str = ""       # set when the mouths were changed (mirrored, shifted), so nothing is mixed up in the cache

    @property
    def key(self):
        return f"{self.name}/{self.condition}"

    @property
    def picture(self):       # clips with the same picture share the lip embedding
        return self.name + ("_turns" if self.condition == "turns" else "") + self.view


def echo(voice: np.ndarray, rng) -> np.ndarray:
    n = int(0.35 * 16000)
    tail = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
    tail *= 0.55 / np.sqrt((tail ** 2).sum())
    tail[0] += 1
    size = 1 << (len(voice) + n).bit_length()
    return np.fft.irfft(np.fft.rfft(voice, size) * np.fft.rfft(tail, size), size)[:len(voice)]


def prepared(name: str) -> Path:
    """Mouth crops and soundtrack of a sample, made once by Mute's own pipeline."""
    out = ROOT / "workspace" / "bench" / name
    if not (out / "result.json").exists():
        from mute.pipeline import process
        process(ROOT / "samples" / f"{name}.mp4", out, "auto", lambda *a, **k: None)
    return out


def load(name: str, condition: str) -> Clip:
    folder = prepared(name)
    clean = np.stack([sf.read(p, dtype="float32")[0] for p in sorted((ROOT / "samples" / name).glob("clean*.wav"))])
    mouths = np.stack([np.load(p) for p in sorted(folder.glob("mouth*.npy"))])
    mix = sf.read(folder / "mix.wav", dtype="float32")[0]
    frames = min(mouths.shape[1], len(mix) // FRAME, clean.shape[1] // FRAME)
    n = frames * FRAME
    mix, clean, mouths = mix[:n], clean[:, :n], mouths[:, :frames]
    rng = np.random.default_rng(1)
    if condition == "room":
        mix = sum(echo(c, rng) for c in clean)
        noise = np.cumsum(rng.standard_normal(n))
        noise -= np.convolve(noise, np.ones(400) / 400, "same")
        mix = mix + noise * mix.std() / noise.std() * 10 ** (-15 / 20)
    elif condition == "turns":
        clean, mouths = clean.copy(), mouths.copy()
        for block, start in enumerate(range(0, frames, 75)):
            if block % 2:
                for p in set(range(len(clean))) - {block // 2 % len(clean)}:
                    clean[p, start * FRAME:(start + 75) * FRAME] = 0
                    mouths[p, start:start + 75] = mouths[p, start]
        mix = clean.sum(0)
    elif condition in ("hidden", "loud"):
        donor = ROOT / "samples" / HIDDEN.get(name, "two_people")
        extra = np.resize(sf.read(sorted(donor.glob("clean*.wav"))[0], dtype="float32")[0], n)
        mix = mix + extra * clean[0].std() / extra.std() * 10 ** ((-5 if condition == "hidden" else 0) / 20)
        if condition == "loud":
            noise = np.cumsum(rng.standard_normal(n))
            noise -= np.convolve(noise, np.ones(400) / 400, "same")
            mix = mix + noise * clean[0].std() / noise.std() * 10 ** (-5 / 20)
    return Clip(name, condition, mix.astype(np.float32), mouths, clean)


class Model:
    """One FALCON checkpoint. The lip embedding is kept, so a repeated pass only costs the sound part."""

    def __init__(self, runtime, name):
        self.runtime, self.name, self.lips = runtime, name, {}

    def __call__(self, clip: Clip, sound: np.ndarray | None = None, batch: int = 1) -> np.ndarray:
        """sound: one input per person (people, samples); default is the mix for everybody."""
        import torch
        people, frames = clip.mouths.shape[:2]
        sound = np.repeat(clip.mix[None], people, 0) if sound is None else sound.astype(np.float32)
        # Experiments share many passes, so each result is kept on disk under a hash of its input.
        kept = ROOT / "workspace" / "bench" / clip.name / f"{self.name}{clip.view}_{hashlib.sha256(sound.tobytes()).hexdigest()[:12]}.npy"
        if kept.exists():
            return np.load(kept)
        starts = window_starts(frames, WINDOW, HOP)
        jobs = [(p, s) for p in range(people) for s in starts]
        with torch.inference_mode():
            saved = ROOT / "workspace" / "bench" / clip.name / f"lips_{self.name}{clip.picture[len(clip.name):]}.pt"
            if clip.picture not in self.lips and saved.exists():
                self.lips[clip.picture] = torch.load(saved, map_location=self.runtime.device)
            if clip.picture not in self.lips:
                crops = np.stack([clip.mouths[p, s:s + WINDOW, 4:92, 4:92] for p, s in jobs])[:, None]
                crops = (torch.from_numpy(crops).float() / 255 - 0.421) / 0.165
                self.lips[clip.picture] = torch.cat([self.runtime.video_model(c.to(self.runtime.device))
                                                  for c in crops.split(batch)])
                part = saved.with_suffix(f".{os.getpid()}")     # other processes may be reading: never show them half a file
                torch.save(self.lips[clip.picture], part)
                os.replace(part, saved)
            pieces = torch.from_numpy(np.stack([sound[p, s * FRAME:(s + WINDOW) * FRAME] for p, s in jobs])).float()
            out = torch.cat([self.runtime.audio_model(a.to(self.runtime.device), v)[:, 0].float().cpu()
                             for a, v in zip(pieces.split(batch), self.lips[clip.picture].split(batch))]).numpy()
        out = out.reshape(people, len(starts), -1)
        voices = np.stack([join(list(o), starts, frames, WINDOW, GUARD) for o in out])
        np.save(kept, voices)
        return voices


def share_rest(mix: np.ndarray, voices: np.ndarray, power: float = 1.0, amount: float = 1.0,
               rest_power: float | None = None) -> np.ndarray:
    """Mixture consistency (Wisdom et al. 2018): hand what is missing from the mix back to the voices.

    Per time-frequency point, in proportion to |voice| ** power. power = 0 gives every voice an equal part.
    With rest_power, the rest itself counts as one more source (noise, or somebody off camera) with that
    weight, so it keeps a share: where the rest is stronger than the voices, little is handed back.
    """
    import torch
    window = torch.hann_window(512)
    spec = lambda a: torch.stft(torch.from_numpy(np.atleast_2d(a)).float(), 512, 128, window=window, return_complex=True)
    s, x = spec(voices), spec(mix)
    w = s.abs() ** power + 1e-8
    rest = x - s.sum(0, keepdim=True)
    total = w.sum(0, keepdim=True) + (0 if rest_power is None else rest_power * rest.abs() ** power)
    s = s + amount * w / total * rest
    return torch.istft(s, 512, 128, window=window, length=len(mix)).numpy()


class Bench:
    def __init__(self, clips=TUNE, conditions=CONDITIONS, device="auto"):
        self.separator = Separator(device)
        self.models = {"base": Model(self.separator._runtime, "base")}
        conditions = [os.environ["BENCH_CONDITION"]] if "BENCH_CONDITION" in os.environ else conditions
        self.clips = [load(n, c) for n in clips for c in conditions]
        self.rows, self.conditions = {}, conditions

    def model(self, name: str) -> Model:
        """Other FALCON checkpoints, from research/weights (see RESEARCH.md for where they come from)."""
        if name not in self.models:
            from falcon_runtime import FalconRuntime
            kind, file = {"big": ("big", "falcon-big.pt")}.get(name, ("small", f"falcon-{name}.pt"))
            self.models[name] = Model(FalconRuntime(kind, Path(__file__).parent / "weights" / file)
                                      .load(self.separator.device), name)
        return self.models[name]

    def measure(self, label: str, method) -> dict[str, np.ndarray]:
        outputs, row = {}, {}
        for clip in self.clips:
            outputs[clip.key] = voices = method(clip)
            row[clip.key] = [round(si_sdr(v, c) - si_sdr(clip.mix, c), 3) for v, c in zip(voices, clip.clean)]
        self.rows[label] = row
        return outputs

    def save(self, name: str) -> None:
        RESULTS.mkdir(exist_ok=True)
        part = "." + self.conditions[0] if "BENCH_CONDITION" in os.environ else ""
        note = "SI-SDR improvement in dB, one number per voice, for each clip/condition"
        (RESULTS / f"{name}{part}.json").write_text(json.dumps({"unit": note, "results": self.rows}, indent=1), "utf-8")


def table(name: str) -> None:
    rows = json.loads((RESULTS / f"{name}.json").read_text("utf-8"))["results"]
    keys = list(next(iter(rows.values())))
    conditions = [c for c in CONDITIONS if any(k.endswith("/" + c) for k in keys)]
    print(name, "- clips:", ", ".join(dict.fromkeys(k.split("/")[0] for k in keys)))
    for label, row in rows.items():
        cells = []
        for condition in conditions:
            v = [np.mean(r) for k, r in row.items() if k.endswith("/" + condition)]
            cells.append(f"{condition} " + " ".join(f"{x:5.1f}" for x in v) + f" = {np.mean(v):5.2f}")
        print(f"{label:38s}" + " | ".join(cells) + f" | mean {np.mean([np.mean(r) for r in row.values()]):5.2f}"
              f" worst {min(min(r) for r in row.values()):5.1f}")


if __name__ == "__main__":
    here = Path(__file__).parent
    for name in sys.argv[1:]:
        started = time.perf_counter()
        run = lambda c: subprocess.run([sys.executable, here / f"{name}.py"], env={**os.environ, "BENCH_CONDITION": c},
                                       stderr=subprocess.PIPE, text=True)
        with ThreadPoolExecutor(2) as pool:          # three at once can fill 8 GB of graphics memory
            runs = list(pool.map(run, CONDITIONS))
        if any(r.returncode for r in runs):
            sys.exit("\n".join(r.stderr[-1500:] for r in runs if r.returncode))
        merged = {}
        for c in CONDITIONS:
            part = RESULTS / f"{name}.{c}.json"
            data = json.loads(part.read_text("utf-8"))
            for label, row in data["results"].items():
                merged.setdefault(label, {}).update(row)
            part.unlink()
        (RESULTS / f"{name}.json").write_text(json.dumps({**data, "results": merged}, indent=1), "utf-8")
        table(name)
        print(f"{time.perf_counter() - started:.0f} s")