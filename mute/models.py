"""Model files: downloaded once into models/, checked by SHA-256, then used offline.

Run `python -m mute.models` to download them ahead of time.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

MODELS = {
    "falcon.pt": (
        "https://huggingface.co/JusperLee/Falcon/resolve/e50af93425c65dfabf15a7f6ea62991c5b632838/falcon.pt",
        "a1888b5a3484a38a68c42d1a0e73334b1f2e7924c6e6444b2cfdd27becce928c",
    ),
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    ),
    "face_detection_yunet_2023mar.onnx": (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
}


def model_path(name: str) -> Path:
    return MODELS_DIR / name


def missing_models() -> list[str]:
    return [name for name in MODELS if not model_path(name).is_file()]


def ensure_models(progress=lambda fraction, text: None) -> None:
    """Download whatever is missing. Makes no network request when all files exist."""
    names = missing_models()
    MODELS_DIR.mkdir(exist_ok=True)
    for i, name in enumerate(names):
        url, expected = MODELS[name]
        part = model_path(name + ".part")
        digest = hashlib.sha256()
        try:
            with urllib.request.urlopen(url, timeout=60) as response, open(part, "wb") as out:
                total = int(response.headers.get("Content-Length") or 0)
                done = 0
                while chunk := response.read(1 << 18):
                    out.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    progress((i + (done / total if total else 0)) / len(names), f"Downloading {name}")
        except OSError as exc:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"Could not download {name}: {exc}. The first run needs internet.") from exc
        if digest.hexdigest() != expected:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"{name} failed its checksum, so it was deleted. Please try again.")
        os.replace(part, model_path(name))


if __name__ == "__main__":
    ensure_models(lambda fraction, text: print(f"\r{text}  {fraction:4.0%}   ", end="", flush=True))
    print("\nAll models are ready:")
    for model in MODELS:
        print(f"  {model}  {model_path(model).stat().st_size / 1e6:.2f} MB")
