"""The whole offline pipeline: video in, one WAV per person out.

Command line: python -m mute.pipeline input.mp4 output_folder [--device cpu]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import soundfile as sf

from . import detect, media, mouth, sync
from .models import ensure_models
from .separate import Separator

_separators: dict[str, Separator] = {}


def get_separator(device: str = "auto") -> Separator:
    if device not in _separators:
        _separators[device] = Separator(device)
    return _separators[device]


def process(video: Path, out: Path, device: str = "auto", report=lambda stage, fraction, text: None) -> dict:
    """report(stage, fraction, text): stage is models, prepare, faces, mouths, sync, person1, person2, ... or again (second pass)"""
    started = time.perf_counter()
    timings: dict[str, float] = {}

    def lap(name: str) -> None:
        timings[name] = round(time.perf_counter() - started - sum(timings.values()), 2)

    out.mkdir(parents=True, exist_ok=True)
    report("models", 0, "Checking models")
    ensure_models(lambda fraction, text: report("models", fraction, text))
    report("models", 1, "Models ready")
    lap("models")

    report("prepare", 0, "Extracting audio")
    mix = media.extract_audio(video, out / "mix.wav")
    report("prepare", 0.3, "Converting video to 25 fps")
    media.make_25fps_video(video, out / "preview.mp4")
    report("prepare", 1, "Audio and video ready")
    lap("prepare")

    count = media.slot_count(len(mix))
    tracks = detect.track_people(media.read_frames(out / "preview.mp4", count), count,
                                 lambda f: report("faces", f, "Tracking faces and lips"))
    if not tracks:
        raise RuntimeError("No face was found. Use a video where the speakers face the camera.")
    lap("faces")

    crops = mouth.crop_mouths(media.read_frames(out / "preview.mp4", count), tracks, count,
                              lambda f: report("mouths", f, "Cropping mouths"))
    lap("mouths")

    boxes = [mouth.face_boxes(track, count) for track in tracks]
    height, width = _save_thumbnail(out, boxes, tracks, count)

    for i, crop in enumerate(crops, 1):
        np.save(out / f"mouth{i}.npy", crop)

    report("sync", 0, "Loading FALCON")
    separator = get_separator(device)
    lap("load_falcon")
    crops = np.stack(crops)
    offset = sync.find_offset(separator.step, mix, crops, places=2 if separator.device == "cpu" else 4,
                              progress=lambda f: report("sync", f, "Checking that lips and sound match"))
    crops = sync.shift(crops, offset)
    lap("sync")

    def heard(person: int, again: bool, fraction: float) -> None:
        if again:
            report("again", (person - 1 + fraction) / len(crops), f"FALCON: second pass, person {person}")
        else:
            report(f"person{person}", fraction, f"FALCON: extracting person {person}")

    for i, voice in enumerate(separator.separate(mix, crops, heard), 1):
        sf.write(out / f"person{i}.wav", voice, media.SAMPLE_RATE, subtype="FLOAT")
    lap("falcon")

    result = {
        "people": [{"id": i, "name": f"Person {i}",
                    "tracked": round(len(track.faces) / count, 3),
                    "landmarks": round(sum(f.from_landmarks for f in track.faces.values()) / count, 3),
                    "boxes": np.round(box).astype(int).tolist()}
                   for i, (track, box) in enumerate(zip(tracks, boxes), 1)],
        "width": width, "height": height, "fps": media.FPS, "frames": count,
        "samples": len(mix), "duration": len(mix) / media.SAMPLE_RATE,
        "offset": offset, "device": separator.device, "timings": timings,
        "seconds": round(time.perf_counter() - started, 2),
    }
    (out / "result.json").write_text(json.dumps(result), encoding="utf-8")
    return result


def _save_thumbnail(out: Path, boxes: list[np.ndarray], tracks, count: int) -> tuple[int, int]:
    """One labelled frame, taken where the most people are really visible."""
    visible = np.zeros(count, int)
    for track in tracks:
        visible[list(track.faces)] += 1
    best = int(np.argmax(visible))
    for index, frame in enumerate(media.read_frames(out / "preview.mp4", best + 1)):
        if index == best:
            picture = frame.copy()
    for i, box in enumerate(boxes, 1):
        x, y, w, h = np.round(box[best]).astype(int).tolist()
        cv2.rectangle(picture, (x, y), (x + w, y + h), (80, 220, 255), 2)
        cv2.putText(picture, f"Person {i}", (x, max(14, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 220, 255), 1,
                    cv2.LINE_AA)
    (out / "thumbnail.jpg").write_bytes(cv2.imencode(".jpg", picture)[1].tobytes())
    return picture.shape[:2]


def main() -> None:
    parser = argparse.ArgumentParser(description="Separate the speakers of one recorded video.")
    parser.add_argument("video", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    result = process(args.video, args.out, args.device,
                     lambda stage, fraction, text: print(f"\r{text:<40}{fraction:5.0%}", end="", flush=True))
    print(f"\n{len(result['people'])} people, {result['duration']:.1f} s clip, "
          f"{result['seconds']:.1f} s processing on {result['device']}. Saved to {args.out}")


if __name__ == "__main__":
    main()
