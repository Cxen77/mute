"""Stream a test clip into a running Mute server at real speed and measure what comes back.

Usage: python tests/live_check.py samples/<name> [--url ws://127.0.0.1:8000] [--late FRAMES] [--loops 3]

--late shifts the picture against the sound (in 40 ms frames) to test the automatic lip sync.
The clip is repeated, and only the last repeat is scored, after the lip sync had time to settle.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import struct
import sys
import tempfile
import time

import cv2
import numpy as np
import soundfile as sf
import websockets

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
from evaluate import si_sdr  # noqa: E402
from mute import media  # noqa: E402

FRAME = 640


async def run(args) -> None:
    with tempfile.TemporaryDirectory() as folder:
        sound = media.extract_audio(Path(f"{args.sample}.mp4"), Path(folder) / "a.wav")
        media.make_25fps_video(Path(f"{args.sample}.mp4"), Path(folder) / "v.mp4")
        count = len(sound) // FRAME
        pictures = [cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
                    for f in media.read_frames(Path(folder) / "v.mp4", count)]
    clean = [sf.read(p, dtype="float32")[0][:count * FRAME] for p in sorted(args.sample.glob("clean*.wav"))]
    total = count * args.loops
    voices = np.zeros((5, (total + 20) * FRAME), np.float32)
    sent_at, delays, steps, again, offsets, last = {}, [], [], [], [], {}

    async with websockets.connect(args.url + "/api/live", origin=args.url.replace("ws", "http", 1),
                                  max_size=None) as socket:
        def parse(data):
            size, = struct.unpack("<I", data[:4])
            return json.loads(data[4:4 + size]), np.frombuffer(data[4 + size:], "<f4")

        ready, _ = parse(await socket.recv())
        if "error" in ready:
            raise SystemExit(ready["error"])

        async def receive():
            async for data in socket:
                header, pcm = parse(data)
                if "error" in header:
                    raise SystemExit(header["error"])
                if "first" not in header:
                    continue
                last.update(header)
                first, n = header["first"], header["count"]
                if first >= 0:
                    delays.append(time.perf_counter() - sent_at[first])
                    for slot, voice in zip(header["slots"], pcm.reshape(len(header["slots"]), -1)):
                        voices[slot, first * FRAME:(first + n) * FRAME] = voice
                if "ms" in header:
                    steps.append(header["ms"])
                    if first >= (args.loops - 1) * count:
                        again.append("again" in header)
                if not offsets or offsets[-1][1] != header["offset"]:
                    offsets.append((round(max(first, 0) / 25, 1), header["offset"]))

        receiver = asyncio.create_task(receive())
        began = time.perf_counter()
        for k in range(total):
            await asyncio.sleep(max(0, began + (k + 1) * 0.04 - time.perf_counter()))   # a block exists once it is over
            sent_at[k] = time.perf_counter() - 0.04
            at = k % count
            await socket.send(sound[at * FRAME:(at + 1) * FRAME].astype("<f4").tobytes()
                              + pictures[(k - args.late) % count])
        await asyncio.sleep(1.5)
        await socket.send("stop")
        await receiver

    start = (args.loops - 1) * count * FRAME
    n = (count - 10) * FRAME
    mix = sound[:n]
    gains = [si_sdr(voices[i + 1, start:start + n], c[:n]) - si_sdr(mix, c[:n]) for i, c in enumerate(clean)]
    print(f"{args.sample.name}, picture {args.late * 40:+d} ms: improvement {np.round(gains, 1)} dB, mean {np.mean(gains):.1f}")
    print(f"  offsets used (from second, frames): {offsets}")
    print(f"  delay until a voice comes back: median {np.median(delays):.2f} s, worst {max(delays[3:]):.2f} s; "
          f"FALCON {np.median(steps):.0f} ms per 0.4 s; dropped pieces {last['skipped']}")
    print(f"  second pass in {np.mean(again):.0%} of the scored steps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sample", type=Path)
    parser.add_argument("--url", default="ws://127.0.0.1:8000")
    parser.add_argument("--late", type=int, default=0)
    parser.add_argument("--loops", type=int, default=3)
    asyncio.run(run(parser.parse_args()))
