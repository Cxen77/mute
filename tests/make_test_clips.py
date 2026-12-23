"""Build test videos with known clean voices from the GRID corpus (CC BY 4.0).

GRID: Cooke, Barker, Cunningham, Shao (2006), https://zenodo.org/records/3625687
Only the few clips needed are fetched (HTTP range requests into the zip files).

Usage: python tests/make_test_clips.py [name ...]   -> samples/<name>.mp4 and samples/<name>/clean*.wav
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import http.client
import io
from pathlib import Path
import struct
import subprocess
import sys
import time
import urllib.request
import zipfile
import zlib

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mute.media import SAMPLE_RATE, ffmpeg_exe  # noqa: E402

SAMPLES = ROOT / "samples"
CLIPS_PER_TAKE = 5       # GRID sentences are 3 s each, so a take is 15 s
# name -> list of (speaker, take number, start delay in seconds). The same speaker with different takes is the
# three-takes test. GRID sentences all share one word pattern and rhythm, so without a delay the three mouths
# move almost in lockstep: the hardest possible case. The staggered sets are closer to three natural takes.
SETS = {
    "three_takes_same_man": [(1, 0, 0), (1, 1, 0), (1, 2, 0)],
    "three_takes_same_woman": [(4, 0, 0), (4, 1, 0), (4, 2, 0)],
    "three_takes_staggered_man": [(1, 0, 0), (1, 1, 1), (1, 2, 2)],
    "three_takes_staggered_woman": [(4, 0, 0), (4, 1, 1), (4, 2, 2)],
    "two_people": [(2, 0, 0), (7, 0, 0)],
    # Held out: never used to choose settings, only to check them.
    "check_two_people": [(5, 0, 0), (11, 0, 0)],
    "check_two_men": [(3, 0, 0), (10, 0, 0)],
    "check_three_people": [(6, 0, 0), (18, 0, 0), (12, 0, 0)],
    "check_three_takes_staggered": [(14, 0, 0), (14, 1, 1), (14, 2, 2)],
}


class RemoteFile(io.RawIOBase):
    """Read-only seekable file over HTTP range requests."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        self.size = int(self._get(0, 0)[1].rsplit("/", 1)[1])

    def _get(self, first: int, last: int) -> tuple[bytes, str]:
        for attempt in range(6):
            try:
                request = urllib.request.Request(self.url, headers={"Range": f"bytes={first}-{last}"})
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status != 206:
                        raise OSError("server ignored the range request")
                    return response.read(), response.headers["Content-Range"]
            except (OSError, http.client.HTTPException):
                if attempt == 5:
                    raise
                time.sleep(2 + 3 * attempt)
        raise AssertionError

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def readinto(self, buffer):
        if self.pos >= self.size or not len(buffer):
            return 0
        data, _ = self._get(self.pos, min(self.pos + len(buffer), self.size) - 1)
        buffer[:len(data)] = data
        self.pos += len(data)
        return len(data)


def ffmpeg(*args) -> None:
    subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", *map(str, args)], check=True)


def fetch_takes(speaker: int, takes: int) -> list[list[Path]]:
    folder = SAMPLES / "grid" / f"s{speaker}"
    folder.mkdir(parents=True, exist_ok=True)
    needed = takes * CLIPS_PER_TAKE
    files = sorted(folder.glob("*.mpg"))
    if len(files) < needed:
        url = f"https://zenodo.org/records/3625687/files/s{speaker}.zip?download=1"
        remote = RemoteFile(url)
        with zipfile.ZipFile(io.BufferedReader(remote, 1 << 18)) as archive:
            entries = sorted((e for e in archive.infolist() if e.filename.endswith(".mpg")
                              and "__MACOSX" not in e.filename), key=lambda e: e.filename)
        # Spread over the session so that the takes contain different sentences.
        chosen = entries[:: len(entries) // needed][:needed]

        def fetch(entry: zipfile.ZipInfo) -> None:
            target = folder / Path(entry.filename).name
            if target.exists():
                return
            start = entry.header_offset
            header, _ = remote._get(start, start + 29)
            start += 30 + sum(struct.unpack("<HH", header[26:30]))
            data, _ = remote._get(start, start + entry.compress_size - 1)
            if entry.compress_type == zipfile.ZIP_DEFLATED:
                data = zlib.decompress(data, -15)
            if zlib.crc32(data) != entry.CRC:
                raise OSError(f"{entry.filename} is damaged")
            target.write_bytes(data)

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(fetch, chosen))
        files = sorted(folder.glob("*.mpg"))
    return [files[i::takes][:CLIPS_PER_TAKE] for i in range(takes)]


def build(name: str, people: list[tuple[int, int, float]]) -> None:
    folder = SAMPLES / name
    folder.mkdir(parents=True, exist_ok=True)
    clean = []
    for i, (speaker, take, delay) in enumerate(people, 1):
        takes = 1 + max(t for s, t, _ in people if s == speaker)
        clips = fetch_takes(speaker, takes)[take]
        inputs = [x for clip in clips for x in ("-i", clip)]
        pads = "".join(f"[{k}:v:0][{k}:a:0]" for k in range(len(clips)))
        ffmpeg(*inputs, "-filter_complex", f"{pads}concat=n={len(clips)}:v=1:a=1[v0][a0];"
               f"[v0]tpad=start_mode=clone:start_duration={delay}[v];[a0]adelay={int(delay * 1000)}:all=1[a]",
               "-map", "[v]", "-r", 25, "-c:v", "libx264", "-crf", 14, folder / f"take{i}.mp4",
               "-map", "[a]", "-ac", 1, "-ar", SAMPLE_RATE, folder / f"take{i}.wav")
        clean.append(sf.read(folder / f"take{i}.wav", dtype="float32")[0])
    length = min(map(len, clean))
    # Equal loudness, so every voice starts at the same level in the mix.
    clean = [c[:length] / np.sqrt(np.mean(c[:length] ** 2)) for c in clean]
    peak = np.abs(np.sum(clean, axis=0)).max()
    clean = [c * 0.8 / peak for c in clean]
    for i, c in enumerate(clean, 1):
        sf.write(folder / f"clean{i}.wav", c, SAMPLE_RATE, subtype="FLOAT")
    sf.write(folder / "mix.wav", np.sum(clean, axis=0), SAMPLE_RATE, subtype="FLOAT")
    videos = [x for i in range(len(people)) for x in ("-i", folder / f"take{i + 1}.mp4")]
    stack = "".join(f"[{i}:v]" for i in range(len(people))) + f"hstack=inputs={len(people)}[v]"
    ffmpeg(*videos, "-i", folder / "mix.wav", "-filter_complex", stack, "-map", "[v]", "-map", f"{len(people)}:a",
           "-c:v", "libx264", "-crf", 16, "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest",
           SAMPLES / f"{name}.mp4")
    print(f"samples/{name}.mp4  {length / SAMPLE_RATE:.1f} s, {len(people)} voices")


if __name__ == "__main__":
    for set_name in sys.argv[1:] or SETS:
        build(set_name, SETS[set_name])
