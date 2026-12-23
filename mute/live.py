"""Live mode: the browser sends 40 ms blocks (sound plus one picture), separated voices come back.

Every 0.4 s FALCON looks at the last 2 s and the newest 0.4 s of each voice is returned, minus
80 ms at the very end where the result is less reliable. Only past sound is available, so live
quality is lower than for a recorded video. The second FALCON pass (see separate.py) runs whenever
it fits into the 0.4 s.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import json
from pathlib import Path
import queue
import struct
import threading
import time
import traceback

import cv2
import numpy as np
import soundfile as sf

from .detect import MAX_PEOPLE, Face, FaceFinder, match_faces
from .media import FPS, SAMPLE_RATE, _run_ffmpeg
from .mouth import CROP, MOUTH_SCALE, crop_mouth
from .separate import FADE, FRAME, Separator, share_rest, without_others
from .sync import MAX_OFFSET, SyncFinder, window_at

WINDOW, HOP, GUARD = 50, 10, 2        # in frames of 40 ms: 2 s, 0.4 s, 80 ms
HISTORY = WINDOW + 2 * MAX_OFFSET      # frames kept, so sound and picture can be shifted
CONFIRM = 8                           # frames a new face must be seen before it gets a fader
FORGET = 5 * FPS                      # frames a lost person keeps the fader
FINDERS = 3                           # face tracking threads
BUDGET = 0.85 * HOP / FPS             # seconds of work per step
RECORD_FRAMES = 5 * 60 * FPS          # the recording keeps the first 5 minutes


class Person:
    def __init__(self, face: Face, index: int):
        self.slot: int | None = None
        self.face = face
        self.hits = 0
        self.last_seen = index
        self.center = face.mouth
        self.width = face.face_width
        self.ratios: deque[float] = deque(maxlen=4 * FPS)
        self.mouths: deque[np.ndarray] = deque(maxlen=HISTORY)

    def see(self, face: Face, index: int) -> None:
        self.face, self.last_seen = face, index
        self.hits += 1
        self.ratios.append(face.mouth_width / face.face_width)
        self.center = self.center + 0.6 * (face.mouth - self.center)
        self.width += 0.2 * (face.face_width - self.width)

    def crop(self, gray: np.ndarray) -> None:
        side = max(MOUTH_SCALE * float(np.median(self.ratios)) * self.width, 8)
        picture = crop_mouth(gray, self.center, side)
        while len(self.mouths) < HISTORY - 1:      # a new person starts with a still mouth
            self.mouths.append(picture)
        self.mouths.append(picture)


class People:
    """Who is on screen now. Each person keeps one fader number (slot)."""

    def __init__(self):
        self.everyone: list[Person] = []

    @property
    def active(self) -> list[Person]:
        return sorted((p for p in self.everyone if p.slot), key=lambda p: p.slot)

    def update(self, index: int, faces: list[Face], gray: np.ndarray) -> None:
        pairs = match_faces([p.face for p in self.everyone], faces)
        for p, f in pairs:
            self.everyone[p].see(faces[f], index)
        taken = {f for _, f in pairs}
        for f, face in enumerate(faces):
            if f not in taken:
                person = Person(face, index)
                person.see(face, index)
                self.everyone.append(person)
        self.everyone = [p for p in self.everyone if index - p.last_seen <= (FORGET if p.slot else 5)]
        used = {p.slot for p in self.everyone}
        free = [s for s in range(1, MAX_PEOPLE + 1) if s not in used]
        ready = [p for p in self.everyone if not p.slot and p.hits >= CONFIRM]
        for person, slot in zip(sorted(ready, key=lambda p: p.face.center[0]), free):
            person.slot = slot
        for person in self.active:
            person.crop(gray)


class LiveSession:
    """add() takes blocks in order; send(bytes) is called from a worker thread with each result."""

    def __init__(self, separator: Separator, folder: Path, send):
        self.folder, self.send = folder, send
        self._separator = separator
        self._finders: queue.SimpleQueue[FaceFinder] = queue.SimpleQueue()
        for _ in range(FINDERS):
            self._finders.put(FaceFinder())
        for people in range(1, MAX_PEOPLE + 1):   # the first run of each size is slow on a GPU
            separator.step(np.zeros((people, WINDOW * FRAME), np.float32),
                           np.full((people, WINDOW, CROP, CROP), 107, np.uint8))
        self._pool = ThreadPoolExecutor(FINDERS)
        self._found: queue.SimpleQueue = queue.SimpleQueue()
        self._work: queue.SimpleQueue = queue.SimpleQueue()
        self._audio = deque([np.zeros(FRAME, np.float32)] * HISTORY, maxlen=HISTORY)
        self._boxes: deque[tuple[int, dict]] = deque(maxlen=HISTORY)
        self.sync = SyncFinder(WINDOW)
        self.people = People()
        self.count = 0
        self._closed = False
        self.tracked = 0
        self.skipped = 0
        self._picture: bytes | None = None
        self._last_faces: Future | None = None
        folder.mkdir(parents=True, exist_ok=True)
        self._wav = sf.SoundFile(folder / "live.wav", "w", SAMPLE_RATE, 1, subtype="PCM_16")
        self._mjpeg = open(folder / "live.mjpeg", "wb")
        self._threads = [threading.Thread(target=self._guarded, args=(job,), daemon=True)
                         for job in (self._track, self._separate)]
        for thread in self._threads:
            thread.start()

    def add(self, sound: np.ndarray, jpeg: bytes) -> None:
        """One block: 640 samples and the picture showing at that moment (empty: same as before)."""
        if sound.shape != (FRAME,) or not np.isfinite(sound).all():
            raise ValueError("bad sound block")
        if jpeg and (self._last_faces is None or self.count - self.tracked < FPS // 2):   # else: tracking is behind
            self._picture = jpeg
            self._last_faces = self._pool.submit(self._look, jpeg)
        if self._last_faces is None:
            return                               # wait for the first picture
        if self.count < RECORD_FRAMES:
            self._wav.write(np.clip(sound, -1, 1))
            self._mjpeg.write(self._picture)
        self._found.put((self.count, sound.astype(np.float32), self._last_faces))
        self.count += 1

    def _look(self, jpeg: bytes) -> tuple[np.ndarray, list[Face]]:
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("bad picture")
        finder = self._finders.get()
        try:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), finder.find(frame)
        finally:
            self._finders.put(finder)

    def _guarded(self, job) -> None:
        try:
            job()
        except Exception as exc:
            traceback.print_exc()
            self.send(pack({"error": f"Live mode stopped: {exc}"}))

    def _track(self) -> None:
        while (item := self._found.get()) is not None:
            index, sound, future = item
            gray, faces = future.result()
            self.people.update(index, faces, gray)
            self._audio.append(sound)
            self._boxes.append((index, {p.slot: np.round(p.face.box).astype(int).tolist()
                                        for p in self.people.active if index - p.last_seen <= FPS // 2}))
            self.tracked = index + 1
            if self.tracked % HOP == 0:
                active = self.people.active
                self._work.put((self.tracked, [p.slot for p in active], np.concatenate(self._audio),
                                np.array([np.stack(p.mouths) for p in active]), list(self._boxes), gray.shape))
        self._work.put(None)

    def _separate(self) -> None:
        tails: dict[int, np.ndarray] = {}         # the start of the next piece, for the crossfade
        ramp = np.linspace(0, 1, FADE, dtype=np.float32)
        sent = -GUARD                             # sound frames up to here have been returned
        while (item := self._work.get()) is not None:
            end, slots, sound, mouths, boxes, shape = item
            began = time.perf_counter()
            offset = self.sync.offset
            a, m = window_at(offset, HISTORY, WINDOW)
            stop = end - max(0, offset) - GUARD   # a late picture means waiting for it
            if stop <= sent:
                continue
            count = min(stop - sent, WINDOW - GUARD - 1)
            header = {"first": stop - count, "count": count, "slots": slots, "offset": offset,
                      "synced": self.sync.certain, "height": shape[0], "width": shape[1],
                      "boxes": [b for b in boxes if stop - count <= b[0] - offset < stop]}
            voices = np.zeros((len(slots), count * FRAME), np.float32)
            if self._work.qsize() >= 2:           # too slow: drop this piece, never fall further behind
                self.skipped += 1
                tails = {}
            elif slots:
                window = sound[a * FRAME:(a + WINDOW) * FRAME]
                lips = self._separator.lips(mouths[:, m:m + WINDOW])
                loaded = time.perf_counter()
                result = self._separator.voices(np.repeat(window[None], len(slots), 0), lips)
                one = time.perf_counter() - loaded
                # While the lip sync search needs the time, it goes first: a wrong offset costs far more.
                needed = one if self.sync.certain and self.sync.resting else 2 * one
                if len(slots) > 1 and self._work.empty() and time.perf_counter() - began + needed < BUDGET:
                    result = self._separator.voices(without_others(window, result), lips)
                    header["again"] = True
                result = share_rest(window, result)
                last = (WINDOW - GUARD) * FRAME
                voices = result[:, last - count * FRAME:last].copy()
                for i, slot in enumerate(slots):
                    voices[i, :FADE] = tails.get(slot, 0) * (1 - ramp) + voices[i, :FADE] * ramp
                tails = {slot: result[i, last:last + FADE].copy() for i, slot in enumerate(slots)}
                header["ms"] = round((time.perf_counter() - began) * 1000)
            sent = stop
            header["skipped"] = self.skipped
            self.send(pack(header, voices))
            # Lip sync search in the time left before the next piece; at least one test until it is certain.
            tested = False
            while "ms" in header and self._work.empty() and not self.sync.resting:
                if time.perf_counter() - began + one > BUDGET and (tested or self.sync.certain):
                    break
                self.sync.run_one(self._separator.step, sound, mouths)
                tested = True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._found.put(None)
        for thread in self._threads:
            thread.join(timeout=10)
        self._pool.shutdown()
        while not self._finders.empty():
            self._finders.get().close()
        self._wav.close()
        self._mjpeg.close()

    def save_recording(self) -> Path:
        """The session as a normal video file, ready for the offline pipeline."""
        video = self.folder / "input.mkv"
        _run_ffmpeg(["-f", "mjpeg", "-framerate", str(FPS), "-i", str(self.folder / "live.mjpeg"),
                     "-itsoffset", str(self.sync.offset / FPS), "-i", str(self.folder / "live.wav"), "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
                     "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", str(video)], "Could not save the live recording")
        return video

    def delete_raw(self) -> None:
        for name in ("live.mjpeg", "live.wav"):
            (self.folder / name).unlink(missing_ok=True)


def pack(header: dict, voices: np.ndarray | None = None) -> bytes:
    """4 bytes header length, JSON padded to a multiple of 4, then float32 voices one after another."""
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 4)
    return struct.pack("<I", len(text)) + text + (b"" if voices is None else voices.astype("<f4").tobytes())


def unpack_block(message: bytes) -> tuple[np.ndarray, bytes]:
    """A block from the browser: 640 float32 samples, then a JPEG (or nothing)."""
    size = FRAME * 4
    if len(message) < size:
        raise ValueError("short block")
    return np.frombuffer(message[:size], "<f4"), message[size:]
