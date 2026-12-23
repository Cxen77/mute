"""Faces (YuNet), lip landmarks (MediaPipe Face Landmarker, Tasks API) and identity tracking."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import os
import queue

import cv2
import numpy as np

from .models import model_path

MAX_PEOPLE = 4
DETECT_SIDE = 960          # long side of the picture given to YuNet
MIN_PRESENCE = 0.25        # ignore faces visible in less of the clip than this
# MediaPipe indices: mouth corners and the two sides of the face
LIP_LEFT, LIP_RIGHT, FACE_LEFT, FACE_RIGHT = 61, 291, 234, 454


@dataclass
class Face:
    box: np.ndarray            # x, y, w, h in pixels
    mouth: np.ndarray          # mouth centre x, y
    mouth_width: float
    face_width: float
    from_landmarks: bool       # False: YuNet's own mouth corners were used instead

    @property
    def center(self) -> np.ndarray:
        return self.box[:2] + self.box[2:] / 2


@dataclass
class Track:
    faces: dict[int, Face] = field(default_factory=dict)   # frame index -> face

    @property
    def last(self) -> Face:
        return self.faces[next(reversed(self.faces))]   # frames are added in order


class FaceFinder:
    def __init__(self):
        from mediapipe.tasks.python import BaseOptions, vision
        self._yunet = cv2.FaceDetectorYN.create(str(model_path("face_detection_yunet_2023mar.onnx")), "",
                                                (320, 320), score_threshold=0.7, nms_threshold=0.3)
        # Loaded from bytes: MediaPipe's own file opening is unreliable with some Windows paths.
        self._landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model_path("face_landmarker.task").read_bytes()),
            running_mode=vision.RunningMode.IMAGE, num_faces=1))

    def close(self) -> None:
        self._landmarker.close()

    def find(self, frame: np.ndarray) -> list[Face]:
        height, width = frame.shape[:2]
        scale = min(1.0, DETECT_SIDE / max(height, width))
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame
        self._yunet.setInputSize((small.shape[1], small.shape[0]))
        _, rows = self._yunet.detect(small)
        return [] if rows is None else [self._measure(frame, row[:14] / scale) for row in rows]

    def _measure(self, frame: np.ndarray, row: np.ndarray) -> Face:
        box = row[:4].astype(np.float64)
        landmarks = self._landmarks(frame, box)
        if landmarks is not None:
            left, right = landmarks[LIP_LEFT], landmarks[LIP_RIGHT]
            face_width = float(np.linalg.norm(landmarks[FACE_LEFT] - landmarks[FACE_RIGHT]))
        else:
            left, right = row[10:12].astype(np.float64), row[12:14].astype(np.float64)
            face_width = float(box[2])
        return Face(box, (left + right) / 2, float(np.linalg.norm(left - right)), face_width, landmarks is not None)

    def _landmarks(self, frame: np.ndarray, box: np.ndarray) -> np.ndarray | None:
        """The 478 landmarks in frame pixels, found inside a padded crop of this one face."""
        import mediapipe as mp
        height, width = frame.shape[:2]
        center, side = box[:2] + box[2:] / 2, max(box[2:]) * 1.6
        x0, y0 = np.maximum(center - side / 2, 0).astype(int)
        x1, y1 = np.minimum(center + side / 2, (width, height)).astype(int)
        if x1 - x0 < 16 or y1 - y0 < 16:
            return None
        crop = frame[y0:y1, x0:x1]
        zoom = max(1.0, 256 / max(crop.shape[:2]))
        if zoom > 1:
            crop = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
        rgb = np.ascontiguousarray(crop[:, :, ::-1])
        result = self._landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not result.face_landmarks:
            return None
        points = np.array([(p.x, p.y) for p in result.face_landmarks[0]])
        points = points * (x1 - x0, y1 - y0) + (x0, y0)
        # Reject a neighbour's face that happened to be inside the padded crop.
        mouth = (points[LIP_LEFT] + points[LIP_RIGHT]) / 2
        inside = np.all(mouth > box[:2] - 0.1 * box[2:]) and np.all(mouth < box[:2] + 1.1 * box[2:])
        return points if inside else None


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    low, high = np.maximum(a[:2], b[:2]), np.minimum(a[:2] + a[2:], b[:2] + b[2:])
    overlap = float(np.prod(np.maximum(high - low, 0)))
    return overlap / (float(a[2] * a[3] + b[2] * b[3]) - overlap)


def match_faces(before: list[Face], now: list[Face]) -> list[tuple[int, int]]:
    """Pairs (index in before, index in now) that are the same face, judged by position and size."""
    pairs = []
    for b, old in enumerate(before):
        for n, new in enumerate(now):
            distance = float(np.linalg.norm(old.center - new.center)) / max(old.box[2], new.box[2])
            if distance < 0.8 and 0.5 < new.box[2] / old.box[2] < 2:
                pairs.append((distance - _iou(old.box, new.box), b, n))
    matched: list[tuple[int, int]] = []
    for _, b, n in sorted(pairs):
        if all(b != x and n != y for x, y in matched):
            matched.append((b, n))
    return matched


class Tracker:
    """Joins faces across frames by position. It follows places, it does not recognise people."""

    def __init__(self):
        self.tracks: list[Track] = []

    def update(self, index: int, faces: list[Face]) -> None:
        pairs = match_faces([track.last for track in self.tracks], faces)
        for t, f in pairs:
            self.tracks[t].faces[index] = faces[f]
        matched = {f for _, f in pairs}
        self.tracks += [Track({index: face}) for f, face in enumerate(faces) if f not in matched]
    def people(self, frame_count: int) -> list[Track]:
        """The most visible faces, ordered left to right by where they first appear."""
        solid = [t for t in self.tracks if len(t.faces) >= MIN_PRESENCE * frame_count]
        solid = sorted(solid, key=lambda t: -len(t.faces))[:MAX_PEOPLE]
        return sorted(solid, key=lambda t: t.faces[min(t.faces)].center[0])


def track_people(frames, frame_count: int, progress=lambda fraction: None) -> list[Track]:
    """Find faces on several threads (one FaceFinder each), then track them in frame order."""
    workers = min(4, os.cpu_count() or 1)
    finders: queue.SimpleQueue[FaceFinder] = queue.SimpleQueue()
    for _ in range(workers):
        finders.put(FaceFinder())
    tracker = Tracker()

    def find(frame: np.ndarray) -> list[Face]:
        finder = finders.get()
        try:
            return finder.find(frame)
        finally:
            finders.put(finder)

    waiting: deque = deque()   # a short queue, so only a few frames are in memory
    done = 0
    try:
        with ThreadPoolExecutor(workers) as pool:
            for frame in frames:
                waiting.append(pool.submit(find, frame))
                while len(waiting) > 2 * workers:
                    tracker.update(done, waiting.popleft().result())
                    done += 1
                    progress(done / frame_count)
            while waiting:
                tracker.update(done, waiting.popleft().result())
                done += 1
                progress(done / frame_count)
    finally:
        while not finders.empty():
            finders.get().close()
    return tracker.people(frame_count)
