"""Mouth crops for FALCON: 25 fps, grayscale, 96x96, one (T, 96, 96) uint8 array per person."""
from __future__ import annotations

import cv2
import numpy as np

from .detect import Track

CROP = 96
# Crop side divided by mouth width. FALCON's own tracker uses 2.13 (a 45 px mouth in a
# 96 px crop). In our tests it separated better than a tighter 1.6 crop.
MOUTH_SCALE = 2.13


def _smooth(values: np.ndarray, radius: int) -> np.ndarray:
    kernel = np.hanning(2 * radius + 3)[1:-1]
    padded = np.pad(values, radius, mode="edge")
    return np.convolve(padded, kernel / kernel.sum(), mode="valid")


def mouth_path(track: Track, count: int, scale: float = MOUTH_SCALE) -> tuple[np.ndarray, np.ndarray]:
    """Crop centre (count, 2) and side (count,) for every frame.

    Frames where the face was lost are interpolated between the neighbours, and held at
    the first or last known position at the ends of the clip.
    """
    known = np.array(sorted(track.faces))
    faces = [track.faces[i] for i in known]
    every = np.arange(count)
    center = np.stack([_smooth(np.interp(every, known, [f.mouth[axis] for f in faces]), 1)
                       for axis in (0, 1)], axis=1)
    # The side follows the face width, not the mouth width, so opening the mouth or
    # smiling does not zoom the crop.
    ratio = np.median([f.mouth_width / f.face_width for f in faces])
    face_width = _smooth(np.interp(every, known, [f.face_width for f in faces]), 6)
    return center, np.maximum(scale * ratio * face_width, 8)


def face_boxes(track: Track, count: int) -> np.ndarray:
    """Face box (x, y, w, h) for every frame, for the preview overlay."""
    known = np.array(sorted(track.faces))
    boxes = np.array([track.faces[i].box for i in known])
    return np.stack([np.interp(np.arange(count), known, boxes[:, k]) for k in range(4)], axis=1)


def crop_mouth(gray: np.ndarray, center: np.ndarray, side: float) -> np.ndarray:
    zoom = CROP / side
    if zoom < 1:  # average before shrinking, otherwise the lips alias
        blur = 0.5 * (1 / zoom - 1)
        if blur > 0.2:
            reach = int(side)
            x0, y0 = np.maximum(center - reach, 0).astype(int)
            gray = cv2.GaussianBlur(gray[y0:y0 + 2 * reach + 1, x0:x0 + 2 * reach + 1], (0, 0), blur)
            center = center - (x0, y0)
    offset = (CROP - 1) / 2 - zoom * np.asarray(center)
    matrix = np.array([[zoom, 0, offset[0]], [0, zoom, offset[1]]])
    return cv2.warpAffine(gray, matrix, (CROP, CROP), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def crop_mouths(frames, tracks: list[Track], count: int, progress=lambda fraction: None,
                scale: float = MOUTH_SCALE) -> list[np.ndarray]:
    paths = [mouth_path(track, count, scale) for track in tracks]
    crops = [np.empty((count, CROP, CROP), np.uint8) for _ in tracks]
    for index, frame in enumerate(frames):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for person, (center, side) in enumerate(paths):
            crops[person][index] = crop_mouth(gray, center[index], side[index])
        progress((index + 1) / count)
    return crops
