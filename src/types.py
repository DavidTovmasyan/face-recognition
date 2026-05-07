"""Domain data types for the face recognition pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DetectedFace:
    """Result of face detection on a single image.

    Attributes:
        bbox: Bounding box as [x1, y1, x2, y2].
        confidence: Detection confidence score in [0, 1].
        landmarks: Facial landmarks, shape (5, 2) for standard 5-point alignment.
        aligned_face: Pre-aligned face crop (112x112 BGR uint8) ready for embedding.
    """

    bbox: np.ndarray
    confidence: float
    landmarks: np.ndarray
    aligned_face: np.ndarray
