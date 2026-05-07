"""Face detection backed by InsightFace RetinaFace."""

from __future__ import annotations

import logging

import numpy as np
from insightface.app import FaceAnalysis
from insightface.utils.face_align import norm_crop

from .base import FaceDetector
from .exceptions import NoFaceDetectedError
from .types import DetectedFace

logger = logging.getLogger(__name__)


class InsightFaceDetector(FaceDetector):
    """Detects faces via InsightFace's RetinaFace and returns an aligned crop.

    This class uses the *detection model only* from a shared
    :class:`FaceAnalysis` instance — the recognition model is not invoked,
    keeping the detector free of embedding-related side effects.

    Args:
        app: A prepared :class:`FaceAnalysis` instance.
        min_confidence: Discard detections below this score.
    """

    def __init__(self, app: FaceAnalysis, *, min_confidence: float = 0.5) -> None:
        self._det_model = app.det_model
        self._min_confidence = min_confidence

    def detect(self, image: np.ndarray) -> DetectedFace:
        bboxes, kpss = self._det_model.detect(image, max_num=0, metric="default")

        if bboxes.shape[0] == 0:
            raise NoFaceDetectedError("No face detected in the image")

        confident = bboxes[:, 4] >= self._min_confidence
        bboxes = bboxes[confident]
        kpss = kpss[confident] if kpss is not None else None

        if bboxes.shape[0] == 0:
            raise NoFaceDetectedError(
                f"No face detected with confidence >= {self._min_confidence:.2f}"
            )

        best_idx = int(np.argmax(bboxes[:, 4]))
        bbox = bboxes[best_idx, :4]
        confidence = float(bboxes[best_idx, 4])
        landmarks = kpss[best_idx] if kpss is not None else None

        aligned_face = norm_crop(image, landmarks)

        logger.debug(
            "Detected face: confidence=%.3f  bbox=%s", confidence, bbox.tolist()
        )

        return DetectedFace(
            bbox=bbox,
            confidence=confidence,
            landmarks=landmarks,
            aligned_face=aligned_face,
        )
