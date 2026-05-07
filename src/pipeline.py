"""Face recognition pipeline — orchestrator."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis

from .base import FaceComparator, FaceDetector, FaceEmbedder
from .comparator import CosineSimilarityComparator
from .config import PipelineConfig
from .detector import InsightFaceDetector
from .embedder import InsightFaceEmbedder
from .exceptions import ImageLoadError

logger = logging.getLogger(__name__)


class FaceRecognitionPipeline:
    """End-to-end face comparison: detect -> embed -> compare.

    Accepts two image paths and returns a cosine similarity score.
    Supports a ``__call__`` interface so it can be used like an ML model::

        pipeline = FaceRecognitionPipeline()
        score = pipeline("photo_a.jpg", "photo_b.jpg")

    Components can be overridden for testing or to swap in alternative
    backends (e.g. a different detector or metric)::

        pipeline = FaceRecognitionPipeline(
            detector=my_custom_detector,
            embedder=my_custom_embedder,
        )

    Args:
        config: Pipeline-wide settings.  Ignored for components that are
            explicitly provided.
        detector: Override the default InsightFace detector.
        embedder: Override the default InsightFace embedder.
        comparator: Override the default cosine-similarity metric.
    """

    def __init__(
        self,
        config: PipelineConfig | None = None,
        *,
        detector: FaceDetector | None = None,
        embedder: FaceEmbedder | None = None,
        comparator: FaceComparator | None = None,
    ) -> None:
        self._config = config or PipelineConfig()

        if detector is not None and embedder is not None:
            self._detector = detector
            self._embedder = embedder
        else:
            app = self._init_model()
            self._detector = detector or InsightFaceDetector(
                app, min_confidence=self._config.min_det_confidence
            )
            self._embedder = embedder or InsightFaceEmbedder(app)

        self._comparator = comparator or CosineSimilarityComparator()
        logger.info("Pipeline ready  [model_pack=%s]", self._config.model_pack)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def __call__(self, image_path_a: str | Path, image_path_b: str | Path) -> float:
        """Compare two face images and return a similarity score.

        Args:
            image_path_a: Path to the first image.
            image_path_b: Path to the second image.

        Returns:
            Cosine similarity in [-1, 1].  Scores above ~0.3 typically
            indicate the same person (exact threshold is use-case dependent).
        """
        img_a = self._load_image(image_path_a)
        img_b = self._load_image(image_path_b)

        face_a = self._detector.detect(img_a)
        face_b = self._detector.detect(img_b)
        logger.info(
            "Faces detected  [conf_a=%.3f  conf_b=%.3f]",
            face_a.confidence,
            face_b.confidence,
        )

        emb_a = self._embedder.embed(face_a.aligned_face)
        emb_b = self._embedder.embed(face_b.aligned_face)

        score = self._comparator.compare(emb_a, emb_b)
        logger.info("Similarity score: %.4f", score)
        return score

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _init_model(self) -> FaceAnalysis:
        logger.info(
            "Loading InsightFace model pack '%s' …", self._config.model_pack
        )
        app = FaceAnalysis(
            name=self._config.model_pack,
            providers=self._config.providers,
        )
        app.prepare(ctx_id=0, det_size=self._config.det_size)
        return app

    @staticmethod
    def _load_image(path: str | Path) -> np.ndarray:
        path = Path(path)
        if not path.exists():
            raise ImageLoadError(f"Image not found: {path}")
        image = cv2.imread(str(path))
        if image is None:
            raise ImageLoadError(f"Failed to decode image: {path}")
        return image
