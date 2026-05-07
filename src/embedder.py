"""Face embedding backed by InsightFace ArcFace."""

from __future__ import annotations

import logging

import numpy as np
from insightface.app import FaceAnalysis

from .base import FaceEmbedder

logger = logging.getLogger(__name__)


class InsightFaceEmbedder(FaceEmbedder):
    """Computes 512-d ArcFace embeddings from aligned face crops.

    Uses the *recognition model only* from a shared :class:`FaceAnalysis`
    instance.  The returned embedding is L2-normalised so that cosine
    similarity reduces to a simple dot product.

    Args:
        app: A prepared :class:`FaceAnalysis` instance whose model pack
            includes a recognition module.
    """

    def __init__(self, app: FaceAnalysis) -> None:
        rec_model = app.models.get("recognition")
        if rec_model is None:
            raise RuntimeError(
                "Recognition model not found in the InsightFace model pack. "
                "Make sure the selected pack includes a recognition module."
            )
        self._rec_model = rec_model

    @property
    def embedding_dim(self) -> int:
        return 512

    def embed(self, aligned_face: np.ndarray) -> np.ndarray:
        raw: np.ndarray = self._rec_model.get_feat(aligned_face).flatten()
        norm = np.linalg.norm(raw)
        if norm > 0:
            raw = raw / norm
        logger.debug("Embedding computed: dim=%d  norm_before=%.4f", raw.shape[0], norm)
        return raw
