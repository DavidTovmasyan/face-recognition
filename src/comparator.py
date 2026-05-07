"""Similarity metrics for face embeddings."""

from __future__ import annotations

import numpy as np

from .base import FaceComparator


class CosineSimilarityComparator(FaceComparator):
    """Cosine similarity between two embedding vectors.

    For L2-normalised inputs this is equivalent to the dot product and
    returns values in [-1, 1].  In practice, face embeddings from the same
    person typically score > 0.3 while different people score < 0.2.
    """

    def compare(self, embedding_a: np.ndarray, embedding_b: np.ndarray) -> float:
        norm_a = np.linalg.norm(embedding_a)
        norm_b = np.linalg.norm(embedding_b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(embedding_a, embedding_b) / (norm_a * norm_b))
