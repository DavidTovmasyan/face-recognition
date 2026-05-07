"""Abstract interfaces for pipeline components.

Each component has a single responsibility and can be swapped independently
via constructor injection in :class:`~src.pipeline.FaceRecognitionPipeline`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .types import DetectedFace


class FaceDetector(ABC):
    """Detects and aligns a single face from an image."""

    @abstractmethod
    def detect(self, image: np.ndarray) -> DetectedFace:
        """Find the most prominent face in *image*.

        Args:
            image: BGR uint8 array as returned by ``cv2.imread``.

        Returns:
            A :class:`DetectedFace` with an aligned crop ready for embedding.

        Raises:
            NoFaceDetectedError: If no face passes the confidence threshold.
        """


class FaceEmbedder(ABC):
    """Produces a fixed-length embedding vector from an aligned face crop."""

    @abstractmethod
    def embed(self, aligned_face: np.ndarray) -> np.ndarray:
        """Compute an L2-normalised embedding for *aligned_face*.

        Args:
            aligned_face: Pre-aligned face crop (e.g. 112x112 BGR uint8).

        Returns:
            1-D float32 embedding vector (unit norm).
        """

    @property
    @abstractmethod
    def embedding_dim(self) -> int:
        """Dimensionality of the embedding vector."""


class FaceComparator(ABC):
    """Compares two face embeddings and returns a similarity score."""

    @abstractmethod
    def compare(self, embedding_a: np.ndarray, embedding_b: np.ndarray) -> float:
        """Return a similarity score for two embeddings.

        Higher values indicate more similar faces.  The concrete range depends
        on the metric (e.g. [-1, 1] for cosine similarity).
        """
