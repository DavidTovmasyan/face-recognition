"""Custom exceptions for the face recognition pipeline."""


class FaceRecognitionError(Exception):
    """Base exception for all pipeline errors."""


class ImageLoadError(FaceRecognitionError):
    """Raised when an image cannot be loaded or is invalid."""


class NoFaceDetectedError(FaceRecognitionError):
    """Raised when no face meets the detection threshold in an image."""
