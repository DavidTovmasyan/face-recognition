"""Pipeline configuration."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PipelineConfig:
    """Immutable configuration for the face recognition pipeline.

    Attributes:
        model_pack: InsightFace model pack name (e.g. "buffalo_l", "buffalo_s").
        det_size: Input resolution for face detection (width, height).
        providers: ONNX Runtime execution providers in priority order.
        min_det_confidence: Minimum detection confidence to accept a face.
    """

    model_pack: str = "buffalo_l"
    det_size: tuple[int, int] = (640, 640)
    providers: list[str] = field(
        default_factory=lambda: ["CPUExecutionProvider"],
    )
    min_det_confidence: float = 0.5
