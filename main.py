#!/usr/bin/env python3
"""CLI entry point for the face recognition pipeline.

Usage:
    python main.py path/to/face_a.jpg path/to/face_b.jpg
    python main.py photo1.png photo2.png --model buffalo_s --det-size 320
"""

from __future__ import annotations

import argparse
import logging
import sys

from src.config import PipelineConfig
from src.exceptions import FaceRecognitionError
from src.pipeline import FaceRecognitionPipeline


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare two face images and report a similarity score.",
    )
    parser.add_argument("image_a", help="Path to the first image")
    parser.add_argument("image_b", help="Path to the second image")

    model_group = parser.add_argument_group("model options")
    model_group.add_argument(
        "--model",
        default="buffalo_l",
        help="InsightFace model pack (default: buffalo_l)",
    )
    model_group.add_argument(
        "--det-size",
        type=int,
        default=640,
        help="Detection input resolution — square side length (default: 640)",
    )
    model_group.add_argument(
        "--min-confidence",
        type=float,
        default=0.5,
        help="Minimum face detection confidence (default: 0.5)",
    )

    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)-8s %(name)s: %(message)s",
    )

    config = PipelineConfig(
        model_pack=args.model,
        det_size=(args.det_size, args.det_size),
        min_det_confidence=args.min_confidence,
    )

    try:
        pipeline = FaceRecognitionPipeline(config=config)
        score = pipeline(args.image_a, args.image_b)
    except FaceRecognitionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Similarity score: {score:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
