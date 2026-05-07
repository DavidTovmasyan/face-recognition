# Face Recognition Pipeline

A modular, offline face recognition pipeline built on [InsightFace](https://github.com/deepinsight/insightface). Detects faces, extracts embeddings, and computes pairwise similarity scores -- all running locally with no external API calls.

---

## Overview

This project provides a clean, extensible pipeline for comparing two face images and producing a similarity score. It wraps state-of-the-art InsightFace models behind well-defined abstractions, making it straightforward to use from the command line or as a Python library.

The pipeline executes four stages in sequence:

1. **Detect** -- Locate faces in each input image using RetinaFace and select the highest-confidence detection.
2. **Align** -- Warp the detected face region into a normalized 112x112 crop using 5-point landmark alignment.
3. **Embed** -- Feed the aligned crop through ArcFace to produce a 512-dimensional, L2-normalized embedding vector.
4. **Compare** -- Compute cosine similarity between the two embedding vectors to produce a final score.

All inference runs on-device via ONNX Runtime. No data leaves the machine.

---

## Architecture

### Pipeline Flow

```
 image_a.jpg ──┐                                          ┌── embedding_a ──┐
               ├──> Detector ──> Aligner ──> Embedder ──> │                 ├──> Comparator ──> score
 image_b.jpg ──┘     (RetinaFace)  (norm_crop) (ArcFace)  └── embedding_b ──┘    (cosine sim)
```

### Source File Map

| File | Role |
|------|------|
| `main.py` | CLI entry point. Parses arguments, builds `PipelineConfig`, runs the pipeline, and prints the similarity score. |
| `src/__init__.py` | Package docstring. |
| `src/config.py` | `PipelineConfig` frozen dataclass holding model pack name, detection resolution, ONNX providers, and confidence threshold. |
| `src/types.py` | `DetectedFace` frozen dataclass carrying bounding box, confidence, landmarks, and the aligned face crop. |
| `src/exceptions.py` | Custom exception hierarchy: `FaceRecognitionError`, `ImageLoadError`, `NoFaceDetectedError`. |
| `src/base.py` | Abstract base classes (`FaceDetector`, `FaceEmbedder`, `FaceComparator`) defining the component contracts. |
| `src/detector.py` | `InsightFaceDetector` -- concrete detector backed by the RetinaFace model from an InsightFace model pack. |
| `src/embedder.py` | `InsightFaceEmbedder` -- concrete embedder backed by the ArcFace recognition model. |
| `src/comparator.py` | `CosineSimilarityComparator` -- concrete comparator that computes cosine similarity between two embeddings. |
| `src/pipeline.py` | `FaceRecognitionPipeline` -- orchestrator that wires components together, loads images, and exposes a callable interface. |

### Design Patterns

**ABC-based component contracts.** Each pipeline stage (detection, embedding, comparison) is defined by an abstract base class in `src/base.py`. Concrete implementations inherit from these ABCs and fulfill a single, well-scoped responsibility. This enforces a consistent interface across implementations and makes the pipeline testable with mocks.

**Dependency injection.** The `FaceRecognitionPipeline` constructor accepts optional `detector`, `embedder`, and `comparator` arguments. When provided, these override the default InsightFace-backed implementations. When omitted, the pipeline constructs defaults from `PipelineConfig`. This pattern allows swapping any stage without modifying pipeline logic.

**Shared model initialization.** When using default components, the pipeline creates a single `FaceAnalysis` instance and passes it to both the detector and embedder. This avoids loading the model pack twice and keeps memory usage predictable.

---

## Models and Accuracy

### The `buffalo_l` Model Pack

The default model pack, `buffalo_l`, is part of InsightFace's pre-trained model zoo. It bundles several ONNX models optimized for different face analysis tasks. The two models relevant to this pipeline are:

| Model | Architecture | Task | Details |
|-------|-------------|------|---------|
| `det_10g` | RetinaFace | Face detection | Single-stage anchor-based detector. Returns bounding boxes, confidence scores, and 5-point facial landmarks (left eye, right eye, nose tip, left mouth corner, right mouth corner). ~10M parameters. |
| `w600k_r50` | ArcFace (ResNet-50) | Face recognition | Trained on a cleaned 600K-identity dataset. Produces a 512-dimensional embedding vector per face. ~65M parameters. |

The pack also includes models for gender/age estimation and 2D/3D landmark prediction, but this pipeline does not use them.

### Embeddings

Each aligned face crop is mapped to a **512-dimensional float32 vector**. The embedder explicitly **L2-normalizes** the output so that every embedding lies on the unit hypersphere. This normalization means cosine similarity between two embeddings reduces to a simple dot product.

### Why Cosine Similarity

ArcFace is trained with **Additive Angular Margin Loss**, which optimizes the angular separation between identity classes on a hypersphere. Because the training objective operates in angular space, cosine similarity (which measures the cosine of the angle between two vectors) is the natural metric for comparing ArcFace embeddings. Euclidean distance works as well on L2-normalized vectors, but cosine similarity maps directly to the geometry the model was trained to optimize.

### Benchmark Accuracy

The `buffalo_l` ArcFace model achieves **99.59% accuracy** on the Labeled Faces in the Wild (LFW) benchmark, a standard evaluation dataset for face verification containing 13,233 images of 5,749 identities.

### Model Download

Models are downloaded automatically on the first run via InsightFace's model management. The `buffalo_l` pack is approximately **300 MB**. Models are cached in `~/.insightface/models/` and reused on subsequent runs.

### Alternative Model Packs

InsightFace provides lighter alternatives for resource-constrained environments:

| Pack | Detection Model | Recognition Model | Trade-off |
|------|----------------|-------------------|-----------|
| `buffalo_l` | `det_10g` | `w600k_r50` | Highest accuracy, larger footprint |
| `buffalo_s` | `det_500m` | `w600k_mbf` | Smaller and faster; uses MobileFaceNet for recognition |
| `buffalo_sc` | `det_500m` | `w600k_mbf` | Same as `buffalo_s` but with only detection + recognition |

Pass the pack name via `--model` on the CLI or the `model_pack` field in `PipelineConfig`.

---

## Installation

### Prerequisites

- Python 3.10 or later
- pip

### Steps

```bash
# Clone the repository
git clone <repository-url>
cd face-recognition

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate    # Linux / macOS
# .venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

On the first run, InsightFace will download the model pack (~300 MB for `buffalo_l`) to `~/.insightface/models/`. Subsequent runs use the cached models.

> **Note:** If you have a CUDA-capable GPU and the `onnxruntime-gpu` package installed, you can configure ONNX Runtime to use GPU acceleration by setting `providers=["CUDAExecutionProvider", "CPUExecutionProvider"]` in `PipelineConfig`.

---

## Usage

### Basic Comparison

```bash
python main.py path/to/face_a.jpg path/to/face_b.jpg
```

Output:

```
Similarity score: 0.6834
```

### All CLI Flags

```
usage: main.py [-h] [--model MODEL] [--det-size DET_SIZE]
               [--min-confidence MIN_CONFIDENCE] [-v] image_a image_b
```

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `image_a` | positional | required | Path to the first image |
| `image_b` | positional | required | Path to the second image |
| `--model` | string | `buffalo_l` | InsightFace model pack name |
| `--det-size` | int | `640` | Detection input resolution (square side length in pixels) |
| `--min-confidence` | float | `0.5` | Minimum face detection confidence; detections below this score are discarded |
| `-v` / `--verbose` | flag | off | Enable debug-level logging |

### Examples

**Same person, high score:**

```bash
python main.py photos/alice_1.jpg photos/alice_2.jpg
# Similarity score: 0.7121
```

**Different people, low score:**

```bash
python main.py photos/alice_1.jpg photos/bob_1.jpg
# Similarity score: 0.0342
```

**Using a lighter model pack:**

```bash
python main.py photos/alice_1.jpg photos/alice_2.jpg --model buffalo_s
# Similarity score: 0.6897
```

**Lower detection resolution for faster inference:**

```bash
python main.py photos/alice_1.jpg photos/alice_2.jpg --det-size 320
```

**Verbose output for debugging:**

```bash
python main.py photos/alice_1.jpg photos/alice_2.jpg -v
# DEBUG    src.pipeline: Loading InsightFace model pack 'buffalo_l' …
# INFO     src.pipeline: Pipeline ready  [model_pack=buffalo_l]
# DEBUG    src.detector: Detected face: confidence=0.998  bbox=[112.5, 87.3, 401.2, 445.6]
# DEBUG    src.embedder: Embedding computed: dim=512  norm_before=22.1437
# ...
# INFO     src.pipeline: Similarity score: 0.7121
# Similarity score: 0.7121
```

---

## Python API

### Basic Usage

```python
from src.pipeline import FaceRecognitionPipeline

pipeline = FaceRecognitionPipeline()
score = pipeline("photo_a.jpg", "photo_b.jpg")
print(f"Similarity: {score:.4f}")
```

### Custom Configuration

```python
from src.config import PipelineConfig
from src.pipeline import FaceRecognitionPipeline

config = PipelineConfig(
    model_pack="buffalo_s",
    det_size=(320, 320),
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    min_det_confidence=0.7,
)

pipeline = FaceRecognitionPipeline(config=config)
score = pipeline("photo_a.jpg", "photo_b.jpg")
```

### Dependency Injection with Custom Components

You can replace any pipeline stage by passing a custom component that implements the corresponding ABC.

```python
import numpy as np
from src.base import FaceComparator
from src.pipeline import FaceRecognitionPipeline


class EuclideanDistanceComparator(FaceComparator):
    """Compare faces using Euclidean distance, converted to a similarity score."""

    def compare(self, embedding_a: np.ndarray, embedding_b: np.ndarray) -> float:
        distance = float(np.linalg.norm(embedding_a - embedding_b))
        # Convert distance to a similarity score in [0, 1].
        # For L2-normalized vectors, max distance is 2.0.
        return 1.0 - (distance / 2.0)


pipeline = FaceRecognitionPipeline(comparator=EuclideanDistanceComparator())
score = pipeline("photo_a.jpg", "photo_b.jpg")
```

You can also inject a custom detector or embedder. When both `detector` and `embedder` are provided, the pipeline skips model initialization entirely, which is useful for testing or for wrapping a non-InsightFace backend:

```python
from src.base import FaceDetector, FaceEmbedder
from src.pipeline import FaceRecognitionPipeline


class MyCustomDetector(FaceDetector):
    def detect(self, image):
        ...  # Your detection logic here


class MyCustomEmbedder(FaceEmbedder):
    @property
    def embedding_dim(self) -> int:
        return 128

    def embed(self, aligned_face):
        ...  # Your embedding logic here


pipeline = FaceRecognitionPipeline(
    detector=MyCustomDetector(),
    embedder=MyCustomEmbedder(),
)
```

---

## Configuration

All configuration is managed through the `PipelineConfig` frozen dataclass.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `model_pack` | `str` | `"buffalo_l"` | Name of the InsightFace model pack to load. Determines which detection and recognition models are used. |
| `det_size` | `tuple[int, int]` | `(640, 640)` | Input resolution for face detection (width, height). Larger values improve detection of small faces at the cost of speed. |
| `providers` | `list[str]` | `["CPUExecutionProvider"]` | ONNX Runtime execution providers in priority order. Add `"CUDAExecutionProvider"` for GPU acceleration. |
| `min_det_confidence` | `float` | `0.5` | Minimum detection confidence in [0, 1]. Faces scoring below this threshold are discarded. |

The dataclass is frozen (immutable). Create a new instance for each configuration variant.

---

## Project Structure

```
face-recognition/
├── main.py                 # CLI entry point
├── requirements.txt        # pip dependencies
├── README.md               # This file
└── src/
    ├── __init__.py          # Package docstring
    ├── config.py            # PipelineConfig dataclass
    ├── types.py             # DetectedFace dataclass
    ├── exceptions.py        # FaceRecognitionError hierarchy
    ├── base.py              # Abstract base classes (FaceDetector, FaceEmbedder, FaceComparator)
    ├── detector.py          # InsightFaceDetector (RetinaFace)
    ├── embedder.py          # InsightFaceEmbedder (ArcFace)
    ├── comparator.py        # CosineSimilarityComparator
    └── pipeline.py          # FaceRecognitionPipeline orchestrator
```

---

## Extending the Pipeline

To add a new component, implement the corresponding abstract base class from `src/base.py` and inject it into the pipeline constructor.

### Abstract Method Signatures

**`FaceDetector`** -- Locate and align a face in an image.

```python
class FaceDetector(ABC):
    @abstractmethod
    def detect(self, image: np.ndarray) -> DetectedFace:
        """Find the most prominent face in a BGR uint8 image.

        Returns a DetectedFace with bbox, confidence, landmarks, and aligned_face.
        Raises NoFaceDetectedError if no face passes the confidence threshold.
        """
```

**`FaceEmbedder`** -- Produce a fixed-length embedding from an aligned crop.

```python
class FaceEmbedder(ABC):
    @abstractmethod
    def embed(self, aligned_face: np.ndarray) -> np.ndarray:
        """Compute an L2-normalised embedding for a 112x112 BGR uint8 face crop.

        Returns a 1-D float32 vector with unit norm.
        """

    @property
    @abstractmethod
    def embedding_dim(self) -> int:
        """Dimensionality of the embedding vector."""
```

**`FaceComparator`** -- Score the similarity between two embeddings.

```python
class FaceComparator(ABC):
    @abstractmethod
    def compare(self, embedding_a: np.ndarray, embedding_b: np.ndarray) -> float:
        """Return a similarity score for two embeddings.

        Higher values indicate more similar faces.
        """
```

### Wiring a Custom Component

```python
from src.pipeline import FaceRecognitionPipeline

pipeline = FaceRecognitionPipeline(
    detector=MyDetector(),      # replaces InsightFaceDetector
    embedder=MyEmbedder(),      # replaces InsightFaceEmbedder
    comparator=MyComparator(),  # replaces CosineSimilarityComparator
)
```

When you supply both a custom `detector` and `embedder`, the pipeline will not initialize InsightFace at all, avoiding unnecessary model downloads and memory usage.

---

## Interpreting Scores

Cosine similarity ranges from -1 to +1. In practice, ArcFace embeddings of real faces always land in the positive range.

### Quick reference

| Score | Meaning |
|-------|---------|
| **> 0.4** | Same person (high confidence) |
| **0.3 -- 0.4** | Same person (likely, but conditions vary -- lighting, angle, age) |
| **0.2 -- 0.3** | Uncertain -- worth a manual look |
| **< 0.2** | Different people |

### Choosing a yes/no threshold

InsightFace does not ship a verification threshold -- that choice depends on your application. The [DeepFace](https://github.com/serengil/deepface) library defaults to **0.32** for ArcFace, which corresponds to roughly FAR = 1e-4 (one false accept per 10,000 impostor attempts). This is a solid starting point for general-purpose verification.

Thresholds at standard operating points for `buffalo_l` (`w600k_r50`):

| FAR | Threshold | When to use |
|-----|-----------|-------------|
| 1e-3 | ~0.25 -- 0.30 | Photo clustering, lenient matching |
| **1e-4** | **~0.32 -- 0.38** | **General verification (recommended default)** |
| 1e-5 | ~0.40 -- 0.45 | Security-sensitive access control |
| 1e-6 | ~0.50+ | High security (expect 5--8% false rejections) |

**FAR** = False Accept Rate (impostors let in). **FRR** = False Reject Rate (real users locked out). Raising the threshold lowers FAR but raises FRR, and vice versa.

If this goes into production, calibrate the threshold on a dataset that matches your real conditions (camera, lighting, demographics).

---

## Requirements

- **Python 3.10+**

| Package | Version | Purpose |
|---------|---------|---------|
| `insightface` | >= 0.7.3 | Pre-trained face detection (RetinaFace) and recognition (ArcFace) models, face alignment utilities |
| `onnxruntime` | >= 1.16.0 | ONNX model inference runtime; executes the neural network models on CPU (or GPU with `onnxruntime-gpu`) |
| `opencv-python` | >= 4.8.0 | Image loading (`cv2.imread`), color space handling, and general image manipulation |
| `numpy` | >= 1.24.0 | Array operations for embeddings, bounding boxes, and linear algebra (dot products, norms) |

---

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.
