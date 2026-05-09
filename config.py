"""
config.py
=========
Central configuration for the entire ASL_CNN project.
All tuneable parameters live here — no magic numbers anywhere else.

Location: ASL_CNN/config.py
"""

import os
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Tuple, List


# ---------------------------------------------------------------------------
# Project root — always resolved relative to this file so the project
# works regardless of where it is cloned or the current working directory.
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).parent.resolve()


# ===========================================================================
# Camera configuration
# ===========================================================================
@dataclass
class CameraConfig:
    """OpenCV webcam settings."""

    # Device index (0 = default webcam, 1 = external, etc.)
    index: int = 0

    # Resolution — 1280×720 gives enough detail for hand crops
    width: int = 1280
    height: int = 720

    # Target FPS fed to VideoCapture (actual rate may differ by hardware)
    fps: int = 30

    # Backend hint — cv2.CAP_DSHOW is faster on Windows; CAP_ANY on Linux/Mac
    # Set to -1 to let OpenCV auto-select
    backend: int = -1


# ===========================================================================
# MediaPipe configuration
# ===========================================================================
@dataclass
class MediaPipeConfig:
    """Parameters passed directly to mediapipe.solutions.hands.Hands()."""

    # Only track one hand to keep predictions unambiguous
    max_num_hands: int = 1

    # Minimum probability for the initial detection to be accepted
    min_detection_confidence: float = 0.80

    # Minimum probability to consider the hand still being tracked frame-to-frame
    min_tracking_confidence: float = 0.75

    # 0 = Lite (fast), 1 = Full (accurate). Use 1 for dataset collection.
    model_complexity: int = 1

    # Run in static-image mode (False = video stream, True = per-frame detection)
    static_image_mode: bool = False


# ===========================================================================
# Image processing / crop configuration
# ===========================================================================
@dataclass
class ImageConfig:
    """Hand crop, resize and normalisation parameters."""

    # Final size (H, W) saved to disk and fed to the CNN
    crop_size: Tuple[int, int] = (224, 224)

    # Fractional padding added around the tight landmark bounding box.
    # 0.25 = 25% of the bbox width/height added on each side.
    bbox_padding: float = 0.25

    # Save images as JPEG to save disk space (use PNG for lossless)
    save_format: str = "jpg"

    # JPEG quality 0-100
    jpeg_quality: int = 95

    # Apply CLAHE (Contrast Limited Adaptive Histogram Equalisation)
    # to normalise lighting variation across sessions
    apply_clahe: bool = True

    # CLAHE clip limit (higher = more contrast enhancement)
    clahe_clip_limit: float = 2.0

    # CLAHE tile grid size
    clahe_tile_grid: Tuple[int, int] = (8, 8)

    # Normalise pixel values to [0, 1] before saving
    # (only relevant if you save as numpy arrays, not images)
    normalize_pixels: bool = False


# ===========================================================================
# Data collection / quality-gate configuration
# ===========================================================================
@dataclass
class CollectionConfig:
    """Controls auto-save rate, quality gates, and per-class limits."""

    # Milliseconds between automatic frame saves (300 ms ≈ 3 saves/second)
    save_interval_ms: int = 300

    # Maximum images saved per class label before collection stops
    max_images_per_class: int = 1000

    # ---- Blur detection ----
    # Laplacian variance below this value = blurry frame → skip
    blur_threshold: float = 80.0

    # ---- Stability detection ----
    # Number of consecutive frames the hand must stay in roughly the same
    # position before a frame is considered "stable" and eligible to save.
    stability_window: int = 8

    # Maximum pixel distance the bounding-box centroid may move between
    # frames and still be counted as stable.
    stability_px_threshold: float = 18.0

    # ---- Duplicate detection ----
    # We compute a lightweight perceptual hash (8×8 mean hash) of every
    # candidate crop and compare it to the previous saved crop.
    # Frames whose Hamming distance is below this value are dropped as duplicates.
    # Lower value = stricter (fewer saves); higher = more permissive.
    duplicate_hamming_threshold: int = 10

    # ---- Confidence ----
    # Minimum MediaPipe detection confidence to accept a hand in a frame
    # (separate from MediaPipeConfig because this is a runtime filter)
    min_confidence: float = 0.80


# ===========================================================================
# Display / overlay configuration
# ===========================================================================
@dataclass
class DisplayConfig:
    """OpenCV window and drawing parameters."""

    window_main: str = "ASL Data Collector  [S=Start  P=Pause  Q=Quit]"
    window_crop: str = "Hand Crop Preview"

    # Overlay text
    font_scale: float = 0.70
    font_thickness: int = 2

    # Colours (BGR)
    colour_bbox: Tuple[int, int, int] = (0, 255, 0)        # green box
    colour_landmark: Tuple[int, int, int] = (255, 0, 0)     # blue dots
    colour_connection: Tuple[int, int, int] = (0, 165, 255) # orange lines
    colour_text: Tuple[int, int, int] = (255, 255, 255)     # white text
    colour_status_bg: Tuple[int, int, int] = (30, 30, 30)   # dark status bar
    colour_saving: Tuple[int, int, int] = (0, 255, 0)       # green = capturing
    colour_paused: Tuple[int, int, int] = (0, 165, 255)     # orange = paused
    colour_idle: Tuple[int, int, int] = (0, 0, 255)         # red = idle

    # Status bar height in pixels at bottom of frame
    status_bar_height: int = 60

    # Crop preview window size
    preview_size: Tuple[int, int] = (300, 300)


# ===========================================================================
# Paths configuration
# ===========================================================================
@dataclass
class PathConfig:
    """All filesystem paths used by the project."""

    root: Path = PROJECT_ROOT

    @property
    def dataset_dir(self) -> Path:
        return self.root / "dataset"

    @property
    def raw_dir(self) -> Path:
        return self.dataset_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.dataset_dir / "processed"

    @property
    def augmented_dir(self) -> Path:
        return self.dataset_dir / "augmented"

    @property
    def splits_dir(self) -> Path:
        return self.dataset_dir / "splits"

    @property
    def saved_models_dir(self) -> Path:
        return self.root / "saved_models"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def capture_log(self) -> Path:
        return self.logs_dir / "capture.log"

    @property
    def training_log(self) -> Path:
        return self.logs_dir / "training.log"

    def raw_class_dir(self, label: str) -> Path:
        """Return the save path for a specific label, e.g. dataset/raw/A/"""
        return self.raw_dir / label.upper()

    def ensure_all_dirs(self) -> None:
        """Create every project directory that does not yet exist."""
        dirs = [
            self.dataset_dir,
            self.raw_dir,
            self.processed_dir,
            self.augmented_dir,
            self.splits_dir / "train",
            self.splits_dir / "val",
            self.splits_dir / "test",
            self.saved_models_dir,
            self.logs_dir,
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)


# ===========================================================================
# Labels configuration
# ===========================================================================
@dataclass
class LabelConfig:
    """All class labels the system recognises."""

    # A-Z plus three special classes
    classes: List[str] = field(default_factory=lambda: [
        *[chr(c) for c in range(ord('A'), ord('Z') + 1)],  # A … Z
        "SPACE",
        "DELETE",
        "NOTHING",
    ])

    # Keyboard shortcuts → label name
    # Single chars A-Z are handled dynamically; the map below handles specials.
    special_key_map: dict = field(default_factory=lambda: {
        32:  "SPACE",       # SPACE bar
        8:   "DELETE",      # Backspace
        110: "NOTHING",     # n
        78:  "NOTHING",     # N
    })

    def label_count(self) -> int:
        return len(self.classes)


# ===========================================================================
# Logging setup — call setup_logging() once at startup
# ===========================================================================
def setup_logging(log_path: Path, level: int = logging.DEBUG) -> logging.Logger:
    """
    Configure root logger with:
      - rotating file handler  → logs/capture.log
      - coloured stream handler → terminal

    Returns the named 'asl_cnn' logger used across all modules.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # File handler — keeps last 5 MB × 3 backup files
    from logging.handlers import RotatingFileHandler
    file_handler = RotatingFileHandler(
        filename=log_path,
        maxBytes=5 * 1024 * 1024,  # 5 MB
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    logger = logging.getLogger("asl_cnn")
    logger.setLevel(level)

    # Avoid adding duplicate handlers if called multiple times
    if not logger.handlers:
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

    return logger


# ===========================================================================
# Master config object — import this in every module
# ===========================================================================
@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    mediapipe: MediaPipeConfig = field(default_factory=MediaPipeConfig)
    image: ImageConfig = field(default_factory=ImageConfig)
    collection: CollectionConfig = field(default_factory=CollectionConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)
    paths: PathConfig = field(default_factory=PathConfig)
    labels: LabelConfig = field(default_factory=LabelConfig)


# Singleton — import `cfg` anywhere in the project
cfg: AppConfig = AppConfig()


# ---------------------------------------------------------------------------
# Quick validation on import
# ---------------------------------------------------------------------------
def _validate_config() -> None:
    assert cfg.image.crop_size[0] > 0 and cfg.image.crop_size[1] > 0, \
        "crop_size must be positive integers"
    assert 0.0 < cfg.mediapipe.min_detection_confidence <= 1.0, \
        "min_detection_confidence must be in (0, 1]"
    assert cfg.collection.save_interval_ms >= 50, \
        "save_interval_ms too low — minimum 50 ms"
    assert cfg.collection.max_images_per_class > 0, \
        "max_images_per_class must be positive"


_validate_config()