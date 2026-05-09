"""
capture/hand_detector.py
========================
MediaPipe-based hand detector with:
  - Landmark extraction and drawing
  - Dynamic bounding box from landmark convex hull
  - Configurable padding
  - Hand crop + resize to CNN input size
  - CLAHE lighting normalisation
  - Laplacian blur detection
  - Centroid-based stability tracking
  - Perceptual hash for duplicate detection

Location: ASL_CNN/capture/hand_detector.py
"""

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

# Import central config — works because config.py is at project root
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import cfg

logger = logging.getLogger("asl_cnn.hand_detector")


# ---------------------------------------------------------------------------
# Data container returned for every processed frame
# ---------------------------------------------------------------------------
@dataclass
class HandResult:
    """
    All information extracted from a single frame by HandDetector.process().

    Attributes
    ----------
    hand_detected   : True when MediaPipe found a hand above confidence threshold
    confidence      : The normalised landmark score (0–1) or 0.0 if no hand
    crop            : Cropped, resized, optionally CLAHE-normalised hand image (BGR)
                      Shape: (H, W, 3) matching cfg.image.crop_size
    crop_raw        : Cropped hand before CLAHE (useful for visualisation)
    bbox            : (x1, y1, x2, y2) padded bounding box in original frame coords
    landmarks_px    : List of (x, y) pixel coords for all 21 landmarks
    annotated_frame : Original frame with landmarks + bbox drawn on it
    is_blurry       : True when Laplacian variance < blur_threshold
    blur_score      : Raw Laplacian variance of the crop
    is_stable       : True when centroid has been stable for stability_window frames
    stability_score : Mean centroid displacement over the stability window (px)
    """
    hand_detected: bool = False
    confidence: float = 0.0
    crop: Optional[np.ndarray] = None
    crop_raw: Optional[np.ndarray] = None
    bbox: Optional[Tuple[int, int, int, int]] = None
    landmarks_px: list = field(default_factory=list)
    annotated_frame: Optional[np.ndarray] = None
    is_blurry: bool = True
    blur_score: float = 0.0
    is_stable: bool = False
    stability_score: float = 0.0


class HandDetector:
    """
    Wraps mediapipe.solutions.hands with quality-gate logic needed for
    clean dataset collection.

    Usage
    -----
    detector = HandDetector()
    result   = detector.process(bgr_frame)
    if result.hand_detected and not result.is_blurry and result.is_stable:
        # safe to save result.crop
    detector.release()
    """

    def __init__(self) -> None:
        self._mp_hands = mp.solutions.hands
        self._mp_draw  = mp.solutions.drawing_utils
        self._mp_styles = mp.solutions.drawing_styles

        # Initialise MediaPipe Hands with values from config
        self._hands = self._mp_hands.Hands(
            static_image_mode=cfg.mediapipe.static_image_mode,
            max_num_hands=cfg.mediapipe.max_num_hands,
            model_complexity=cfg.mediapipe.model_complexity,
            min_detection_confidence=cfg.mediapipe.min_detection_confidence,
            min_tracking_confidence=cfg.mediapipe.min_tracking_confidence,
        )

        # CLAHE engine (created once, reused per frame)
        self._clahe = cv2.createCLAHE(
            clipLimit=cfg.image.clahe_clip_limit,
            tileGridSize=cfg.image.clahe_tile_grid,
        )

        # Centroid history for stability detection
        # Stores (cx, cy) for the last `stability_window` frames
        self._centroid_history: Deque[Tuple[float, float]] = deque(
            maxlen=cfg.collection.stability_window
        )

        # Last saved perceptual hash (used for duplicate detection across frames)
        self._last_phash: Optional[np.ndarray] = None

        logger.info(
            "HandDetector initialised | complexity=%d | det_conf=%.2f | track_conf=%.2f",
            cfg.mediapipe.model_complexity,
            cfg.mediapipe.min_detection_confidence,
            cfg.mediapipe.min_tracking_confidence,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(self, bgr_frame: np.ndarray) -> HandResult:
        """
        Run the full detection + extraction pipeline on one BGR frame.

        Steps:
          1. Convert BGR → RGB for MediaPipe
          2. Run MediaPipe Hands inference
          3. If hand detected and confidence ok:
             a. Extract pixel landmarks
             b. Compute padded bounding box
             c. Crop & resize
             d. CLAHE normalise
             e. Blur detection
             f. Stability detection
          4. Draw landmarks + bbox on a copy of the frame
          5. Return HandResult

        Parameters
        ----------
        bgr_frame : np.ndarray
            Raw BGR frame from OpenCV VideoCapture.

        Returns
        -------
        HandResult
        """
        if bgr_frame is None or bgr_frame.size == 0:
            logger.warning("process() received empty frame — skipping")
            return HandResult()

        result = HandResult()
        h, w = bgr_frame.shape[:2]

        # Work on a copy so the caller's frame is never mutated
        annotated = bgr_frame.copy()

        # --- MediaPipe inference (requires RGB) ---
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False          # small speed gain
        mp_result = self._hands.process(rgb)
        rgb.flags.writeable = True

        result.annotated_frame = annotated

        if not mp_result.multi_hand_landmarks:
            # No hand found — reset centroid history so stability resets
            self._centroid_history.clear()
            return result

        # Use only the first detected hand
        hand_landmarks = mp_result.multi_hand_landmarks[0]

        # Extract confidence from handedness classifier (0–1 score)
        confidence = 0.0
        if mp_result.multi_handedness:
            confidence = mp_result.multi_handedness[0].classification[0].score
        result.confidence = confidence

        # Apply confidence threshold filter
        if confidence < cfg.collection.min_confidence:
            logger.debug("Frame skipped — confidence %.3f < threshold %.3f",
                         confidence, cfg.collection.min_confidence)
            self._centroid_history.clear()
            return result

        result.hand_detected = True

        # --- Extract landmark pixel coordinates ---
        landmarks_px = self._extract_landmarks_px(hand_landmarks, w, h)
        result.landmarks_px = landmarks_px

        # --- Compute padded bounding box ---
        bbox = self._compute_bbox(landmarks_px, w, h, cfg.image.bbox_padding)
        result.bbox = bbox
        x1, y1, x2, y2 = bbox

        # --- Draw landmarks and bbox on annotated frame ---
        self._draw_landmarks(annotated, hand_landmarks, w, h)
        self._draw_bbox(annotated, bbox)
        result.annotated_frame = annotated

        # --- Crop hand region ---
        crop_raw = bgr_frame[y1:y2, x1:x2]
        if crop_raw.size == 0:
            logger.warning("Computed crop is empty — bbox may be degenerate")
            return result

        crop_raw = cv2.resize(
            crop_raw,
            (cfg.image.crop_size[1], cfg.image.crop_size[0]),
            interpolation=cv2.INTER_AREA,
        )
        result.crop_raw = crop_raw.copy()

        # --- CLAHE normalisation ---
        if cfg.image.apply_clahe:
            crop = self._apply_clahe(crop_raw)
        else:
            crop = crop_raw.copy()
        result.crop = crop

        # --- Blur detection ---
        blur_score = self._compute_blur_score(crop)
        result.blur_score = blur_score
        result.is_blurry = blur_score < cfg.collection.blur_threshold

        # --- Stability detection ---
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        self._centroid_history.append((cx, cy))

        stability_score, is_stable = self._check_stability()
        result.stability_score = stability_score
        result.is_stable = is_stable

        return result

    def is_duplicate(self, crop: np.ndarray) -> bool:
        """
        Check whether `crop` is too similar to the last saved frame using
        a mean perceptual hash (8×8 block average).

        Returns True when the Hamming distance < cfg.collection.duplicate_hamming_threshold
        (meaning the frames are near-identical and should NOT be saved again).
        """
        phash = self._compute_phash(crop)

        if self._last_phash is None:
            return False

        hamming = int(np.count_nonzero(phash != self._last_phash))
        is_dup = hamming < cfg.collection.duplicate_hamming_threshold

        if is_dup:
            logger.debug("Duplicate frame detected — Hamming dist %d < threshold %d",
                         hamming, cfg.collection.duplicate_hamming_threshold)
        return is_dup

    def register_saved(self, crop: np.ndarray) -> None:
        """Call this immediately after a frame is successfully saved to disk
        so the next call to is_duplicate() compares against it."""
        self._last_phash = self._compute_phash(crop)

    def reset_duplicate_state(self) -> None:
        """Reset stored hash — call when switching label so the first frame
        of the new class is never incorrectly flagged as duplicate."""
        self._last_phash = None
        logger.debug("Duplicate state reset")

    def reset_stability(self) -> None:
        """Clear centroid history — call when capture is paused/resumed
        to avoid false stability readings from stale history."""
        self._centroid_history.clear()
        logger.debug("Stability history cleared")

    def release(self) -> None:
        """Release MediaPipe resources. Always call on shutdown."""
        self._hands.close()
        logger.info("HandDetector released")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _extract_landmarks_px(
        self,
        hand_landmarks,
        frame_w: int,
        frame_h: int,
    ) -> list:
        """Convert normalised MediaPipe landmarks to absolute pixel coordinates."""
        return [
            (int(lm.x * frame_w), int(lm.y * frame_h))
            for lm in hand_landmarks.landmark
        ]

    def _compute_bbox(
        self,
        landmarks_px: list,
        frame_w: int,
        frame_h: int,
        padding: float,
    ) -> Tuple[int, int, int, int]:
        """
        Compute a padded axis-aligned bounding box from landmark pixel positions.

        1. Find min/max x and y across all 21 landmarks.
        2. Add `padding` fraction of box size on each side.
        3. Clamp to frame boundaries.

        Returns (x1, y1, x2, y2).
        """
        xs = [p[0] for p in landmarks_px]
        ys = [p[1] for p in landmarks_px]

        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)

        bw = xmax - xmin  # tight bbox width
        bh = ymax - ymin  # tight bbox height

        pad_x = int(bw * padding)
        pad_y = int(bh * padding)

        x1 = max(0, xmin - pad_x)
        y1 = max(0, ymin - pad_y)
        x2 = min(frame_w, xmax + pad_x)
        y2 = min(frame_h, ymax + pad_y)

        # Guard against degenerate box
        if x2 <= x1:
            x2 = min(frame_w, x1 + 1)
        if y2 <= y1:
            y2 = min(frame_h, y1 + 1)

        return x1, y1, x2, y2

    def _draw_landmarks(self, frame: np.ndarray, hand_landmarks, w: int, h: int) -> None:
        """Draw MediaPipe hand skeleton (21 landmarks + connections) on `frame`."""
        self._mp_draw.draw_landmarks(
            frame,
            hand_landmarks,
            self._mp_hands.HAND_CONNECTIONS,
            landmark_drawing_spec=self._mp_draw.DrawingSpec(
                color=cfg.display.colour_landmark,
                thickness=2,
                circle_radius=3,
            ),
            connection_drawing_spec=self._mp_draw.DrawingSpec(
                color=cfg.display.colour_connection,
                thickness=2,
            ),
        )

    def _draw_bbox(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> None:
        """Draw the padded bounding box rectangle on `frame`."""
        x1, y1, x2, y2 = bbox
        cv2.rectangle(
            frame, (x1, y1), (x2, y2),
            cfg.display.colour_bbox, thickness=2,
        )

    def _apply_clahe(self, bgr_crop: np.ndarray) -> np.ndarray:
        """
        Apply CLAHE per channel in LAB colour space to normalise lighting
        without shifting hue or saturation.
        """
        lab = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        l_chan = self._clahe.apply(l_chan)
        lab_eq = cv2.merge([l_chan, a_chan, b_chan])
        return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)

    @staticmethod
    def _compute_blur_score(bgr_crop: np.ndarray) -> float:
        """
        Compute Laplacian variance of the grayscale crop.
        Higher = sharper; below blur_threshold = blurry.
        """
        gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    @staticmethod
    def _compute_phash(bgr_crop: np.ndarray) -> np.ndarray:
        """
        Compute a simple 64-bit mean perceptual hash.

        1. Resize to 8×8
        2. Convert to grayscale
        3. Threshold each pixel against the mean → binary array of shape (64,)
        """
        small = cv2.resize(bgr_crop, (8, 8), interpolation=cv2.INTER_AREA)
        gray  = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).flatten().astype(np.float32)
        mean  = gray.mean()
        return (gray >= mean).astype(np.uint8)

    def _check_stability(self) -> Tuple[float, bool]:
        """
        Compute mean Euclidean displacement between consecutive centroids
        in the history buffer.

        Returns (mean_displacement_px, is_stable).
        is_stable is True when:
          - history is full (window filled)
          - mean displacement < stability_px_threshold
        """
        window = cfg.collection.stability_window
        if len(self._centroid_history) < window:
            return 0.0, False

        centroids = list(self._centroid_history)
        displacements = [
            np.hypot(centroids[i][0] - centroids[i - 1][0],
                     centroids[i][1] - centroids[i - 1][1])
            for i in range(1, len(centroids))
        ]
        mean_disp = float(np.mean(displacements)) if displacements else 0.0
        is_stable = mean_disp < cfg.collection.stability_px_threshold
        return mean_disp, is_stable