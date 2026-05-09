"""
capture/collect_data.py
=======================
Main data collection script.

Workflow:
  Webcam → MediaPipe → Bounding Box → Crop → Quality Gates → Auto-Save

Keyboard controls:
  A-Z         → select label
  SPACE       → select SPACE class
  BACKSPACE   → select DELETE class
  N / n       → select NOTHING class
  S / s       → start / resume capturing
  P / p       → pause capturing
  Q / q       → quit

Quality gates (all must pass before a frame is saved):
  1. MediaPipe confidence >= threshold
  2. Hand is stable (centroid hasn't moved much)
  3. Frame is not blurry (Laplacian variance)
  4. Frame is not a duplicate of the last saved frame

Location: ASL_CNN/capture/collect_data.py
Run from project root:  python capture/collect_data.py
"""

import logging
import sys
import time
from enum import Enum, auto
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# Ensure project root on path so `config` and `capture` imports resolve correctly
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from config import cfg, setup_logging
from capture.hand_detector import HandDetector, HandResult


# ---------------------------------------------------------------------------
# Set up logger before anything else
# ---------------------------------------------------------------------------
logger = setup_logging(cfg.paths.capture_log)
logger = logging.getLogger("asl_cnn.collect_data")


# ===========================================================================
# Capture state machine
# ===========================================================================
class CaptureState(Enum):
    IDLE       = auto()   # No label selected or capture not started
    CAPTURING  = auto()   # Actively saving frames
    PAUSED     = auto()   # Label selected but saving suspended


# ===========================================================================
# DataCollector
# ===========================================================================
class DataCollector:
    """
    Manages the end-to-end data collection session.

    Responsibilities
    ----------------
    - Open and manage the webcam stream
    - Delegate per-frame processing to HandDetector
    - Enforce save interval, quality gates, per-class image limits
    - Render the two-window live UI
    - Handle all keyboard input
    - Persist frames to dataset/raw/<LABEL>/
    - Log every significant event
    """

    # ------------------------------------------------------------------
    # Construction / setup
    # ------------------------------------------------------------------

    def __init__(self) -> None:
        self._detector   = HandDetector()
        self._cap        = self._open_camera()
        self._state      = CaptureState.IDLE
        self._label: Optional[str] = None

        # Per-label save counters (avoids disk scan each frame)
        self._counts: dict = {}

        # Timing
        self._last_save_time: float = 0.0   # epoch time of last save

        # Ensure all dataset directories exist before we start
        cfg.paths.ensure_all_dirs()
        self._pre_create_label_dirs()

        logger.info("DataCollector ready | root=%s", cfg.paths.raw_dir)

    def _open_camera(self) -> cv2.VideoCapture:
        """Open webcam with configured resolution and FPS. Raises on failure."""
        cam_cfg = cfg.camera
        backend = cam_cfg.backend if cam_cfg.backend != -1 else cv2.CAP_ANY
        cap = cv2.VideoCapture(cam_cfg.index, backend)

        if not cap.isOpened():
            logger.critical("Could not open camera index %d", cam_cfg.index)
            raise RuntimeError(f"Camera index {cam_cfg.index} could not be opened.")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  cam_cfg.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg.height)
        cap.set(cv2.CAP_PROP_FPS,          cam_cfg.fps)

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS)

        logger.info(
            "Camera opened | index=%d | resolution=%dx%d | fps=%.1f",
            cam_cfg.index, actual_w, actual_h, actual_fps,
        )
        return cap

    def _pre_create_label_dirs(self) -> None:
        """Create dataset/raw/<LABEL>/ for every class and pre-count existing images."""
        for label in cfg.labels.classes:
            label_dir = cfg.paths.raw_class_dir(label)
            label_dir.mkdir(parents=True, exist_ok=True)
            self._counts[label] = self._count_existing_images(label_dir)

        logger.info(
            "Label dirs ready | classes=%d | existing images per class: %s",
            len(cfg.labels.classes),
            {k: v for k, v in self._counts.items() if v > 0} or "none",
        )

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        """
        Enter the main capture loop.
        Blocks until the user presses Q or the window is closed.
        Guarantees camera and MediaPipe cleanup on exit.
        """
        logger.info("Capture session started")
        self._print_controls()

        try:
            while True:
                ok, frame = self._cap.read()
                if not ok:
                    logger.error("Failed to read frame from camera — retrying …")
                    time.sleep(0.05)
                    continue

                # Flip horizontally (mirror view — more natural for user)
                frame = cv2.flip(frame, 1)

                # Run MediaPipe detection + quality analysis
                result = self._detector.process(frame)

                # Attempt to save if we are in CAPTURING state
                if self._state == CaptureState.CAPTURING:
                    self._try_save(result)

                # Render both windows
                self._render_main(result)
                self._render_crop(result)

                # Handle keyboard
                should_quit = self._handle_key(cv2.waitKey(1) & 0xFF)
                if should_quit:
                    break

        except KeyboardInterrupt:
            logger.info("Keyboard interrupt — shutting down")
        except Exception as exc:
            logger.exception("Unhandled exception in capture loop: %s", exc)
        finally:
            self._shutdown()

    # ------------------------------------------------------------------
    # Save logic
    # ------------------------------------------------------------------

    def _try_save(self, result: HandResult) -> None:
        """
        Attempt to save the current crop to disk.
        All quality gates are checked before writing the file.

        Quality gates (all must pass):
          1.  Hand detected
          2.  Not blurry
          3.  Hand is stable
          4.  Not a duplicate of the last saved frame
          5.  Save interval elapsed
          6.  Per-class limit not exceeded
        """
        if self._label is None:
            return

        # Gate 1: hand present
        if not result.hand_detected:
            return

        # Gate 2: blur
        if result.is_blurry:
            logger.debug("SKIP — blurry (score=%.1f < threshold=%.1f)",
                         result.blur_score, cfg.collection.blur_threshold)
            return

        # Gate 3: stability
        if not result.is_stable:
            logger.debug("SKIP — unstable (disp=%.1fpx)", result.stability_score)
            return

        # Gate 4: duplicate
        if self._detector.is_duplicate(result.crop):
            return

        # Gate 5: save interval
        now = time.monotonic()
        elapsed_ms = (now - self._last_save_time) * 1000.0
        if elapsed_ms < cfg.collection.save_interval_ms:
            return

        # Gate 6: per-class limit
        current_count = self._counts.get(self._label, 0)
        if current_count >= cfg.collection.max_images_per_class:
            logger.info(
                "Class '%s' reached limit of %d images — pausing",
                self._label, cfg.collection.max_images_per_class,
            )
            self._state = CaptureState.PAUSED
            return

        # All gates passed — write image
        self._save_image(result.crop)
        self._detector.register_saved(result.crop)
        self._last_save_time = now

    def _save_image(self, crop: np.ndarray) -> None:
        """
        Write `crop` to dataset/raw/<LABEL>/<timestamp>.jpg.
        Uses microsecond timestamp to guarantee uniqueness.
        """
        label_dir   = cfg.paths.raw_class_dir(self._label)
        timestamp   = int(time.time() * 1_000_000)
        ext         = cfg.image.save_format.lower().lstrip(".")
        filename    = f"{self._label}_{timestamp}.{ext}"
        save_path   = label_dir / filename

        encode_params = []
        if ext in ("jpg", "jpeg"):
            encode_params = [cv2.IMWRITE_JPEG_QUALITY, cfg.image.jpeg_quality]

        success = cv2.imwrite(str(save_path), crop, encode_params)

        if success:
            self._counts[self._label] = self._counts.get(self._label, 0) + 1
            count = self._counts[self._label]
            logger.info(
                "SAVED [%s] #%04d → %s",
                self._label, count, save_path.name,
            )
        else:
            logger.error("cv2.imwrite failed for path: %s", save_path)

    # ------------------------------------------------------------------
    # Keyboard handling
    # ------------------------------------------------------------------

    def _handle_key(self, key: int) -> bool:
        """
        Process a single keypress.

        Returns
        -------
        bool : True = caller should quit the loop.
        """
        if key == 255 or key == -1:
            # No key pressed (waitKey timeout)
            return False

        # Quit
        if key in (ord('q'), ord('Q')):
            logger.info("Quit key pressed")
            return True

        # Start capturing
        if key in (ord('s'), ord('S')):
            if self._label is None:
                logger.warning("Cannot start — no label selected. Press A-Z first.")
            else:
                self._state = CaptureState.CAPTURING
                self._detector.reset_stability()
                self._last_save_time = 0.0   # force immediate first save attempt
                logger.info("Capturing STARTED for label '%s'", self._label)
            return False

        # Pause
        if key in (ord('p'), ord('P')):
            if self._state == CaptureState.CAPTURING:
                self._state = CaptureState.PAUSED
                self._detector.reset_stability()
                logger.info("Capturing PAUSED")
            return False

        # Special class keys
        special = cfg.labels.special_key_map.get(key)
        if special is not None:
            self._select_label(special)
            return False

        # A-Z label selection (handles both upper and lower case)
        if ord('a') <= key <= ord('z'):
            self._select_label(chr(key).upper())
        elif ord('A') <= key <= ord('Z'):
            self._select_label(chr(key))

        return False

    def _select_label(self, label: str) -> None:
        """Switch active label, reset duplicate state and stability."""
        if label not in cfg.labels.classes:
            logger.warning("Unknown label '%s' — ignored", label)
            return

        prev = self._label
        self._label = label
        self._state = CaptureState.IDLE    # require user to re-press S
        self._detector.reset_duplicate_state()
        self._detector.reset_stability()

        count = self._counts.get(label, 0)
        logger.info(
            "Label selected: '%s' (was '%s') | existing images: %d / %d",
            label, prev, count, cfg.collection.max_images_per_class,
        )

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _render_main(self, result: HandResult) -> None:
        """
        Render the main camera window with:
          - Landmarks and bounding box (from HandDetector)
          - Status bar at bottom showing label, count, state, FPS hint
          - Quality indicator overlay
        """
        frame = result.annotated_frame
        if frame is None:
            return

        h, w = frame.shape[:2]
        disp = cfg.display

        # Draw status bar background
        bar_y = h - disp.status_bar_height
        cv2.rectangle(
            frame,
            (0, bar_y),
            (w, h),
            disp.colour_status_bg,
            thickness=-1,
        )

        # State colour
        state_colours = {
            CaptureState.IDLE:      disp.colour_idle,
            CaptureState.CAPTURING: disp.colour_saving,
            CaptureState.PAUSED:    disp.colour_paused,
        }
        state_colour = state_colours.get(self._state, disp.colour_idle)
        state_text   = self._state.name

        # Label display
        label_display = self._label if self._label else "— none —"
        count_display = self._counts.get(self._label, 0) if self._label else 0
        limit_display = cfg.collection.max_images_per_class

        # Line 1: label + count
        text_line1 = f"Label: [{label_display}]   Saved: {count_display}/{limit_display}"
        cv2.putText(
            frame, text_line1,
            (12, bar_y + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            disp.font_scale,
            disp.colour_text,
            disp.font_thickness,
            cv2.LINE_AA,
        )

        # Line 2: state indicator + quality flags
        quality_flags = []
        if result.hand_detected:
            quality_flags.append(f"Conf:{result.confidence:.2f}")
            quality_flags.append(
                "Sharp" if not result.is_blurry else f"BLUR({result.blur_score:.0f})"
            )
            quality_flags.append(
                "Stable" if result.is_stable else f"Moving({result.stability_score:.0f}px)"
            )
        else:
            quality_flags.append("No hand")

        text_line2 = f"State: {state_text}   " + "   ".join(quality_flags)
        cv2.putText(
            frame, text_line2,
            (12, bar_y + 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            disp.font_scale * 0.85,
            state_colour,
            disp.font_thickness,
            cv2.LINE_AA,
        )

        # Confidence badge top-right
        if result.hand_detected:
            conf_text = f"Conf: {result.confidence:.2f}"
            (tw, _), _ = cv2.getTextSize(
                conf_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1
            )
            cv2.putText(
                frame, conf_text,
                (w - tw - 12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                disp.colour_saving, 2, cv2.LINE_AA,
            )

        # Saving pulse indicator (blinking dot when capturing)
        if self._state == CaptureState.CAPTURING:
            blink = int(time.monotonic() * 3) % 2 == 0
            if blink:
                cv2.circle(frame, (w - 20, 20), 8, disp.colour_saving, -1)

        cv2.imshow(disp.window_main, frame)

    def _render_crop(self, result: HandResult) -> None:
        """
        Render the crop preview window.
        Shows the CLAHE-normalised crop, or a placeholder when no hand.
        """
        disp = cfg.display
        pw, ph = disp.preview_size

        if result.crop is not None:
            preview = cv2.resize(result.crop, (pw, ph), interpolation=cv2.INTER_LINEAR)
        else:
            # Dark placeholder with centred text
            preview = np.zeros((ph, pw, 3), dtype=np.uint8)
            msg = "No hand"
            (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.putText(
                preview, msg,
                ((pw - tw) // 2, (ph + th) // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (100, 100, 100), 2, cv2.LINE_AA,
            )

        # Annotate with blur score
        if result.crop is not None:
            blur_label = (
                f"Sharp ({result.blur_score:.0f})"
                if not result.is_blurry
                else f"BLURRY ({result.blur_score:.0f})"
            )
            blur_colour = (
                cfg.display.colour_saving if not result.is_blurry
                else cfg.display.colour_idle
            )
            cv2.putText(
                preview, blur_label,
                (6, ph - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                blur_colour, 1, cv2.LINE_AA,
            )

        cv2.imshow(disp.window_crop, preview)

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _count_existing_images(label_dir: Path) -> int:
        """Count image files already in a label directory (non-recursive)."""
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        return sum(
            1 for f in label_dir.iterdir()
            if f.is_file() and f.suffix.lower() in extensions
        )

    def _shutdown(self) -> None:
        """Release all resources gracefully."""
        logger.info("Shutting down — releasing camera and MediaPipe")
        if self._cap and self._cap.isOpened():
            self._cap.release()
        self._detector.release()
        cv2.destroyAllWindows()
        self._print_session_summary()

    def _print_session_summary(self) -> None:
        """Log a table of images captured per class during this session."""
        logger.info("=" * 60)
        logger.info("SESSION SUMMARY")
        logger.info("=" * 60)
        total = 0
        for label, count in sorted(self._counts.items()):
            if count > 0:
                logger.info("  %-10s : %d images", label, count)
                total += count
        logger.info("  %-10s : %d images", "TOTAL", total)
        logger.info("=" * 60)

    @staticmethod
    def _print_controls() -> None:
        """Print keyboard controls to stdout at startup."""
        border = "=" * 56
        print(f"\n{border}")
        print("  ASL_CNN — Data Collection Module")
        print(f"{border}")
        print("  A-Z       → select letter class")
        print("  SPACE     → select SPACE class")
        print("  BACKSPACE → select DELETE class")
        print("  N         → select NOTHING class")
        print("  S         → start / resume capturing")
        print("  P         → pause capturing")
        print("  Q         → quit")
        print(f"{border}")
        print(f"  Save interval  : {cfg.collection.save_interval_ms} ms")
        print(f"  Max per class  : {cfg.collection.max_images_per_class} images")
        print(f"  Blur threshold : {cfg.collection.blur_threshold}")
        print(f"  Dataset path   : {cfg.paths.raw_dir}")
        print(f"{border}\n")


# ===========================================================================
# Entry point
# ===========================================================================
def main() -> None:
    """
    Script entry point.
    Instantiates DataCollector and runs the capture loop.
    """
    try:
        collector = DataCollector()
        collector.run()
    except RuntimeError as exc:
        logger.critical("Fatal error: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()