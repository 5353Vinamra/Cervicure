from __future__ import annotations

import logging
import math
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Optional

import cv2
import mediapipe as mp
import numpy as np
from plyer import notification

from PySide6.QtCore import QSettings, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QAction, QCloseEvent, QColor, QIcon, QImage, QKeySequence,
    QPainter, QPen, QPixmap, QShortcut,
)
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFrame,
    QGridLayout, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QProgressBar,
    QPushButton, QScrollArea, QSlider, QSizePolicy, QSpinBox, QStatusBar,
    QTabWidget, QVBoxLayout, QWidget,
)

# pyautogui touches the OS input subsystem at import time and can raise on
# headless / restricted environments. Import it defensively so the rest of
# the application (posture tracking, UI) keeps working even if hotkey-based
# zoom is unavailable; ZoomEngine falls back to a safe no-op in that case.
try:
    import pyautogui
    pyautogui.FAILSAFE = False
    pyautogui.PAUSE = 0.0
    PYAUTOGUI_AVAILABLE = True
except Exception:  # pragma: no cover - depends on host environment
    pyautogui = None
    PYAUTOGUI_AVAILABLE = False

# QSoundEffect (QtMultimedia) is optional; if the multimedia module is not
# installed we fall back to winsound (Windows) or the system bell.
try:
    from PySide6.QtMultimedia import QSoundEffect
    QT_MULTIMEDIA_AVAILABLE = True
except Exception:  # pragma: no cover - depends on host environment
    QSoundEffect = None  # type: ignore[assignment]
    QT_MULTIMEDIA_AVAILABLE = False

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

APP_NAME = "Cervicure"
APP_VERSION = "1.0.0"
AUTHOR_NAME = "Vinamra Singh"

LOG_DIR = Path.home() / ".cervicure"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "application.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
LOGGER = logging.getLogger(APP_NAME)

if not PYAUTOGUI_AVAILABLE:
    LOGGER.warning("pyautogui unavailable; automatic zoom hotkeys will be disabled")


def hex_to_bgr(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    r, g, b = (int(value[i:i + 2], 16) for i in (0, 2, 4))
    return b, g, r


# Google Material palette, shared by the Qt stylesheet and the OpenCV overlay.
BRAND_ACCENT = "#1A73E8"
BRAND_GOOD = "#188038"
BRAND_BAD = "#D93025"
BRAND_IRIS = "#A142F4"

STATUS_PALETTES: dict[str, dict[str, str]] = {
    "dark": {"good": "#81C995", "bad": "#F28B82", "accent": "#8AB4F8", "muted": "#9AA0A6"},
    "light": {"good": "#188038", "bad": "#D93025", "accent": "#1A73E8", "muted": "#5F6368"},
}


@dataclass(frozen=True)
class Colors:
    background: tuple[int, int, int] = (32, 33, 36)
    panel: tuple[int, int, int] = (41, 42, 45)
    text: tuple[int, int, int] = (232, 234, 237)
    muted: tuple[int, int, int] = hex_to_bgr(STATUS_PALETTES["dark"]["muted"])
    good: tuple[int, int, int] = hex_to_bgr(BRAND_GOOD)
    bad: tuple[int, int, int] = hex_to_bgr(BRAND_BAD)
    accent: tuple[int, int, int] = hex_to_bgr(BRAND_ACCENT)
    iris: tuple[int, int, int] = hex_to_bgr(BRAND_IRIS)


COLORS = Colors()


@dataclass(frozen=True)
class PerformanceProfile:
    pose_skip: int
    face_skip: int
    pose_scale: float
    face_scale: float
    model_complexity: int


PERFORMANCE_PROFILES: dict[str, PerformanceProfile] = {
    "Efficiency": PerformanceProfile(4, 3, 0.65, 0.55, 0),
    "Balanced": PerformanceProfile(3, 2, 0.80, 0.65, 0),
    "Accuracy": PerformanceProfile(2, 1, 1.00, 0.80, 1),
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def bgr_to_qimage(frame: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb = np.ascontiguousarray(rgb)
    height, width, channels = rgb.shape
    return QImage(rgb.data, width, height, channels * width, QImage.Format.Format_RGB888).copy()


def put_text(frame: np.ndarray, value: str, position: tuple[int, int],
              color: tuple[int, int, int] = COLORS.text, scale: float = 0.55,
              thickness: int = 1) -> None:
    cv2.putText(frame, value, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def repolish(widget: Any) -> None:
    """Force Qt to re-evaluate a stylesheet after a dynamic property changes."""
    widget.style().unpolish(widget)
    widget.style().polish(widget)


# ---------------------------------------------------------------------------
# Posture engine
# ---------------------------------------------------------------------------


class PostureEngine:
    # Calibration now averages over more samples (via median, not mean) so
    # a single noisy frame during the ~1-2s calibration window can't skew
    # the reference the whole session is measured against.
    CALIBRATION_SAMPLES = 20

    # Number of recent per-frame classifications a status flip must win by
    # majority vote. This is what keeps the status from flickering good/bad
    # every time a landmark jitters slightly near the decision boundary.
    VOTE_WINDOW = 5

    # Exponential smoothing applied to the raw feature vector itself before
    # classification, damping landmark noise at the source rather than only
    # after the fact.
    FEATURE_SMOOTHING_ALPHA = 0.35

    # Below this per-side visibility, that side's ear/shoulder pair is
    # excluded from the bilateral average instead of being allowed to drag
    # the reading toward garbage (e.g. a head turned mostly away from camera).
    MIN_SIDE_VISIBILITY = 0.35

    # Below this overall pose-landmark visibility, a frame is too unreliable
    # to vote on a fresh classification at all; the last known status is held
    # instead of guessing off noisy landmarks.
    MIN_OVERALL_VISIBILITY = 0.35

    # Empirical scale constants that bring the angle-based features (degrees)
    # and the ratio-based features (roughly 0-1 range) onto comparable
    # magnitudes before they're combined in one Euclidean distance. Without
    # this, a raw mix of degrees and image-space ratios is dominated by
    # whichever feature happens to have the larger raw numeric range, not by
    # which feature actually best separates good from bad posture.
    NECK_ANGLE_SCALE = 12.0
    TORSO_ANGLE_SCALE = 10.0
    FORWARD_HEAD_SCALE = 0.12
    TORSO_LENGTH_SCALE = 0.12

    def __init__(self) -> None:
        self.good_reference: Optional[tuple[float, float, float, float]] = None
        self.bad_reference: Optional[tuple[float, float, float, float]] = None

        self.mode: Optional[str] = None
        self.calibration_buffer: list[tuple[float, float, float, float]] = []

        self.status: Optional[bool] = None
        self.confidence = 0.0
        self.pose_confidence = 0.0
        self.sensitivity = 1.0
        self.alerts_enabled = True

        self.good_seconds = 0.0
        self.bad_seconds = 0.0
        self.unknown_seconds = 0.0

        self.session_started = time.monotonic()
        self.bad_started: Optional[float] = None
        self.last_pose_at = 0.0
        self.last_history_at = 0.0

        self.history: Deque[Optional[bool]] = deque(maxlen=120)

        self._smoothed_feature: Optional[tuple[float, float, float, float]] = None
        self._recent_votes: Deque[bool] = deque(maxlen=self.VOTE_WINDOW)

    def _feature(self, landmarks: Any) -> tuple[float, float, float, float]:
        """Extract a scale-invariant, multi-signal posture feature vector.

        The previous implementation looked at a single ear/shoulder pair
        from one side of the body, which breaks down the moment the person
        turns their head slightly or an ear becomes occluded, and mixed a
        pixel-scale displacement with a degree-scale angle in one distance
        calculation. This version blends both sides (weighted by how
        visible each landmark actually is) and adds two torso-based signals
        via the hips, so posture that changes at the waist -- not just the
        neck -- is also picked up:

        1. ``neck_angle`` -- bilateral ear-to-shoulder tilt from vertical.
        2. ``torso_angle`` -- shoulder-midpoint-to-hip-midpoint tilt from
           vertical, i.e. whether the whole upper body is leaning forward.
        3. ``forward_head_ratio`` -- horizontal head offset ahead of the
           shoulders, normalized by shoulder width so it stays meaningful
           regardless of how close the person is sitting to the camera.
        4. ``torso_length_ratio`` -- shoulder-to-hip vertical span
           normalized by shoulder width, which drops when someone sinks or
           hunches down in their chair.
        """
        landmark = mp.solutions.pose.PoseLandmark

        l_shoulder, r_shoulder = landmarks[landmark.LEFT_SHOULDER], landmarks[landmark.RIGHT_SHOULDER]
        l_ear, r_ear = landmarks[landmark.LEFT_EAR], landmarks[landmark.RIGHT_EAR]
        l_hip, r_hip = landmarks[landmark.LEFT_HIP], landmarks[landmark.RIGHT_HIP]

        shoulder_mid_x = (l_shoulder.x + r_shoulder.x) / 2.0
        shoulder_mid_y = (l_shoulder.y + r_shoulder.y) / 2.0
        hip_mid_x = (l_hip.x + r_hip.x) / 2.0
        hip_mid_y = (l_hip.y + r_hip.y) / 2.0

        shoulder_width = max(math.hypot(l_shoulder.x - r_shoulder.x, l_shoulder.y - r_shoulder.y), 1e-3)

        def neck_angle(ear: Any, shoulder: Any) -> float:
            dx = ear.x - shoulder.x
            dy = shoulder.y - ear.y
            return math.degrees(math.atan2(abs(dx), max(dy, 1e-6)))

        left_weight = min(l_ear.visibility, l_shoulder.visibility)
        right_weight = min(r_ear.visibility, r_shoulder.visibility)
        left_weight = left_weight if left_weight >= self.MIN_SIDE_VISIBILITY else 0.0
        right_weight = right_weight if right_weight >= self.MIN_SIDE_VISIBILITY else 0.0
        weight_sum = left_weight + right_weight

        if weight_sum > 1e-6:
            neck_angle_deg = (
                left_weight * neck_angle(l_ear, l_shoulder) + right_weight * neck_angle(r_ear, r_shoulder)
            ) / weight_sum
            ear_mid_x = (left_weight * l_ear.x + right_weight * r_ear.x) / weight_sum
        else:
            # Both ears poorly visible -- fall back to a plain average
            # rather than dropping the frame; pose_confidence reflects the
            # reduced reliability downstream instead.
            neck_angle_deg = (neck_angle(l_ear, l_shoulder) + neck_angle(r_ear, r_shoulder)) / 2.0
            ear_mid_x = (l_ear.x + r_ear.x) / 2.0

        torso_angle_deg = math.degrees(
            math.atan2(abs(shoulder_mid_x - hip_mid_x), max(hip_mid_y - shoulder_mid_y, 1e-6))
        )
        forward_head_ratio = (ear_mid_x - shoulder_mid_x) / shoulder_width
        torso_length_ratio = abs(shoulder_mid_y - hip_mid_y) / shoulder_width

        return (
            neck_angle_deg / self.NECK_ANGLE_SCALE,
            torso_angle_deg / self.TORSO_ANGLE_SCALE,
            forward_head_ratio / self.FORWARD_HEAD_SCALE,
            torso_length_ratio / self.TORSO_LENGTH_SCALE,
        )

    @staticmethod
    def _distance(first: tuple[float, ...], second: tuple[float, ...]) -> float:
        return math.sqrt(sum((a - b) ** 2 for a, b in zip(first, second)))

    def begin_calibration(self, posture_type: str) -> None:
        if posture_type not in {"good", "bad"}:
            raise ValueError(f"Unsupported posture calibration: {posture_type}")
        self.mode = posture_type
        self.calibration_buffer.clear()
        LOGGER.info("Started %s posture calibration", posture_type)

    def set_sensitivity(self, value: float) -> None:
        self.sensitivity = clamp(value, 0.5, 1.5)

    def reset_session(self) -> None:
        self.good_seconds = 0.0
        self.bad_seconds = 0.0
        self.unknown_seconds = 0.0
        self.session_started = time.monotonic()
        self.bad_started = None
        self.history.clear()

    def clear_calibration(self) -> None:
        self.good_reference = None
        self.bad_reference = None
        self.mode = None
        self.calibration_buffer.clear()
        self.status = None
        self.confidence = 0.0
        self.bad_started = None
        self._recent_votes.clear()
        self._smoothed_feature = None

    def process(self, landmarks: Any, now: float) -> None:
        raw_feature = self._feature(landmarks)
        self.last_pose_at = now

        pose_landmark = mp.solutions.pose.PoseLandmark
        # Confidence is now based on every landmark the feature extraction
        # actually relies on (both shoulders, both ears, both hips) instead
        # of just one side, so it reflects whether *this* classification can
        # be trusted rather than only whether the left side is in frame.
        relevant = (
            landmarks[pose_landmark.LEFT_SHOULDER].visibility,
            landmarks[pose_landmark.RIGHT_SHOULDER].visibility,
            landmarks[pose_landmark.LEFT_EAR].visibility,
            landmarks[pose_landmark.RIGHT_EAR].visibility,
            landmarks[pose_landmark.LEFT_HIP].visibility,
            landmarks[pose_landmark.RIGHT_HIP].visibility,
        )
        self.pose_confidence = float(np.mean(relevant))

        # Smooth the feature vector itself (not just the final decision) so
        # a single jittery frame from the pose model doesn't get to swing
        # the classification on its own.
        if self._smoothed_feature is None:
            feature = raw_feature
        else:
            feature = tuple(
                previous + self.FEATURE_SMOOTHING_ALPHA * (current - previous)
                for previous, current in zip(self._smoothed_feature, raw_feature)
            )
        self._smoothed_feature = feature

        if self.mode is not None:
            self.calibration_buffer.append(feature)
            if len(self.calibration_buffer) >= self.CALIBRATION_SAMPLES:
                # Median rather than mean: a single stray frame during
                # calibration (blink of motion blur, a hand passing in
                # front of the camera) shouldn't drag the whole reference.
                reference = tuple(
                    float(np.median([sample[index] for sample in self.calibration_buffer]))
                    for index in range(len(feature))
                )
                if self.mode == "good":
                    self.good_reference = reference
                else:
                    self.bad_reference = reference
                LOGGER.info("Completed %s posture calibration", self.mode)
                self.mode = None
                self.calibration_buffer.clear()

        if self.good_reference is None or self.bad_reference is None:
            self.status = None
            self.confidence = 0.0
            return

        good_distance = self._distance(feature, self.good_reference)
        bad_distance = self._distance(feature, self.bad_reference)

        total_distance = max(good_distance + bad_distance, 1e-6)
        separation = abs(good_distance - bad_distance) / total_distance
        self.confidence = clamp(0.65 * separation + 0.35 * self.pose_confidence, 0.0, 1.0)

        if self.pose_confidence < self.MIN_OVERALL_VISIBILITY:
            # Landmarks are present but too unreliable right now (heavy
            # occlusion, motion blur, partly off-frame) to trust a fresh
            # classification; hold the last known status instead of voting
            # on what is likely noise.
            return

        raw_status = bad_distance < good_distance * self.sensitivity
        self._recent_votes.append(raw_status)
        bad_votes = sum(1 for vote in self._recent_votes if vote)
        # Majority vote over the last few classified frames -- this is what
        # keeps status from flickering good/bad every time a landmark jitters
        # right around the decision boundary.
        self.status = bad_votes * 2 >= len(self._recent_votes)

    def mark_pose_missing(self, now: float) -> None:
        if now - self.last_pose_at > 0.6:
            self.status = None
            self.confidence = 0.0
            self.pose_confidence = 0.0
            self.bad_started = None
            self._recent_votes.clear()
            self._smoothed_feature = None

    def tick(self, dt: float, now: float) -> None:
        if self.status is True:
            self.bad_seconds += dt
            if self.bad_started is None:
                self.bad_started = now
        elif self.status is False:
            self.good_seconds += dt
            self.bad_started = None
        else:
            self.unknown_seconds += dt
            self.bad_started = None

        if now - self.last_history_at >= 0.25:
            self.history.append(self.status)
            self.last_history_at = now

    @property
    def calibrated(self) -> bool:
        return self.good_reference is not None and self.bad_reference is not None

    @property
    def calibration_progress(self) -> float:
        if self.mode is None:
            return 0.0
        return len(self.calibration_buffer) / self.CALIBRATION_SAMPLES

    @property
    def bad_elapsed(self) -> float:
        if self.bad_started is None:
            return 0.0
        return time.monotonic() - self.bad_started

    @property
    def session_elapsed(self) -> float:
        return time.monotonic() - self.session_started

    @property
    def good_percentage(self) -> float:
        classified = self.good_seconds + self.bad_seconds
        if classified <= 0:
            return 0.0
        return self.good_seconds / classified * 100.0

    @property
    def health_score(self) -> float:
        """Live Ergonomic Health Score (0-100).

        Blends the whole-session good/bad ratio with a recency-weighted
        ratio drawn from the rolling history buffer, so the score reacts
        quickly to a recent slouch while still reflecting overall session
        behaviour.
        """
        classified = self.good_seconds + self.bad_seconds
        session_ratio = (self.good_seconds / classified * 100.0) if classified > 0 else 100.0

        recent = [value for value in self.history if value is not None]
        if recent:
            recent_ratio = (recent.count(False) / len(recent)) * 100.0
        else:
            recent_ratio = session_ratio

        score = 0.6 * session_ratio + 0.4 * recent_ratio
        return clamp(score, 0.0, 100.0)


# ---------------------------------------------------------------------------
# Zoom engine
# ---------------------------------------------------------------------------


class ZoomEngine:
    LEFT_IRIS = 468
    RIGHT_IRIS = 473

    CALIBRATION_SECONDS = 2.0
    SMOOTHING_ALPHA = 0.35
    MIN_ACTION_INTERVAL = 0.15
    RATIO_SPAN = 0.35
    FLASH_SECONDS = 0.18

    ZOOM_LEVELS = (80, 90, 100, 110, 125, 150, 175, 200)
    NEUTRAL_INDEX = ZOOM_LEVELS.index(100)

    def __init__(self) -> None:
        self.enabled = True
        self.sensitivity = 1.0
        self.history: Deque[float] = deque(maxlen=100)
        self.reset()

    def reset(self) -> None:
        self.baseline: Optional[float] = None
        self.calibrating = True
        self.calibration_started = time.monotonic()
        self.calibration_samples: list[float] = []
        self.smoothed: Optional[float] = None

        self.zoom_index = self.NEUTRAL_INDEX
        self.target_percentage = 100.0
        self.last_action = 0.0
        self.last_direction: Optional[str] = None
        self.history.clear()
        LOGGER.info("Zoom calibration reset")

    def set_sensitivity(self, value: float) -> None:
        self.sensitivity = clamp(value, 0.5, 1.5)

    def feed(self, raw_distance: float, now: float) -> None:
        if not math.isfinite(raw_distance) or raw_distance <= 0:
            return

        if self.smoothed is None:
            self.smoothed = raw_distance
        else:
            self.smoothed += self.SMOOTHING_ALPHA * (raw_distance - self.smoothed)

        if self.calibrating:
            self.calibration_samples.append(self.smoothed)
            enough_time = now - self.calibration_started >= self.CALIBRATION_SECONDS
            enough_samples = len(self.calibration_samples) >= 10
            if enough_time and enough_samples:
                self.baseline = float(np.median(self.calibration_samples))
                self.calibrating = False
                LOGGER.info("Zoom calibration completed with baseline %.2f px", self.baseline)
            return

        if self.baseline is None or self.baseline <= 0:
            self.reset()
            return

        ratio = self.smoothed / self.baseline
        self.history.append(ratio)

        effective_span = self.RATIO_SPAN / self.sensitivity
        normalized = float(np.clip((1.0 - ratio) / effective_span, -1, 1))

        maximum = self.ZOOM_LEVELS[-1]
        minimum = self.ZOOM_LEVELS[0]

        if normalized >= 0:
            self.target_percentage = 100 + normalized * (maximum - 100)
        else:
            self.target_percentage = 100 + normalized * (100 - minimum)

        if not self.enabled:
            return
        if now - self.last_action < self.MIN_ACTION_INTERVAL:
            return

        current = self.current_percentage

        if self.zoom_index < len(self.ZOOM_LEVELS) - 1:
            next_level = self.ZOOM_LEVELS[self.zoom_index + 1]
            if self.target_percentage >= (current + next_level) / 2:
                if self._send_zoom_action("in"):
                    self.zoom_index += 1
                return

        if self.zoom_index > 0:
            previous_level = self.ZOOM_LEVELS[self.zoom_index - 1]
            if self.target_percentage <= (current + previous_level) / 2:
                if self._send_zoom_action("out"):
                    self.zoom_index -= 1

    def _send_zoom_action(self, direction: str) -> bool:
        if not PYAUTOGUI_AVAILABLE:
            return False
        try:
            pyautogui.hotkey("ctrl", "+" if direction == "in" else "-")
            self.last_action = time.monotonic()
            self.last_direction = direction
            return True
        except Exception:
            LOGGER.exception("Could not send zoom hotkey")
            return False

    @property
    def current_percentage(self) -> int:
        return self.ZOOM_LEVELS[self.zoom_index]

    @property
    def direction(self) -> str:
        difference = self.target_percentage - self.current_percentage
        if difference > 2:
            return "in"
        if difference < -2:
            return "out"
        return "stable"

    @property
    def calibration_progress(self) -> float:
        elapsed = time.monotonic() - self.calibration_started
        return clamp(elapsed / self.CALIBRATION_SECONDS, 0.0, 1.0)

    @property
    def flashing(self) -> bool:
        return self.last_direction is not None and time.monotonic() - self.last_action < self.FLASH_SECONDS


# ---------------------------------------------------------------------------
# Camera + MediaPipe worker
# ---------------------------------------------------------------------------


class VisionWorker(QThread):
    frame_ready = Signal(QImage, object)
    message = Signal(str)
    fatal_error = Signal(str)
    posture_alert_triggered = Signal()
    posture_popup_requested = Signal()

    BAD_POSTURE_THRESHOLD = 5.0
    # Desktop notification and audio chime now fire together as one alert
    # channel on a shared cooldown (see _maybe_emit_alert). The on-screen
    # activity popup is a separate, independently toggleable channel with
    # its own, longer cooldown since it's the most intrusive of the three.
    NOTIFY_SOUND_COOLDOWN = 25.0
    POPUP_COOLDOWN = 45.0

    def __init__(self, camera_index: int = 0, profile_name: str = "Balanced") -> None:
        super().__init__()
        self.camera_index = camera_index
        self.profile_name = profile_name
        self.profile = PERFORMANCE_PROFILES[profile_name]

        self.posture = PostureEngine()
        self.zoom = ZoomEngine()

        self.notify_sound_enabled = True
        self._last_alert_at = 0.0
        self.popup_alert_enabled = True
        self._last_popup_alert = 0.0
        self._stop_event = threading.Event()
        self._command_lock = threading.Lock()
        self._commands: Deque[tuple[str, Any]] = deque()

    def send_command(self, command: str, value: Any = None) -> None:
        with self._command_lock:
            self._commands.append((command, value))

    def stop(self) -> None:
        self._stop_event.set()

    def _process_commands(self) -> bool:
        reopen_camera = False
        with self._command_lock:
            commands = list(self._commands)
            self._commands.clear()

        for command, value in commands:
            try:
                if command == "camera":
                    camera_index = int(value)
                    if camera_index != self.camera_index:
                        self.camera_index = camera_index
                        reopen_camera = True
                elif command == "calibrate_good":
                    self.posture.begin_calibration("good")
                elif command == "calibrate_bad":
                    self.posture.begin_calibration("bad")
                elif command == "calibrate_zoom":
                    self.zoom.reset()
                elif command == "clear_posture":
                    self.posture.clear_calibration()
                elif command == "reset_session":
                    self.posture.reset_session()
                elif command == "posture_sensitivity":
                    self.posture.set_sensitivity(float(value))
                elif command == "zoom_sensitivity":
                    self.zoom.set_sensitivity(float(value))
                elif command == "zoom_enabled":
                    self.zoom.enabled = bool(value)
                elif command == "posture_alerts_enabled":
                    self.posture.alerts_enabled = bool(value)
                elif command == "notify_sound_enabled":
                    self.notify_sound_enabled = bool(value)
                elif command == "popup_alert_enabled":
                    self.popup_alert_enabled = bool(value)
                elif command == "profile":
                    profile_name = str(value)
                    if profile_name in PERFORMANCE_PROFILES:
                        if PERFORMANCE_PROFILES[profile_name].model_complexity != self.profile.model_complexity:
                            reopen_camera = True
                        self.profile_name = profile_name
                        self.profile = PERFORMANCE_PROFILES[profile_name]
            except (TypeError, ValueError):
                LOGGER.exception("Invalid worker command: %s=%r", command, value)

        return reopen_camera

    def _open_camera(self) -> Optional[cv2.VideoCapture]:
        """Open the configured camera, tolerating any backend failure.

        DirectShow opens noticeably faster and more reliably than the
        default Media Foundation backend on Windows, so it is tried first
        there. If DirectShow (or, on other platforms, the default backend)
        raises instead of simply failing to open, the error is swallowed
        and ``None`` is returned so the caller's existing retry loop takes
        over rather than crashing the vision thread.
        """
        LOGGER.info("Opening camera %s", self.camera_index)
        capture: Optional[cv2.VideoCapture] = None
        try:
            if sys.platform.startswith("win"):
                capture = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
                if not capture.isOpened():
                    capture.release()
                    capture = cv2.VideoCapture(self.camera_index)
            else:
                capture = cv2.VideoCapture(self.camera_index)

            if not capture.isOpened():
                capture.release()
                return None

            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return capture
        except Exception:
            LOGGER.exception("Camera %s failed to open; will retry", self.camera_index)
            if capture is not None:
                capture.release()
            return None

    def _maybe_emit_alert(self, now: float) -> None:
        """Fire the desktop notification and audio chime together.

        These used to run on independent toggles and independent cooldowns,
        so a user could end up with a silent notification banner or a chime
        with no banner and no clear way to reason about why. They're now one
        alert channel -- "notification + sound" -- with a single toggle and
        a single cooldown. Sound playback itself happens on the GUI thread
        via the queued ``posture_alert_triggered`` signal so the vision loop
        is never blocked by it.
        """
        if not self.posture.alerts_enabled:
            return
        if not self.notify_sound_enabled:
            return
        if self.posture.status is not True:
            return
        if self.posture.bad_elapsed < self.BAD_POSTURE_THRESHOLD:
            return
        if now - self._last_alert_at < self.NOTIFY_SOUND_COOLDOWN:
            return
        self._last_alert_at = now

        try:
            notification.notify(
                title="Posture reminder",
                message="You have been leaning for a while. Sit back and relax.",
                app_name=APP_NAME,
                timeout=5,
            )
        except Exception:
            LOGGER.exception("Desktop notification failed")

        self.posture_alert_triggered.emit()

    def _maybe_emit_popup_alert(self, now: float) -> None:
        """Signal the UI to raise the on-screen activity popup.

        Independent toggle and cooldown from ``_maybe_emit_alert`` so a
        person can choose only the popup, only the notification + sound, or
        both together.
        """
        if not self.posture.alerts_enabled:
            return
        if not self.popup_alert_enabled:
            return
        if self.posture.status is not True:
            return
        if self.posture.bad_elapsed < self.BAD_POSTURE_THRESHOLD:
            return
        if now - self._last_popup_alert < self.POPUP_COOLDOWN:
            return
        self._last_popup_alert = now
        self.posture_popup_requested.emit()

    def _build_metadata(self, fps: float, face_detected: bool) -> dict[str, Any]:
        if self.posture.mode:
            status = f"calibrating_{self.posture.mode}"
        elif not self.posture.calibrated:
            status = "needs_calibration"
        elif self.posture.status is True:
            status = "bad"
        elif self.posture.status is False:
            status = "good"
        else:
            status = "unknown"

        return {
            "fps": fps,
            "profile": self.profile_name,
            "posture_status": status,
            "posture_confidence": self.posture.confidence,
            "pose_confidence": self.posture.pose_confidence,
            "posture_calibration_progress": self.posture.calibration_progress,
            "good_calibrated": self.posture.good_reference is not None,
            "bad_calibrated": self.posture.bad_reference is not None,
            "good_seconds": self.posture.good_seconds,
            "bad_seconds": self.posture.bad_seconds,
            "unknown_seconds": self.posture.unknown_seconds,
            "session_elapsed": self.posture.session_elapsed,
            "good_percentage": self.posture.good_percentage,
            "health_score": self.posture.health_score,
            "bad_elapsed": self.posture.bad_elapsed,
            "posture_history": list(self.posture.history),
            "face_detected": face_detected,
            "zoom_enabled": self.zoom.enabled,
            "zoom_calibrating": self.zoom.calibrating,
            "zoom_calibration_progress": self.zoom.calibration_progress,
            "iris_distance": self.zoom.smoothed,
            "iris_baseline": self.zoom.baseline,
            "zoom_percentage": self.zoom.current_percentage,
            "zoom_target": self.zoom.target_percentage,
            "zoom_direction": self.zoom.direction,
            "posture_alerts_enabled": self.posture.alerts_enabled,
            "notify_sound_enabled": self.notify_sound_enabled,
            "popup_alert_enabled": self.popup_alert_enabled,
        }

    def run(self) -> None:
        capture: Optional[cv2.VideoCapture] = None
        frame_count = 0
        fps = 0.0
        previous_time = time.monotonic()
        last_ui_emit = 0.0
        camera_error_reported = False

        last_pose_landmarks: Any = None
        last_pose_timestamp = 0.0
        iris_points: Optional[tuple[tuple[int, int], tuple[int, int]]] = None
        face_detected = False

        try:
            pose_solution = mp.solutions.pose
            face_mesh_solution = mp.solutions.face_mesh
            drawing = mp.solutions.drawing_utils
        except Exception as error:
            LOGGER.exception("MediaPipe solutions module unavailable")
            self.fatal_error.emit(f"MediaPipe solutions module unavailable: {error}")
            return

        try:
            pose = pose_solution.Pose(
                static_image_mode=False,
                model_complexity=self.profile.model_complexity,
                smooth_landmarks=True,
                min_detection_confidence=0.6,
                min_tracking_confidence=0.6,
            )
        except Exception as error:
            LOGGER.exception("MediaPipe Pose initialization failed")
            self.fatal_error.emit(f"Could not initialize MediaPipe Pose: {error}")
            return

        try:
            face_mesh = face_mesh_solution.FaceMesh(
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.6,
                min_tracking_confidence=0.6,
            )
        except Exception as error:
            LOGGER.exception("MediaPipe FaceMesh initialization failed")
            self.fatal_error.emit(f"Could not initialize MediaPipe FaceMesh: {error}")
            pose.close()
            return

        try:
            while not self._stop_event.is_set():
                reopen = self._process_commands()
                if reopen and capture is not None:
                    capture.release()
                    capture = None

                if capture is None:
                    capture = self._open_camera()
                    if capture is None:
                        if not camera_error_reported:
                            self.message.emit(f"Camera {self.camera_index} is unavailable. Retrying automatically…")
                            camera_error_reported = True
                        self.msleep(800)
                        continue
                    camera_error_reported = False
                    self.message.emit(f"Camera {self.camera_index} connected")

                ok, frame = capture.read()
                if not ok or frame is None:
                    LOGGER.warning("Camera read failed; reconnecting")
                    self.message.emit("Camera disconnected. Reconnecting…")
                    capture.release()
                    capture = None
                    self.msleep(500)
                    continue

                now = time.monotonic()
                dt = clamp(now - previous_time, 0.0, 0.25)
                previous_time = now

                instantaneous_fps = 1.0 / max(dt, 1e-6)
                fps = instantaneous_fps if fps == 0 else (0.90 * fps + 0.10 * instantaneous_fps)

                frame_count += 1
                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]

                run_pose = frame_count % self.profile.pose_skip == 0
                run_face = frame_count % self.profile.face_skip == 0

                if run_pose:
                    try:
                        pose_frame = frame
                        if self.profile.pose_scale != 1.0:
                            pose_frame = cv2.resize(frame, None, fx=self.profile.pose_scale,
                                                     fy=self.profile.pose_scale, interpolation=cv2.INTER_LINEAR)
                        pose_rgb = cv2.cvtColor(pose_frame, cv2.COLOR_BGR2RGB)
                        pose_rgb.flags.writeable = False
                        pose_result = pose.process(pose_rgb)

                        if pose_result.pose_landmarks:
                            last_pose_landmarks = pose_result.pose_landmarks
                            last_pose_timestamp = now
                            self.posture.process(pose_result.pose_landmarks.landmark, now)
                        else:
                            self.posture.mark_pose_missing(now)
                    except Exception:
                        LOGGER.exception("Pose processing failed")
                        self.posture.mark_pose_missing(now)

                if run_face:
                    face_detected = False
                    iris_points = None
                    try:
                        face_frame = frame
                        if self.profile.face_scale != 1.0:
                            face_frame = cv2.resize(frame, None, fx=self.profile.face_scale,
                                                     fy=self.profile.face_scale, interpolation=cv2.INTER_LINEAR)
                        face_rgb = cv2.cvtColor(face_frame, cv2.COLOR_BGR2RGB)
                        face_rgb.flags.writeable = False
                        face_result = face_mesh.process(face_rgb)

                        if face_result.multi_face_landmarks:
                            face_detected = True
                            landmarks = face_result.multi_face_landmarks[0].landmark
                            left = landmarks[ZoomEngine.LEFT_IRIS]
                            right = landmarks[ZoomEngine.RIGHT_IRIS]
                            left_point = (int(left.x * width), int(left.y * height))
                            right_point = (int(right.x * width), int(right.y * height))
                            iris_points = left_point, right_point

                            distance = float(np.hypot(left_point[0] - right_point[0], left_point[1] - right_point[1]))
                            self.zoom.feed(distance, now)
                    except Exception:
                        LOGGER.exception("Face processing failed")

                self.posture.mark_pose_missing(now)
                self.posture.tick(dt, now)
                self._maybe_emit_alert(now)
                self._maybe_emit_popup_alert(now)

                if last_pose_landmarks is not None and now - last_pose_timestamp <= 0.6:
                    if self.posture.status is True:
                        landmark_color = COLORS.bad
                    elif self.posture.status is False:
                        landmark_color = COLORS.good
                    else:
                        landmark_color = COLORS.accent

                    drawing.draw_landmarks(
                        frame, last_pose_landmarks, pose_solution.POSE_CONNECTIONS,
                        drawing.DrawingSpec(color=landmark_color, thickness=2, circle_radius=2),
                        drawing.DrawingSpec(color=(200, 200, 200), thickness=1),
                    )

                if iris_points:
                    left_point, right_point = iris_points
                    cv2.circle(frame, left_point, 5, COLORS.iris, -1, cv2.LINE_AA)
                    cv2.circle(frame, right_point, 5, COLORS.iris, -1, cv2.LINE_AA)
                    cv2.line(frame, left_point, right_point, COLORS.iris, 1, cv2.LINE_AA)

                if (self.posture.alerts_enabled and self.posture.status is True
                        and self.posture.bad_elapsed >= self.BAD_POSTURE_THRESHOLD):
                    pulse = 0.55 + 0.45 * abs(math.sin(now * 4.0))
                    pulse_color = tuple(int(channel * pulse) for channel in COLORS.bad)
                    cv2.rectangle(frame, (2, 2), (width - 3, height - 3), pulse_color, 7)

                if self.zoom.flashing:
                    flash_color = COLORS.accent if self.zoom.last_direction == "in" else COLORS.bad
                    cv2.rectangle(frame, (8, 8), (width - 9, height - 9), flash_color, 3)

                put_text(frame, f"{fps:.0f} FPS", (width - 92, 30), COLORS.muted, 0.48)

                if now - last_ui_emit >= 1.0 / 30.0:
                    metadata = self._build_metadata(fps, face_detected)
                    self.frame_ready.emit(bgr_to_qimage(frame), metadata)
                    last_ui_emit = now

        except Exception as error:
            LOGGER.exception("Unhandled vision worker error")
            self.fatal_error.emit(str(error))
        finally:
            if capture is not None:
                capture.release()
            pose.close()
            face_mesh.close()
            LOGGER.info("Vision worker stopped")


# ---------------------------------------------------------------------------
# Qt widgets
# ---------------------------------------------------------------------------


class VideoView(QLabel):
    def __init__(self) -> None:
        super().__init__("Connecting to camera…")
        self._source: Optional[QImage] = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(640, 420)
        self.setObjectName("videoView")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_image(self, image: QImage) -> None:
        self._source = image
        self._render()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._render()

    def _render(self) -> None:
        if self._source is None:
            return
        pixmap = QPixmap.fromImage(self._source)
        pixmap = pixmap.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                Qt.TransformationMode.SmoothTransformation)
        self.setPixmap(pixmap)


class VideoPanel(QFrame):
    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("videoPanel")
        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.video_view = VideoView()
        layout.addWidget(self.video_view, 0, 0)

        self.live_badge = QLabel("● LIVE")
        self.live_badge.setObjectName("liveBadge")
        self.live_badge.setProperty("state", "starting")
        layout.addWidget(self.live_badge, 0, 0,
                         Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)

    def set_live_state(self, state: str) -> None:
        if self.live_badge.property("state") != state:
            self.live_badge.setProperty("state", state)
            repolish(self.live_badge)
            if state == "live":
                self.live_badge.setText("● LIVE")
            elif state == "error":
                self.live_badge.setText("● ERROR")
            else:
                self.live_badge.setText("● STARTING")


class HistoryWidget(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.values: list[Optional[bool]] = []
        self.setMinimumHeight(84)
        self.setObjectName("historyWidget")
        self._surface = "#292A2D"
        self._border = "#3C4043"
        self._muted = "#9AA0A6"

    def set_theme(self, surface: str, border: str, muted: str) -> None:
        self._surface = surface
        self._border = border
        self._muted = muted
        self.update()

    def set_values(self, values: list[Optional[bool]]) -> None:
        self.values = values
        self.update()

    def paintEvent(self, event: Any) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = self.rect().adjusted(1, 1, -1, -1)
        painter.setPen(QPen(QColor(self._border), 1))
        painter.setBrush(QColor(self._surface))
        painter.drawRoundedRect(rect, 10, 10)

        if not self.values:
            painter.setPen(QColor(self._muted))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "Posture history will appear here")
            return

        available_width = max(1, rect.width() - 16)
        bar_width = available_width / max(1, len(self.values))
        baseline = rect.bottom() - 10
        bar_gap = max(1, int(bar_width * 0.18))

        for index, value in enumerate(self.values):
            x = rect.left() + 8 + index * bar_width + bar_gap / 2
            width = max(2, int(bar_width - bar_gap))
            if value is True:
                color = QColor(BRAND_BAD)
                height = rect.height() - 20
            elif value is False:
                color = QColor(BRAND_GOOD)
                height = int((rect.height() - 20) * 0.58)
            else:
                color = QColor(self._muted)
                height = int((rect.height() - 20) * 0.28)

            bar_rect_x = int(x)
            bar_rect_y = baseline - height
            painter.setBrush(color)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(bar_rect_x, bar_rect_y, width, height, 2, 2)


class MetricCard(QFrame):
    def __init__(self, title: str, value: str = "—", accent: str = "primary") -> None:
        super().__init__()
        self.setObjectName("metricCard")
        self.setProperty("accent", accent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(6)

        title_label = QLabel(title.upper())
        title_label.setObjectName("metricTitle")
        self.value_label = QLabel(value)
        self.value_label.setObjectName("metricValue")

        layout.addWidget(title_label)
        layout.addWidget(self.value_label)

    def set_value(self, value: str) -> None:
        self.value_label.setText(value)

    def set_accent(self, accent: str) -> None:
        if self.property("accent") != accent:
            self.setProperty("accent", accent)
            repolish(self)


# ---------------------------------------------------------------------------
# Ergonomic micro-break dialog
# ---------------------------------------------------------------------------

MICRO_EXERCISES: tuple[tuple[str, str], ...] = (
    ("👁️ Eye Rest (20-20-20 Rule)", "Look at an object 20 feet away for 20 seconds."),
    ("🙆‍♂️ Neck Rolls", "Slowly roll your head in a circle 5 times."),
    ("🧘‍♀️ Shoulder Retraction", "Pull shoulders back and hold for 10 seconds."),
)


class ActivityDialog(QDialog):
    """Modal micro-exercise prompt ("activity page").

    Shared by two triggers: the scheduled smart-break countdown, and the
    posture engine's on-screen popup alert when bad posture has persisted
    too long. The heading/subheading are parametrized so each trigger can
    explain itself appropriately while reusing the same exercise list and
    layout.
    """

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        heading: str = "Time for a quick reset",
        subheading: str = "Run through these three micro-exercises before you continue working.",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Ergonomic Micro-Break")
        self.setModal(True)
        self.setMinimumWidth(380)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(14)

        heading_label = QLabel(heading)
        heading_label.setObjectName("largeStatus")
        subheading_label = QLabel(subheading)
        subheading_label.setWordWrap(True)
        subheading_label.setObjectName("mutedLabel")
        layout.addWidget(heading_label)
        layout.addWidget(subheading_label)

        exercises_frame = QFrame()
        exercises_frame.setObjectName("sectionCard")
        exercises_layout = QVBoxLayout(exercises_frame)
        exercises_layout.setContentsMargins(16, 14, 16, 14)
        exercises_layout.setSpacing(12)

        for title, description in MICRO_EXERCISES:
            title_label = QLabel(title)
            title_label.setObjectName("appTitle")
            title_label.setStyleSheet("font-size: 15px;")
            description_label = QLabel(description)
            description_label.setWordWrap(True)
            description_label.setObjectName("mutedLabel")
            exercises_layout.addWidget(title_label)
            exercises_layout.addWidget(description_label)

        layout.addWidget(exercises_frame)

        button_box = QDialogButtonBox()
        resume_button = QPushButton("Done & Resume Focus")
        resume_button.setObjectName("primaryButton")
        resume_button.setDefault(True)
        resume_button.clicked.connect(self.accept)
        button_box.addButton(resume_button, QDialogButtonBox.ButtonRole.AcceptRole)
        layout.addWidget(button_box)


class DurationSpinBox(QSpinBox):
    """Seconds-based duration spinner covering 1 second up to 1 hour.

    Replaces the old minutes-only spinner (5-120 min) so the break/exercise
    timer can be set anywhere from 1 second to a full hour. The up/down
    arrows accelerate their step size as the value grows so reaching the far
    end doesn't take thousands of individual clicks, while fine one-second
    control near the low end is preserved.
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setRange(1, 3600)
        self.setSuffix(" sec")
        self.setValue(1200)

    def stepBy(self, steps: int) -> None:
        value = self.value()
        if value >= 600:
            increment = 60
        elif value >= 120:
            increment = 15
        elif value >= 30:
            increment = 5
        else:
            increment = 1
        self.setValue(int(clamp(value + steps * increment, self.minimum(), self.maximum())))


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.settings = QSettings(APP_NAME)
        self.latest_metadata: dict[str, Any] = {}

        camera_index = int(self.settings.value("camera", 0))
        profile_name = str(self.settings.value("profile", "Balanced"))
        if profile_name not in PERFORMANCE_PROFILES:
            profile_name = "Balanced"

        self.worker = VisionWorker(camera_index, profile_name)
        self.worker.frame_ready.connect(self._on_frame)
        self.worker.message.connect(self.statusBar().showMessage)
        self.worker.fatal_error.connect(self._on_fatal_error)
        self.worker.posture_alert_triggered.connect(self._play_posture_chime)
        self.worker.posture_popup_requested.connect(self._show_posture_activity_popup)
        self._activity_dialog_open = False

        self.setWindowTitle(f"{APP_NAME} · {APP_VERSION}")
        self.setMinimumSize(1120, 720)
        self.resize(int(self.settings.value("window_width", 1320)), int(self.settings.value("window_height", 860)))

        self._sound_effect: Optional["QSoundEffect"] = None
        self._init_sound_effect()

        self._build_ui()
        self._build_menu()
        self._install_shortcuts()
        self._restore_preferences()
        self._apply_theme(self.theme_combo.currentText())
        self._init_break_timer()

        self.worker.start()

    # -- UI construction ---------------------------------------------------

    def _wrap_scroll_page(self, page: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(page)
        return scroll

    @staticmethod
    def _make_checkbox(text: str, slot: Any) -> QCheckBox:
        """Every toggle in this app defaults to checked; consolidate that."""
        box = QCheckBox(text)
        box.setChecked(True)
        box.toggled.connect(slot)
        return box

    def _make_break_spinbox(self) -> DurationSpinBox:
        """Overview and Settings each host a copy of the same break-interval spinner.

        Adjustable from 1 second up to 1 hour (see DurationSpinBox).
        """
        spin = DurationSpinBox()
        spin.valueChanged.connect(self._on_break_interval_changed)
        return spin

    @staticmethod
    def _make_sensitivity_row(title: str, slot: Any) -> tuple[QVBoxLayout, QLabel, QSlider]:
        """Posture and Zoom tabs each host an identical labeled sensitivity slider."""
        header = QHBoxLayout()
        title_label = QLabel(title)
        title_label.setObjectName("sectionLabel")
        value_label = QLabel("100%")
        value_label.setObjectName("mutedLabel")
        header.addWidget(title_label)
        header.addStretch()
        header.addWidget(value_label)

        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(50, 150)
        slider.setValue(100)
        slider.valueChanged.connect(slot)

        container = QVBoxLayout()
        container.addLayout(header)
        container.addWidget(slider)
        return container, value_label, slider

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)

        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(24, 20, 24, 16)
        root_layout.setSpacing(18)
        root_layout.addWidget(self._build_header())

        content_layout = QHBoxLayout()
        content_layout.setSpacing(18)
        root_layout.addLayout(content_layout, 1)

        video_column = QVBoxLayout()
        video_column.setSpacing(14)

        self.video_panel = VideoPanel()
        self.video_view = self.video_panel.video_view
        video_column.addWidget(self.video_panel, 1)

        history_header = QHBoxLayout()
        history_title = QLabel("POSTURE HISTORY")
        history_title.setObjectName("sectionLabel")
        self.history_summary = QLabel("Waiting for calibration")
        self.history_summary.setObjectName("mutedLabel")
        history_header.addWidget(history_title)
        history_header.addStretch()
        history_header.addWidget(self.history_summary)
        video_column.addLayout(history_header)

        self.history_widget = HistoryWidget()
        video_column.addWidget(self.history_widget)
        content_layout.addLayout(video_column, 1)

        self.sidebar = QFrame()
        self.sidebar.setObjectName("sidebar")
        self.sidebar.setFixedWidth(380)

        sidebar_layout = QVBoxLayout(self.sidebar)
        sidebar_layout.setContentsMargins(16, 16, 16, 16)
        sidebar_layout.setSpacing(14)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.addTab(self._wrap_scroll_page(self._build_overview_tab()), "Overview")
        self.tabs.addTab(self._wrap_scroll_page(self._build_posture_tab()), "Posture")
        self.tabs.addTab(self._wrap_scroll_page(self._build_zoom_tab()), "Zoom")
        self.tabs.addTab(self._wrap_scroll_page(self._build_settings_tab()), "Settings")
        sidebar_layout.addWidget(self.tabs)
        content_layout.addWidget(self.sidebar)

        footer = QHBoxLayout()
        footer.setSpacing(8)
        footer_credit = QLabel(f"Developed by {AUTHOR_NAME}")
        footer_credit.setObjectName("footerCredit")
        footer_version = QLabel(f"Version {APP_VERSION}")
        footer_version.setObjectName("mutedLabel")
        footer.addWidget(footer_credit)
        footer.addStretch()
        footer.addWidget(footer_version)
        root_layout.addLayout(footer)

        self.setStatusBar(QStatusBar())
        self.statusBar().setSizeGripEnabled(False)
        self.statusBar().showMessage(f"Developed by {AUTHOR_NAME} · Starting vision engine…")

    def _build_header(self) -> QFrame:
        header = QFrame()
        header.setObjectName("headerBar")
        layout = QHBoxLayout(header)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(16)

        brand_badge = QLabel("C")
        brand_badge.setObjectName("brandBadge")
        brand_badge.setFixedSize(44, 44)
        brand_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)

        brand_column = QVBoxLayout()
        brand_column.setSpacing(2)
        title = QLabel(APP_NAME)
        title.setObjectName("appTitle")
        subtitle = QLabel("Posture coaching and hands-free zoom control")
        subtitle.setObjectName("appSubtitle")
        credit = QLabel(f"Created by {AUTHOR_NAME}")
        credit.setObjectName("authorCredit")
        brand_column.addWidget(title)
        brand_column.addWidget(subtitle)
        brand_column.addWidget(credit)

        brand_row = QHBoxLayout()
        brand_row.setSpacing(14)
        brand_row.addWidget(brand_badge)
        brand_row.addLayout(brand_column)
        layout.addLayout(brand_row)
        layout.addStretch()

        controls = QFrame()
        controls.setObjectName("headerControls")
        controls_layout = QHBoxLayout(controls)
        controls_layout.setContentsMargins(12, 8, 12, 8)
        controls_layout.setSpacing(10)

        self.engine_indicator = QLabel("●  STARTING")
        self.engine_indicator.setObjectName("engineIndicator")

        self.camera_combo = QComboBox()
        self.camera_combo.setAccessibleName("Camera selection")
        self.camera_combo.setMinimumWidth(150)
        for camera_index in range(6):
            self.camera_combo.addItem(f"Camera {camera_index + 1}", camera_index)
        self.camera_combo.currentIndexChanged.connect(self._on_camera_changed)

        self.profile_combo = QComboBox()
        self.profile_combo.setAccessibleName("Performance profile")
        self.profile_combo.addItems(PERFORMANCE_PROFILES.keys())
        self.profile_combo.setMinimumWidth(138)
        self.profile_combo.currentTextChanged.connect(self._on_profile_changed)

        controls_layout.addWidget(self.engine_indicator)
        controls_layout.addWidget(self.camera_combo)
        controls_layout.addWidget(self.profile_combo)
        layout.addWidget(controls)
        return header

    def _build_overview_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 14, 4, 4)
        layout.setSpacing(12)

        self.status_card = QFrame()
        self.status_card.setObjectName("statusCard")
        status_layout = QVBoxLayout(self.status_card)
        status_layout.setContentsMargins(18, 16, 18, 16)
        status_layout.setSpacing(7)

        self.overall_status = QLabel("Getting ready")
        self.overall_status.setObjectName("largeStatus")
        self.status_detail = QLabel("Keep your face and upper body visible.")
        self.status_detail.setWordWrap(True)
        self.status_detail.setObjectName("mutedLabel")
        status_layout.addWidget(self.overall_status)
        status_layout.addWidget(self.status_detail)
        layout.addWidget(self.status_card)

        metrics = QGridLayout()
        metrics.setHorizontalSpacing(10)
        metrics.setVerticalSpacing(10)

        self.session_metric = MetricCard("Session", "00:00", "primary")
        self.good_metric = MetricCard("Good posture", "0.0%", "good")
        self.confidence_metric = MetricCard("Confidence", "—", "iris")
        self.zoom_metric = MetricCard("Zoom", "100%", "primary")
        metrics.addWidget(self.session_metric, 0, 0)
        metrics.addWidget(self.good_metric, 0, 1)
        metrics.addWidget(self.confidence_metric, 1, 0)
        metrics.addWidget(self.zoom_metric, 1, 1)
        layout.addLayout(metrics)

        self.health_score_metric = MetricCard("Ergonomic Health Score", "—", "good")
        layout.addWidget(self.health_score_metric)

        toggles_section = QLabel("SYSTEM TOGGLES")
        toggles_section.setObjectName("sectionLabel")
        layout.addWidget(toggles_section)

        toggles_frame = QFrame()
        toggles_frame.setObjectName("sectionCard")
        toggles_layout = QVBoxLayout(toggles_frame)
        toggles_layout.setContentsMargins(14, 12, 14, 12)
        toggles_layout.setSpacing(10)

        self.overview_posture_alerts_check = self._make_checkbox("Posture engine alerts", self._set_posture_alerts)
        self.overview_zoom_check = self._make_checkbox("Zoom engine macros", self._set_zoom_enabled)
        self.overview_notify_check = self._make_checkbox(
            "Notification + sound chime", self._set_notify_sound)
        self.overview_popup_check = self._make_checkbox(
            "On-screen activity popup", self._set_popup_alert)
        for checkbox in (
            self.overview_posture_alerts_check, self.overview_zoom_check,
            self.overview_notify_check, self.overview_popup_check,
        ):
            toggles_layout.addWidget(checkbox)
        layout.addWidget(toggles_frame)

        break_section = QLabel("SMART BREAK TIMER")
        break_section.setObjectName("sectionLabel")
        layout.addWidget(break_section)

        break_frame = QFrame()
        break_frame.setObjectName("sectionCard")
        break_layout = QVBoxLayout(break_frame)
        break_layout.setContentsMargins(14, 12, 14, 12)
        break_layout.setSpacing(8)

        break_row = QHBoxLayout()
        break_label = QLabel("Remind me every")
        self.overview_break_spin = self._make_break_spinbox()
        self.overview_break_hint = QLabel()
        self.overview_break_hint.setObjectName("mutedLabel")
        break_row.addWidget(break_label)
        break_row.addWidget(self.overview_break_spin)
        break_row.addWidget(self.overview_break_hint)
        break_row.addStretch()
        break_layout.addLayout(break_row)

        self.next_break_label = QLabel("Next break in 20:00")
        self.next_break_label.setObjectName("mutedLabel")
        break_layout.addWidget(self.next_break_label)
        layout.addWidget(break_frame)

        section = QLabel("QUICK ACTIONS")
        section.setObjectName("sectionLabel")
        layout.addWidget(section)

        good_button = QPushButton("Calibrate good posture")
        good_button.setObjectName("primaryButton")
        good_button.clicked.connect(lambda: self.worker.send_command("calibrate_good"))

        bad_button = QPushButton("Calibrate bad posture")
        bad_button.clicked.connect(lambda: self.worker.send_command("calibrate_bad"))

        zoom_button = QPushButton("Recalibrate zoom distance")
        zoom_button.clicked.connect(lambda: self.worker.send_command("calibrate_zoom"))

        layout.addWidget(good_button)
        layout.addWidget(bad_button)
        layout.addWidget(zoom_button)
        layout.addStretch()

        reset_session_button = QPushButton("Reset session statistics")
        reset_session_button.setObjectName("quietButton")
        reset_session_button.clicked.connect(self._reset_session)
        layout.addWidget(reset_session_button)
        return page

    def _build_posture_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 14, 4, 4)
        layout.setSpacing(12)

        self.posture_status_label = QLabel("Calibration required")
        self.posture_status_label.setObjectName("largeStatus")
        self.posture_description = QLabel(
            "Record one natural upright posture and one posture you want the application to identify as unhealthy."
        )
        self.posture_description.setWordWrap(True)
        self.posture_description.setObjectName("mutedLabel")
        layout.addWidget(self.posture_status_label)
        layout.addWidget(self.posture_description)

        self.posture_calibration_progress = QProgressBar()
        self.posture_calibration_progress.setRange(0, 100)
        self.posture_calibration_progress.setTextVisible(False)
        layout.addWidget(self.posture_calibration_progress)

        calibration_grid = QGridLayout()
        self.good_calibration_button = QPushButton("S · Record good")
        self.good_calibration_button.setObjectName("goodButton")
        self.good_calibration_button.clicked.connect(lambda: self.worker.send_command("calibrate_good"))
        self.bad_calibration_button = QPushButton("B · Record bad")
        self.bad_calibration_button.setObjectName("badButton")
        self.bad_calibration_button.clicked.connect(lambda: self.worker.send_command("calibrate_bad"))
        calibration_grid.addWidget(self.good_calibration_button, 0, 0)
        calibration_grid.addWidget(self.bad_calibration_button, 0, 1)
        layout.addLayout(calibration_grid)

        sensitivity_row, self.posture_sensitivity_value, self.posture_sensitivity_slider = (
            self._make_sensitivity_row("Detection sensitivity", self._on_posture_sensitivity_changed)
        )
        layout.addLayout(sensitivity_row)

        confidence_title = QLabel("Detection confidence")
        confidence_title.setObjectName("sectionLabel")
        layout.addWidget(confidence_title)

        self.posture_confidence_bar = QProgressBar()
        self.posture_confidence_bar.setRange(0, 100)
        self.posture_confidence_bar.setFormat("%p%")
        layout.addWidget(self.posture_confidence_bar)

        self.bad_duration_label = QLabel("Bad posture duration: 0.0s")
        self.bad_duration_label.setObjectName("mutedLabel")
        layout.addWidget(self.bad_duration_label)

        self.posture_alerts_check = self._make_checkbox(
            "Enable posture alerts (pulse border + notifications)", self._set_posture_alerts)
        layout.addWidget(self.posture_alerts_check)

        self.posture_notify_check = self._make_checkbox(
            "Notification + sound chime", self._set_notify_sound)
        layout.addWidget(self.posture_notify_check)

        self.posture_popup_check = self._make_checkbox(
            "On-screen activity popup", self._set_popup_alert)
        layout.addWidget(self.posture_popup_check)
        layout.addStretch()

        clear_button = QPushButton("Clear posture calibration")
        clear_button.setObjectName("quietButton")
        clear_button.clicked.connect(self._clear_posture_calibration)
        layout.addWidget(clear_button)
        return page

    def _build_zoom_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 14, 4, 4)
        layout.setSpacing(12)

        self.zoom_status_label = QLabel("Calibrating")
        self.zoom_status_label.setObjectName("largeStatus")
        self.zoom_description = QLabel(
            "Sit naturally and look toward the screen while the initial viewing distance is measured."
        )
        self.zoom_description.setWordWrap(True)
        self.zoom_description.setObjectName("mutedLabel")
        layout.addWidget(self.zoom_status_label)
        layout.addWidget(self.zoom_description)

        self.zoom_calibration_progress = QProgressBar()
        self.zoom_calibration_progress.setRange(0, 100)
        self.zoom_calibration_progress.setTextVisible(False)
        layout.addWidget(self.zoom_calibration_progress)

        zoom_metrics = QGridLayout()
        zoom_metrics.setSpacing(10)
        self.iris_metric = MetricCard("Iris distance", "—")
        self.baseline_metric = MetricCard("Baseline", "—")
        self.target_zoom_metric = MetricCard("Target", "100%")
        self.current_zoom_metric = MetricCard("Current", "100%")
        zoom_metrics.addWidget(self.iris_metric, 0, 0)
        zoom_metrics.addWidget(self.baseline_metric, 0, 1)
        zoom_metrics.addWidget(self.target_zoom_metric, 1, 0)
        zoom_metrics.addWidget(self.current_zoom_metric, 1, 1)
        layout.addLayout(zoom_metrics)

        self.zoom_enabled_check = self._make_checkbox(
            "Enable automatic application zoom (Zoom macros)", self._set_zoom_enabled)
        layout.addWidget(self.zoom_enabled_check)

        sensitivity_row, self.zoom_sensitivity_value, self.zoom_sensitivity_slider = (
            self._make_sensitivity_row("Distance sensitivity", self._on_zoom_sensitivity_changed)
        )
        layout.addLayout(sensitivity_row)

        recalibrate_button = QPushButton("R · Recalibrate viewing distance")
        recalibrate_button.setObjectName("primaryButton")
        recalibrate_button.clicked.connect(lambda: self.worker.send_command("calibrate_zoom"))
        layout.addWidget(recalibrate_button)
        layout.addStretch()

        note = QLabel("Zoom commands are sent to the currently focused application using Ctrl + and Ctrl −.")
        note.setWordWrap(True)
        note.setObjectName("mutedLabel")
        layout.addWidget(note)
        return page

    def _build_settings_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 14, 4, 4)
        layout.setSpacing(12)

        author_card = QFrame()
        author_card.setObjectName("authorCard")
        author_layout = QVBoxLayout(author_card)
        author_layout.setContentsMargins(16, 14, 16, 14)
        author_layout.setSpacing(4)

        author_heading = QLabel("APPLICATION")
        author_heading.setObjectName("sectionLabel")
        author_name = QLabel(AUTHOR_NAME)
        author_name.setObjectName("authorName")
        author_role = QLabel("Designer & Developer")
        author_role.setObjectName("mutedLabel")
        author_note = QLabel(
            f"{APP_NAME} is an original application authored by {AUTHOR_NAME}. "
            "All vision processing runs locally on your device."
        )
        author_note.setWordWrap(True)
        author_note.setObjectName("mutedLabel")
        author_layout.addWidget(author_heading)
        author_layout.addWidget(author_name)
        author_layout.addWidget(author_role)
        author_layout.addWidget(author_note)
        layout.addWidget(author_card)

        appearance_title = QLabel("APPEARANCE")
        appearance_title.setObjectName("sectionLabel")
        layout.addWidget(appearance_title)

        self.theme_combo = QComboBox()
        self.theme_combo.addItems(("Dark", "Light"))
        self.theme_combo.currentTextChanged.connect(self._on_theme_changed)
        layout.addWidget(self.theme_combo)

        alerts_title = QLabel("ALERTS")
        alerts_title.setObjectName("sectionLabel")
        layout.addWidget(alerts_title)

        self.settings_notify_check = self._make_checkbox(
            "Notification + sound chime", self._set_notify_sound)
        layout.addWidget(self.settings_notify_check)

        self.settings_popup_check = self._make_checkbox(
            "On-screen activity popup", self._set_popup_alert)
        layout.addWidget(self.settings_popup_check)

        break_timer_title = QLabel("SMART BREAK TIMER")
        break_timer_title.setObjectName("sectionLabel")
        layout.addWidget(break_timer_title)

        break_timer_row = QHBoxLayout()
        break_timer_label = QLabel("Ergonomic micro-break every")
        self.settings_break_spin = self._make_break_spinbox()
        self.settings_break_hint = QLabel()
        self.settings_break_hint.setObjectName("mutedLabel")
        break_timer_row.addWidget(break_timer_label)
        break_timer_row.addWidget(self.settings_break_spin)
        break_timer_row.addWidget(self.settings_break_hint)
        break_timer_row.addStretch()
        layout.addLayout(break_timer_row)

        privacy_title = QLabel("PRIVACY & PROCESSING")
        privacy_title.setObjectName("sectionLabel")
        layout.addWidget(privacy_title)

        privacy_text = QLabel("Camera frames are processed locally and are never uploaded or stored by this application.")
        privacy_text.setWordWrap(True)
        privacy_text.setObjectName("mutedLabel")
        layout.addWidget(privacy_text)

        performance_title = QLabel("PERFORMANCE")
        performance_title.setObjectName("sectionLabel")
        layout.addWidget(performance_title)

        self.fps_label = QLabel("Frame rate: —")
        self.fps_label.setObjectName("mutedLabel")
        self.profile_label = QLabel("Profile: Balanced")
        self.profile_label.setObjectName("mutedLabel")
        self.face_state_label = QLabel("Face tracking: waiting")
        self.face_state_label.setObjectName("mutedLabel")
        layout.addWidget(self.fps_label)
        layout.addWidget(self.profile_label)
        layout.addWidget(self.face_state_label)

        shortcuts_title = QLabel("KEYBOARD SHORTCUTS")
        shortcuts_title.setObjectName("sectionLabel")
        layout.addWidget(shortcuts_title)

        shortcuts = QLabel(
            "S   Calibrate good posture\n"
            "B   Calibrate bad posture\n"
            "R   Recalibrate zoom\n"
            "Ctrl+Shift+Z   Toggle automatic zoom\n"
            "Ctrl+Shift+N   Toggle notifications\n"
            "Q or Esc   Quit"
        )
        shortcuts.setObjectName("mutedLabel")
        shortcuts.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(shortcuts)
        layout.addStretch()

        log_path = QLabel(f"Logs: {LOG_DIR / 'application.log'}")
        log_path.setWordWrap(True)
        log_path.setObjectName("mutedLabel")
        log_path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(log_path)
        return page

    def _build_menu(self) -> None:
        application_menu = self.menuBar().addMenu("&Application")
        reset_action = QAction("Reset session statistics", self)
        reset_action.triggered.connect(self._reset_session)
        application_menu.addAction(reset_action)
        application_menu.addSeparator()
        quit_action = QAction("Quit", self)
        quit_action.setShortcut(QKeySequence.StandardKey.Quit)
        quit_action.triggered.connect(self.close)
        application_menu.addAction(quit_action)

        calibration_menu = self.menuBar().addMenu("&Calibration")
        good_action = QAction("Record good posture", self)
        good_action.triggered.connect(lambda: self.worker.send_command("calibrate_good"))
        calibration_menu.addAction(good_action)
        bad_action = QAction("Record bad posture", self)
        bad_action.triggered.connect(lambda: self.worker.send_command("calibrate_bad"))
        calibration_menu.addAction(bad_action)
        zoom_action = QAction("Recalibrate zoom distance", self)
        zoom_action.triggered.connect(lambda: self.worker.send_command("calibrate_zoom"))
        calibration_menu.addAction(zoom_action)

        help_menu = self.menuBar().addMenu("&Help")
        about_action = QAction(f"About {APP_NAME}", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    def _install_shortcuts(self) -> None:
        self.shortcuts: list[QShortcut] = []
        bindings = (
            ("S", lambda: self.worker.send_command("calibrate_good")),
            ("B", lambda: self.worker.send_command("calibrate_bad")),
            ("R", lambda: self.worker.send_command("calibrate_zoom")),
            ("Q", self.close),
            ("Escape", self.close),
            ("Ctrl+Shift+Z", self._toggle_zoom),
            ("Ctrl+Shift+N", self._toggle_notifications),
        )
        for sequence, callback in bindings:
            shortcut = QShortcut(QKeySequence(sequence), self)
            shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
            shortcut.activated.connect(callback)
            self.shortcuts.append(shortcut)

    # -- Audio chimes ---------------------------------------------------------

    def _init_sound_effect(self) -> None:
        """Load an optional local chime asset for prolonged-slouch alerts.

        This always degrades safely: if QtMultimedia isn't installed, no
        chime asset is bundled next to the script, or loading otherwise
        fails, ``self._sound_effect`` is simply left as ``None`` and
        ``_play_posture_chime`` falls back to ``QApplication.beep()``.
        """
        if not QT_MULTIMEDIA_AVAILABLE:
            return
        chime_path = Path(__file__).resolve().parent / "assets" / "chime.wav"
        if not chime_path.exists():
            return
        try:
            effect = QSoundEffect(self)
            effect.setSource(QUrl.fromLocalFile(str(chime_path)))
            effect.setVolume(0.55)
            self._sound_effect = effect
        except Exception:
            LOGGER.exception("Could not initialize chime sound effect")

    def _play_posture_chime(self) -> None:
        """Play the slouch-alert chime, falling back to the system beep."""
        try:
            if self._sound_effect is not None and self._sound_effect.isLoaded():
                self._sound_effect.play()
            else:
                QApplication.beep()
        except Exception:
            LOGGER.exception("Chime playback failed; falling back to system beep")
            QApplication.beep()

    # -- Smart break timer ------------------------------------------------

    def _init_break_timer(self) -> None:
        """Start the recurring ergonomic micro-break countdown."""
        self.break_remaining_seconds = self.break_interval_seconds
        self.break_timer = QTimer(self)
        self.break_timer.setInterval(1000)
        self.break_timer.timeout.connect(self._on_break_tick)
        self._update_break_label()
        self.break_timer.start()

    def _on_break_tick(self) -> None:
        self.break_remaining_seconds -= 1
        if self.break_remaining_seconds <= 0:
            self._prompt_break()
        else:
            self._update_break_label()

    def _update_break_label(self) -> None:
        self.next_break_label.setText(f"Next break in {format_duration(self.break_remaining_seconds)}")

    def _update_break_hint_labels(self, seconds: int) -> None:
        text = f"≈ {format_duration(seconds)}"
        for label in (self.overview_break_hint, self.settings_break_hint):
            label.setText(text)

    def _show_activity_dialog(self, heading: Optional[str] = None, subheading: Optional[str] = None) -> None:
        """Show the micro-exercise dialog, guarding against two stacking at once."""
        if self._activity_dialog_open:
            return
        self._activity_dialog_open = True
        try:
            kwargs: dict[str, str] = {}
            if heading is not None:
                kwargs["heading"] = heading
            if subheading is not None:
                kwargs["subheading"] = subheading
            ActivityDialog(self, **kwargs).exec()
        finally:
            self._activity_dialog_open = False

    def _prompt_break(self) -> None:
        """Pause the countdown and show the modal micro-exercise dialog."""
        self.break_timer.stop()
        self._show_activity_dialog()
        self._restart_break_countdown()

    def _show_posture_activity_popup(self) -> None:
        """Raise the on-screen activity popup in response to prolonged bad posture."""
        self._show_activity_dialog(
            heading="You've been slouching for a while",
            subheading="Straighten up, then run through these micro-exercises before you continue.",
        )

    def _restart_break_countdown(self) -> None:
        self.break_remaining_seconds = self.break_interval_seconds
        self._update_break_label()
        self.break_timer.start()

    def _on_break_interval_changed(self, seconds: int) -> None:
        self.break_interval_seconds = seconds
        self.settings.setValue("break_interval_seconds", seconds)
        for spin in (self.overview_break_spin, self.settings_break_spin):
            if spin.value() != seconds:
                spin.blockSignals(True)
                spin.setValue(seconds)
                spin.blockSignals(False)
        self._update_break_hint_labels(seconds)
        self._restart_break_countdown()

    # -- Preferences ---------------------------------------------------------

    @staticmethod
    def _setting_bool(value: Any, default: bool) -> bool:
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in {"1", "true", "yes", "on"}

    def _restore_preferences(self) -> None:
        camera_index = int(self.settings.value("camera", 0))
        camera_combo_index = self.camera_combo.findData(camera_index)
        if camera_combo_index >= 0:
            self.camera_combo.blockSignals(True)
            self.camera_combo.setCurrentIndex(camera_combo_index)
            self.camera_combo.blockSignals(False)

        profile = str(self.settings.value("profile", "Balanced"))
        profile_index = self.profile_combo.findText(profile)
        if profile_index >= 0:
            self.profile_combo.blockSignals(True)
            self.profile_combo.setCurrentIndex(profile_index)
            self.profile_combo.blockSignals(False)

        posture_sensitivity = int(self.settings.value("posture_sensitivity", 100))
        zoom_sensitivity = int(self.settings.value("zoom_sensitivity", 100))
        self.posture_sensitivity_slider.setValue(int(clamp(posture_sensitivity, 50, 150)))
        self.zoom_sensitivity_slider.setValue(int(clamp(zoom_sensitivity, 50, 150)))

        zoom_enabled = self._setting_bool(self.settings.value("zoom_enabled", True), True)
        posture_alerts_enabled = self._setting_bool(self.settings.value("posture_alerts_enabled", True), True)

        # notify_sound_enabled replaces the older, independently-toggled
        # notifications_enabled / audio_alerts_enabled settings. Fall back to
        # either of those if present so an existing install doesn't have its
        # preference silently reset.
        legacy_notify_default = self._setting_bool(self.settings.value("notifications_enabled", True), True)
        legacy_audio_default = self._setting_bool(self.settings.value("audio_alerts_enabled", True), True)
        notify_sound_default = legacy_notify_default or legacy_audio_default
        notify_sound_enabled = self._setting_bool(
            self.settings.value("notify_sound_enabled", notify_sound_default), notify_sound_default)
        popup_alert_enabled = self._setting_bool(self.settings.value("popup_alert_enabled", True), True)

        self.zoom_enabled_check.setChecked(zoom_enabled)
        self.overview_zoom_check.setChecked(zoom_enabled)
        self.overview_posture_alerts_check.setChecked(posture_alerts_enabled)
        self.posture_alerts_check.setChecked(posture_alerts_enabled)
        for checkbox in (self.overview_notify_check, self.posture_notify_check, self.settings_notify_check):
            checkbox.setChecked(notify_sound_enabled)
        for checkbox in (self.overview_popup_check, self.posture_popup_check, self.settings_popup_check):
            checkbox.setChecked(popup_alert_enabled)

        # break_interval_seconds replaces the older minutes-only setting;
        # migrate an existing minutes value if present so upgrading doesn't
        # reset a user's chosen break cadence.
        legacy_minutes = self.settings.value("break_interval_minutes")
        legacy_seconds_default = int(legacy_minutes) * 60 if legacy_minutes is not None else 1200
        break_interval = int(self.settings.value("break_interval_seconds", legacy_seconds_default))
        break_interval = int(clamp(break_interval, 1, 3600))
        self.break_interval_seconds = break_interval
        for spin in (self.overview_break_spin, self.settings_break_spin):
            spin.blockSignals(True)
            spin.setValue(break_interval)
            spin.blockSignals(False)
        self._update_break_hint_labels(break_interval)

        theme = str(self.settings.value("theme", "Dark"))
        theme_index = self.theme_combo.findText(theme)
        if theme_index >= 0:
            self.theme_combo.blockSignals(True)
            self.theme_combo.setCurrentIndex(theme_index)
            self.theme_combo.blockSignals(False)

        self.worker.send_command("posture_sensitivity", posture_sensitivity / 100.0)
        self.worker.send_command("zoom_sensitivity", zoom_sensitivity / 100.0)
        self.worker.send_command("zoom_enabled", zoom_enabled)
        self.worker.send_command("posture_alerts_enabled", posture_alerts_enabled)
        self.worker.send_command("notify_sound_enabled", notify_sound_enabled)
        self.worker.send_command("popup_alert_enabled", popup_alert_enabled)

    # -- Event handlers -------------------------------------------------------

    @property
    def _status_palette(self) -> dict[str, str]:
        return STATUS_PALETTES["light" if self.theme_combo.currentText() == "Light" else "dark"]

    def _on_camera_changed(self, combo_index: int) -> None:
        camera_index = self.camera_combo.itemData(combo_index)
        if camera_index is None:
            return
        self.settings.setValue("camera", int(camera_index))
        self.worker.send_command("camera", int(camera_index))
        self.statusBar().showMessage(f"Switching to camera {int(camera_index) + 1}…")

    def _on_profile_changed(self, profile_name: str) -> None:
        if profile_name not in PERFORMANCE_PROFILES:
            return
        self.settings.setValue("profile", profile_name)
        self.worker.send_command("profile", profile_name)
        self.profile_label.setText(f"Profile: {profile_name}")
        self.statusBar().showMessage(f"{profile_name} performance profile enabled", 3000)

    def _on_posture_sensitivity_changed(self, value: int) -> None:
        self.posture_sensitivity_value.setText(f"{value}%")
        self.settings.setValue("posture_sensitivity", value)
        self.worker.send_command("posture_sensitivity", value / 100.0)

    def _on_zoom_sensitivity_changed(self, value: int) -> None:
        self.zoom_sensitivity_value.setText(f"{value}%")
        self.settings.setValue("zoom_sensitivity", value)
        self.worker.send_command("zoom_sensitivity", value / 100.0)

    def _on_theme_changed(self, theme: str) -> None:
        self.settings.setValue("theme", theme)
        self._apply_theme(theme)

    def _toggle_zoom(self) -> None:
        self.zoom_enabled_check.setChecked(not self.zoom_enabled_check.isChecked())

    def _toggle_notifications(self) -> None:
        self.settings_notify_check.setChecked(not self.settings_notify_check.isChecked())

    @staticmethod
    def _sync_checkboxes(checkboxes: tuple[QCheckBox, ...], checked: bool) -> None:
        for checkbox in checkboxes:
            if checkbox.isChecked() != checked:
                checkbox.blockSignals(True)
                checkbox.setChecked(checked)
                checkbox.blockSignals(False)

    def _set_posture_alerts(self, enabled: bool) -> None:
        self.settings.setValue("posture_alerts_enabled", enabled)
        self.worker.send_command("posture_alerts_enabled", enabled)
        self._sync_checkboxes((self.overview_posture_alerts_check, self.posture_alerts_check), enabled)

    def _set_zoom_enabled(self, enabled: bool) -> None:
        self.settings.setValue("zoom_enabled", enabled)
        self.worker.send_command("zoom_enabled", enabled)
        self._sync_checkboxes((self.overview_zoom_check, self.zoom_enabled_check), enabled)

    def _set_notify_sound(self, enabled: bool) -> None:
        self.settings.setValue("notify_sound_enabled", enabled)
        self.worker.send_command("notify_sound_enabled", enabled)
        self._sync_checkboxes(
            (self.overview_notify_check, self.posture_notify_check, self.settings_notify_check), enabled)

    def _set_popup_alert(self, enabled: bool) -> None:
        self.settings.setValue("popup_alert_enabled", enabled)
        self.worker.send_command("popup_alert_enabled", enabled)
        self._sync_checkboxes(
            (self.overview_popup_check, self.posture_popup_check, self.settings_popup_check), enabled)

    def _reset_session(self) -> None:
        self.worker.send_command("reset_session")
        self.statusBar().showMessage("Session statistics reset", 3000)

    def _clear_posture_calibration(self) -> None:
        response = QMessageBox.question(
            self, "Clear posture calibration?",
            "Both good and bad posture references will be removed. You will need to calibrate them again.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if response == QMessageBox.StandardButton.Yes:
            self.worker.send_command("clear_posture")
            self.statusBar().showMessage("Posture calibration cleared", 3000)

    def _on_frame(self, image: QImage, metadata: dict[str, Any]) -> None:
        self.latest_metadata = metadata
        self.video_view.set_image(image)
        self._update_dashboard(metadata)

    def _update_dashboard(self, data: dict[str, Any]) -> None:
        fps = float(data.get("fps", 0.0))
        status = str(data.get("posture_status", "unknown"))
        confidence = float(data.get("posture_confidence", 0.0))
        good_percentage = float(data.get("good_percentage", 0.0))
        bad_elapsed = float(data.get("bad_elapsed", 0.0))

        self.engine_indicator.setText("●  LIVE")
        self.engine_indicator.setProperty("state", "live")
        repolish(self.engine_indicator)
        self.video_panel.set_live_state("live")

        self.session_metric.set_value(format_duration(float(data.get("session_elapsed", 0.0))))
        self.good_metric.set_value(f"{good_percentage:.1f}%")
        self.confidence_metric.set_value(
            f"{confidence * 100:.0f}%" if status not in {"needs_calibration", "unknown"} else "—"
        )
        self.zoom_metric.set_value(f"{int(data.get('zoom_percentage', 100))}%")

        self.fps_label.setText(f"Frame rate: {fps:.1f} FPS")
        self.profile_label.setText(f"Profile: {data.get('profile', 'Balanced')}")
        self.face_state_label.setText(
            "Face tracking: visible" if data.get("face_detected") else "Face tracking: not detected"
        )
        self.history_widget.set_values(list(data.get("posture_history", [])))

        palette = self._status_palette

        if status == "good":
            heading, detail = "Good posture", "You are sitting close to your calibrated upright pose."
            color, summary = palette["good"], f"Good posture {good_percentage:.1f}%"
        elif status == "bad":
            heading = "Adjust your posture"
            detail = f"Unhealthy posture detected for {bad_elapsed:.1f} seconds."
            color, summary = palette["bad"], f"Bad posture {bad_elapsed:.1f}s"
        elif status == "calibrating_good":
            progress = int(float(data.get("posture_calibration_progress", 0.0)) * 100)
            heading, detail = "Recording good posture", f"Hold your natural upright position · {progress}%"
            color, summary = palette["good"], "Calibrating good posture"
        elif status == "calibrating_bad":
            progress = int(float(data.get("posture_calibration_progress", 0.0)) * 100)
            heading, detail = "Recording bad posture", f"Hold the posture you want to avoid · {progress}%"
            color, summary = palette["bad"], "Calibrating bad posture"
        elif status == "needs_calibration":
            heading, detail = "Calibration required", "Record both good and bad posture references."
            color, summary = palette["accent"], "Waiting for posture calibration"
        else:
            heading, detail = "Pose not detected", "Keep your ear and upper body visible to the camera."
            color, summary = palette["muted"], "No pose visible"

        self.overall_status.setText(heading)
        self.status_detail.setText(detail)
        self.overall_status.setStyleSheet(f"color: {color};")
        self.posture_status_label.setText(heading)
        self.posture_status_label.setStyleSheet(f"color: {color};")
        self.posture_description.setText(detail)
        self.history_summary.setText(summary)

        status_key = "good" if status == "good" else "bad" if status == "bad" else "accent" if status.startswith("calibrating") else "muted"
        self.status_card.setProperty("status", status_key)
        repolish(self.status_card)

        calibration_progress = int(float(data.get("posture_calibration_progress", 0.0)) * 100)
        self.posture_calibration_progress.setValue(calibration_progress)
        self.posture_confidence_bar.setValue(int(clamp(confidence * 100, 0, 100)))
        self.bad_duration_label.setText(f"Bad posture duration: {bad_elapsed:.1f}s")

        good_calibrated = bool(data.get("good_calibrated"))
        bad_calibrated = bool(data.get("bad_calibrated"))
        self.good_calibration_button.setText("S · Re-record good" if good_calibrated else "S · Record good")
        self.bad_calibration_button.setText("B · Re-record bad" if bad_calibrated else "B · Record bad")

        self._update_zoom_panel(data)

    def _update_zoom_panel(self, data: dict[str, Any]) -> None:
        calibrating = bool(data.get("zoom_calibrating"))
        enabled = bool(data.get("zoom_enabled"))
        face_detected = bool(data.get("face_detected"))

        iris_distance = data.get("iris_distance")
        baseline = data.get("iris_baseline")
        current_zoom = int(data.get("zoom_percentage", 100))
        target_zoom = float(data.get("zoom_target", 100.0))
        direction = str(data.get("zoom_direction", "stable"))

        self.iris_metric.set_value(f"{float(iris_distance):.1f} px" if iris_distance is not None else "—")
        self.baseline_metric.set_value(f"{float(baseline):.1f} px" if baseline is not None else "—")
        self.target_zoom_metric.set_value(f"{target_zoom:.0f}%")
        self.current_zoom_metric.set_value(f"{current_zoom}%")

        progress = int(float(data.get("zoom_calibration_progress", 0.0)) * 100)
        self.zoom_calibration_progress.setValue(progress)

        palette = self._status_palette

        if calibrating:
            self.zoom_status_label.setText("Calibrating distance")
            self.zoom_status_label.setStyleSheet(f"color: {palette['accent']};")
            self.zoom_description.setText("Sit naturally and look toward the screen until calibration completes.")
        elif not face_detected:
            self.zoom_status_label.setText("Face not detected")
            self.zoom_status_label.setStyleSheet(f"color: {palette['muted']};")
            self.zoom_description.setText("Keep both eyes visible to use distance-based zoom.")
        elif not enabled:
            self.zoom_status_label.setText("Automatic zoom paused")
            self.zoom_status_label.setStyleSheet(f"color: {palette['muted']};")
            self.zoom_description.setText("Distance tracking remains visible, but no zoom shortcuts are being sent.")
        elif direction == "in":
            self.zoom_status_label.setText("Zooming in")
            self.zoom_status_label.setStyleSheet(f"color: {palette['accent']};")
            self.zoom_description.setText("You are closer than the calibrated viewing distance.")
        elif direction == "out":
            self.zoom_status_label.setText("Zooming out")
            self.zoom_status_label.setStyleSheet(f"color: {palette['accent']};")
            self.zoom_description.setText("You are farther away than the calibrated viewing distance.")
        else:
            self.zoom_status_label.setText("At target")
            self.zoom_status_label.setStyleSheet(f"color: {palette['good']};")
            self.zoom_description.setText("The current zoom level matches your viewing distance.")

    def _on_fatal_error(self, message: str) -> None:
        LOGGER.error("Fatal vision error: %s", message)
        self.engine_indicator.setText("●  ERROR")
        self.engine_indicator.setProperty("state", "error")
        repolish(self.engine_indicator)
        self.video_panel.set_live_state("error")
        QMessageBox.critical(
            self, "Vision engine error",
            "The camera processing engine encountered an unrecoverable error:\n\n"
            f"{message}\n\nMore information is available in:\n{LOG_DIR / 'application.log'}",
        )

    def _show_about(self) -> None:
        QMessageBox.about(
            self, f"About {APP_NAME}",
            f"<h2>{APP_NAME}</h2>"
            f"<p style='margin-top:4px;'>Version {APP_VERSION}</p>"
            f"<p>A local, privacy-friendly posture coach and hands-free distance zoom controller.</p>"
            f"<hr>"
            f"<p><b>Author</b><br>{AUTHOR_NAME}<br>"
            f"<span style='color:#5F6368;'>Designer &amp; Developer</span></p>"
            f"<p>Powered by OpenCV, MediaPipe, NumPy, PyAutoGUI and Qt.</p>"
            f"<p style='color:#5F6368;font-size:12px;'>© {AUTHOR_NAME}. All rights reserved.</p>",
        )

    # -- Theme -----------------------------------------------------------------

    def _apply_theme(self, theme: str) -> None:
        light = theme == "Light"

        if light:
            palette = {
                "background": "#F8F9FA", "panel": "#FFFFFF", "panel_alt": "#F1F3F4",
                "border": "#DADCE0", "text": "#202124", "muted": "#5F6368",
                "hover": "#E8EAED", "input": "#F1F3F4", "video": "#1F1F1F",
                "header": "#FFFFFF", "shadow": "rgba(60,64,67,0.08)",
            }
        else:
            palette = {
                "background": "#17181B", "panel": "#222327", "panel_alt": "#2A2B30",
                "border": "#3A3B40", "text": "#ECEFF4", "muted": "#9AA0A6",
                "hover": "#323338", "input": "#2A2B30", "video": "#0D0E10",
                "header": "#1E1F23", "shadow": "rgba(0,0,0,0.25)",
            }

        accent = BRAND_ACCENT
        good = BRAND_GOOD
        bad = BRAND_BAD

        self.history_widget.set_theme(palette["panel"], palette["border"], palette["muted"])

        self.setStyleSheet(f"""
        * {{
            font-family: "Segoe UI Variable", "Segoe UI", "Google Sans", Roboto, "Helvetica Neue", Arial, sans-serif;
            font-size: 13px;
            color: {palette["text"]};
        }}
        QMainWindow, QWidget#root {{ background: {palette["background"]}; }}
        QMenuBar {{ background: {palette["background"]}; border-bottom: 1px solid {palette["border"]}; padding: 4px; }}
        QMenuBar::item {{ padding: 7px 12px; border-radius: 6px; }}
        QMenuBar::item:selected, QMenu::item:selected {{ background: {palette["hover"]}; }}
        QMenu {{ background: {palette["panel"]}; border: 1px solid {palette["border"]}; padding: 6px; border-radius: 8px; }}
        QMenu::item {{ padding: 8px 30px 8px 12px; border-radius: 6px; }}

        QFrame#headerBar {{
            background: {palette["header"]}; border: 1px solid {palette["border"]}; border-radius: 14px;
        }}
        QFrame#headerControls {{
            background: {palette["panel_alt"]}; border: 1px solid {palette["border"]}; border-radius: 10px;
        }}
        QLabel#brandBadge {{
            color: #FFFFFF; font-size: 20px; font-weight: 700;
            background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 {accent}, stop:1 #1557B0);
            border-radius: 12px;
        }}
        QLabel#appTitle {{ font-size: 21px; font-weight: 600; letter-spacing: -0.3px; }}
        QLabel#appSubtitle, QLabel#mutedLabel {{ color: {palette["muted"]}; }}
        QLabel#authorCredit, QLabel#footerCredit {{ color: {accent}; font-size: 12px; font-weight: 600; }}
        QLabel#authorName {{ font-size: 18px; font-weight: 600; letter-spacing: -0.2px; }}
        QLabel#sectionLabel, QLabel#metricTitle {{
            color: {palette["muted"]}; font-size: 10px; font-weight: 600; letter-spacing: 1px;
        }}
        QLabel#largeStatus {{ font-size: 20px; font-weight: 600; letter-spacing: -0.2px; }}
        QLabel#metricValue {{ font-size: 20px; font-weight: 600; letter-spacing: -0.3px; }}

        QLabel#engineIndicator {{
            color: {accent}; font-size: 11px; font-weight: 600; padding: 7px 12px;
            background: {palette["panel"]}; border: 1px solid {palette["border"]}; border-radius: 8px;
        }}
        QLabel#engineIndicator[state="live"] {{ color: {good}; }}
        QLabel#engineIndicator[state="error"] {{ color: {bad}; }}

        QFrame#videoPanel {{
            background: {palette["video"]}; border: 1px solid {palette["border"]}; border-radius: 14px;
        }}
        QLabel#videoView {{
            color: {palette["muted"]}; background: transparent; border: none; border-radius: 14px;
        }}
        QLabel#liveBadge {{
            color: {palette["muted"]}; font-size: 11px; font-weight: 600;
            background: rgba(0, 0, 0, 0.55); padding: 6px 12px; margin: 12px;
            border-radius: 999px; border: 1px solid rgba(255, 255, 255, 0.12);
        }}
        QLabel#liveBadge[state="live"] {{ color: {good}; }}
        QLabel#liveBadge[state="error"] {{ color: {bad}; }}

        QFrame#sidebar, QFrame#sectionCard, QFrame#authorCard {{
            background: {palette["panel"]}; border: 1px solid {palette["border"]}; border-radius: 14px;
        }}
        QFrame#statusCard {{
            background: {palette["panel"]}; border: 1px solid {palette["border"]};
            border-left: 4px solid {accent}; border-radius: 14px;
        }}
        QFrame#statusCard[status="good"] {{ border-left-color: {good}; }}
        QFrame#statusCard[status="bad"] {{ border-left-color: {bad}; }}
        QFrame#statusCard[status="accent"] {{ border-left-color: {accent}; }}
        QFrame#statusCard[status="muted"] {{ border-left-color: {palette["muted"]}; }}
        QFrame#metricCard {{
            background: {palette["panel_alt"]}; border: 1px solid {palette["border"]}; border-radius: 12px;
            border-top: 3px solid {accent};
        }}
        QFrame#metricCard[accent="good"] {{ border-top-color: {good}; }}
        QFrame#metricCard[accent="iris"] {{ border-top-color: {BRAND_IRIS}; }}
        QFrame#metricCard[accent="primary"] {{ border-top-color: {accent}; }}

        QTabWidget::pane {{ border: none; background: transparent; }}
        QTabBar::tab {{
            color: {palette["muted"]}; background: transparent; border: none;
            padding: 10px 14px; margin-right: 4px; font-weight: 500;
        }}
        QTabBar::tab:hover {{ color: {palette["text"]}; background: {palette["hover"]}; border-radius: 8px; }}
        QTabBar::tab:selected {{
            color: {accent}; background: {palette["panel_alt"]}; border-radius: 8px; font-weight: 600;
        }}

        QScrollArea {{ background: transparent; border: none; }}
        QScrollBar:vertical {{
            width: 8px; background: transparent; margin: 4px 2px 4px 0;
        }}
        QScrollBar::handle:vertical {{
            background: {palette["border"]}; border-radius: 4px; min-height: 24px;
        }}
        QScrollBar::handle:vertical:hover {{ background: {palette["muted"]}; }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}

        QPushButton {{
            min-height: 36px; background: {palette["panel_alt"]}; border: 1px solid {palette["border"]};
            border-radius: 10px; padding: 0 16px; font-weight: 500;
        }}
        QPushButton:hover {{ background: {palette["hover"]}; border-color: {palette["muted"]}; }}
        QPushButton:pressed {{ padding-top: 1px; }}
        QPushButton#primaryButton {{
            color: #FFFFFF; background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {accent}, stop:1 #1557B0);
            border-color: {accent}; font-weight: 600;
        }}
        QPushButton#primaryButton:hover {{ background: #1B66C9; }}
        QPushButton#goodButton {{ color: #FFFFFF; background: {good}; border-color: {good}; font-weight: 600; }}
        QPushButton#badButton {{ color: #FFFFFF; background: {bad}; border-color: {bad}; font-weight: 600; }}
        QPushButton#quietButton {{
            color: {palette["muted"]}; background: transparent; border-color: {palette["border"]};
        }}
        QPushButton#quietButton:hover {{ color: {palette["text"]}; background: {palette["hover"]}; }}

        QComboBox {{
            min-height: 34px; background: {palette["input"]}; border: 1px solid {palette["border"]};
            border-radius: 9px; padding: 0 12px; font-weight: 500;
        }}
        QComboBox:hover {{ border-color: {accent}; }}
        QComboBox::drop-down {{ width: 24px; border: none; }}
        QComboBox QAbstractItemView {{
            background: {palette["panel"]}; border: 1px solid {palette["border"]};
            selection-background-color: {palette["hover"]}; outline: none; border-radius: 8px;
        }}

        QProgressBar {{
            min-height: 8px; max-height: 8px; color: transparent; background: {palette["input"]};
            border: none; border-radius: 4px;
        }}
        QProgressBar::chunk {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {accent}, stop:1 #4285F4); border-radius: 4px; }}

        QSlider::groove:horizontal {{ height: 5px; background: {palette["input"]}; border-radius: 3px; }}
        QSlider::sub-page:horizontal {{ background: {accent}; border-radius: 3px; }}
        QSlider::handle:horizontal {{
            width: 18px; height: 18px; margin: -7px 0; background: {accent};
            border: 2px solid {palette["panel"]}; border-radius: 9px;
        }}
        QSlider::handle:horizontal:hover {{ background: #4285F4; }}

        QCheckBox {{ spacing: 10px; }}
        QCheckBox::indicator {{
            width: 18px; height: 18px; border: 1px solid {palette["border"]}; border-radius: 5px;
            background: {palette["input"]};
        }}
        QCheckBox::indicator:checked {{ background: {accent}; border-color: {accent}; }}

        QStatusBar {{ color: {palette["muted"]}; background: {palette["background"]}; border-top: 1px solid {palette["border"]}; padding-left: 6px; }}
        QStatusBar::item {{ border: none; }}
        """)

    # -- Lifecycle ---------------------------------------------------------

    def closeEvent(self, event: QCloseEvent) -> None:
        self.settings.setValue("window_width", self.width())
        self.settings.setValue("window_height", self.height())
        self.settings.sync()

        if self.worker.isRunning():
            self.statusBar().showMessage("Shutting down vision engine…")
            self.worker.stop()
            self.worker.wait(3000)
            if self.worker.isRunning():
                LOGGER.warning("Vision worker did not stop in time; terminating")
                self.worker.terminate()
                self.worker.wait(1000)

        LOGGER.info("Application closed")
        event.accept()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> int:
    # Qt6 scales for High-DPI displays natively; AA_EnableHighDpiScaling and
    # AA_UseHighDpiPixmaps are Qt5-era attributes that are deprecated (and a
    # no-op) under PySide6/Qt6, so they are intentionally not set here.
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)

    icon_path = Path(__file__).resolve().parent / "icon.png"
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))

    window = MainWindow()
    window.show()

    LOGGER.info("%s %s started", APP_NAME, APP_VERSION)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
