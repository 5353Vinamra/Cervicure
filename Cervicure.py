"""Cervicure - local posture coach, analytics reporter, and hands-free distance zoom."""
from __future__ import annotations

import bisect
import csv
import datetime
import html
import json
import logging
import math
import sqlite3
import sys
import threading
import time
import urllib.request
from collections import deque, namedtuple
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from string import Template
from types import SimpleNamespace

import cv2
import mediapipe as mp
import numpy as np
from PySide6.QtCore import QRect, QSettings, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QAction, QActionGroup, QColor, QDesktopServices, QFont, QIcon, QImage, QKeySequence,
    QPainter, QPalette, QPen, QPixmap, QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QFileDialog, QFrame,
    QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLayout, QMainWindow, QMessageBox,
    QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider, QSpinBox, QTableWidget,
    QTableWidgetItem, QTabWidget, QToolTip, QVBoxLayout, QWidget,
)

# Optional integrations: the app must keep working if any of these is missing on the host.
try:
    import pyautogui
    pyautogui.FAILSAFE, pyautogui.PAUSE = False, 0.0
except Exception:
    pyautogui = None
try:
    from plyer import notification
except Exception:
    notification = None
try:
    from PySide6.QtMultimedia import QSoundEffect
except Exception:
    QSoundEffect = None

APP_NAME, APP_VERSION, AUTHOR_NAME = "Cervicure", "2.1.0", "Vinamra Singh"
LOG_DIR = Path.home() / ".cervicure"
LOG_DIR.mkdir(parents=True, exist_ok=True)
HISTORY_FILE = LOG_DIR / "posture_events.json"
ANALYTICS_DB = LOG_DIR / "posture_analytics.db"
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    handlers=[logging.FileHandler(LOG_DIR / "application.log", encoding="utf-8"), logging.StreamHandler()])
LOGGER = logging.getLogger(APP_NAME)
if pyautogui is None:
    LOGGER.warning("pyautogui unavailable; automatic zoom hotkeys will be disabled")

BRAND_ACCENT, BRAND_GOOD, BRAND_BAD, BRAND_IRIS = "#1A73E8", "#188038", "#D93025", "#A142F4"
STATUS_PALETTES = {
    "dark": dict(good="#81C995", bad="#F28B82", warn="#FDD663", accent="#8AB4F8", muted="#9AA0A6"),
    "light": dict(good="#188038", bad="#D93025", warn="#C56200", accent="#1A73E8", muted="#5F6368"),
}

# Report time horizons from 15 minutes up to 1 month (30 days): (key, label, count, step_min, unit)
REPORT_RANGES = (
    ("15m", "Last 15 minutes", 15, 1, "minute"),
    ("1h", "Last 1 hour", 60, 5, "minute"),
    ("6h", "Last 6 hours", 360, 30, "minute"),
    ("24h", "Last 24 hours", 1440, 60, "hour"),
    ("7d", "Last 7 days", 7, 1440, "day"),
    ("30d", "Last 30 days (1 Month)", 30, 1440, "day"),
)
REPORT_RANGE_MAP = {r[0]: r for r in REPORT_RANGES}


def hex_to_bgr(value):
    v = value.lstrip("#")
    return int(v[4:6], 16), int(v[2:4], 16), int(v[0:2], 16)


BGR = dict(good=hex_to_bgr(BRAND_GOOD), bad=hex_to_bgr(BRAND_BAD), accent=hex_to_bgr(BRAND_ACCENT),
           iris=hex_to_bgr(BRAND_IRIS), muted=hex_to_bgr("#9AA0A6"), text=(232, 234, 237))
Profile = namedtuple("Profile", "pose_skip face_skip pose_scale face_scale complexity")
PROFILES = {"Efficiency": Profile(4, 3, 0.65, 0.55, 0), "Balanced": Profile(3, 2, 0.80, 0.65, 0),
            "Accuracy": Profile(2, 1, 1.00, 0.80, 1)}
ZOOM_POLICIES = ("Primary Person (Slot 1)", "Secondary Person (Slot 2)", "Closest Person", "Largest Face",
                 "Pause When 2 People Visible")
POSE_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10), (11, 12), (11, 13), (13, 15),
    (15, 17), (15, 19), (15, 21), (17, 19), (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28), (27, 29), (28, 30), (29, 31),
    (30, 32), (27, 31), (28, 32))


def clamp(value, lo, hi):
    return lo if value < lo else (hi if value > hi else value)


def format_duration(seconds):
    minutes, secs = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def format_human_duration(seconds):
    total = max(0, int(round(seconds)))
    if total < 60:
        return f"{total}s"
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours >= 10:
        return f"{hours}h {minutes:02d}m"
    if hours > 0:
        return f"{hours}h {minutes}m"
    return f"{minutes}m {secs:02d}s" if minutes < 10 and secs else f"{minutes}m"


def format_axis_duration(seconds):
    if seconds <= 0:
        return "0"
    if seconds < 60:
        return f"{int(round(seconds))}s"
    if seconds < 3600:
        return f"{int(round(seconds / 60))}m"
    hours = seconds / 3600.0
    return f"{hours:.0f}h" if abs(hours - round(hours)) < 0.05 else f"{hours:.1f}h"


def format_insights(report):
    return "\n\n".join(f"• {line}" for line in report["insights"])


def bgr_to_qimage(frame):
    h, w = frame.shape[:2]
    return QImage(frame.data, w, h, 3 * w, QImage.Format.Format_BGR888).copy()  # copy: frame buffer is reused


def put_text(frame, text, pos, color=BGR["text"], scale=0.55, thickness=1):
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_pill(frame, text, pos, bg_bgr, text_bgr=(255, 255, 255), scale=0.50, thickness=1):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x1, y1 = max(4, pos[0]), max(4, pos[1])
    x2, y2 = min(frame.shape[1] - 4, x1 + tw + 20), min(frame.shape[0] - 4, y1 + th + 12)
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    overlay = np.full_like(roi, bg_bgr)
    cv2.addWeighted(overlay, 0.78, roi, 0.22, 0, roi)
    cv2.rectangle(frame, (x1, y1), (x2, y2), bg_bgr, 1, cv2.LINE_AA)
    put_text(frame, text, (x1 + 10, y2 - 6 - max(0, base // 3)), text_bgr, scale, thickness)


def set_prop(widget, name, value):
    if widget.property(name) != value:
        widget.setProperty(name, value)
        widget.style().unpolish(widget)
        widget.style().polish(widget)
        return True
    return False


def set_text(widget, text):
    if widget.text() != text:
        widget.setText(text)


def set_color(widget, color):
    style = f"color: {color};"
    if getattr(widget, "_style", None) != style:
        widget._style = style
        widget.setStyleSheet(style)


def set_quiet(widget, value, setter="setValue"):
    widget.blockSignals(True)
    getattr(widget, setter)(value)
    widget.blockSignals(False)


def to_rgb(frame, scale):
    return cv2.cvtColor(cv2.resize(frame, None, fx=scale, fy=scale) if scale != 1.0 else frame, cv2.COLOR_BGR2RGB)


def draw_pose(img, landmarks, color):
    h, w = img.shape[:2]
    pts = {i: (int(clamp(l.x * w, 0, w - 1)), int(clamp(l.y * h, 0, h - 1)))
           for i, l in enumerate(landmarks) if l.visibility >= 0.5}
    for a, b in POSE_CONNECTIONS:
        if a in pts and b in pts:
            cv2.line(img, pts[a], pts[b], (200, 200, 200), 1, cv2.LINE_AA)
    for p in pts.values():
        cv2.circle(img, p, 3, color, -1, cv2.LINE_AA)


@dataclass
class SimpleLandmark:
    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0


@dataclass
class FaceMetrics:
    iris_left_px: tuple[int, int]
    iris_right_px: tuple[int, int]
    iris_px: float
    ipd_norm: float
    face_h_norm: float
    cx: float
    cy: float
    head_roll_deg: float
    face_pitch_ratio: float
    head_yaw_ratio: float
    timestamp: float


# ---------------------------------------------------------------------------
# MediaPipe backends: legacy ``mp.solutions`` when present, otherwise Tasks API
# ---------------------------------------------------------------------------

_BASE = "https://storage.googleapis.com/mediapipe-models/"
MODEL_URLS = {
    "pose_landmarker_lite.task": _BASE + "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
    "pose_landmarker_full.task": _BASE + "pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
    "face_landmarker.task": _BASE + "face_landmarker/face_landmarker/float16/1/face_landmarker.task",
}


def model_path(name):
    """Find a Tasks model next to the script or in ~/.cervicure/models, downloading it once if missing."""
    for folder in (Path(__file__).resolve().parent / "models", LOG_DIR / "models"):
        if (folder / name).exists():
            return str(folder / name)
    dest = LOG_DIR / "models" / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Downloading MediaPipe model %s", name)
    urllib.request.urlretrieve(MODEL_URLS[name], dest.with_suffix(".part"))
    dest.with_suffix(".part").replace(dest)
    return str(dest)


class _TaskRunner:
    """Gives a Tasks landmarker the ``process()/close()`` interface of the legacy solutions."""

    def __init__(self, cls, opts_cls, model, **opts):
        vis = mp.tasks.vision
        options = getattr(vis, opts_cls)(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path(model)),
            running_mode=vis.RunningMode.VIDEO, **opts)
        self.task, self.ts = getattr(vis, cls).create_from_options(options), 0

    def run(self, rgb):
        self.ts = max(self.ts + 1, int(time.monotonic() * 1000))
        return self.task.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), self.ts)

    def close(self):
        self.task.close()


class TasksPose(_TaskRunner):
    def __init__(self, complexity):
        super().__init__(
            "PoseLandmarker", "PoseLandmarkerOptions",
            "pose_landmarker_full.task" if complexity else "pose_landmarker_lite.task", num_poses=1,
            min_pose_detection_confidence=0.55, min_pose_presence_confidence=0.55, min_tracking_confidence=0.55)

    def process(self, rgb):
        found = self.run(rgb).pose_landmarks
        return SimpleNamespace(pose_landmarks=SimpleNamespace(landmark=found[0]) if found else None)


class TasksFaceMesh(_TaskRunner):
    def __init__(self):
        super().__init__(
            "FaceLandmarker", "FaceLandmarkerOptions", "face_landmarker.task", num_faces=2,
            min_face_detection_confidence=0.6, min_face_presence_confidence=0.6, min_tracking_confidence=0.6)

    def process(self, rgb):
        found = self.run(rgb).face_landmarks
        return SimpleNamespace(multi_face_landmarks=[SimpleNamespace(landmark=f) for f in found] or None)


def make_backends():
    """Return (pose_factory(complexity), face_mesh_factory())."""
    sol = getattr(mp, "solutions", None)
    if sol is None:
        return TasksPose, TasksFaceMesh
    return (
        lambda c: sol.pose.Pose(static_image_mode=False, model_complexity=c, smooth_landmarks=True,
                                min_detection_confidence=0.55, min_tracking_confidence=0.55),
        lambda: sol.face_mesh.FaceMesh(max_num_faces=2, refine_landmarks=True,
                                       min_detection_confidence=0.6, min_tracking_confidence=0.6))


# ---------------------------------------------------------------------------
# Core posture behaviour specifications and per-behaviour runtime state
# ---------------------------------------------------------------------------


@dataclass
class BehaviourSpec:
    name: str
    short_label: str
    threshold: float
    hysteresis: float
    min_duration: float
    alpha: float
    min_vis: float
    definite: str
    uncertain: str
    tip: str


BEHAVIOUR_SPECS = {
    "too_close": BehaviourSpec(
        "Too Close to Screen", "Too close", 0.24, 0.72, 3.5, 0.30, 0.35,
        "You have been sitting too close to the screen for a while.",
        "You appear to be leaning quite close to the screen.",
        "Keep the monitor roughly an arm's length away and raise text zoom rather than leaning in."),
    "head_tilt": BehaviourSpec(
        "Head Tilt & Neck Strain", "Head tilt", 14.0, 0.75, 4.5, 0.28, 0.40,
        "A sustained head tilt or strained neck angle was detected.",
        "Your head appears tilted or craned at an awkward angle.",
        "Keep your head level, avoid resting your chin on one hand, and center your primary window."),
    "sideways_lean": BehaviourSpec(
        "Sideways Lean", "Sideways lean", 12.0, 0.75, 4.5, 0.28, 0.40,
        "A sustained sideways lean was detected.",
        "Possible sideways lean noticed.",
        "Distribute weight evenly across both hips instead of leaning onto one armrest."),
}


@dataclass
class BehaviourState:
    enabled: bool = True
    state: str = "inactive"  # inactive | detected | uncertain | unavailable
    smoothed_metric: float | None = None
    confidence: float = 0.0
    active_since: float | None = None
    persisted_seconds: float = 0.0
    warning_active: bool = False
    dismissed_until: float = 0.0

    def mark_unavailable(self):
        self.state, self.confidence, self.warning_active = "unavailable", 0.0, False
        self.active_since, self.persisted_seconds = None, 0.0

    def reset_runtime(self):
        self.mark_unavailable()
        self.state, self.smoothed_metric = "inactive", None


# ---------------------------------------------------------------------------
# Long-term local analytics store (SQLite, 15 minutes to 30+ days)
# ---------------------------------------------------------------------------


class PostureAnalyticsStore:
    """Thread-safe local SQLite store tracking per-minute posture totals for up to 35 days."""

    RETENTION_DAYS, FLUSH_INTERVAL = 35, 15.0

    def __init__(self, path=ANALYTICS_DB):
        self.path, self._lock, self._pending = path, threading.Lock(), {}
        self._last_flush, self._last_prune = time.monotonic(), 0.0
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        with self._conn:
            self._conn.executescript("""
                CREATE TABLE IF NOT EXISTS posture_minutes (
                    epoch_minute INTEGER NOT NULL, slot_index INTEGER NOT NULL DEFAULT 0,
                    good_seconds REAL NOT NULL DEFAULT 0.0, bad_seconds REAL NOT NULL DEFAULT 0.0,
                    unknown_seconds REAL NOT NULL DEFAULT 0.0, behaviour_json TEXT NOT NULL DEFAULT '{}',
                    PRIMARY KEY (epoch_minute, slot_index)
                );
                CREATE INDEX IF NOT EXISTS idx_posture_minutes_time ON posture_minutes(epoch_minute);
                CREATE TABLE IF NOT EXISTS posture_events_log (
                    event_id TEXT PRIMARY KEY, epoch_start INTEGER NOT NULL,
                    start_time_iso TEXT NOT NULL, end_time_iso TEXT NOT NULL,
                    person_slot INTEGER NOT NULL, person_id INTEGER NOT NULL,
                    behaviour_code TEXT NOT NULL, behaviour_name TEXT NOT NULL,
                    duration_seconds REAL NOT NULL, confidence REAL NOT NULL, resolution TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_events_time ON posture_events_log(epoch_start);
            """)
        self._prune_old_locked(time.time())

    def _prune_old_locked(self, wall_now):
        if wall_now - self._last_prune < 3600.0:
            return
        cutoff_sec = int(wall_now - self.RETENTION_DAYS * 86400)
        try:
            with self._conn:
                self._conn.execute("DELETE FROM posture_minutes WHERE epoch_minute < ?", (cutoff_sec // 60,))
                self._conn.execute("DELETE FROM posture_events_log WHERE epoch_start < ?", (cutoff_sec,))
            self._last_prune = wall_now
        except Exception:
            LOGGER.exception("Failed pruning old analytics records")

    def record_tick(self, slot_index, status, active_codes, dt, wall_now=None):
        if dt <= 0.0:
            return
        wall_now = time.time() if wall_now is None else wall_now
        key = (int(wall_now // 60), int(slot_index))
        with self._lock:
            bucket = self._pending.get(key)
            if bucket is None:
                bucket = self._pending[key] = [0.0, 0.0, 0.0, {}]
            if status is False:
                bucket[0] += dt
            elif status is True:
                bucket[1] += dt
                beh = bucket[3]
                for code in active_codes:
                    beh[code] = beh.get(code, 0.0) + dt
            else:
                bucket[2] += dt
            if time.monotonic() - self._last_flush >= self.FLUSH_INTERVAL:
                self._flush_locked()
                self._prune_old_locked(wall_now)

    def _flush_locked(self):
        if not self._pending:
            self._last_flush = time.monotonic()
            return
        items = list(self._pending.items())
        self._pending.clear()
        try:
            mins = tuple({k[0] for k, _ in items})
            ph = ",".join("?" * len(mins))
            existing = {
                (r[0], r[1]): r[2:] for r in self._conn.execute(
                    f"SELECT epoch_minute, slot_index, good_seconds, bad_seconds, unknown_seconds, behaviour_json "
                    f"FROM posture_minutes WHERE epoch_minute IN ({ph})", mins)
            }
            rows = []
            for key, (good_d, bad_d, unk_d, beh_d) in items:
                row = existing.get(key)
                if row is None:
                    good_t, bad_t, unk_t, beh_t = good_d, bad_d, unk_d, dict(beh_d)
                else:
                    good_t, bad_t, unk_t = row[0] + good_d, row[1] + bad_d, row[2] + unk_d
                    try:
                        beh_t = json.loads(row[3]) if row[3] else {}
                    except Exception:
                        beh_t = {}
                    for code, secs in beh_d.items():
                        beh_t[code] = round(beh_t.get(code, 0.0) + secs, 3)
                total = good_t + bad_t + unk_t
                if total > 60.0:  # guard against clock jumps inflating a single minute beyond 60s
                    scale = 60.0 / total
                    good_t, bad_t, unk_t = good_t * scale, bad_t * scale, unk_t * scale
                beh_t = {k: round(min(v, 60.0), 3) for k, v in beh_t.items() if k in BEHAVIOUR_SPECS and v > 0.0}
                rows.append((key[0], key[1], round(good_t, 3), round(bad_t, 3), round(unk_t, 3), json.dumps(beh_t)))
            with self._conn:
                self._conn.executemany(
                    "INSERT INTO posture_minutes (epoch_minute, slot_index, good_seconds, bad_seconds, "
                    "unknown_seconds, behaviour_json) VALUES (?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(epoch_minute, slot_index) DO UPDATE SET "
                    "good_seconds=excluded.good_seconds, bad_seconds=excluded.bad_seconds, "
                    "unknown_seconds=excluded.unknown_seconds, behaviour_json=excluded.behaviour_json", rows)
            self._last_flush = time.monotonic()
        except Exception:
            LOGGER.exception("Failed flushing posture analytics to SQLite")

    def flush(self):
        with self._lock:
            self._flush_locked()

    def record_event(self, event):
        try:
            epoch_start = int(time.mktime(time.strptime(event["start_time_iso"], "%Y-%m-%d %H:%M:%S")))
        except Exception:
            epoch_start = int(time.time())
        with self._lock:
            try:
                with self._conn:
                    self._conn.execute(
                        "INSERT OR REPLACE INTO posture_events_log "
                        "(event_id, epoch_start, start_time_iso, end_time_iso, person_slot, person_id, "
                        "behaviour_code, behaviour_name, duration_seconds, confidence, resolution) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (event["event_id"], epoch_start, event["start_time_iso"], event["end_time_iso"],
                         int(event["person_slot"]), int(event["person_id"]), event["behaviour_code"],
                         event["behaviour_name"], float(event["duration_seconds"]),
                         float(event["confidence"]), event["resolution"]))
            except Exception:
                LOGGER.exception("Failed saving event into analytics DB")

    def clear_all(self):
        with self._lock:
            self._pending.clear()
            try:
                with self._conn:
                    self._conn.execute("DELETE FROM posture_minutes")
                    self._conn.execute("DELETE FROM posture_events_log")
            except Exception:
                LOGGER.exception("Failed clearing analytics database")

    def close(self):
        with self._lock:
            self._flush_locked()
            try:
                self._conn.close()
            except Exception:
                LOGGER.exception("Failed closing analytics database")

    @staticmethod
    def _build_buckets(range_key):
        key, label, count, step_min, unit = REPORT_RANGE_MAP.get(range_key, REPORT_RANGE_MAP["24h"])
        now_dt = datetime.datetime.now()
        buckets = []
        if unit == "day":
            today = now_dt.date()
            start_day = today - datetime.timedelta(days=count - 1)
            for i in range(count):
                d = start_day + datetime.timedelta(days=i)
                dn = d + datetime.timedelta(days=1)
                buckets.append(dict(
                    t0=int(datetime.datetime(d.year, d.month, d.day).timestamp()) // 60,
                    t1=int(datetime.datetime(dn.year, dn.month, dn.day).timestamp()) // 60,
                    label="Today" if (count <= 7 and i == count - 1) else d.strftime("%b %d"),
                    full_label=d.strftime("%a, %b %d, %Y"), good_s=0.0, bad_s=0.0, unk_s=0.0,
                    behaviours=dict.fromkeys(BEHAVIOUR_SPECS, 0.0)))
            prev_day = start_day - datetime.timedelta(days=count)
            prev_t0 = int(datetime.datetime(prev_day.year, prev_day.month, prev_day.day).timestamp()) // 60
            span_desc = f"{start_day.strftime('%b %d, %Y')} – {today.strftime('%b %d, %Y')}"
        else:
            num_buckets = max(1, count // step_min)
            cur = now_dt.replace(second=0, microsecond=0)
            last_start = (cur.replace(minute=0) if step_min == 60 else
                          cur.replace(minute=(cur.minute // step_min) * step_min) if step_min > 1 else cur)
            first_start = last_start - datetime.timedelta(minutes=step_min * (num_buckets - 1))
            for i in range(num_buckets):
                bs = first_start + datetime.timedelta(minutes=step_min * i)
                be = bs + datetime.timedelta(minutes=step_min)
                buckets.append(dict(
                    t0=int(bs.timestamp()) // 60, t1=int(be.timestamp()) // 60, label=bs.strftime("%H:%M"),
                    full_label=f"{bs.strftime('%b %d · %H:%M')} – {be.strftime('%H:%M')}",
                    good_s=0.0, bad_s=0.0, unk_s=0.0, behaviours=dict.fromkeys(BEHAVIOUR_SPECS, 0.0)))
            prev_t0 = int((first_start - datetime.timedelta(minutes=step_min * num_buckets)).timestamp()) // 60
            span_desc = f"{first_start.strftime('%b %d %H:%M')} – {now_dt.strftime('%b %d %H:%M')}"
        return key, label, unit, buckets, prev_t0, span_desc

    @staticmethod
    def _grade(tracked_s, good_pct):
        if tracked_s < 60.0:
            return "—"
        for cutoff, letter in ((92.0, "A+"), (85.0, "A"), (78.0, "B+"), (70.0, "B"), (60.0, "C+"), (50.0, "C")):
            if good_pct >= cutoff:
                return letter
        return "D"

    def query_report(self, range_key="24h", slot_index=0):
        """Return a complete posture analytics report dict for the requested range."""
        key, range_label, unit, buckets, prev_t0, span_desc = self._build_buckets(range_key)
        cur_t0, cur_t1 = buckets[0]["t0"], buckets[-1]["t1"]
        m_cond, e_cond = "epoch_minute >= ? AND epoch_minute < ?", "epoch_start >= ? AND epoch_start < ?"
        m_args, e_args = [prev_t0, cur_t1], [cur_t0 * 60, cur_t1 * 60]
        if slot_index is not None:
            m_cond, e_cond = "slot_index = ? AND " + m_cond, "person_slot = ? AND " + e_cond
            m_args.insert(0, int(slot_index))
            e_args.insert(0, int(slot_index) + 1)
        with self._lock:
            self._flush_locked()
            rows = self._conn.execute(
                f"SELECT epoch_minute, good_seconds, bad_seconds, unknown_seconds, behaviour_json "
                f"FROM posture_minutes WHERE {m_cond}", m_args).fetchall()
            event_rows = self._conn.execute(
                f"SELECT behaviour_code, COUNT(*) FROM posture_events_log WHERE {e_cond} GROUP BY behaviour_code",
                e_args).fetchall()

        starts = [b["t0"] for b in buckets]
        prev_good = prev_bad = good_total = bad_total = unk_total = 0.0
        beh_totals = dict.fromkeys(BEHAVIOUR_SPECS, 0.0)
        active_days_set = set()
        hour_bad, hour_tracked = [0.0] * 24, [0.0] * 24

        for epoch_min, g_s, b_s, u_s, beh_json in rows:
            if epoch_min < cur_t0:
                prev_good += g_s
                prev_bad += b_s
                continue
            idx = bisect.bisect_right(starts, epoch_min) - 1
            if not (0 <= idx < len(buckets)) or epoch_min >= buckets[idx]["t1"]:
                continue
            b = buckets[idx]
            b["good_s"] += g_s
            b["bad_s"] += b_s
            b["unk_s"] += u_s
            good_total += g_s
            bad_total += b_s
            unk_total += u_s
            if g_s + b_s >= 5.0:
                dt_local = datetime.datetime.fromtimestamp(epoch_min * 60)
                active_days_set.add(dt_local.date())
                hour_bad[dt_local.hour] += b_s
                hour_tracked[dt_local.hour] += g_s + b_s
            if beh_json and beh_json != "{}":
                try:
                    for code, secs in json.loads(beh_json).items():
                        if code in beh_totals and secs > 0:
                            val = float(secs)
                            beh_totals[code] += val
                            b["behaviours"][code] += val
                except Exception:
                    pass

        event_counts = dict.fromkeys(BEHAVIOUR_SPECS, 0)
        total_events = 0
        for code, cnt in event_rows:
            if code in event_counts:
                event_counts[code] = int(cnt)
                total_events += int(cnt)

        for b in buckets:
            b["total_s"] = b["good_s"] + b["bad_s"]
            b["good_pct"] = (b["good_s"] / b["total_s"] * 100.0) if b["total_s"] > 0 else 0.0
            top_code, top_val = max(b["behaviours"].items(), key=lambda kv: kv[1], default=(None, 0.0))
            b["top_issue"] = BEHAVIOUR_SPECS[top_code].short_label if (top_code and top_val >= 2.0) else "—"

        tracked_total = good_total + bad_total
        good_pct = (good_total / tracked_total * 100.0) if tracked_total > 0 else 0.0
        bad_pct = (bad_total / tracked_total * 100.0) if tracked_total > 0 else 0.0
        prev_tracked = prev_good + prev_bad
        prev_good_pct = (prev_good / prev_tracked * 100.0) if prev_tracked >= 60.0 else None
        trend_delta = (good_pct - prev_good_pct) if (prev_good_pct is not None and tracked_total >= 60.0) else None
        active_days = len(active_days_set)

        denom = max(sum(beh_totals.values()), bad_total, 1e-6)
        breakdown = sorted(
            (dict(code=c, name=sp.name, short_label=sp.short_label, tip=sp.tip, seconds=beh_totals[c],
                  pct_of_bad=clamp(beh_totals[c] / denom * 100.0, 0.0, 100.0) if beh_totals[c] > 0 else 0.0,
                  incidents=event_counts[c]) for c, sp in BEHAVIOUR_SPECS.items()),
            key=lambda x: (x["seconds"], x["incidents"]), reverse=True)

        populated = [b for b in buckets if b["total_s"] >= 30.0]
        best_bucket = max(populated, key=lambda b: b["good_pct"], default=None)
        worst_bucket = min(populated, key=lambda b: b["good_pct"], default=None)
        worst_hour = max(
            ((h, hour_bad[h] / hour_tracked[h] * 100.0, hour_bad[h])
             for h in range(24) if hour_tracked[h] >= 120.0),
            key=lambda x: (x[1], x[2]), default=None)
        insights = self._build_insights(
            range_label, tracked_total, good_pct, bad_total, trend_delta, active_days,
            breakdown, best_bucket, worst_hour, unit)

        return dict(
            range_key=key, range_label=range_label, span_desc=span_desc, unit=unit, slot_index=slot_index,
            tracked_seconds=tracked_total, good_seconds=good_total, bad_seconds=bad_total,
            unknown_seconds=unk_total, good_pct=good_pct, bad_pct=bad_pct, prev_good_pct=prev_good_pct,
            trend_delta=trend_delta, grade=self._grade(tracked_total, good_pct), active_days=active_days,
            avg_daily_seconds=(tracked_total / active_days) if active_days > 0 else 0.0,
            total_events=total_events, buckets=buckets, breakdown=breakdown,
            best_bucket=best_bucket, worst_bucket=worst_bucket, worst_hour=worst_hour, insights=insights)

    @staticmethod
    def _build_insights(range_label, tracked_s, good_pct, bad_s, trend_delta, active_days,
                        breakdown, best_bucket, worst_hour, unit):
        if tracked_s < 30.0:
            return ["Keep Cervicure running while you work to build detailed posture insights for this period."]
        day_suffix = (f" across {active_days} active day{'s' if active_days != 1 else ''}."
                      if unit == "day" and active_days else ".")
        tips = [f"You sat in tracked view for {format_human_duration(tracked_s)} over the {range_label.lower()} "
                f"with {good_pct:.1f}% good posture{day_suffix}"]
        if trend_delta is not None:
            tips.append(
                f"Posture alignment improved by +{trend_delta:.1f}% compared to the prior equivalent period."
                if trend_delta >= 2.0 else
                f"Good posture dipped by {trend_delta:.1f}% compared to the prior period — try re-calibrating your upright pose (S)."
                if trend_delta <= -2.0 else
                "Your posture consistency has stayed steady compared to the previous period.")
        top = breakdown[0] if breakdown and breakdown[0]["seconds"] >= 5.0 else None
        if top:
            tips.append(f"Primary habit to watch: {top['name']} ({format_human_duration(top['seconds'])}, "
                        f"{top['pct_of_bad']:.0f}% of flagged time). {top['tip']}")
        elif bad_s < 15.0:
            tips.append("Excellent alignment — almost no sustained posture deviations detected in this window.")
        if worst_hour and worst_hour[1] >= 25.0:
            hr = worst_hour[0]
            tips.append(f"Posture tends to slip most around {hr:02d}:00–{(hr + 1) % 24:02d}:00 "
                        f"({worst_hour[1]:.0f}% bad posture). Scheduling shorter breaks around then can help.")
        if best_bucket and unit == "day" and best_bucket["good_pct"] >= 80.0:
            tips.append(f"Strongest day: {best_bucket['full_label']} ({best_bucket['good_pct']:.1f}% good posture).")
        return tips


def build_html_report(report):
    """Generate a self-contained styled HTML report suitable for viewing or printing to PDF."""
    esc = html.escape
    max_total = max((b["total_s"] for b in report["buckets"]), default=1.0) or 1.0
    bars_html = []
    for b in report["buckets"]:
        total_pct = clamp(b["total_s"] / max_total * 100.0, 0.0, 100.0)
        good_share = (b["good_s"] / b["total_s"] * 100.0) if b["total_s"] > 0 else 0.0
        bad_share = 100.0 - good_share if b["total_s"] > 0 else 0.0
        tip = (f"{b['full_label']}: Tracked {format_human_duration(b['total_s'])}, "
               f"Good {format_human_duration(b['good_s'])} ({b['good_pct']:.1f}%), "
               f"Bad {format_human_duration(b['bad_s'])}")
        bars_html.append(
            f"<div class='bar-col' title='{esc(tip)}'><div class='bar-track'>"
            f"<div class='bar-stack' style='height:{total_pct:.1f}%'>"
            f"<div class='bar-bad' style='height:{bad_share:.1f}%'></div>"
            f"<div class='bar-good' style='height:{good_share:.1f}%'></div>"
            f"</div></div><div class='bar-lbl'>{esc(b['label'])}</div></div>")
    beh_rows = [
        f"<tr><td><strong>{esc(it['name'])}</strong></td><td>{esc(format_human_duration(it['seconds']))}</td>"
        f"<td><div class='prog'><div style='width:{it['pct_of_bad']:.1f}%'></div></div> {it['pct_of_bad']:.0f}%</td>"
        f"<td>{it['incidents']}</td></tr>" for it in report["breakdown"]]
    period_rows = [
        f"<tr><td>{esc(b['full_label'])}</td><td>{esc(format_human_duration(b['total_s']))}</td>"
        f"<td class='good'>{esc(format_human_duration(b['good_s']))}</td>"
        f"<td class='bad'>{esc(format_human_duration(b['bad_s']))}</td>"
        f"<td><strong>{b['good_pct']:.1f}%</strong></td><td>{esc(b['top_issue'])}</td></tr>"
        for b in reversed(report["buckets"]) if b["total_s"] >= 1.0
    ] or ["<tr><td colspan='6' class='muted'>No tracked posture intervals in this window.</td></tr>"]
    trend = (f"{report['trend_delta']:+.1f}% vs prior period"
             if report["trend_delta"] is not None else "No prior comparison yet")
    insights_li = "".join(f"<li>{esc(line)}</li>" for line in report["insights"])
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>{APP_NAME} Posture Report · {esc(report['range_label'])}</title>
<style>
  body {{ font-family: "Segoe UI", Roboto, Arial, sans-serif; background: #F4F6F9; color: #1F2328; margin: 0; padding: 32px; }}
  .wrap {{ max-width: 980px; margin: 0 auto; }}
  .header {{ background: #FFFFFF; border: 1px solid #D8DEE6; border-radius: 14px; padding: 22px 26px; display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; }}
  h1 {{ margin: 0 0 4px 0; font-size: 24px; }} .muted {{ color: #5F6670; font-size: 13px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 20px; }}
  .kpi {{ background: #FFFFFF; border: 1px solid #D8DEE6; border-top: 3px solid #1A73E8; border-radius: 12px; padding: 16px; }}
  .kpi.good {{ border-top-color: #188038; }} .kpi.bad {{ border-top-color: #D93025; }}
  .kpi-title {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: #5F6670; font-weight: 600; }}
  .kpi-val {{ font-size: 24px; font-weight: 700; margin: 6px 0 2px 0; }}
  .card {{ background: #FFFFFF; border: 1px solid #D8DEE6; border-radius: 14px; padding: 20px 22px; margin-bottom: 20px; }}
  .card h2 {{ margin: 0 0 14px 0; font-size: 15px; text-transform: uppercase; letter-spacing: 0.04em; color: #5F6670; }}
  .chart {{ display: flex; align-items: flex-end; gap: 6px; height: 180px; padding: 12px 6px 4px 6px; border-bottom: 1px solid #E5E9F0; }}
  .bar-col {{ flex: 1; min-width: 14px; height: 100%; display: flex; flex-direction: column; align-items: center; }}
  .bar-track {{ flex: 1; width: 100%; display: flex; align-items: flex-end; justify-content: center; }}
  .bar-stack {{ width: 76%; max-width: 28px; display: flex; flex-direction: column; border-radius: 4px 4px 0 0; overflow: hidden; }}
  .bar-good {{ background: #188038; }} .bar-bad {{ background: #D93025; }}
  .bar-lbl {{ font-size: 10px; color: #5F6670; margin-top: 6px; white-space: nowrap; overflow: hidden; max-width: 44px; text-overflow: ellipsis; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid #EAEEF3; }}
  th {{ color: #5F6670; font-size: 11px; text-transform: uppercase; }}
  .good {{ color: #188038; font-weight: 600; }} .bad {{ color: #D93025; font-weight: 600; }}
  .prog {{ display: inline-block; width: 110px; height: 8px; background: #EAEEF3; border-radius: 4px; overflow: hidden; vertical-align: middle; margin-right: 8px; }}
  .prog > div {{ height: 100%; background: #D93025; }}
  ul {{ margin: 0; padding-left: 20px; line-height: 1.65; }}
  .footer {{ text-align: center; color: #5F6670; font-size: 12px; margin-top: 24px; }}
</style></head><body><div class="wrap">
  <div class="header">
    <div><h1>{APP_NAME} Posture Report</h1><div class="muted">{esc(report['range_label'])} · {esc(report['span_desc'])}</div></div>
    <div class="muted" style="text-align:right">Generated {esc(time.strftime('%Y-%m-%d %H:%M:%S'))}<br>Created by {esc(AUTHOR_NAME)}</div>
  </div>
  <div class="kpis">
    <div class="kpi"><div class="kpi-title">Alignment Grade</div><div class="kpi-val">{esc(report['grade'])}</div><div class="muted">{esc(trend)}</div></div>
    <div class="kpi good"><div class="kpi-title">Good Posture</div><div class="kpi-val">{esc(format_human_duration(report['good_seconds']))}</div><div class="muted">{report['good_pct']:.1f}% of tracked time</div></div>
    <div class="kpi bad"><div class="kpi-title">Bad Posture</div><div class="kpi-val">{esc(format_human_duration(report['bad_seconds']))}</div><div class="muted">{report['bad_pct']:.1f}% · {report['total_events']} alerts</div></div>
    <div class="kpi"><div class="kpi-title">Total Tracked</div><div class="kpi-val">{esc(format_human_duration(report['tracked_seconds']))}</div><div class="muted">{report['active_days']} active day(s)</div></div>
  </div>
  <div class="card"><h2>Posture Distribution Over Time (Green = Good · Red = Bad)</h2><div class="chart">{''.join(bars_html)}</div></div>
  <div class="card"><h2>Coaching Insights</h2><ul>{insights_li}</ul></div>
  <div class="card"><h2>Posture Habits Breakdown</h2><table><thead><tr><th>Posture Habit</th><th>Duration</th><th>Share of Bad Time</th><th>Alerts</th></tr></thead><tbody>{''.join(beh_rows)}</tbody></table></div>
  <div class="card"><h2>Detailed Period Log</h2><table><thead><tr><th>Period</th><th>Tracked</th><th>Good</th><th>Bad</th><th>Good %</th><th>Top Issue</th></tr></thead><tbody>{''.join(period_rows)}</tbody></table></div>
  <div class="footer">{APP_NAME} {APP_VERSION} · 100% Local &amp; Private Vision Analytics</div>
</div></body></html>"""


# ---------------------------------------------------------------------------
# Local posture event history (JSON, no images or video stored)
# ---------------------------------------------------------------------------


class PostureHistoryStore:
    MAX_RECORDS = 300
    REQUIRED = {"person_slot", "person_id", "behaviour_name", "duration_seconds", "confidence", "resolution"}

    def __init__(self, path=HISTORY_FILE, analytics_store=None):
        self.path, self.analytics_store = path, analytics_store
        self.records, self._active = deque(maxlen=self.MAX_RECORDS), {}
        self._counter, self._dirty, self._last_save = 0, False, 0.0
        try:
            raw = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
            self.records.extend(r for r in raw[-self.MAX_RECORDS:]
                                if isinstance(r, dict) and self.REQUIRED <= r.keys()
                                and r.get("behaviour_code") in BEHAVIOUR_SPECS)
        except Exception:
            LOGGER.warning("Could not load posture event history; starting fresh")

    def _save(self):
        try:
            self.path.write_text(json.dumps(list(self.records), indent=2), encoding="utf-8")
            self._dirty, self._last_save = False, time.monotonic()
        except Exception:
            LOGGER.exception("Failed to save posture history")

    def flush(self):
        if self._dirty:
            self._save()

    def start_or_update_event(self, pid, slot, code, confidence, now):
        per_person = self._active.setdefault(pid, {})
        if code in per_person:
            per_person[code]["confidence"] = max(per_person[code]["confidence"], confidence)
            return
        self._counter += 1
        per_person[code] = dict(
            event_id=f"evt_{int(time.time())}_{self._counter}", person_id=pid, person_slot=slot,
            behaviour_code=code, behaviour_name=BEHAVIOUR_SPECS[code].name,
            start_time_iso=time.strftime("%Y-%m-%d %H:%M:%S"), confidence=confidence, _start=now)

    def end_event(self, pid, code, now, resolution="corrected"):
        per_person = self._active.get(pid)
        event = per_person.pop(code, None) if per_person else None
        if event is None:
            return
        if not per_person:
            self._active.pop(pid, None)
        start = event.pop("_start")
        event.update(end_time_iso=time.strftime("%Y-%m-%d %H:%M:%S"), duration_seconds=round(max(0.1, now - start), 1),
                     confidence=round(event["confidence"], 2), resolution=resolution)
        self.records.append(event)
        if self.analytics_store is not None:
            self.analytics_store.record_event(event)
        self._dirty = True
        if time.monotonic() - self._last_save >= 5.0:
            self._save()

    def end_all_for_person(self, pid, now, resolution="session_ended"):
        for code in list(self._active.get(pid, ())):
            self.end_event(pid, code, now, resolution)

    def clear(self):
        self._active.clear()
        self.records.clear()
        try:
            self.path.unlink(missing_ok=True)
        except Exception:
            LOGGER.exception("Could not remove history file")

    def recent_summaries(self, limit=12):
        return list(islice(reversed(self.records), limit))


# ---------------------------------------------------------------------------
# Alert manager: cooldowns, plain-English messages, dismissal
# ---------------------------------------------------------------------------


class AlertManager:
    def __init__(self, store):
        self.store, self.cooldown_seconds, self.popup_cooldown = store, 25.0, 45.0
        self._last_alert, self._last_notify, self._last_popup = {}, {}, 0.0

    def reset_for_person(self, pid):
        self._last_notify.pop(pid, None)
        self._last_alert.pop(pid, None)

    def dismiss_warnings(self, engine, now, snooze=60.0):
        count = 0
        for code, b in engine.behaviours.items():
            if b.warning_active or b.state in ("detected", "uncertain"):
                b.dismissed_until, b.warning_active, b.active_since, b.persisted_seconds = now + snooze, False, None, 0.0
                self.store.end_event(engine.person_id, code, now, "dismissed")
                count += 1
        engine.bad_started = None
        return count

    def evaluate_person(self, engine, now, sound_on, popup_on, two_person=False):
        """Return ((title, message) or None, show_popup)."""
        pid, slot = engine.person_id, engine.slot_index + 1
        for code, b in engine.behaviours.items():
            if b.enabled and b.warning_active:
                self.store.start_or_update_event(pid, slot, code, b.confidence, now)
            else:
                self.store.end_event(pid, code, now, "corrected")
        if not engine.alerts_enabled:
            return None, False

        per_alert = self._last_alert.get(pid, {})
        due = [(code, b) for code, b in engine.behaviours.items()
               if b.enabled and b.warning_active and now >= b.dismissed_until
               and now - per_alert.get(code, -1e9) >= self.cooldown_seconds]
        if not due or now - self._last_notify.get(pid, -1e9) < 8.0:
            return None, False

        prefix = f"Person {slot}: " if two_person else ""
        sure = all(b.state == "detected" and b.confidence >= 0.65 for _, b in due)
        if len(due) == 1:
            spec = BEHAVIOUR_SPECS[due[0][0]]
            msg = prefix + (spec.definite if sure else spec.uncertain)
        else:
            labels = ", ".join(BEHAVIOUR_SPECS[c].short_label.lower() for c, _ in due[:3])
            msg = prefix + (f"Multiple posture habits detected ({labels})." if sure
                            else f"Possible {labels} noticed; consider resetting your posture.")

        dest = self._last_alert.setdefault(pid, {})
        for code, _ in due:
            dest[code] = now
        self._last_notify[pid] = now
        popup = popup_on and now - self._last_popup >= self.popup_cooldown
        if popup:
            self._last_popup = now
        return (("Posture reminder", msg) if sound_on else None), popup


# ---------------------------------------------------------------------------
# Posture engine (2D front-camera modes only + upright baseline calibration)
# ---------------------------------------------------------------------------


class PostureEngine:
    CAL_SAMPLES, MIN_VIS = 20, 0.35

    def __init__(self, person_id=1, slot_index=0):
        self.person_id, self.slot_index = person_id, slot_index
        self.baseline_geometry = self.mode = None
        self.geom_buffer = []
        self.status = self.proximity_ratio = self.bad_started = None
        self.confidence = self.pose_confidence = 0.0
        self.sensitivity, self.warning_duration, self.alerts_enabled = 1.0, 5.0, True
        self.good_seconds = self.bad_seconds = self.unknown_seconds = 0.0
        self.session_started, self.last_pose_at, self.last_history_at = time.monotonic(), 0.0, 0.0
        self.history, self._hist_good, self._hist_bad = deque(maxlen=240), 0, 0
        self.behaviours = {code: BehaviourState() for code in BEHAVIOUR_SPECS}

    def set_behaviour_enabled(self, code, enabled):
        if code in self.behaviours:
            self.behaviours[code].enabled = bool(enabled)
            if not enabled:
                self.behaviours[code].reset_runtime()

    def set_warning_duration(self, seconds):
        self.warning_duration = clamp(float(seconds), 1.0, 60.0)

    def set_sensitivity(self, value):
        self.sensitivity = clamp(value, 0.5, 1.5)

    def begin_calibration(self, kind="good"):
        self.mode = "good"
        self.geom_buffer.clear()
        LOGGER.info("Person %d started upright posture calibration", self.person_id)

    def reset_session(self):
        self.good_seconds = self.bad_seconds = self.unknown_seconds = 0.0
        self.session_started, self.bad_started = time.monotonic(), None
        self.history.clear()
        self._hist_good = self._hist_bad = 0
        for b in self.behaviours.values():
            b.reset_runtime()

    def clear_calibration(self):
        self.baseline_geometry = self.mode = None
        self.geom_buffer.clear()
        self.status = self.bad_started = self.proximity_ratio = None
        self.confidence = 0.0
        for b in self.behaviours.values():
            b.reset_runtime()

    def _geometry(self, lm, aspect=4.0 / 3.0, face: FaceMetrics | None = None):
        """Aspect-corrected 2D frontal-plane geometry, head-pose, and proximity signals."""
        nose, l_eye, l_eye_out, r_eye, r_eye_out, l_sh, r_sh, l_hip, r_hip = (
            lm[i] for i in (0, 2, 3, 5, 6, 11, 12, 23, 24))
        deg = lambda dy, dx: math.degrees(math.atan2(dy, dx))
        adist = lambda dx, dy: math.hypot(dx * aspect, dy) / aspect

        smx, smy = (l_sh.x + r_sh.x) * 0.5, (l_sh.y + r_sh.y) * 0.5
        emx, emy = (l_eye.x + r_eye.x) * 0.5, (l_eye.y + r_eye.y) * 0.5
        shw = adist(l_sh.x - r_sh.x, l_sh.y - r_sh.y)
        pose_eye_out = adist(l_eye_out.x - r_eye_out.x, l_eye_out.y - r_eye_out.y)
        pose_head_roll = deg(abs(l_eye.y - r_eye.y), max(abs(l_eye.x - r_eye.x) * aspect, 1e-4))
        scale = max(shw, pose_eye_out * 2.6, 0.04)

        # Only use hip-based torso lean when hips are genuinely visible inside the frame
        vis_hips = min(l_hip.visibility, r_hip.visibility)
        hips_in_frame = (vis_hips >= 0.55 and 0.0 <= l_hip.y <= 0.98 and 0.0 <= r_hip.y <= 0.98
                         and (l_hip.y + r_hip.y) * 0.5 > smy + 0.08)
        if hips_in_frame:
            hmx, hmy = (l_hip.x + r_hip.x) * 0.5, (l_hip.y + r_hip.y) * 0.5
            lateral_torso = deg((smx - hmx) * aspect, max(hmy - smy, 0.05))
        else:
            lateral_torso = 0.0

        # Use face center / eye midpoint over shoulder midpoint so ear occlusion never causes jumps
        hx = face.cx if face is not None else emx
        hy = face.cy if face is not None else emy
        lateral_upper = deg((hx - smx) * aspect, max(smy - hy, 0.35 * scale))

        vis_eyes = min(l_eye.visibility, r_eye.visibility)
        vis_shoulders = min(l_sh.visibility, r_sh.visibility)
        sh_clipped = float(not (0.03 <= l_sh.x <= 0.97 and 0.03 <= r_sh.x <= 0.97) or max(l_sh.y, r_sh.y) > 0.96)

        if face is not None:
            ipd_norm, face_h_norm, head_roll_deg, face_pitch_ratio, head_yaw_ratio, has_face = (
                face.ipd_norm, face.face_h_norm, face.head_roll_deg, face.face_pitch_ratio, face.head_yaw_ratio, 1.0)
        else:
            ipd_norm, face_h_norm, head_roll_deg, face_pitch_ratio, head_yaw_ratio, has_face = (
                pose_eye_out * 0.68, 0.0, pose_head_roll, 0.62, 0.0, 0.0)

        return dict(
            lateral_upper_deg=lateral_upper, lateral_torso_deg=lateral_torso,
            hips_in_frame=float(hips_in_frame), sh_edge_clipped=sh_clipped,
            pose_eye_norm=pose_eye_out, ipd_norm=ipd_norm, face_h_norm=face_h_norm,
            head_roll_deg=head_roll_deg, face_pitch_ratio=face_pitch_ratio, head_yaw_ratio=head_yaw_ratio,
            has_face=has_face, vis_upper=min(vis_shoulders, vis_eyes),
            vis_shoulders=vis_shoulders, vis_head=min(nose.visibility, vis_eyes))

    @staticmethod
    def _face_tilt_metrics(base, roll, yaw, pitch):
        has_base = bool(base)
        base_roll = min(base.get("head_roll_deg", 0.0), 4.5) if has_base else 0.0
        base_yaw = min(base.get("head_yaw_ratio", 0.0), 0.14) if has_base else 0.14
        base_pitch = (clamp(base.get("face_pitch_ratio", 0.62), 0.54, 0.70)
                      if (has_base and base.get("has_face", 0.0) > 0.5) else 0.62)
        return max(
            max(0.0, roll - base_roll),
            max(0.0, yaw - base_yaw) * 75.0,
            max(0.0, abs(pitch - base_pitch) - 0.12) * 140.0,
        )

    def _is_active(self, b):
        return (b.enabled and b.state in ("detected", "uncertain")
                and (b.warning_active or b.persisted_seconds >= min(0.9, self.warning_duration)))

    def _update(self, code, metric, visibility, now):
        b, spec = self.behaviours[code], BEHAVIOUR_SPECS[code]
        if not b.enabled:
            return b.reset_runtime()
        if now < b.dismissed_until:
            b.state, b.confidence, b.warning_active = "inactive", 0.0, False
            b.active_since, b.persisted_seconds = None, 0.0
            return
        if visibility < spec.min_vis:
            b.smoothed_metric = None
            return b.mark_unavailable()
        b.smoothed_metric = metric if b.smoothed_metric is None else b.smoothed_metric + spec.alpha * (metric - b.smoothed_metric)
        eff = spec.threshold / max(self.sensitivity, 0.5)
        limit = eff * spec.hysteresis if b.state in ("detected", "uncertain") else eff
        if b.smoothed_metric >= limit:
            over = clamp((b.smoothed_metric - limit) / max(eff * 0.5, 1e-4), 0.0, 1.0)
            b.confidence = clamp(0.50 * visibility + 0.50 * max(0.35, over), 0.0, 1.0)
            b.state = "detected" if b.confidence >= 0.62 else "uncertain"
            b.active_since = now if b.active_since is None else b.active_since
            b.persisted_seconds = max(0.0, now - b.active_since)
            b.warning_active = b.persisted_seconds >= max(spec.min_duration * (self.warning_duration / 5.0), 1.0)
        else:
            b.state, b.confidence = "inactive", clamp(visibility * 0.9, 0.0, 1.0)
            b.active_since, b.persisted_seconds, b.warning_active = None, 0.0, False

    def _evaluate(self, g, now):
        base, update = self.baseline_geometry or {}, self._update
        has_base, has_face = bool(base), g["has_face"] > 0.5

        # 1. Too Close to Screen (2D optical face/iris scale)
        prox_vis = 0.94 if has_face else min(max(g["vis_head"], g["vis_shoulders"]), 0.80)
        if has_base:
            eye_ratio = (g["ipd_norm"] / clamp(base.get("ipd_norm", 0.085), 0.045, 0.132)
                         if (has_face and base.get("has_face", 0.0) > 0.5)
                         else g["pose_eye_norm"] / clamp(base.get("pose_eye_norm", 0.12), 0.06, 0.195))
            self.proximity_ratio = eye_ratio
            ipd_g = max(0.0, eye_ratio - 1.0)
            fh_g = (max(0.0, g["face_h_norm"] / clamp(base.get("face_h_norm", 0.25), 0.14, 0.36) - 1.0)
                    if has_face and base.get("face_h_norm", 0.0) > 0.10 else 0.0)
            abs_close = max(
                0.0, (g["ipd_norm"] - 0.128) / 0.110 if has_face else 0.0,
                (g["face_h_norm"] - 0.36) / 0.30 if has_face else 0.0)
            clip_bonus = 0.10 if (g["sh_edge_clipped"] > 0.5 and ipd_g > 0.14) else 0.0
            too_close_metric = max(ipd_g, fh_g * 0.95, abs_close) + clip_bonus
        else:
            self.proximity_ratio = g["ipd_norm"] / 0.095 if g["ipd_norm"] > 0 else None
            too_close_metric = max(
                max(0.0, (g["ipd_norm"] - 0.106) / 0.106),
                max(0.0, (g["face_h_norm"] - 0.32) / 0.32) if has_face else 0.0)
        update("too_close", too_close_metric, prox_vis, now)

        # 2. Head Tilt & Neck Strain (2D eye roll, yaw, and steep vertical pitch)
        if has_face:
            tilt_metric = self._face_tilt_metrics(base, g["head_roll_deg"], g["head_yaw_ratio"], g["face_pitch_ratio"])
        else:
            base_roll = min(base.get("head_roll_deg", 0.0), 4.5) if has_base else 0.0
            tilt_metric = max(0.0, g["head_roll_deg"] - base_roll)
        update("head_tilt", tilt_metric, 0.90 if has_face else g["vis_head"], now)

        # 3. Sideways Lean (2D frontal lateral angle)
        if g["hips_in_frame"] > 0.5:
            base_lat = clamp(base["lateral_torso_deg"], -6.0, 6.0) if (has_base and base.get("hips_in_frame", 0.0) > 0.5) else 0.0
            lat_metric = abs(g["lateral_torso_deg"] - base_lat)
        else:
            base_lat = clamp(base.get("lateral_upper_deg", 0.0), -6.0, 6.0) if has_base else 0.0
            lat_metric = abs(g["lateral_upper_deg"] - base_lat)
        update("sideways_lean", lat_metric, g["vis_upper"], now)

    def process_face_only(self, face: FaceMetrics, now):
        """Fallback when someone sits so close that shoulders clip off frame while face is clearly visible."""
        self.last_pose_at, self.pose_confidence = now, 0.88
        base = self.baseline_geometry or {}
        if base and base.get("has_face", 0.0) > 0.5:
            self.proximity_ratio = face.ipd_norm / clamp(base.get("ipd_norm", 0.085), 0.045, 0.132)
            base_fh = clamp(base.get("face_h_norm", 0.25), 0.14, 0.36) if base.get("face_h_norm", 0.0) > 0.10 else 0.28
            too_close_metric = max(
                max(0.0, self.proximity_ratio - 1.0), max(0.0, face.face_h_norm / base_fh - 1.0) * 0.95,
                max(0.0, (face.ipd_norm - 0.125) / 0.110, (face.face_h_norm - 0.36) / 0.30))
        else:
            self.proximity_ratio = face.ipd_norm / 0.095 if face.ipd_norm > 0 else None
            too_close_metric = max(0.0, (face.ipd_norm - 0.106) / 0.106, (face.face_h_norm - 0.32) / 0.32)

        self._update("too_close", too_close_metric, 0.94, now)
        tilt = self._face_tilt_metrics(base, face.head_roll_deg, face.head_yaw_ratio, face.face_pitch_ratio)
        self._update("head_tilt", tilt, 0.85, now)
        self.behaviours["sideways_lean"].mark_unavailable()

        active = [b for b in self.behaviours.values() if self._is_active(b)]
        if active:
            self.status, self.confidence = True, max(b.confidence for b in active)
        else:
            self.status, self.confidence = None, 0.0

    def process(self, lm, now, aspect=4.0 / 3.0, face: FaceMetrics | None = None):
        g = self._geometry(lm, aspect=aspect, face=face)
        self.last_pose_at = now
        self.pose_confidence = (lm[11].visibility + lm[12].visibility + min(lm[2].visibility, lm[5].visibility) + lm[0].visibility) / 4.0

        if self.mode == "good":
            self.geom_buffer.append(g)
            if len(self.geom_buffer) >= self.CAL_SAMPLES:
                keys = tuple(g)
                meds = np.median([[x[k] for k in keys] for x in self.geom_buffer], axis=0)
                self.baseline_geometry = {k: float(v) for k, v in zip(keys, meds)}
                LOGGER.info("Person %d completed upright posture calibration", self.person_id)
                self.mode = None
                self.geom_buffer.clear()

        self._evaluate(g, now)
        active = [b for b in self.behaviours.values() if self._is_active(b)]
        if active:
            self.status = True
            self.confidence = max(b.confidence for b in active)
        elif self.pose_confidence >= self.MIN_VIS:
            self.status = False
            self.confidence = clamp(self.pose_confidence, 0.0, 1.0)
        else:
            self.status = None
            self.confidence = 0.0

    def mark_pose_missing(self, now):
        if now - self.last_pose_at > 0.65:
            self.status = self.bad_started = self.proximity_ratio = None
            self.confidence = self.pose_confidence = 0.0
            for b in self.behaviours.values():
                b.smoothed_metric = None
                b.mark_unavailable()

    def _append_history(self, status):
        if len(self.history) == self.history.maxlen:
            old = self.history[0]
            if old is False:
                self._hist_good -= 1
            elif old is True:
                self._hist_bad -= 1
        self.history.append(status)
        if status is False:
            self._hist_good += 1
        elif status is True:
            self._hist_bad += 1

    def tick(self, dt, now):
        if self.status is True:
            self.bad_seconds += dt
            self.bad_started = now if self.bad_started is None else self.bad_started
        else:
            self.bad_started = None
            if self.status is False:
                self.good_seconds += dt
            else:
                self.unknown_seconds += dt
        if now - self.last_history_at >= 0.25:
            self._append_history(self.status)
            self.last_history_at = now

    def active_codes(self):
        return [c for c, b in self.behaviours.items() if self._is_active(b)]

    @property
    def calibrated(self):
        return self.baseline_geometry is not None

    @property
    def has_personal_baseline(self):
        return self.baseline_geometry is not None

    @property
    def calibration_progress(self):
        return 0.0 if self.mode is None else len(self.geom_buffer) / self.CAL_SAMPLES

    @property
    def bad_elapsed(self):
        return max((b.persisted_seconds for b in self.behaviours.values() if self._is_active(b)), default=0.0)

    @property
    def session_elapsed(self):
        return time.monotonic() - self.session_started

    @property
    def good_percentage(self):
        classified = self.good_seconds + self.bad_seconds
        return self.good_seconds / classified * 100.0 if classified > 0 else 0.0

    @property
    def health_score(self):
        """Observational alignment score (0-100) blending session and recent ratios."""
        classified = self.good_seconds + self.bad_seconds
        session = self.good_seconds / classified * 100.0 if classified > 0 else 100.0
        tot = self._hist_good + self._hist_bad
        return clamp(0.6 * session + 0.4 * (self._hist_good / tot * 100.0 if tot else session), 0.0, 100.0)

    def active_behaviour_summaries(self):
        return [dict(code=c, short_label=BEHAVIOUR_SPECS[c].short_label, confidence=b.confidence,
                     duration=b.persisted_seconds) for c, b in self.behaviours.items() if self._is_active(b)]


# ---------------------------------------------------------------------------
# Multi-person detection and identity-preserving tracker
# ---------------------------------------------------------------------------


@dataclass
class Candidate:
    landmarks: object
    cx: float
    cy: float
    sw: float
    th: float
    vis: float
    bbox: tuple[float, float, float, float]


@dataclass
class Slot:
    slot_index: int
    person_id: int
    posture: PostureEngine
    active: bool = False
    state: str = "not_detected"  # tracked | low_confidence | occluded | not_detected
    cx: float = 0.5
    cy: float = 0.5
    vx: float = 0.0
    vy: float = 0.0
    sw: float = 0.20
    th: float = 0.30
    last_seen: float = 0.0
    landmarks: object = None
    bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


def build_candidate(lm):
    nose, l_ear, r_ear, l_sh, r_sh, l_hip, r_hip = (lm[i] for i in (0, 7, 8, 11, 12, 23, 24))
    vis = (l_sh.visibility + r_sh.visibility + max(l_ear.visibility, r_ear.visibility) + nose.visibility) / 4.0
    if vis < 0.30 or min(l_sh.visibility, r_sh.visibility) < 0.22:
        return None
    sx, sy = (l_sh.x + r_sh.x) * 0.5, (l_sh.y + r_sh.y) * 0.5
    sw = max(math.hypot(l_sh.x - r_sh.x, l_sh.y - r_sh.y), 0.04)
    pts = (nose, l_ear, r_ear, l_sh, r_sh) + ((l_hip, r_hip) if min(l_hip.visibility, r_hip.visibility) >= 0.35 else ())
    xs, ys, pad = [p.x for p in pts], [p.y for p in pts], sw * 0.35
    bbox = (clamp(min(xs) - pad, 0.0, 1.0), clamp(min(ys) - pad, 0.0, 1.0),
            clamp(max(xs) + pad, 0.0, 1.0), clamp(max(ys) + pad, 0.0, 1.0))
    return Candidate(lm, 0.65 * sx + 0.35 * nose.x, 0.65 * sy + 0.35 * nose.y, sw,
                     max(abs((l_hip.y + r_hip.y) * 0.5 - sy), 0.08), vis, bbox)


def dedup(candidates, limit=2):
    kept = []
    for c in sorted(candidates, key=lambda c: c.vis, reverse=True):
        if all(math.hypot(c.cx - k.cx, c.cy - k.cy) >= max(0.10, min(c.sw, k.sw) * 0.70) for k in kept):
            kept.append(c)
        if len(kept) >= limit:
            break
    return kept


class PoseDetector:
    """Single-person by default; optional two-person pose detection via guided half-frame crops."""

    def __init__(self, make_pose, complexity=0):
        self.make, self.complexity = make_pose, complexity
        self.primary, self.secondary = make_pose(complexity), make_pose(complexity)

    def set_complexity(self, complexity):
        if complexity != self.complexity:
            new = (self.make(complexity), self.make(complexity))
            self.close()
            self.primary, self.secondary, self.complexity = *new, complexity

    def close(self):
        self.primary.close()
        self.secondary.close()

    @staticmethod
    def _run(det, rgb, x0, y0, x1, y1):
        """Detect inside a normalised crop and return a candidate in full-frame coordinates."""
        h, w = rgb.shape[:2]
        px0, py0, px1, py1 = round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)
        if px1 - px0 < 32 or py1 - py0 < 32:
            return None
        res = det.process(np.ascontiguousarray(rgb[py0:py1, px0:px1]))
        if not res.pose_landmarks:
            return None
        bw, bh = (px1 - px0) / w, (py1 - py0) / h
        return build_candidate([SimpleLandmark(px0 / w + l.x * bw, py0 / h + l.y * bh, l.z * bw, l.visibility)
                                for l in res.pose_landmarks.landmark])

    def detect(self, rgb, faces, slots, two_person=False):
        if not two_person:
            res = self.primary.process(rgb)
            cand = build_candidate(res.pose_landmarks.landmark) if res.pose_landmarks else None
            return [cand] if cand else []

        h, w = rgb.shape[:2]
        xs, overlap = None, 0.10
        if len(faces) >= 2:
            xs, overlap = sorted(f.cx for f in faces[:2]), 0.08
        elif sum(s.active for s in slots) >= 2:
            xs = sorted(s.cx for s in slots if s.active)
        if xs and w >= 64 and h >= 64:
            mid = clamp((xs[0] + xs[1]) * 0.5, 0.25, 0.75)
            crops = ((self.primary, (0.0, 0.0, clamp(mid + overlap, 0.35, 1.0), 1.0)),
                     (self.secondary, (clamp(mid - overlap, 0.0, 0.65), 0.0, 1.0, 1.0)))
            return dedup([c for c in (self._run(d, rgb, *box) for d, box in crops) if c])

        res, found = self.primary.process(rgb), []
        if res.pose_landmarks:
            first = build_candidate(res.pose_landmarks.landmark)
            if first:
                found.append(first)
                if w >= 64 and h >= 64:
                    other_box = (0.45, 0.0, 1.0, 1.0) if first.cx < 0.5 else (0.0, 0.0, 0.55, 1.0)
                    second = self._run(self.secondary, rgb, *other_box)
                    if second:
                        found.append(second)
        return dedup(found, limit=2)


class Tracker:
    """Tracks up to two people; identities (and calibrations) are never transferred between people."""

    MAX_COST, HOLD, EXPIRE = 0.48, 1.5, 12.0

    def __init__(self, store, alerts, analytics=None):
        self.store, self.alerts, self.analytics, self._next_id = store, alerts, analytics, 1
        self.slots = [self._new_slot(0), self._new_slot(1)]

    def _new_id(self):
        self._next_id += 1
        return self._next_id - 1

    def _new_slot(self, index):
        pid = self._new_id()
        return Slot(index, pid, PostureEngine(pid, index))

    @staticmethod
    def _cost(s, c, now):
        dt = clamp(now - s.last_seen, 0.0, 1.0)
        pos = math.hypot(c.cx - clamp(s.cx + s.vx * dt, 0.0, 1.0), c.cy - clamp(s.cy + s.vy * dt, 0.0, 1.0))
        return 0.70 * pos + 0.20 * abs(c.sw - s.sw) / max(s.sw, 0.05) + 0.10 * abs(c.th - s.th) / max(s.th, 0.08)

    def expire_slot(self, s, now):
        self.store.end_all_for_person(s.person_id, now, "session_ended")
        self.alerts.reset_for_person(s.person_id)
        old, s.person_id = s.posture, self._new_id()
        s.posture = PostureEngine(s.person_id, s.slot_index)
        s.posture.sensitivity, s.posture.warning_duration, s.posture.alerts_enabled = (
            old.sensitivity, old.warning_duration, old.alerts_enabled)
        for code, b in old.behaviours.items():
            s.posture.behaviours[code].enabled = b.enabled
        s.active, s.state, s.landmarks, s.vx, s.vy = False, "not_detected", None, 0.0, 0.0
        LOGGER.info("Slot %d expired; assigned fresh person_id=%d", s.slot_index + 1, s.person_id)

    def tick_slot(self, s, dt, now, wall_now=None):
        s.posture.tick(dt, now)
        if self.analytics is not None:
            codes = s.posture.active_codes() if s.posture.status is True else ()
            self.analytics.record_tick(s.slot_index, s.posture.status, codes, dt, wall_now)

    def tick_only(self, dt, now, two_person=False, wall_now=None):
        for s in (self.slots if two_person else self.slots[:1]):
            if s.active:
                s.posture.mark_pose_missing(now)
                self.tick_slot(s, dt, now, wall_now)

    @staticmethod
    def _match_face(faces, cx, cy, two_person, used_faces):
        if not faces:
            return None, None
        if not two_person:
            return (0, faces[0]) if 0 not in used_faces else (None, None)
        best = min(
            ((math.hypot(f.cx - cx, f.cy - cy), idx, f) for idx, f in enumerate(faces) if idx not in used_faces),
            key=lambda item: item[0], default=None)
        return (best[1], best[2]) if (best is not None and best[0] <= 0.32) else (None, None)

    @staticmethod
    def _face_needs_fallback(slot, face):
        """True when a face-only frame clearly represents extreme proximity or strong head strain."""
        base = slot.posture.baseline_geometry or {}
        if base and base.get("has_face", 0.0) > 0.5 and face.ipd_norm >= clamp(base.get("ipd_norm", 0.085), 0.045, 0.132) * 1.22:
            return True
        return face.ipd_norm >= 0.125 or face.face_h_norm >= 0.36 or face.head_roll_deg >= 16.0 or face.face_pitch_ratio >= 0.76

    def update(self, raw, now, dt, two_person=False, faces=(), aspect=4.0 / 3.0, wall_now=None):
        if not two_person and self.slots[1].active:
            self.expire_slot(self.slots[1], now)

        managed = self.slots if two_person else self.slots[:1]
        cands = dedup(raw, limit=2 if two_person else 1)
        active = [s for s in managed if s.active]
        if len(active) == 2 and len(cands) == 2:  # optimal 2x2 assignment
            c = [[self._cost(s, k, now) for k in cands] for s in active]
            order = [(0, 0), (1, 1)] if c[0][0] + c[1][1] <= c[0][1] + c[1][0] else [(0, 1), (1, 0)]
            options = [(c[i][j], active[i], j) for i, j in order]
        else:
            options = sorted(((self._cost(s, k, now), s, j) for s in active for j, k in enumerate(cands)),
                             key=lambda o: o[0])
        pairs, used_slots, used_cands = [], set(), set()
        for cost, s, j in options:
            if (cost <= self.MAX_COST or not two_person) and s.slot_index not in used_slots and j not in used_cands:
                pairs.append((s, cands[j]))
                used_slots.add(s.slot_index)
                used_cands.add(j)

        free = [s for s in managed if not s.active and s.slot_index not in used_slots]
        fresh = sorted(((j, k) for j, k in enumerate(cands) if j not in used_cands), key=lambda t: t[1].cx)
        for (_, k), s in zip(fresh, free):
            s.active, s.last_seen, s.cx, s.cy, s.vx, s.vy, s.sw, s.th = True, now, k.cx, k.cy, 0.0, 0.0, k.sw, k.th
            pairs.append((s, k))
            used_slots.add(s.slot_index)

        used_faces = set()
        for s, k in pairs:
            elapsed = max(now - s.last_seen, 1e-3)
            if elapsed < 0.8:
                s.vx = 0.6 * s.vx + 0.4 * clamp((k.cx - s.cx) / elapsed, -1.5, 1.5)
                s.vy = 0.6 * s.vy + 0.4 * clamp((k.cy - s.cy) / elapsed, -1.5, 1.5)
            else:
                s.vx = s.vy = 0.0
            s.cx, s.cy, s.sw, s.th = k.cx, k.cy, 0.8 * s.sw + 0.2 * k.sw, 0.8 * s.th + 0.2 * k.th
            s.last_seen, s.landmarks, s.bbox = now, k.landmarks, k.bbox
            f_idx, matched_face = self._match_face(faces, s.cx, s.cy, two_person, used_faces)
            if f_idx is not None:
                used_faces.add(f_idx)
            s.posture.process(k.landmarks, now, aspect=aspect, face=matched_face)
            s.state = "tracked" if s.posture.pose_confidence >= PostureEngine.MIN_VIS else "low_confidence"

        # Handle unmatched slots, including extreme-close face-only fallback when shoulders clip off frame
        for s in managed:
            if s.slot_index not in used_slots:
                f_idx, fallback = self._match_face(faces, s.cx if s.active else 0.5, s.cy if s.active else 0.5,
                                                   two_person, used_faces)
                if fallback is not None and self._face_needs_fallback(s, fallback):
                    used_faces.add(f_idx)
                    s.active, s.cx, s.cy, s.last_seen, s.landmarks = True, fallback.cx, fallback.cy, now, None
                    s.posture.process_face_only(fallback, now)
                    s.state = "tracked"
                else:
                    missing = now - s.last_seen
                    if not s.active:
                        s.state = "not_detected"
                    elif missing >= self.EXPIRE:
                        self.expire_slot(s, now)
                    else:
                        s.state = "occluded" if missing <= self.HOLD else "not_detected"
                        s.posture.mark_pose_missing(now)
            if s.active:
                self.tick_slot(s, dt, now, wall_now)
        return self.slots


# ---------------------------------------------------------------------------
# Zoom engine (iris distance -> browser/app zoom hotkeys)
# ---------------------------------------------------------------------------


class ZoomEngine:
    CAL_SECONDS, ALPHA, MIN_INTERVAL, SPAN, FLASH = 2.0, 0.35, 0.15, 0.35, 0.18
    LEVELS = (80, 90, 100, 110, 125, 150, 175, 200)

    def __init__(self):
        self.enabled, self.sensitivity, self.policy = True, 1.0, ZOOM_POLICIES[0]
        self.reset()

    def reset(self):
        self.baseline = self.smoothed = self.last_direction = None
        self.calibrating, self.samples, self.cal_start = True, [], 0.0
        self.idx, self.target, self.last_action = self.LEVELS.index(100), 100.0, 0.0
        LOGGER.info("Zoom calibration reset")

    def set_sensitivity(self, value):
        self.sensitivity = clamp(value, 0.5, 1.5)

    def set_policy(self, policy):
        if policy in ZOOM_POLICIES:
            self.policy = policy

    def select_face_distance(self, faces, slots, two_person=False):
        """Return the iris pixel distance that should drive zoom, or None."""
        if not faces:
            return None
        if not two_person:
            return faces[0].iris_px
        policy = self.policy
        if len(faces) == 1:
            return None if policy == ZOOM_POLICIES[1] and not slots[1].active else faces[0].iris_px
        if policy == ZOOM_POLICIES[4]:
            return None
        if policy in ZOOM_POLICIES[2:4]:
            return max(faces, key=lambda f: f.iris_px).iris_px
        slot = slots[1 if policy == ZOOM_POLICIES[1] else 0]
        if not slot.active:
            return faces[0].iris_px
        return min(faces, key=lambda f: math.hypot(f.cx - slot.cx, f.cy - slot.cy)).iris_px

    def feed(self, distance, now):
        if not (math.isfinite(distance) and distance > 0):
            return
        self.smoothed = distance if self.smoothed is None else self.smoothed + self.ALPHA * (distance - self.smoothed)
        if self.calibrating:
            if not self.samples:
                self.cal_start = now
            self.samples.append(self.smoothed)
            if now - self.cal_start >= self.CAL_SECONDS and len(self.samples) >= 10:
                self.baseline, self.calibrating = float(np.median(self.samples)), False
                LOGGER.info("Zoom calibration completed with baseline %.2f px", self.baseline)
            return
        normalized = clamp((1.0 - self.smoothed / self.baseline) / (self.SPAN / self.sensitivity), -1.0, 1.0)
        self.target = 100.0 + normalized * ((self.LEVELS[-1] - 100) if normalized >= 0 else (100 - self.LEVELS[0]))
        if not self.enabled or now - self.last_action < self.MIN_INTERVAL:
            return
        cur = self.current_percentage
        if self.idx < len(self.LEVELS) - 1 and self.target >= (cur + self.LEVELS[self.idx + 1]) * 0.5:
            self.idx += self._send("in")
        elif self.idx > 0 and self.target <= (cur + self.LEVELS[self.idx - 1]) * 0.5:
            self.idx -= self._send("out")

    def _send(self, direction):
        """Press Ctrl/Cmd +/-; returns 1 if sent else 0."""
        if pyautogui is None:
            return 0
        try:
            pyautogui.hotkey("command" if sys.platform == "darwin" else "ctrl", "+" if direction == "in" else "-")
        except Exception:
            LOGGER.exception("Could not send zoom hotkey")
            return 0
        self.last_action, self.last_direction = time.monotonic(), direction
        return 1

    @property
    def current_percentage(self):
        return self.LEVELS[self.idx]

    @property
    def direction(self):
        diff = self.target - self.current_percentage
        return "in" if diff > 2 else ("out" if diff < -2 else "stable")

    @property
    def calibration_progress(self):
        if not self.calibrating:
            return 1.0
        return clamp((time.monotonic() - self.cal_start) / self.CAL_SECONDS, 0.0, 1.0) if self.samples else 0.0

    @property
    def flashing(self):
        return self.last_direction is not None and time.monotonic() - self.last_action < self.FLASH


# ---------------------------------------------------------------------------
# Camera + MediaPipe worker thread
# ---------------------------------------------------------------------------


def send_notification(title, message):
    """plyer can block for seconds, so it must never run on the vision thread."""
    if notification is None:
        return
    try:
        notification.notify(title=title, message=message, app_name=APP_NAME, timeout=5)
    except Exception:
        LOGGER.warning("Desktop notification failed", exc_info=True)


def extract_face_metrics(lm, w, h, now):
    """Extract resolution- and aspect-corrected FaceMetrics from MediaPipe FaceMesh landmarks."""
    if len(lm) > 473:
        left, right = lm[468], lm[473]
    else:
        left = SimpleNamespace(x=(lm[33].x + lm[133].x) * 0.5, y=(lm[33].y + lm[133].y) * 0.5)
        right = SimpleNamespace(x=(lm[362].x + lm[263].x) * 0.5, y=(lm[362].y + lm[263].y) * 0.5)
    a, b = (int(left.x * w), int(left.y * h)), (int(right.x * w), int(right.y * h))
    iris_px = math.hypot(a[0] - b[0], a[1] - b[1])
    head_roll_deg = abs(math.degrees(math.atan2((right.y - left.y) * h, max(abs((right.x - left.x) * w), 1.0))))
    forehead, nose, chin, l_cheek, r_cheek = lm[10], lm[1], lm[152], lm[234], lm[454]
    face_h_norm = max(abs(chin.y - forehead.y), 0.04)
    face_w_norm = max(abs(r_cheek.x - l_cheek.x), 0.04)
    return FaceMetrics(
        a, b, iris_px, iris_px / max(float(w), 1.0), face_h_norm,
        (left.x + right.x) * 0.5, (left.y + right.y) * 0.5, head_roll_deg,
        clamp((nose.y - forehead.y) / face_h_norm, 0.1, 1.2),
        abs(nose.x - (l_cheek.x + r_cheek.x) * 0.5) / face_w_norm, now)


class VisionWorker(QThread):
    frame_ready = Signal(QImage, object)  # (frame, metadata or None)
    message = Signal(str)
    fatal_error = Signal(str)
    posture_alert_triggered = Signal()
    posture_popup_requested = Signal()

    def __init__(self, camera_index=0, profile_name="Balanced"):
        super().__init__()
        self.camera_index, self.profile_name, self.profile = camera_index, profile_name, PROFILES[profile_name]
        self.analytics_store = PostureAnalyticsStore()
        self.history_store = PostureHistoryStore(analytics_store=self.analytics_store)
        self.alert_manager = AlertManager(self.history_store)
        self.tracker = Tracker(self.history_store, self.alert_manager, self.analytics_store)
        self.zoom, self.selected, self.two_person_mode = ZoomEngine(), 0, False
        self.notify_sound_enabled = self.popup_alert_enabled = True
        self._stop_event, self._lock, self._commands = threading.Event(), threading.Lock(), deque()

    def send_command(self, command, value=None):
        with self._lock:
            self._commands.append((command, value))

    def stop(self):
        self._stop_event.set()

    def _target(self, value):
        """Commands may carry {"slot": i, "value": v}; otherwise they act on the selected person."""
        if isinstance(value, dict) and "slot" in value and 0 <= int(value["slot"]) < len(self.tracker.slots):
            return self.tracker.slots[int(value["slot"])].posture, value.get("value")
        return self.tracker.slots[self.selected].posture, value

    def _process_commands(self):
        """Apply queued UI commands; returns (reopen_camera, reinit_pose)."""
        with self._lock:
            commands, self._commands = list(self._commands), deque()
        reopen = reinit = False
        slots = self.tracker.slots
        for cmd, val in commands:
            try:
                engine, inner = self._target(val)
                if cmd == "camera" and int(val) != self.camera_index:
                    self.camera_index, reopen = int(val), True
                elif cmd == "two_person_mode":
                    self.two_person_mode = bool(val)
                    if not self.two_person_mode:
                        self.selected = 0
                        if slots[1].active:
                            self.tracker.expire_slot(slots[1], time.monotonic())
                elif cmd == "select_person" and 0 <= int(val) < len(slots):
                    self.selected = int(val) if self.two_person_mode else 0
                elif cmd == "calibrate_good":
                    engine.begin_calibration("good")
                elif cmd == "calibrate_zoom":
                    self.zoom.reset()
                elif cmd == "clear_posture":
                    engine.clear_calibration()
                elif cmd == "reset_session":
                    for s in slots:
                        s.posture.reset_session()
                elif cmd == "posture_sensitivity":
                    engine.set_sensitivity(float(inner))
                elif cmd == "warning_duration":
                    engine.set_warning_duration(float(inner))
                elif cmd == "alert_cooldown":
                    self.alert_manager.cooldown_seconds = clamp(float(val), 5.0, 300.0)
                elif cmd == "behaviour_enabled":
                    for s in slots:
                        s.posture.set_behaviour_enabled(str(val["code"]), bool(val["enabled"]))
                elif cmd == "dismiss_warning":
                    idx = self.selected if val is None else int(val)
                    if 0 <= idx < len(slots):
                        count = self.alert_manager.dismiss_warnings(slots[idx].posture, time.monotonic())
                        who = f" for Person {idx + 1}" if self.two_person_mode else ""
                        self.message.emit(f"Dismissed {count or 1} warning(s){who} (snoozed 60s)")
                elif cmd == "clear_history":
                    self.history_store.clear()
                    self.message.emit("Recent posture event log cleared")
                elif cmd == "zoom_sensitivity":
                    self.zoom.set_sensitivity(float(val))
                elif cmd == "zoom_enabled":
                    self.zoom.enabled = bool(val)
                elif cmd == "zoom_policy":
                    self.zoom.set_policy(str(val))
                elif cmd == "posture_alerts_enabled":
                    for s in slots:
                        s.posture.alerts_enabled = bool(val)
                elif cmd in ("notify_sound_enabled", "popup_alert_enabled"):
                    setattr(self, cmd, bool(val))
                elif cmd == "profile" and str(val) in PROFILES:
                    reinit = reinit or PROFILES[str(val)].complexity != self.profile.complexity
                    self.profile_name, self.profile = str(val), PROFILES[str(val)]
            except (TypeError, ValueError, KeyError):
                LOGGER.exception("Invalid worker command: %s=%r", cmd, val)
        return reopen, reinit

    def _open_camera(self):
        """Open the configured camera, preferring DirectShow on Windows."""
        LOGGER.info("Opening camera %s", self.camera_index)
        cap = None
        try:
            windows = sys.platform.startswith("win")
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW) if windows else cv2.VideoCapture(self.camera_index)
            if windows and not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(self.camera_index)
            if not cap.isOpened():
                cap.release()
                return None
            # MJPG + explicit FPS lets most USB webcams deliver 30 FPS instead of falling back to slow raw modes.
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            for prop, value in ((cv2.CAP_PROP_FRAME_WIDTH, 960), (cv2.CAP_PROP_FRAME_HEIGHT, 720),
                                (cv2.CAP_PROP_FPS, 30), (cv2.CAP_PROP_BUFFERSIZE, 1)):
                cap.set(prop, value)
            return cap
        except Exception:
            LOGGER.exception("Camera %s failed to open; will retry", self.camera_index)
            if cap is not None:
                cap.release()
            return None

    def _emit_alerts(self, now):
        for s in (self.tracker.slots if self.two_person_mode else self.tracker.slots[:1]):
            if not s.active:
                continue
            payload, popup = self.alert_manager.evaluate_person(
                s.posture, now, self.notify_sound_enabled, self.popup_alert_enabled, self.two_person_mode)
            if payload is not None:
                threading.Thread(target=send_notification, args=payload, daemon=True).start()
                self.posture_alert_triggered.emit()
            if popup:
                self.posture_popup_requested.emit()

    @staticmethod
    def _slot_meta(s):
        p = s.posture
        active = p.active_behaviour_summaries()
        if p.mode:
            status = f"calibrating_{p.mode}"
        elif not s.active or s.state == "not_detected":
            status = "unknown"
        elif s.state in ("occluded", "low_confidence"):
            status = s.state
        elif active:
            status = "bad"
        elif p.status is False:
            status = "good" if p.has_personal_baseline else "good_default"
        else:
            status = "needs_calibration" if not p.has_personal_baseline else "unknown"
        return dict(
            slot_index=s.slot_index, person_id=s.person_id, tracking_state=s.state, posture_status=status,
            posture_confidence=p.confidence, posture_calibration_progress=p.calibration_progress,
            good_calibrated=p.has_personal_baseline, bad_calibrated=False,
            proximity_ratio=p.proximity_ratio, too_close_active=p.behaviours["too_close"].state in ("detected", "uncertain"),
            session_elapsed=p.session_elapsed, good_percentage=p.good_percentage, health_score=p.health_score,
            bad_elapsed=p.bad_elapsed, posture_history=list(p.history), sensitivity=p.sensitivity,
            warning_duration=p.warning_duration, active_behaviours=active)

    def _metadata(self, fps, face_count):
        persons, z = [self._slot_meta(s) for s in self.tracker.slots], self.zoom
        visible = self.tracker.slots if self.two_person_mode else self.tracker.slots[:1]
        meta = dict(persons[self.selected])
        meta.update(
            fps=fps, profile=self.profile_name, two_person_mode=self.two_person_mode,
            selected_person_slot=self.selected, persons=persons,
            active_people_count=sum(s.active and s.state in ("tracked", "low_confidence", "occluded") for s in visible),
            recent_events=self.history_store.recent_summaries(6), face_detected=face_count > 0, face_count=face_count,
            zoom_enabled=z.enabled, zoom_calibrating=z.calibrating, zoom_calibration_progress=z.calibration_progress,
            iris_distance=z.smoothed, iris_baseline=z.baseline, zoom_percentage=z.current_percentage,
            zoom_target=z.target, zoom_direction=z.direction)
        return meta

    def _overlay(self, frame, now, faces, fps):
        h, w = frame.shape[:2]
        alert = any_too_close = False
        for s in (self.tracker.slots if self.two_person_mode else self.tracker.slots[:1]):
            st = s.posture.status
            color = BGR["bad"] if st is True else BGR["good"] if st is False else BGR["accent"]
            if s.active and s.landmarks is not None and now - s.last_seen <= 0.8:
                draw_pose(frame, s.landmarks, color)
                if self.two_person_mode:
                    put_text(frame, f"P{s.slot_index + 1} (ID #{s.person_id})",
                             (int(clamp(int(s.cx * w) - 48, 8, w - 140)), max(24, int(s.bbox[1] * h) - 10)),
                             color, 0.52, 2)
            any_too_close = any_too_close or (s.active and s.posture.behaviours["too_close"].state in ("detected", "uncertain"))
            alert = alert or (s.active and s.posture.alerts_enabled
                              and any(b.enabled and b.warning_active for b in s.posture.behaviours.values()))

        iris_col = BGR["bad"] if any_too_close else BGR["iris"]
        for fm in faces:
            cv2.circle(frame, fm.iris_left_px, 5, iris_col, -1, cv2.LINE_AA)
            cv2.circle(frame, fm.iris_right_px, 5, iris_col, -1, cv2.LINE_AA)
            cv2.line(frame, fm.iris_left_px, fm.iris_right_px, iris_col, 1, cv2.LINE_AA)

        sel = self.tracker.slots[self.selected]
        if sel.posture.mode:
            draw_pill(frame, f"CALIBRATING UPRIGHT · {int(sel.posture.calibration_progress * 100)}%",
                      (14, 14), BGR["accent"])
        elif sel.active:
            labels = [b["short_label"].upper() for b in sel.posture.active_behaviour_summaries()[:2]]
            if labels:
                draw_pill(frame, f"ADJUST: {' · '.join(labels)}", (14, 14), BGR["bad"])

        if alert:
            pulse = 0.55 + 0.45 * abs(math.sin(now * 4.0))
            cv2.rectangle(frame, (2, 2), (w - 3, h - 3), tuple(int(c * pulse) for c in BGR["bad"]), 7)
        if self.zoom.flashing:
            cv2.rectangle(frame, (8, 8), (w - 9, h - 9),
                          BGR["accent"] if self.zoom.last_direction == "in" else BGR["bad"], 3)
        put_text(frame, f"{fps:.0f} FPS", (w - 92, h - 16), BGR["muted"], 0.48)

    def run(self):
        self.message.emit("Preparing vision engine (first run may download models)…")
        try:
            make_pose, make_face = make_backends()
            pose, face_mesh = PoseDetector(make_pose, self.profile.complexity), make_face()
        except Exception as error:
            LOGGER.exception("MediaPipe initialisation failed")
            self.fatal_error.emit(f"Could not initialize MediaPipe: {error}\n\n"
                                  f"If a model download failed, copy the .task files into {LOG_DIR / 'models'}")
            return

        cap, frames, emits, fps = None, 0, 0, 0.0
        prev, last_emit, camera_error, face_metrics = time.monotonic(), 0.0, False, []
        try:
            while not self._stop_event.is_set():
                reopen, reinit = self._process_commands()
                if reinit:
                    try:
                        pose.set_complexity(self.profile.complexity)
                    except Exception:
                        LOGGER.exception("Could not reinitialize MediaPipe Pose for new profile")
                if reopen and cap is not None:
                    cap.release()
                    cap = None
                if cap is None:
                    cap = self._open_camera()
                    if cap is None:
                        if not camera_error:
                            self.message.emit(f"Camera {self.camera_index} is unavailable. Retrying automatically…")
                            camera_error = True
                        self.msleep(800)
                        continue
                    camera_error = False
                    self.message.emit(f"Camera {self.camera_index} connected")

                ok, frame = cap.read()
                if not ok or frame is None:
                    LOGGER.warning("Camera read failed; reconnecting")
                    self.message.emit("Camera disconnected. Reconnecting…")
                    cap.release()
                    cap = None
                    self.msleep(500)
                    continue

                now, wall_now = time.monotonic(), time.time()
                dt, prev = clamp(now - prev, 0.0, 0.25), now
                fps = 1.0 / max(dt, 1e-6) if fps == 0 else 0.9 * fps + 0.1 / max(dt, 1e-6)
                frames += 1
                cv2.flip(frame, 1, dst=frame)
                h, w = frame.shape[:2]
                aspect, prof = w / max(float(h), 1.0), self.profile

                if frames % prof.face_skip == 0:
                    face_metrics = []
                    try:
                        result = face_mesh.process(to_rgb(frame, prof.face_scale))
                        limit = 2 if self.two_person_mode else 1
                        face_metrics = [extract_face_metrics(f.landmark, w, h, now)
                                        for f in (result.multi_face_landmarks or [])[:limit]]
                        dist = self.zoom.select_face_distance(face_metrics, self.tracker.slots, self.two_person_mode)
                        if dist is not None:
                            self.zoom.feed(dist, now)
                    except Exception:
                        LOGGER.exception("Face processing failed")

                fresh_faces = [f for f in face_metrics if now - f.timestamp <= 0.7]
                if frames % prof.pose_skip == 0:
                    try:
                        detected = pose.detect(to_rgb(frame, prof.pose_scale), face_metrics, self.tracker.slots,
                                               two_person=self.two_person_mode)
                    except Exception:
                        LOGGER.exception("Pose processing failed")
                        detected = []
                    self.tracker.update(detected, now, dt, two_person=self.two_person_mode,
                                        faces=fresh_faces, aspect=aspect, wall_now=wall_now)
                else:
                    self.tracker.tick_only(dt, now, two_person=self.two_person_mode, wall_now=wall_now)

                self._emit_alerts(now)

                if now - last_emit >= 1.0 / 30.0:
                    last_emit, emits = now, emits + 1
                    self._overlay(frame, now, face_metrics, fps)
                    # Metadata drives the dashboard widgets; ~10 Hz keeps the GUI thread light.
                    self.frame_ready.emit(bgr_to_qimage(frame),
                                          self._metadata(fps, len(face_metrics)) if emits % 3 == 1 else None)
        except Exception as error:
            LOGGER.exception("Unhandled vision worker error")
            self.fatal_error.emit(str(error))
        finally:
            if cap is not None:
                cap.release()
            pose.close()
            face_mesh.close()
            for s in self.tracker.slots:
                if s.active:
                    self.history_store.end_all_for_person(s.person_id, time.monotonic(), "session_ended")
            self.history_store.flush()
            self.analytics_store.flush()
            LOGGER.info("Vision worker stopped")


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------


def box(kind, items=(), margins=(0, 0, 0, 0), spacing=8):
    """Build a layout from widgets/layouts; the string "-" adds a stretch."""
    layout = kind()
    layout.setContentsMargins(*margins)
    layout.setSpacing(spacing)
    for item in items:
        if isinstance(item, str):
            layout.addStretch()
        elif isinstance(item, QLayout):
            layout.addLayout(item)
        else:
            layout.addWidget(item)
    return layout


def card(name, items, margins=(14, 12, 14, 12), spacing=10):
    frame = QFrame()
    frame.setObjectName(name)
    frame.setLayout(box(QVBoxLayout, items, margins, spacing))
    return frame


def grid(items, columns=2, spacing=10):
    layout = QGridLayout()
    layout.setSpacing(spacing)
    for i, item in enumerate(items):
        layout.addWidget(item, i // columns, i % columns)
    return layout


def page(items):
    inner = QWidget()
    inner.setObjectName("scrollPage")
    inner.setLayout(box(QVBoxLayout, items, (4, 12, 6, 8), 12))
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.viewport().setObjectName("scrollViewport")
    scroll.setWidget(inner)
    return scroll


def label(text="", name="", wrap=False):
    widget = QLabel(text)
    if name:
        widget.setObjectName(name)
    widget.setWordWrap(wrap)
    return widget


def button(text, slot, name="", height=0):
    widget = QPushButton(text)
    widget.clicked.connect(lambda *_: slot())
    if name:
        widget.setObjectName(name)
    if height:
        widget.setFixedHeight(height)
    return widget


def combo(items, slot, accessible="", min_width=0, initial=0):
    widget = QComboBox()
    if accessible:
        widget.setAccessibleName(accessible)
    if min_width:
        widget.setMinimumWidth(min_width)
    for i, item in enumerate(items):
        text, data = item if isinstance(item, tuple) else (item, i)
        widget.addItem(text, data)
    if initial:
        widget.setCurrentIndex(initial)
    widget.currentIndexChanged.connect(slot)
    return widget


def progress(name=""):
    bar = QProgressBar()
    bar.setRange(0, 100)
    bar.setTextVisible(False)
    if name:
        bar.setObjectName(name)
    return bar


def sec_spin(lo, hi, value, slot):
    spin = QSpinBox()
    spin.setRange(lo, hi)
    spin.setSuffix(" sec")
    spin.setValue(value)
    spin.valueChanged.connect(slot)
    return spin


def sensitivity_row(title, slot):
    title_lbl, val_lbl, slider = label(title, "sectionLabel"), label("100%", "mutedLabel"), QSlider(Qt.Orientation.Horizontal)
    slider.setRange(50, 150)
    slider.setValue(100)
    slider.valueChanged.connect(slot)
    return box(QVBoxLayout, [box(QHBoxLayout, [title_lbl, "-", val_lbl]), slider]), val_lbl, slider, title_lbl


# ---------------------------------------------------------------------------
# Themes, QPalette, and stylesheet (complete Light & Dark parity)
# ---------------------------------------------------------------------------

THEMES = {
    "Light": dict(
        background="#F4F6F9", panel="#FFFFFF", panel_alt="#F1F4F8", border="#D8DEE6",
        text="#1F2328", muted="#5F6670", hover="#E6ECF2", input="#F6F8FA",
        video="#E5EAF0", header="#FFFFFF", badge_bg="rgba(255, 255, 255, 0.88)",
        badge_border="rgba(31, 35, 40, 0.14)", accent_soft="#E8F0FE",
        check_bg="#FFFFFF", check_border="#B0BAC5", table_alt="#F7F9FC",
    ),
    "Dark": dict(
        background="#17181B", panel="#222327", panel_alt="#2A2B30", border="#3A3B40",
        text="#ECEFF4", muted="#9AA0A6", hover="#323338", input="#2A2B30",
        video="#0D0E10", header="#1E1F23", badge_bg="rgba(14, 16, 20, 0.72)",
        badge_border="rgba(255, 255, 255, 0.14)", accent_soft="#263246",
        check_bg="#2A2B30", check_border="#4D5057", table_alt="#26272C",
    ),
}


def build_app_palette(theme_name):
    """Build an explicit QPalette so Qt never bleeds OS dark/light surfaces into dialogs or scroll areas."""
    t, pal = THEMES.get(theme_name, THEMES["Dark"]), QPalette()
    R = QPalette.ColorRole
    for role, hex_col in (
        (R.Window, t["background"]), (R.WindowText, t["text"]), (R.Base, t["panel"]),
        (R.AlternateBase, t["table_alt"]), (R.ToolTipBase, t["panel"]), (R.ToolTipText, t["text"]),
        (R.Text, t["text"]), (R.Button, t["panel_alt"]), (R.ButtonText, t["text"]),
        (R.BrightText, "#FFFFFF"), (R.Highlight, BRAND_ACCENT), (R.HighlightedText, "#FFFFFF"),
        (R.PlaceholderText, t["muted"]), (R.Mid, t["border"]),
    ):
        pal.setColor(role, QColor(hex_col))
    for role in (R.Text, R.ButtonText):
        pal.setColor(QPalette.ColorGroup.Disabled, role, QColor(t["muted"]))
    return pal


QSS = Template("""
* { font-family: "Segoe UI Variable", "Segoe UI", "Google Sans", Roboto, "Helvetica Neue", Arial, sans-serif; font-size: 13px; color: $text; }
QMainWindow, QDialog, QMessageBox, QWidget#root { background: $background; }
QToolTip { background: $panel; color: $text; border: 1px solid $border; padding: 6px 8px; border-radius: 6px; }
QMenuBar { background: $background; border-bottom: 1px solid $border; padding: 4px; color: $text; }
QMenuBar::item { padding: 7px 12px; border-radius: 6px; background: transparent; }
QMenuBar::item:selected, QMenu::item:selected { background: $hover; color: $text; }
QMenu { background: $panel; border: 1px solid $border; padding: 6px; border-radius: 8px; color: $text; }
QMenu::item { padding: 8px 30px 8px 12px; border-radius: 6px; background: transparent; }
QMenu::separator { height: 1px; background: $border; margin: 4px 8px; }
QFrame#headerBar { background: $header; border: 1px solid $border; border-radius: 14px; }
QFrame#headerControls { background: $panel_alt; border: 1px solid $border; border-radius: 10px; }
QLabel { background: transparent; }
QLabel#brandBadge { color: #FFFFFF; font-size: 20px; font-weight: 700; background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 $accent, stop:1 #1557B0); border-radius: 12px; }
QLabel#appTitle { font-size: 20px; font-weight: 600; }
QLabel#appSubtitle, QLabel#mutedLabel { color: $muted; }
QLabel#authorCredit, QLabel#footerCredit { color: $accent; font-size: 12px; font-weight: 600; }
QLabel#authorName { font-size: 18px; font-weight: 600; }
QLabel#sectionLabel, QLabel#metricTitle { color: $muted; font-size: 10px; font-weight: 600; letter-spacing: 0.4px; }
QLabel#habitName { font-weight: 500; }
QLabel#largeStatus { font-size: 17px; font-weight: 600; }
QLabel#metricValue { font-size: 20px; font-weight: 600; }
QLabel#gradeBadge { color: $accent; background: $accent_soft; border: 1px solid $border; border-radius: 10px; font-size: 22px; font-weight: 700; padding: 6px 14px; }
QLabel#distanceBadge { background: $panel_alt; border: 1px solid $border; border-radius: 8px; padding: 6px 10px; font-weight: 600; }
QLabel#distanceBadge[state="good"] { color: $good; }
QLabel#distanceBadge[state="bad"] { color: $bad; border-color: $bad; }
QLabel#distanceBadge[state="warn"] { color: $accent; }
QLabel#engineIndicator { color: $accent; font-size: 11px; font-weight: 600; padding: 7px 12px; background: $panel; border: 1px solid $border; border-radius: 8px; }
QLabel#engineIndicator[state="live"] { color: $good; }
QLabel#engineIndicator[state="error"] { color: $bad; }
QFrame#videoPanel { background: $video; border: 1px solid $border; border-radius: 14px; }
QLabel#videoView { color: $muted; background: transparent; border: none; border-radius: 14px; }
QLabel#liveBadge { color: $muted; font-size: 11px; font-weight: 600; background: $badge_bg; padding: 6px 12px; margin: 12px; border-radius: 999px; border: 1px solid $badge_border; }
QLabel#liveBadge[state="live"] { color: $good; }
QLabel#liveBadge[state="error"] { color: $bad; }
QFrame#sidebar, QFrame#sectionCard, QFrame#authorCard { background: $panel; border: 1px solid $border; border-radius: 14px; }
QFrame#statusCard { background: $panel; border: 1px solid $border; border-left: 4px solid $accent; border-radius: 14px; }
QFrame#statusCard[status="good"] { border-left-color: $good; }
QFrame#statusCard[status="bad"] { border-left-color: $bad; }
QFrame#statusCard[status="accent"] { border-left-color: $accent; }
QFrame#statusCard[status="muted"] { border-left-color: $muted; }
QFrame#metricCard { background: $panel_alt; border: 1px solid $border; border-radius: 12px; border-top: 3px solid $accent; }
QFrame#metricCard[accent="good"] { border-top-color: $good; }
QFrame#metricCard[accent="bad"] { border-top-color: $bad; }
QFrame#metricCard[accent="iris"] { border-top-color: $iris; }
QFrame#metricCard[accent="primary"] { border-top-color: $accent; }
QTabWidget, QTabWidget::pane, QTabBar { border: none; background: transparent; }
QTabBar::tab { color: $muted; background: transparent; border: none; padding: 9px 10px; margin-right: 2px; font-weight: 500; border-radius: 8px; }
QTabBar::tab:hover { color: $text; background: $hover; }
QTabBar::tab:selected { color: $accent; background: $accent_soft; font-weight: 600; }
QScrollArea, QWidget#scrollViewport, QWidget#scrollPage { background: transparent; border: none; }
QScrollBar:vertical { width: 8px; background: transparent; margin: 4px 2px 4px 0; }
QScrollBar::handle:vertical { background: $border; border-radius: 4px; min-height: 24px; }
QScrollBar::handle:vertical:hover { background: $muted; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QTableWidget { background: $panel; alternate-background-color: $table_alt; border: 1px solid $border; border-radius: 10px; gridline-color: $border; color: $text; selection-background-color: $accent_soft; selection-color: $text; }
QHeaderView::section { background: $panel_alt; color: $muted; border: none; border-bottom: 1px solid $border; padding: 7px 8px; font-size: 11px; font-weight: 600; }
QTableCornerButton::section { background: $panel_alt; border: none; }
QPushButton { min-height: 35px; color: $text; background: $panel_alt; border: 1px solid $border; border-radius: 10px; padding: 0 14px; font-weight: 500; }
QPushButton:hover { background: $hover; border-color: $muted; }
QPushButton:pressed { padding-top: 1px; }
QPushButton#primaryButton { color: #FFFFFF; background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 $accent, stop:1 #1557B0); border-color: $accent; font-weight: 600; }
QPushButton#primaryButton:hover { background: #1B66C9; }
QPushButton#goodButton { color: #FFFFFF; background: $good; border-color: $good; font-weight: 600; }
QPushButton#badButton { color: #FFFFFF; background: $bad; border-color: $bad; font-weight: 600; }
QPushButton#quietButton { color: $muted; background: transparent; border-color: $border; }
QPushButton#quietButton:hover { color: $text; background: $hover; }
QPushButton#rangePill { min-height: 30px; padding: 0 12px; border-radius: 8px; color: $muted; background: $panel_alt; border: 1px solid $border; font-weight: 600; }
QPushButton#rangePill:hover { color: $text; background: $hover; }
QPushButton#rangePill[active="true"] { color: #FFFFFF; background: $accent; border-color: $accent; }
QComboBox, QSpinBox { min-height: 34px; color: $text; background: $input; border: 1px solid $border; border-radius: 9px; padding: 0 12px; font-weight: 500; }
QComboBox:hover, QSpinBox:hover { border-color: $accent; }
QComboBox::drop-down { width: 24px; border: none; background: transparent; }
QSpinBox::up-button, QSpinBox::down-button { background: transparent; border: none; width: 18px; }
QComboBox QAbstractItemView { background: $panel; color: $text; border: 1px solid $border; selection-background-color: $accent_soft; selection-color: $text; outline: none; border-radius: 8px; padding: 4px; }
QProgressBar { min-height: 8px; max-height: 8px; color: transparent; background: $input; border: none; border-radius: 4px; }
QProgressBar::chunk { background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 $accent, stop:1 #4285F4); border-radius: 4px; }
QProgressBar#habitBar { min-height: 6px; max-height: 6px; background: $input; border-radius: 3px; }
QProgressBar#habitBar::chunk { background: $bad; border-radius: 3px; }
QSlider::groove:horizontal { height: 5px; background: $input; border-radius: 3px; }
QSlider::sub-page:horizontal { background: $accent; border-radius: 3px; }
QSlider::handle:horizontal { width: 18px; height: 18px; margin: -7px 0; background: $accent; border: 2px solid $panel; border-radius: 9px; }
QSlider::handle:horizontal:hover { background: #4285F4; }
QCheckBox { spacing: 10px; background: transparent; color: $text; }
QCheckBox::indicator { width: 18px; height: 18px; border: 1px solid $check_border; border-radius: 5px; background: $check_bg; }
QCheckBox::indicator:checked { background: $accent; border-color: $accent; }
QStatusBar { color: $muted; background: $background; border-top: 1px solid $border; padding-left: 6px; }
QStatusBar::item { border: none; }
""")


# ---------------------------------------------------------------------------
# Widgets
# ---------------------------------------------------------------------------


class VideoView(QLabel):
    def __init__(self):
        super().__init__("Connecting to camera…")
        self._source = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(620, 400)
        self.setObjectName("videoView")
        # Ignored: the pixmap must not dictate the label size (otherwise the window can never shrink).
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

    def set_image(self, image):
        self._source = image
        self._render()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._render()

    def _render(self):
        if self._source is not None:
            self.setPixmap(QPixmap.fromImage(self._source).scaled(
                self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))


class VideoPanel(QFrame):
    _LABELS = {"live": "● LIVE", "error": "● ERROR"}

    def __init__(self):
        super().__init__()
        self.setObjectName("videoPanel")
        self.video_view, self.live_badge = VideoView(), label("● STARTING", "liveBadge")
        self.live_badge.setProperty("state", "starting")
        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.video_view, 0, 0)
        layout.addWidget(self.live_badge, 0, 0, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)

    def set_live_state(self, state):
        if set_prop(self.live_badge, "state", state):
            self.live_badge.setText(self._LABELS.get(state, "● STARTING"))


class HistoryWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.values = []
        self.setMinimumHeight(80)
        self.setObjectName("historyWidget")
        self.apply_palette(THEMES["Dark"])

    def apply_palette(self, palette):
        self._surface = QColor(palette["panel"])
        self._border = QPen(QColor(palette["border"]), 1)
        self._muted = QColor(palette["muted"])
        self.update()

    def set_values(self, values):
        if values != self.values:
            self.values = values
            self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect().adjusted(1, 1, -1, -1)
        p.setPen(self._border)
        p.setBrush(self._surface)
        p.drawRoundedRect(rect, 10, 10)
        if not self.values:
            p.setPen(self._muted)
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, "Live 60-second posture strip will appear here")
            return
        slot_w = max(1, rect.width() - 16) / len(self.values)
        gap, max_h = max(1, int(slot_w * 0.16)), rect.height() - 18
        styles = {True: (QColor(BRAND_BAD), max_h), False: (QColor(BRAND_GOOD), int(max_h * 0.62)),
                  None: (self._muted, int(max_h * 0.25))}
        p.setPen(Qt.PenStyle.NoPen)
        bar_w = max(2, int(slot_w - gap))
        for i, value in enumerate(self.values):
            color, h = styles[value]
            p.setBrush(color)
            p.drawRoundedRect(int(rect.left() + 8 + gap / 2 + i * slot_w), rect.bottom() - 9 - h, bar_w, h, 2, 2)


class AnalyticsChartWidget(QWidget):
    """Interactive stacked Good/Bad posture bar chart covering 15 minutes up to 30 days."""

    def __init__(self, min_height=165):
        super().__init__()
        self.buckets, self._plot, self._col_w, self._hovered = [], None, 0.0, -1
        self.setMinimumHeight(min_height)
        self.setMouseTracking(True)
        self.apply_palette(THEMES["Dark"])

    def apply_palette(self, palette):
        self._surface, self._border = QColor(palette["panel_alt"]), QColor(palette["border"])
        self._text, self._muted, self._hover = QColor(palette["text"]), QColor(palette["muted"]), QColor(palette["hover"])
        self._good, self._bad = QColor(BRAND_GOOD), QColor(BRAND_BAD)
        self.update()

    def set_data(self, buckets):
        self.buckets = buckets or []
        self._hovered = -1
        self._col_w = (self._plot.width() / len(self.buckets)) if (self._plot is not None and self.buckets) else 0.0
        self.update()

    def leaveEvent(self, event):
        if self._hovered != -1:
            self._hovered = -1
            self.update()
        QToolTip.hideText()
        super().leaveEvent(event)

    def mouseMoveEvent(self, event):
        pos = event.position().toPoint()
        found = -1
        if self._plot is not None and self.buckets and self._col_w > 0:
            r = self._plot
            if r.left() - 2 <= pos.x() <= r.right() + 2 and r.top() <= pos.y() <= r.bottom():
                found = int(clamp((pos.x() - r.left()) / self._col_w, 0, len(self.buckets) - 1))
        if found != self._hovered:
            self._hovered = found
            self.update()
        if found != -1:
            b = self.buckets[found]
            if b["total_s"] > 0:
                tip = (f"{b['full_label']}\nTracked: {format_human_duration(b['total_s'])}\n"
                       f"Good: {format_human_duration(b['good_s'])} ({b['good_pct']:.1f}%)\n"
                       f"Bad: {format_human_duration(b['bad_s'])} ({100.0 - b['good_pct']:.1f}%)"
                       + (f"\nTop issue: {b['top_issue']}" if b.get("top_issue", "—") != "—" else ""))
            else:
                tip = f"{b['full_label']}\nNo tracked posture data"
            QToolTip.showText(event.globalPosition().toPoint(), tip, self)
        else:
            QToolTip.hideText()
        super().mouseMoveEvent(event)

    @staticmethod
    def _nice_ceiling(max_seconds):
        for limit, step in ((60, 60.0), (300, 60.0), (1800, 300.0), (3600, 900.0)):
            if max_seconds <= limit:
                return 60.0 if limit == 60 else math.ceil(max_seconds / step) * step
        return math.ceil(max_seconds / 1800.0) * 1800.0

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        outer = self.rect().adjusted(1, 1, -1, -1)
        p.setPen(QPen(self._border, 1))
        p.setBrush(self._surface)
        p.drawRoundedRect(outer, 12, 12)

        max_total = max((b["total_s"] for b in self.buckets), default=0.0)
        if not self.buckets or max_total < 0.5:
            self._plot, self._col_w = None, 0.0
            p.setPen(self._muted)
            p.drawText(outer.adjusted(16, 16, -16, -16), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                       "No tracked posture data for this period yet.\nKeep Cervicure running to build your history.")
            return

        left, top, right, bottom = 44, 26, 14, 26
        plot = QRect(outer.left() + left, outer.top() + top,
                     max(40, outer.width() - left - right), max(40, outer.height() - top - bottom))
        n = len(self.buckets)
        col_w = plot.width() / n
        self._plot, self._col_w = plot, col_w
        y_max = self._nice_ceiling(max_total)

        small_font = QFont(self.font())
        small_font.setPointSize(max(8, small_font.pointSize() - 2))
        p.setFont(small_font)
        lx, ly = plot.right() - 102, outer.top() + 9
        for dx, col, text in ((0, self._good, "Good"), (54, self._bad, "Bad")):
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(col)
            p.drawEllipse(lx + dx, ly + 2, 8, 8)
            p.setPen(self._muted)
            p.drawText(lx + dx + 12, ly + 10, text)

        grid_pen = QPen(self._border, 1, Qt.PenStyle.DashLine)
        for frac in (0.0, 0.5, 1.0):
            y = int(plot.bottom() - frac * plot.height())
            p.setPen(grid_pen if frac > 0 else QPen(self._border, 1))
            p.drawLine(plot.left(), y, plot.right(), y)
            p.setPen(self._muted)
            p.drawText(QRect(outer.left() + 4, y - 8, left - 10, 16),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, format_axis_duration(y_max * frac))

        bar_w = max(3, min(28, int(col_w * 0.68)))
        label_step = max(1, int(math.ceil(46.0 / max(col_w, 1.0))))
        for i, b in enumerate(self.buckets):
            cx = plot.left() + (i + 0.5) * col_w
            bx = int(round(cx - bar_w * 0.5))
            if i == self._hovered:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(self._hover)
                p.drawRoundedRect(QRect(int(plot.left() + i * col_w) + 1, plot.top(),
                                        max(2, int(math.ceil(col_w))) - 2, plot.height()), 4, 4)
            if b["total_s"] > 0:
                total_h = max(3, int(round(plot.height() * (b["total_s"] / y_max))))
                good_h = int(round(total_h * (b["good_s"] / b["total_s"])))
                bad_h = total_h - good_h
                p.setPen(Qt.PenStyle.NoPen)
                if good_h > 0:
                    p.setBrush(self._good)
                    p.drawRoundedRect(bx, plot.bottom() - good_h, bar_w, good_h, 2, 2)
                if bad_h > 0:
                    p.setBrush(self._bad)
                    p.drawRoundedRect(bx, plot.bottom() - good_h - bad_h, bar_w, bad_h, 2, 2)
            if i % label_step == 0 or i == n - 1:
                if i == n - 1 and i > 0 and (i % label_step) != 0 and (n - 1 - ((n - 2) // label_step) * label_step) < max(1, label_step // 2):
                    continue
                p.setPen(self._text if i == self._hovered else self._muted)
                p.drawText(QRect(int(cx - 26), plot.bottom() + 4, 52, 18), Qt.AlignmentFlag.AlignCenter, b["label"])


class HabitBreakdownWidget(QFrame):
    """Per-posture-habit breakdown showing duration, % of bad posture, and incident count."""

    def __init__(self):
        super().__init__()
        self.setObjectName("sectionCard")
        self._rows, items = {}, []
        for code, spec in BEHAVIOUR_SPECS.items():
            stat_lbl, bar = label("0s · 0%", "mutedLabel"), progress("habitBar")
            self._rows[code] = (stat_lbl, bar)
            items.append(box(QVBoxLayout, [box(QHBoxLayout, [label(spec.name, "habitName"), "-", stat_lbl]), bar], spacing=4))
        self.setLayout(box(QVBoxLayout, items, (14, 12, 14, 12), 10))

    def update_breakdown(self, breakdown):
        for item in breakdown:
            stat_lbl, bar = self._rows[item["code"]]
            if item["seconds"] < 0.5:
                set_text(stat_lbl, "0s · 0%")
                bar.setValue(0)
            else:
                inc = f" · {item['incidents']} alert{'s' if item['incidents'] != 1 else ''}" if item["incidents"] else ""
                set_text(stat_lbl, f"{format_human_duration(item['seconds'])} · {item['pct_of_bad']:.0f}%{inc}")
                bar.setValue(max(2, int(round(item["pct_of_bad"]))))


class MetricCard(QFrame):
    def __init__(self, title, value="—", accent="primary", subtext=""):
        super().__init__()
        self.setObjectName("metricCard")
        self.setProperty("accent", accent)
        self.value_label, self.sub_label = label(value, "metricValue"), label(subtext, "mutedLabel")
        self.sub_label.setVisible(bool(subtext))
        self.setLayout(box(QVBoxLayout, [label(title.upper(), "metricTitle"), self.value_label, self.sub_label],
                           (14, 12, 14, 12), 4))

    def set_value(self, value):
        set_text(self.value_label, value)

    def set_subtext(self, text):
        set_text(self.sub_label, text)
        self.sub_label.setVisible(bool(text))


class PersonStatusCard(QFrame):
    """Status card for one tracked person slot (shown only in 2-Person Mode)."""

    def __init__(self, slot_index, on_dismiss):
        super().__init__()
        self.setObjectName("statusCard")
        self.setProperty("status", "muted")
        self.title_label = label(f"PERSON {slot_index + 1}", "sectionLabel")
        self.tracking_badge = label("Not in frame", "mutedLabel")
        self.status_label = label("Waiting for detection", "largeStatus")
        self.detail_label = label("Sit in view of the camera to begin tracking.", "mutedLabel", True)
        self.behaviours_label = label("Detected behaviours: none", "mutedLabel", True)
        self.metrics_label = label("Good: 0.0% · Conf: —", "mutedLabel")
        self.setLayout(box(QVBoxLayout, [
            box(QHBoxLayout, [self.title_label, "-", self.tracking_badge]), self.status_label, self.detail_label,
            self.behaviours_label,
            box(QHBoxLayout, [self.metrics_label, "-",
                              button("Dismiss warning", lambda: on_dismiss(slot_index), "quietButton", 28)])],
            (14, 12, 14, 12), 5))


MICRO_EXERCISES = (
    ("👁️ Eye Rest (20-20-20 Rule)", "Look at an object 20 feet away for 20 seconds."),
    ("🙆‍♂️ Neck Rolls", "Slowly roll your head in a circle 5 times."),
    ("🧘‍♀️ Shoulder Retraction", "Pull shoulders back and hold for 10 seconds."),
)


class ActivityDialog(QDialog):
    """Modal micro-exercise prompt shared by scheduled breaks and sustained-posture popups."""

    def __init__(self, parent=None, heading="Time for a quick reset",
                 subheading="Run through these three micro-exercises before you continue working."):
        super().__init__(parent)
        self.setWindowTitle("Ergonomic Micro-Break")
        self.setModal(True)
        self.setMinimumWidth(380)
        items = []
        for title, description in MICRO_EXERCISES:
            heading_lbl = label(title, "appTitle")
            heading_lbl.setStyleSheet("font-size: 15px;")
            items += [heading_lbl, label(description, "mutedLabel", True)]
        resume = button("Done & Resume Focus", self.accept, "primaryButton")
        resume.setDefault(True)
        self.setLayout(box(QVBoxLayout, [label(heading, "largeStatus"), label(subheading, "mutedLabel", True),
                                         card("sectionCard", items, (16, 14, 16, 14), 12), box(QHBoxLayout, ["-", resume])],
                           (24, 22, 24, 20), 14))


def _export_report(parent, report, title, ext, filt, write_fn, ask_open=False):
    default = str(Path.home() / f"Cervicure_Report_{report['range_key']}_{time.strftime('%Y%m%d_%H%M')}.{ext}")
    path, _ = QFileDialog.getSaveFileName(parent, title, default, filt)
    if not path:
        return
    try:
        write_fn(path, report)
        if ask_open:
            yes = QMessageBox.StandardButton.Yes
            if QMessageBox.question(parent, "Report exported",
                                    f"Posture report saved to:\n{path}\n\nOpen it in your browser now?",
                                    yes | QMessageBox.StandardButton.No, yes) == yes:
                QDesktopServices.openUrl(QUrl.fromLocalFile(path))
        else:
            QMessageBox.information(parent, "CSV exported", f"Posture analytics data saved to:\n{path}")
    except Exception as error:
        LOGGER.exception("Failed exporting %s report", ext.upper())
        QMessageBox.warning(parent, "Export failed", f"Could not save {ext.upper()} report:\n{error}")


def export_report_html(parent, report):
    _export_report(parent, report, "Export HTML Posture Report", "html", "HTML Report (*.html)",
                   lambda path, rep: Path(path).write_text(build_html_report(rep), encoding="utf-8"), ask_open=True)


def export_report_csv(parent, report):
    def _write(path, rep):
        codes = list(BEHAVIOUR_SPECS)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["Period", "Tracked_Seconds", "Good_Seconds", "Bad_Seconds", "Good_Percent",
                        *[f"{c}_seconds" for c in codes]])
            for b in rep["buckets"]:
                w.writerow([b["full_label"], round(b["total_s"], 1), round(b["good_s"], 1), round(b["bad_s"], 1),
                            round(b["good_pct"], 1), *[round(b["behaviours"].get(c, 0.0), 1) for c in codes]])
    _export_report(parent, report, "Export CSV Posture Data", "csv", "CSV File (*.csv)", _write)


class PostureReportDialog(QDialog):
    """Full-screen-friendly detailed posture analytics report (15 min to 30 days) with export."""

    def __init__(self, parent, analytics_store, initial_range="24h", two_person_mode=False, initial_slot=0):
        super().__init__(parent)
        self.analytics_store = analytics_store
        self.range_key = initial_range if initial_range in REPORT_RANGE_MAP else "24h"
        self.slot_index = initial_slot if two_person_mode else 0
        self._last_report = None
        self.setWindowTitle(f"{APP_NAME} · Detailed Posture Report")
        self.setMinimumSize(940, 680)
        self.resize(1040, 740)

        self.span_lbl = label("", "mutedLabel")
        self.range_buttons = {key: button(key, lambda k=key: self.set_range(k), "rangePill", 32)
                              for key, *_ in REPORT_RANGES}
        self.slot_combo = combo((("Person 1", 0), ("Person 2", 1), ("All People", None)),
                                self._on_slot_changed, "Person filter", initial=0 if self.slot_index == 0 else 1)
        self.slot_combo.setVisible(two_person_mode)

        top_bar = card("headerBar", [
            box(QHBoxLayout, [
                box(QVBoxLayout, [label("Detailed Posture Report", "appTitle"), self.span_lbl], spacing=2), "-",
                self.slot_combo, button("Export CSV", self.export_csv, height=34),
                button("Export HTML", self.export_html, "primaryButton", 34),
            ], spacing=10),
            box(QHBoxLayout, [label("TIME RANGE", "sectionLabel"), *self.range_buttons.values(), "-"], spacing=6),
        ], (18, 14, 18, 14), 10)

        self.grade_card = MetricCard("Alignment Grade", "—", "primary", "Collect 1 min+ for grade")
        self.good_card = MetricCard("Good Posture", "0s", "good", "0.0% of tracked")
        self.bad_card = MetricCard("Bad Posture", "0s", "bad", "0.0% · 0 alerts")
        self.total_card = MetricCard("Total Tracked", "0s", "iris", "0 active days")
        self.chart = AnalyticsChartWidget(min_height=210)
        self.breakdown_widget, self.insights_lbl = HabitBreakdownWidget(), label("", "mutedLabel", True)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(("Period", "Tracked", "Good", "Bad", "Good %", "Top Issue"))
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in range(1, 6):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)

        lower = box(QHBoxLayout, [
            box(QVBoxLayout, [label("POSTURE HABITS BREAKDOWN", "sectionLabel"), self.breakdown_widget,
                              card("sectionCard", [label("COACHING INSIGHTS", "sectionLabel"), self.insights_lbl],
                                   (14, 12, 14, 12), 8), "-"], spacing=10),
            box(QVBoxLayout, [label("PERIOD-BY-PERIOD LOG", "sectionLabel"), self.table], spacing=8),
        ], spacing=14)
        lower.setStretch(0, 5)
        lower.setStretch(1, 6)

        self.setLayout(box(QVBoxLayout, [
            top_bar, box(QHBoxLayout, [self.grade_card, self.good_card, self.bad_card, self.total_card], spacing=12),
            card("sectionCard", [
                box(QHBoxLayout, [label("POSTURE TIME DISTRIBUTION", "sectionLabel"), "-",
                                  label("Hover any bar for exact hours, minutes & %", "mutedLabel")]),
                self.chart], (16, 12, 16, 14), 8),
            lower], (20, 18, 20, 18), 14))

        self._timer = QTimer(self)
        self._timer.setInterval(5000)
        self._timer.timeout.connect(self.refresh)
        self._timer.start()
        self.refresh()

    def apply_theme(self, palette):
        self.chart.apply_palette(palette)

    def set_range(self, range_key):
        if range_key in REPORT_RANGE_MAP:
            self.range_key = range_key
            self.refresh()

    def _on_slot_changed(self, idx):
        self.slot_index = self.slot_combo.itemData(idx)
        self.refresh()

    def refresh(self):
        for key, btn in self.range_buttons.items():
            set_prop(btn, "active", key == self.range_key)
        rep = self._last_report = self.analytics_store.query_report(self.range_key, self.slot_index)
        set_text(self.span_lbl, f"{rep['range_label']} · {rep['span_desc']}")
        trend = (f"{rep['trend_delta']:+.1f}% vs prior period" if rep["trend_delta"] is not None
                 else ("Collect 1 min+ for grade" if rep["tracked_seconds"] < 60 else "Baseline period"))
        self.grade_card.set_value(rep["grade"])
        self.grade_card.set_subtext(trend)
        self.good_card.set_value(format_human_duration(rep["good_seconds"]))
        self.good_card.set_subtext(f"{rep['good_pct']:.1f}% of tracked time")
        self.bad_card.set_value(format_human_duration(rep["bad_seconds"]))
        self.bad_card.set_subtext(f"{rep['bad_pct']:.1f}% · {rep['total_events']} alerts")
        self.total_card.set_value(format_human_duration(rep["tracked_seconds"]))
        day_str = f"{rep['active_days']} active day{'s' if rep['active_days'] != 1 else ''}"
        if rep["active_days"] >= 2:
            day_str += f" · avg {format_human_duration(rep['avg_daily_seconds'])}/day"
        self.total_card.set_subtext(day_str)

        self.chart.set_data(rep["buckets"])
        self.breakdown_widget.update_breakdown(rep["breakdown"])
        set_text(self.insights_lbl, format_insights(rep))

        rows = [b for b in reversed(rep["buckets"]) if b["total_s"] >= 1.0]
        self.table.setRowCount(len(rows))
        right_align = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        for r, b in enumerate(rows):
            for c, val in enumerate((b["full_label"], format_human_duration(b["total_s"]),
                                     format_human_duration(b["good_s"]), format_human_duration(b["bad_s"]),
                                     f"{b['good_pct']:.1f}%", b["top_issue"])):
                item = QTableWidgetItem(val)
                if c in (1, 2, 3, 4):
                    item.setTextAlignment(right_align)
                self.table.setItem(r, c, item)

    def export_html(self):
        if self._last_report is None:
            self.refresh()
        export_report_html(self, self._last_report)

    def export_csv(self):
        if self._last_report is None:
            self.refresh()
        export_report_csv(self, self._last_report)

    def closeEvent(self, event):
        self._timer.stop()
        super().closeEvent(event)


class DurationSpinBox(QSpinBox):
    """Seconds spinner from 1 second to 1 hour with an adaptive step size."""

    def __init__(self):
        super().__init__()
        self.setRange(1, 3600)
        self.setSuffix(" sec")
        self.setValue(1200)

    def stepBy(self, steps):
        v = self.value()
        step = 60 if v >= 600 else (15 if v >= 120 else (5 if v >= 30 else 1))
        self.setValue(int(clamp(v + steps * step, self.minimum(), self.maximum())))


# ---------------------------------------------------------------------------
# Status maps
# ---------------------------------------------------------------------------

OVERALL_STATUS = {
    "good": ("Good posture", "None of the enabled posture issues are currently detected.", "good", "Good posture {good:.1f}%", "good"),
    "good_default": ("Good posture (default)", "2D front-camera rules active · Press S to personalize.", "good", "Good posture {good:.1f}%", "good"),
    "bad": ("{names}", "{names} detected for {bad:.1f} seconds.", "bad", "{names} · {bad:.1f}s", "bad"),
    "calibrating_good": ("Recording upright posture", "Hold your natural upright position at arm's length · {cal}%", "good", "Calibrating upright posture", "accent"),
    "occluded": ("Temporarily occluded", "Holding person tracking state during brief occlusion.", "warn", "Occluded", "muted"),
    "low_confidence": ("Low tracking confidence", "Keep shoulders, eyes, and face clearly visible.", "warn", "Low visibility", "muted"),
    "needs_calibration": ("Ready to track", "Sit in view or press S to record your personal upright baseline.", "accent", "Waiting for posture detection", "muted"),
}
OVERALL_UNKNOWN = ("Pose not detected", "Keep your face and upper body visible to the camera.", "muted", "No pose visible", "muted")

PERSON_STATUS = {
    "good": ("Aligned posture", "No enabled posture issues detected.", "good", "good"),
    "good_default": ("Aligned (default rules)", "Press S to record personal upright baseline.", "good", "good"),
    "bad": ("{names}", "Persisting for {bad:.1f}s", "bad", "bad"),
    "occluded": ("Temporarily occluded", "Holding identity while view is blocked.", "warn", "muted"),
    "low_confidence": ("Cannot track reliably", "Landmarks partially occluded or out of view.", "warn", "muted"),
    "calibrating": ("Calibrating ({cal}%)", "Hold steady until sampling finishes.", "accent", "accent"),
    "needs_calibration": ("Uncalibrated (default rules active)", "Record upright posture for personal baseline.", "accent", "muted"),
}
PERSON_UNKNOWN = ("Not detected", "No person currently assigned to this slot.", "muted", "muted")
TRACKING_LABELS = {"tracked": "● Tracked reliably", "low_confidence": "◐ Low landmark visibility",
                   "occluded": "◌ Temporarily occluded", "not_detected": "○ Not in frame"}
ZOOM_STATUS = {
    "calibrating": ("Calibrating distance", "Sit naturally and look toward the screen until calibration completes.", "accent"),
    "noface": ("Face not detected", "Keep both eyes visible to use distance-based zoom.", "muted"),
    "paused": ("Automatic zoom paused", "Distance tracking remains visible, but no zoom shortcuts are being sent.", "muted"),
    "in": ("Zooming in", "You are closer than the calibrated viewing distance.", "accent"),
    "out": ("Zooming out", "You are farther away than the calibrated viewing distance.", "accent"),
    "stable": ("At target", "The current zoom level matches your viewing distance.", "good"),
}
TOGGLES = (("posture_alerts_enabled", True), ("zoom_enabled", True), ("notify_sound_enabled", True), ("popup_alert_enabled", True))


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings = QSettings(APP_NAME)
        profile = str(self.settings.value("profile", "Balanced"))
        self.worker = VisionWorker(int(self.settings.value("camera", 0)), profile if profile in PROFILES else "Balanced")
        self.worker.frame_ready.connect(self._on_frame)
        self.worker.message.connect(self.statusBar().showMessage)
        self.worker.fatal_error.connect(self._on_fatal_error)
        self.worker.posture_alert_triggered.connect(self._play_posture_chime)
        self.worker.posture_popup_requested.connect(lambda: self._show_activity_dialog(
            "Sustained posture habit detected", "Straighten up, then run through these micro-exercises before you continue."))
        self._dialog_open, self._shown_slot, self.two_person_mode = False, None, False
        self._last_meta = self._last_report = self._report_dialog = None
        self.toggle_boxes = {k: [] for k, _ in TOGGLES}
        self.break_spins, self.break_hints = [], []
        self.setWindowTitle(f"{APP_NAME} · {APP_VERSION}")
        self.setMinimumSize(1160, 740)
        self.resize(int(self.settings.value("window_width", 1380)), int(self.settings.value("window_height", 880)))
        self._init_sound()
        self._build_ui()
        self._build_menu()
        self._install_shortcuts()
        self._restore_preferences()
        self._apply_tracking_mode(False)
        self._apply_theme(self.theme_combo.currentText())
        self._init_timers()
        self._refresh_report_panel()
        self.worker.start()

    # -- construction -------------------------------------------------------

    def _cmd(self, command, value=None):
        return lambda: self.worker.send_command(command, value)

    def _set_pref(self, key, value, command=None, payload=None):
        self.settings.setValue(key, value)
        if command:
            self.worker.send_command(command, value if payload is None else payload)

    def _toggle_box(self, text, key):
        widget = QCheckBox(text)
        widget.setChecked(True)
        widget.toggled.connect(lambda on: self._toggle(key, on))
        self.toggle_boxes[key].append(widget)
        return widget

    def _break_row(self, prefix_text):
        spin, hint = DurationSpinBox(), label("", "mutedLabel")
        spin.valueChanged.connect(self._on_break_interval_changed)
        self.break_spins.append(spin)
        self.break_hints.append(hint)
        return box(QHBoxLayout, [QLabel(prefix_text), spin, hint, "-"])

    def _build_ui(self):
        self.video_panel = VideoPanel()
        self.video_view = self.video_panel.video_view
        self.timeline_label = label("POSTURE TIMELINE (LIVE 60S)", "sectionLabel")
        self.history_summary = label("Starting vision engine", "mutedLabel")
        self.history_widget = HistoryWidget()
        video_column = box(QVBoxLayout, [
            self.video_panel,
            box(QHBoxLayout, [self.timeline_label, "-", self.history_summary,
                              button("Reports ↗", self._open_full_report, "quietButton", 26)], spacing=10),
            self.history_widget,
            box(QHBoxLayout, [label("● Green: Good   ● Red: Bad   ● Gray: Away / Detecting", "mutedLabel"), "-"]),
        ], spacing=10)
        video_column.setStretch(0, 1)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        for build, name in ((self._overview_tab, "Overview"), (self._posture_tab, "Posture"),
                            (self._reports_tab, "Reports"), (self._zoom_tab, "Zoom"),
                            (self._settings_tab, "Settings")):
            self.tabs.addTab(build(), name)
        self.reports_tab_index = 2
        self.tabs.currentChanged.connect(lambda idx: self._refresh_report_panel() if idx == self.reports_tab_index else None)

        sidebar = card("sidebar", [self.tabs], (14, 14, 14, 14), 12)
        sidebar.setFixedWidth(435)
        content = box(QHBoxLayout, [video_column, sidebar], spacing=18)
        content.setStretch(0, 1)
        root = QWidget()
        root.setObjectName("root")
        root_layout = box(QVBoxLayout, [self._header(), content,
                                        box(QHBoxLayout, [label(f"Developed by {AUTHOR_NAME}", "footerCredit"), "-",
                                                          label(f"Version {APP_VERSION}", "mutedLabel")])], (22, 18, 22, 14), 16)
        root_layout.setStretch(1, 1)
        root.setLayout(root_layout)
        self.setCentralWidget(root)
        self.statusBar().setSizeGripEnabled(False)
        self.statusBar().showMessage(f"Developed by {AUTHOR_NAME} · Starting vision engine…")

    def _header(self):
        badge = label("C", "brandBadge")
        badge.setFixedSize(44, 44)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.app_subtitle = label("Posture coaching, long-term reports & hands-free zoom", "appSubtitle")
        brand = box(QHBoxLayout, [badge, box(QVBoxLayout, [
            label(APP_NAME, "appTitle"), self.app_subtitle,
            label(f"Created by {AUTHOR_NAME}", "authorCredit")], spacing=2)], spacing=14)
        self.engine_indicator = label("●  STARTING", "engineIndicator")
        self.person_selector_combo = combo(("Person 1 (Slot 1)", "Person 2 (Slot 2)"), self._on_person_slot_changed, "Active person slot")
        self.camera_combo = combo([f"Camera {i + 1}" for i in range(6)], self._on_camera_changed, "Camera selection", 130)
        self.profile_combo = combo(PROFILES, self._on_profile_changed, "Performance profile", 120)
        controls = QFrame()
        controls.setObjectName("headerControls")
        controls.setLayout(box(QHBoxLayout, [self.engine_indicator, self.person_selector_combo, self.camera_combo,
                                             self.profile_combo], (12, 8, 12, 8), 10))
        header = QFrame()
        header.setObjectName("headerBar")
        header.setLayout(box(QHBoxLayout, [brand, "-", controls], (18, 12, 18, 12), 16))
        return header

    def _overview_tab(self):
        self.overall_status = label("Getting ready", "largeStatus")
        self.status_detail = label("Keep your face and upper body visible.", "mutedLabel", True)
        self.status_card = card("statusCard", [self.overall_status, self.status_detail], (16, 12, 16, 12), 5)
        self.tracked_people_label = label("TRACKED PEOPLE (UP TO 2 SIMULTANEOUS)", "sectionLabel")
        self.person_cards = [PersonStatusCard(i, self._dismiss) for i in (0, 1)]
        self.session_metric, self.good_metric = MetricCard("Session", "00:00"), MetricCard("Good posture", "0.0%", "good")
        self.confidence_metric, self.zoom_metric = MetricCard("Confidence", "—", "iris"), MetricCard("Zoom", "100%")
        self.health_score_metric = MetricCard("Observational Alignment Score", "—", "good")

        self.today_summary_label = label("Today: No tracked posture recorded yet.", "mutedLabel", True)
        today_card = card("sectionCard", [
            box(QHBoxLayout, [label("LAST 24H SNAPSHOT", "sectionLabel"), "-",
                              button("View Reports", lambda: self.tabs.setCurrentIndex(self.reports_tab_index), "quietButton", 28)]),
            self.today_summary_label], (14, 10, 14, 10), 6)

        toggles = card("sectionCard", [self._toggle_box(text, key) for text, key in (
            ("Posture engine alerts", "posture_alerts_enabled"), ("Zoom engine macros", "zoom_enabled"),
            ("Notification + sound chime", "notify_sound_enabled"), ("On-screen activity popup", "popup_alert_enabled"))])
        self.next_break_label = label("Next break in 20:00", "mutedLabel")
        breaks = card("sectionCard", [self._break_row("Remind me every"), self.next_break_label])
        self.quick_actions_label = label("QUICK ACTIONS", "sectionLabel")
        return page([
            self.status_card, self.tracked_people_label, *self.person_cards,
            grid([self.session_metric, self.good_metric, self.confidence_metric, self.zoom_metric]),
            self.health_score_metric, today_card,
            label("SYSTEM TOGGLES", "sectionLabel"), toggles, label("SMART BREAK TIMER", "sectionLabel"), breaks,
            self.quick_actions_label,
            button("S · Calibrate good posture", self._cmd("calibrate_good"), "primaryButton"),
            button("B · Calibrate bad posture (optional)", self._cmd("calibrate_bad")),
            button("R · Recalibrate zoom distance", self._cmd("calibrate_zoom")), "-",
            button("Reset session statistics", self._reset_session, "quietButton")])

    def _posture_tab(self):
        self.posture_status_label = label("Ready to track", "largeStatus")
        self.posture_description = label(
            "Ergonomic & screen-proximity rules are active automatically. Press S while upright to personalize.",
            "mutedLabel", True)
        self.distance_badge = label("Screen distance: Measuring…", "distanceBadge")
        self.distance_badge.setProperty("state", "warn")
        self.posture_calibration_progress, self.posture_confidence_bar = progress(), progress()
        self.good_calibration_button = button("S · Record good", self._cmd("calibrate_good"), "goodButton")
        self.bad_calibration_button = button("B · Record bad", self._cmd("calibrate_bad"), "badButton")
        self.p2_good_button = button("Record P2 good", self._cmd("calibrate_good", {"slot": 1}))
        self.p2_bad_button = button("Record P2 bad", self._cmd("calibrate_bad", {"slot": 1}))
        sens, self.posture_sensitivity_value, self.posture_sensitivity_slider, self.posture_sensitivity_label = sensitivity_row(
            "Detection sensitivity", self._on_posture_sensitivity_changed)
        self.warning_duration_spin = sec_spin(1, 60, 5, lambda s: self._set_pref("warning_duration", s, "warning_duration", float(s)))
        self.bad_duration_label = label("Bad posture duration: 0.0s", "mutedLabel")
        self.behaviour_checks = {}
        for code, spec in BEHAVIOUR_SPECS.items():
            check = QCheckBox(spec.name)
            check.setChecked(True)
            check.toggled.connect(lambda on, c=code: self._set_pref(f"behaviour_{c}", on, "behaviour_enabled", {"code": c, "enabled": on}))
            self.behaviour_checks[code] = check
        self.recent_events_label = label("No posture events recorded yet.", "mutedLabel", True)
        return page([
            self.posture_status_label, self.posture_description, self.distance_badge,
            self.posture_calibration_progress,
            grid([self.good_calibration_button, self.bad_calibration_button, self.p2_good_button, self.p2_bad_button], spacing=6),
            sens, box(QHBoxLayout, [label("Warning persistence duration", "sectionLabel"), "-", self.warning_duration_spin]),
            label("Detection confidence", "sectionLabel"), self.posture_confidence_bar, self.bad_duration_label,
            button("Dismiss active warning (snooze 60s)", lambda: self._dismiss(self.person_selector_combo.currentIndex()), "quietButton"),
            label("DETECTED POSTURE TYPES", "sectionLabel"), card("sectionCard", list(self.behaviour_checks.values())),
            label("RECENT POSTURE EVENTS LOG", "sectionLabel"), self.recent_events_label,
            button("Clear recent event log", self._cmd("clear_history"), "quietButton"),
            self._toggle_box("Enable posture alerts (pulse border + notifications)", "posture_alerts_enabled"),
            self._toggle_box("Notification + sound chime", "notify_sound_enabled"),
            self._toggle_box("On-screen activity popup", "popup_alert_enabled"), "-",
            button("Clear posture calibration", self._clear_posture_calibration, "quietButton")])

    def _reports_tab(self):
        self.report_range_combo = combo([(title, key) for key, title, *_ in REPORT_RANGES],
                                        self._on_report_range_changed, "Report time range", initial=3)
        refresh_btn = button("Refresh", self._refresh_report_panel, "quietButton")
        refresh_btn.setFixedWidth(78)

        self.report_grade_badge = label("—", "gradeBadge")
        self.report_grade_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.report_grade_badge.setFixedWidth(64)
        self.report_headline = label("No data yet", "largeStatus")
        self.report_span_label = label("Keep Cervicure running to record history.", "mutedLabel", True)
        summary_card = card("sectionCard", [
            box(QHBoxLayout, [self.report_grade_badge,
                              box(QVBoxLayout, [self.report_headline, self.report_span_label], spacing=2)], spacing=12)
        ], (14, 12, 14, 12), 6)

        self.rep_good_card = MetricCard("Good posture", "0s", "good", "0.0%")
        self.rep_bad_card = MetricCard("Bad posture", "0s", "bad", "0.0%")
        self.rep_total_card = MetricCard("Total tracked", "0s", "primary", "0 active days")
        self.rep_events_card = MetricCard("Posture alerts", "0", "iris", "0 habits flagged")
        self.report_chart = AnalyticsChartWidget(min_height=160)
        self.report_breakdown = HabitBreakdownWidget()
        self.report_insights_label = label("Sit in view of the camera to build personalized posture insights.", "mutedLabel", True)

        return page([
            label("HISTORY TIMEFRAME (15 MIN TO 1 MONTH)", "sectionLabel"),
            box(QHBoxLayout, [self.report_range_combo, refresh_btn], spacing=8),
            summary_card,
            grid([self.rep_good_card, self.rep_bad_card, self.rep_total_card, self.rep_events_card]),
            box(QHBoxLayout, [label("GOOD VS BAD POSTURE CHART", "sectionLabel"), "-", label("Hover bars for details", "mutedLabel")]),
            self.report_chart,
            label("POSTURE HABITS BREAKDOWN", "sectionLabel"), self.report_breakdown,
            card("sectionCard", [label("COACHING INSIGHTS", "sectionLabel"), self.report_insights_label], (14, 12, 14, 12), 6),
            button("Open Full Report Window (Ctrl+Shift+R)", self._open_full_report, "primaryButton"),
            box(QHBoxLayout, [button("Export HTML Report", self._export_current_html),
                              button("Export CSV", self._export_current_csv)], spacing=8), "-",
            button("Clear 30-day analytics history…", self._clear_analytics_history, "quietButton")])

    def _zoom_tab(self):
        self.zoom_status_label = label("Calibrating", "largeStatus")
        self.zoom_description = label("Sit naturally and look toward the screen while the initial viewing distance is measured.",
                                      "mutedLabel", True)
        self.zoom_calibration_progress = progress()
        self.iris_metric, self.baseline_metric = MetricCard("Iris distance"), MetricCard("Baseline")
        self.target_zoom_metric, self.current_zoom_metric = MetricCard("Target", "100%"), MetricCard("Current", "100%")
        self.zoom_policy_label = label("MULTI-PERSON ZOOM POLICY", "sectionLabel")
        self.zoom_policy_combo = combo(ZOOM_POLICIES, lambda i: self._set_pref("zoom_policy", self.zoom_policy_combo.itemText(i), "zoom_policy"),
                                       "Multi-person zoom policy")
        sens, self.zoom_sensitivity_value, self.zoom_sensitivity_slider, _ = sensitivity_row(
            "Distance sensitivity", self._on_zoom_sensitivity_changed)
        return page([
            self.zoom_status_label, self.zoom_description, self.zoom_calibration_progress,
            grid([self.iris_metric, self.baseline_metric, self.target_zoom_metric, self.current_zoom_metric]),
            self._toggle_box("Enable automatic application zoom (Zoom macros)", "zoom_enabled"),
            self.zoom_policy_label, self.zoom_policy_combo, sens,
            button("R · Recalibrate viewing distance", self._cmd("calibrate_zoom"), "primaryButton"), "-",
            label("Zoom commands are sent to the currently focused application using Ctrl + and Ctrl −.", "mutedLabel", True)])

    def _settings_tab(self):
        selectable = Qt.TextInteractionFlag.TextSelectableByMouse
        self.theme_combo = combo(("Dark", "Light"), self._on_theme_changed, "Theme")
        self.cooldown_spin = sec_spin(5, 300, 25, lambda s: self._set_pref("alert_cooldown", s, "alert_cooldown", float(s)))
        self.fps_label, self.profile_label = label("Frame rate: —", "mutedLabel"), label("Profile: Balanced", "mutedLabel")
        self.face_state_label = label("Face tracking: waiting", "mutedLabel")
        self.shortcuts_label = label("", "mutedLabel")
        self.shortcuts_label.setTextInteractionFlags(selectable)
        log_path = label(f"Logs: {LOG_DIR / 'application.log'}\nAnalytics DB: {ANALYTICS_DB}", "mutedLabel", True)
        log_path.setTextInteractionFlags(selectable)
        author = card("authorCard", [
            label("APPLICATION", "sectionLabel"), label(AUTHOR_NAME, "authorName"), label("Designer & Developer", "mutedLabel"),
            label(f"{APP_NAME} is an original application authored by {AUTHOR_NAME}. "
                  "All vision processing and 30-day posture analytics stay 100% local on your device.", "mutedLabel", True)],
            (16, 14, 16, 14), 4)
        return page([
            author, label("APPEARANCE", "sectionLabel"), self.theme_combo, label("ALERTS & COOLDOWN", "sectionLabel"),
            self._toggle_box("Notification + sound chime", "notify_sound_enabled"),
            self._toggle_box("On-screen activity popup", "popup_alert_enabled"),
            box(QHBoxLayout, [QLabel("Alert repeat cooldown"), self.cooldown_spin, "-"]),
            label("SMART BREAK TIMER", "sectionLabel"), self._break_row("Ergonomic micro-break every"),
            label("PRIVACY & PROCESSING", "sectionLabel"),
            label("Camera frames are processed locally and are never uploaded or stored by this application. "
                  "Only anonymous posture timing counts are stored in your local analytics database.", "mutedLabel", True),
            label("PERFORMANCE", "sectionLabel"), self.fps_label, self.profile_label, self.face_state_label,
            label("KEYBOARD SHORTCUTS", "sectionLabel"), self.shortcuts_label, "-", log_path])

    def _build_menu(self):
        def add(menu, text, callback, shortcut=None):
            action = QAction(text, self)
            action.triggered.connect(lambda *_: callback())
            if shortcut:
                action.setShortcut(shortcut)
            menu.addAction(action)
            return action

        app_menu = self.menuBar().addMenu("&Application")
        add(app_menu, "Reset session statistics", self._reset_session)
        add(app_menu, "Clear recent event log", self._cmd("clear_history"))
        add(app_menu, "Clear 30-day analytics history…", self._clear_analytics_history)
        app_menu.addSeparator()
        add(app_menu, "Quit", self.close, QKeySequence.StandardKey.Quit)

        mode_menu, mode_group = self.menuBar().addMenu("&Mode"), QActionGroup(self)
        mode_group.setExclusive(True)
        self.one_person_action = QAction("1-Person Mode", self, checkable=True)
        self.two_person_action = QAction("2-Person Mode", self, checkable=True)
        self.one_person_action.setChecked(True)
        for act, two in ((self.one_person_action, False), (self.two_person_action, True)):
            mode_group.addAction(act)
            act.triggered.connect(lambda _=False, t=two: self._set_two_person_mode(t))
            mode_menu.addAction(act)

        cal_menu = self.menuBar().addMenu("&Calibration")
        for text, cmd in (("Record good posture", "calibrate_good"), ("Record bad posture", "calibrate_bad"),
                          ("Recalibrate zoom distance", "calibrate_zoom")):
            add(cal_menu, text, self._cmd(cmd))

        rep_menu = self.menuBar().addMenu("&Reports")
        add(rep_menu, "Open Detailed Posture Report", self._open_full_report, "Ctrl+Shift+R")
        add(rep_menu, "Export HTML Report…", self._export_current_html)
        add(rep_menu, "Export CSV Data…", self._export_current_csv)

        add(self.menuBar().addMenu("&Help"), f"About {APP_NAME}", self._show_about)

    def _install_shortcuts(self):
        self.shortcuts = []
        for seq, cb in (("S", self._cmd("calibrate_good")), ("B", self._cmd("calibrate_bad")),
                        ("R", self._cmd("calibrate_zoom")), ("Q", self.close), ("Escape", self.close),
                        ("Ctrl+Shift+Z", lambda: self._flip("zoom_enabled")),
                        ("Ctrl+Shift+N", lambda: self._flip("notify_sound_enabled"))):
            sc = QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.ShortcutContext.ApplicationShortcut)
            sc.activated.connect(cb)
            self.shortcuts.append(sc)

    def _set_two_person_mode(self, enabled):
        self.two_person_mode = bool(enabled)
        self.one_person_action.setChecked(not self.two_person_mode)
        self.two_person_action.setChecked(self.two_person_mode)
        if not self.two_person_mode:
            set_quiet(self.person_selector_combo, 0, "setCurrentIndex")
            self.worker.send_command("select_person", 0)
        self.worker.send_command("two_person_mode", self.two_person_mode)
        self._apply_tracking_mode(self.two_person_mode)
        self._refresh_report_panel()
        self.statusBar().showMessage("2-Person Mode enabled" if self.two_person_mode else "1-Person Mode enabled", 3000)

    def _apply_tracking_mode(self, two_person):
        for widget in (self.person_selector_combo, self.tracked_people_label, *self.person_cards,
                       self.p2_good_button, self.p2_bad_button, self.zoom_policy_label, self.zoom_policy_combo):
            widget.setVisible(two_person)
        self.app_subtitle.setText("Multi-person posture coaching, reports & hands-free zoom" if two_person
                                  else "Posture coaching, long-term reports & hands-free zoom")
        self.timeline_label.setText("POSTURE TIMELINE · LIVE 60S (SELECTED PERSON)" if two_person
                                    else "POSTURE TIMELINE (LIVE 60S)")
        self.quick_actions_label.setText("QUICK ACTIONS (SELECTED PERSON)" if two_person else "QUICK ACTIONS")
        self.posture_sensitivity_label.setText("Detection sensitivity (selected person)" if two_person else "Detection sensitivity")
        suffix = " (selected person)" if two_person else ""
        self.shortcuts_label.setText(
            f"S   Calibrate good posture{suffix}\nB   Calibrate bad posture{suffix}\n"
            "R   Recalibrate zoom\nCtrl+Shift+R   Open full posture report\n"
            "Ctrl+Shift+Z   Toggle automatic zoom\nCtrl+Shift+N   Toggle notifications\nQ or Esc   Quit")
        if not two_person:
            set_text(self.good_calibration_button, "S · Record good")
            set_text(self.bad_calibration_button, "B · Record bad")

    # -- reports & analytics --------------------------------------------------

    def _init_timers(self):
        self.break_left = self.break_seconds
        self.break_timer = QTimer(self)
        self.break_timer.setInterval(1000)
        self.break_timer.timeout.connect(self._on_break_tick)
        self._update_break_label()
        self.break_timer.start()

        self.report_timer = QTimer(self)
        self.report_timer.setInterval(5000)
        self.report_timer.timeout.connect(self._on_report_tick)
        self.report_timer.start()

    def _on_report_tick(self):
        if self.tabs.currentIndex() == self.reports_tab_index:
            self._refresh_report_panel()
        else:
            self._refresh_today_snapshot()

    def _current_report_slot(self):
        return self.person_selector_combo.currentIndex() if self.two_person_mode else 0

    def _on_report_range_changed(self, _index):
        self.settings.setValue("report_range", str(self.report_range_combo.currentData() or "24h"))
        self._refresh_report_panel()

    def _refresh_today_snapshot(self, rep=None):
        if rep is None:
            rep = self.worker.analytics_store.query_report("24h", self._current_report_slot())
        if rep["tracked_seconds"] < 10.0:
            set_text(self.today_summary_label, "Last 24h: Sit in view to begin recording daily posture totals.")
        else:
            set_text(self.today_summary_label,
                     f"Tracked {format_human_duration(rep['tracked_seconds'])} · "
                     f"Good {format_human_duration(rep['good_seconds'])} ({rep['good_pct']:.1f}%) · "
                     f"Bad {format_human_duration(rep['bad_seconds'])} ({rep['bad_pct']:.1f}%) · Grade {rep['grade']}")

    def _refresh_report_panel(self):
        key = str(self.report_range_combo.currentData() or "24h")
        rep = self._last_report = self.worker.analytics_store.query_report(key, self._current_report_slot())
        self._refresh_today_snapshot(rep if key == "24h" else None)

        set_text(self.report_grade_badge, rep["grade"])
        if rep["tracked_seconds"] < 10.0:
            set_text(self.report_headline, "Waiting for posture data")
            set_text(self.report_span_label, f"{rep['span_desc']}\nStay in view to start populating this timeframe.")
        else:
            trend = f" ({rep['trend_delta']:+.1f}% vs prior)" if rep["trend_delta"] is not None else ""
            set_text(self.report_headline, f"{rep['good_pct']:.1f}% Good Posture{trend}")
            set_text(self.report_span_label, rep["span_desc"])

        self.rep_good_card.set_value(format_human_duration(rep["good_seconds"]))
        self.rep_good_card.set_subtext(f"{rep['good_pct']:.1f}% of tracked")
        self.rep_bad_card.set_value(format_human_duration(rep["bad_seconds"]))
        self.rep_bad_card.set_subtext(f"{rep['bad_pct']:.1f}% of tracked")
        self.rep_total_card.set_value(format_human_duration(rep["tracked_seconds"]))
        self.rep_total_card.set_subtext(f"{rep['active_days']} active day{'s' if rep['active_days'] != 1 else ''}")
        self.rep_events_card.set_value(str(rep["total_events"]))
        flagged = sum(1 for item in rep["breakdown"] if item["seconds"] >= 5.0)
        self.rep_events_card.set_subtext(f"{flagged} habit{'s' if flagged != 1 else ''} spotted")

        self.report_chart.set_data(rep["buckets"])
        self.report_breakdown.update_breakdown(rep["breakdown"])
        set_text(self.report_insights_label, format_insights(rep))

    def _open_full_report(self):
        key = str(self.report_range_combo.currentData() or "24h")
        dlg = PostureReportDialog(self, self.worker.analytics_store, key, self.two_person_mode, self._current_report_slot())
        dlg.apply_theme(THEMES.get(self.theme_combo.currentText(), THEMES["Dark"]))
        self._report_dialog = dlg
        try:
            dlg.exec()
        finally:
            self._report_dialog = None
            self._refresh_report_panel()

    def _export_current_html(self):
        self._refresh_report_panel()
        if self._last_report is not None:
            export_report_html(self, self._last_report)

    def _export_current_csv(self):
        self._refresh_report_panel()
        if self._last_report is not None:
            export_report_csv(self, self._last_report)

    def _clear_analytics_history(self):
        yes = QMessageBox.StandardButton.Yes
        if QMessageBox.question(
            self, "Clear 30-day posture analytics?",
            "This will permanently delete all stored 15-minute to 30-day posture history and charts on this device.",
            yes | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel,
        ) == yes:
            self.worker.analytics_store.clear_all()
            self._refresh_report_panel()
            self.statusBar().showMessage("30-day posture analytics history cleared", 3500)

    # -- audio, popups and break timer ----------------------------------------

    def _init_sound(self):
        self._sound = None
        path = Path(__file__).resolve().parent / "assets" / "chime.wav"
        if QSoundEffect is not None and path.exists():
            try:
                self._sound = QSoundEffect(self)
                self._sound.setSource(QUrl.fromLocalFile(str(path)))
                self._sound.setVolume(0.55)
            except Exception:
                LOGGER.exception("Could not initialize chime sound effect")
                self._sound = None

    def _play_posture_chime(self):
        try:
            if self._sound is not None and self._sound.isLoaded():
                self._sound.play()
                return
        except Exception:
            LOGGER.exception("Chime playback failed; falling back to system beep")
        QApplication.beep()

    def _show_activity_dialog(self, *texts):
        if self._dialog_open:
            return
        self._dialog_open = True
        try:
            ActivityDialog(self, *texts).exec()
        finally:
            self._dialog_open = False

    def _on_break_tick(self):
        self.break_left -= 1
        if self.break_left > 0:
            return self._update_break_label()
        self.break_timer.stop()
        self._show_activity_dialog()
        self._restart_break()

    def _update_break_label(self):
        self.next_break_label.setText(f"Next break in {format_duration(self.break_left)}")

    def _restart_break(self):
        self.break_left = self.break_seconds
        self._update_break_label()
        self.break_timer.start()

    def _on_break_interval_changed(self, seconds):
        self.break_seconds = seconds
        self.settings.setValue("break_interval_seconds", seconds)
        for spin in self.break_spins:
            if spin.value() != seconds:
                set_quiet(spin, seconds)
        for hint in self.break_hints:
            hint.setText(f"≈ {format_duration(seconds)}")
        self._restart_break()

    # -- preferences ----------------------------------------------------------

    def _restore_preferences(self):
        s = self.settings
        flag = lambda key, default=True: str(s.value(key, default)).strip().lower() in ("1", "true", "yes", "on")
        num = lambda key, default, lo, hi: int(clamp(int(s.value(key, default)), lo, hi))
        set_quiet(self.camera_combo, max(0, self.camera_combo.findData(self.worker.camera_index)), "setCurrentIndex")
        set_quiet(self.profile_combo, max(0, self.profile_combo.findText(self.worker.profile_name)), "setCurrentIndex")
        self.profile_label.setText(f"Profile: {self.worker.profile_name}")
        policy = str(s.value("zoom_policy", ZOOM_POLICIES[0]))
        set_quiet(self.zoom_policy_combo, max(0, self.zoom_policy_combo.findText(policy)), "setCurrentIndex")
        set_quiet(self.theme_combo, max(0, self.theme_combo.findText(str(s.value("theme", "Dark")))), "setCurrentIndex")
        idx = self.report_range_combo.findData(str(s.value("report_range", "24h")))
        set_quiet(self.report_range_combo, idx if idx >= 0 else 3, "setCurrentIndex")

        posture_sens, zoom_sens = num("posture_sensitivity", 100, 50, 150), num("zoom_sensitivity", 100, 50, 150)
        warning, cooldown = num("warning_duration", 5, 1, 60), num("alert_cooldown", 25, 5, 300)
        for slider, val_lbl, val in ((self.posture_sensitivity_slider, self.posture_sensitivity_value, posture_sens),
                                     (self.zoom_sensitivity_slider, self.zoom_sensitivity_value, zoom_sens)):
            set_quiet(slider, val)
            val_lbl.setText(f"{val}%")
        set_quiet(self.warning_duration_spin, warning)
        set_quiet(self.cooldown_spin, cooldown)

        legacy_min = s.value("break_interval_minutes")
        self.break_seconds = num("break_interval_seconds", int(legacy_min) * 60 if legacy_min is not None else 1200, 1, 3600)
        for spin in self.break_spins:
            set_quiet(spin, self.break_seconds)
        for hint in self.break_hints:
            hint.setText(f"≈ {format_duration(self.break_seconds)}")
        for code, check in self.behaviour_checks.items():
            enabled = flag(f"behaviour_{code}")
            set_quiet(check, enabled, "setChecked")
            self.worker.send_command("behaviour_enabled", {"code": code, "enabled": enabled})
        legacy_notify = flag("notifications_enabled") or flag("audio_alerts_enabled")
        for key, default in TOGGLES:
            self._toggle(key, flag(key, legacy_notify if key == "notify_sound_enabled" and s.value(key) is None else default))
        for slot in (0, 1):
            self.worker.send_command("posture_sensitivity", {"slot": slot, "value": posture_sens / 100.0})
            self.worker.send_command("warning_duration", {"slot": slot, "value": float(warning)})
        for cmd, val in (("alert_cooldown", float(cooldown)), ("zoom_sensitivity", zoom_sens / 100.0), ("zoom_policy", policy)):
            self.worker.send_command(cmd, val)

    @property
    def _palette(self):
        return STATUS_PALETTES[self.theme_combo.currentText().lower()]

    # -- event handlers -------------------------------------------------------

    def _on_person_slot_changed(self, index):
        slot = int(self.person_selector_combo.itemData(index) or 0)
        self.worker.send_command("select_person", slot)
        self._refresh_report_panel()
        self.statusBar().showMessage(f"Viewing and controlling Person {slot + 1}", 2500)

    def _on_camera_changed(self, index):
        cam = int(self.camera_combo.itemData(index))
        self._set_pref("camera", cam, "camera")
        self.statusBar().showMessage(f"Switching to camera {cam + 1}…")

    def _on_profile_changed(self, index):
        name = self.profile_combo.itemText(index)
        self._set_pref("profile", name, "profile")
        self.profile_label.setText(f"Profile: {name}")
        self.statusBar().showMessage(f"{name} performance profile enabled", 3000)

    def _on_posture_sensitivity_changed(self, value):
        self.posture_sensitivity_value.setText(f"{value}%")
        self._set_pref("posture_sensitivity", value, "posture_sensitivity", value / 100.0)

    def _on_zoom_sensitivity_changed(self, value):
        self.zoom_sensitivity_value.setText(f"{value}%")
        self._set_pref("zoom_sensitivity", value, "zoom_sensitivity", value / 100.0)

    def _on_theme_changed(self, index):
        theme = self.theme_combo.itemText(index)
        self.settings.setValue("theme", theme)
        self._apply_theme(theme)

    def _dismiss(self, slot):
        self.worker.send_command("dismiss_warning", int(slot) if self.two_person_mode else 0)

    def _toggle(self, key, enabled):
        """Persist a system toggle, forward it to the worker and keep every linked checkbox in sync."""
        self._set_pref(key, enabled, key)
        for check in self.toggle_boxes[key]:
            if check.isChecked() != enabled:
                set_quiet(check, enabled, "setChecked")

    def _flip(self, key):
        self._toggle(key, not self.toggle_boxes[key][0].isChecked())

    def _reset_session(self):
        self.worker.send_command("reset_session")
        self.statusBar().showMessage("Session statistics reset (30-day history preserved)", 3000)

    def _clear_posture_calibration(self):
        yes = QMessageBox.StandardButton.Yes
        prompt = ("Both good and bad posture references for the selected person will be removed."
                  if self.two_person_mode else "Both good and bad posture references will be removed.")
        if QMessageBox.question(self, "Clear posture calibration?", prompt,
                                yes | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel) == yes:
            self.worker.send_command("clear_posture")
            self.statusBar().showMessage("Posture calibration cleared (default ergonomic rules remain active)", 3000)

    # -- live dashboard -------------------------------------------------------

    def _on_frame(self, image, meta):
        self.video_view.set_image(image)
        if meta is not None:
            self._last_meta = meta
            self._update_dashboard(meta)

    def _update_person_card(self, c, p):
        pal, status = self._palette, p["posture_status"]
        heading, detail, color, skey = PERSON_STATUS.get("calibrating" if status.startswith("calibrating") else status, PERSON_UNKNOWN)
        behaviours = p["active_behaviours"][:3]
        names = ", ".join(b["short_label"] for b in behaviours)
        fmt = dict(names=names, bad=p["bad_elapsed"], cal=int(p["posture_calibration_progress"] * 100))
        set_text(c.title_label, f"PERSON {p['slot_index'] + 1} · TEMP ID #{p['person_id']}")
        set_text(c.tracking_badge, TRACKING_LABELS.get(p["tracking_state"], "○ Not in frame"))
        set_text(c.status_label, heading.format(**fmt))
        set_color(c.status_label, pal[color])
        set_text(c.detail_label, detail.format(**fmt))
        set_text(c.behaviours_label, "Detected: " + " · ".join(
            f"{b['short_label']} ({int(b['confidence'] * 100)}%, {b['duration']:.1f}s)" for b in behaviours)
            if behaviours else "Detected behaviours: none")
        set_text(c.metrics_label, f"Good: {p['good_percentage']:.1f}% · Conf: {p['posture_confidence'] * 100:.0f}%"
                 if p["tracking_state"] == "tracked" else "Good: — · Conf: —")
        set_prop(c, "status", skey)

    def _update_distance_badge(self, d):
        ratio, too_close = d.get("proximity_ratio"), bool(d.get("too_close_active"))
        if ratio is None:
            txt, state = "Screen distance: Waiting for face / pose", "warn"
        elif too_close or ratio >= 1.25:
            txt, state = f"Screen distance: Too close (+{max(1, int(round((ratio - 1.0) * 100)))}% closer)", "bad"
        elif ratio >= 1.15:
            txt, state = f"Screen distance: Slightly close (+{int(round((ratio - 1.0) * 100))}%)", "warn"
        else:
            txt, state = "Screen distance: Optimal viewing range", "good"
        set_text(self.distance_badge, txt)
        set_prop(self.distance_badge, "state", state)

    def _update_dashboard(self, d):
        pal, status = self._palette, d["posture_status"]
        two_person = bool(d.get("two_person_mode", self.two_person_mode))
        bad, good_pct, conf, cal = d["bad_elapsed"], d["good_percentage"], d["posture_confidence"], int(d["posture_calibration_progress"] * 100)
        set_prop(self.engine_indicator, "state", "live")
        set_text(self.engine_indicator, f"●  LIVE ({d['active_people_count']}P)" if two_person else "●  LIVE")
        self.video_panel.set_live_state("live")
        if two_person:
            for c, p in zip(self.person_cards, d["persons"]):
                self._update_person_card(c, p)
        if d["selected_person_slot"] != self._shown_slot:  # sliders show the selected person's own values
            self._shown_slot = d["selected_person_slot"]
            sens_pct = round(d["sensitivity"] * 100)
            set_quiet(self.posture_sensitivity_slider, sens_pct)
            self.posture_sensitivity_value.setText(f"{sens_pct}%")
            set_quiet(self.warning_duration_spin, int(d["warning_duration"]))

        self.session_metric.set_value(format_duration(d["session_elapsed"]))
        self.good_metric.set_value(f"{good_pct:.1f}%")
        self.confidence_metric.set_value("—" if status in ("needs_calibration", "unknown") else f"{conf * 100:.0f}%")
        self.zoom_metric.set_value(f"{int(d['zoom_percentage'])}%")
        has_tracked = d["good_calibrated"] or status in ("good", "good_default", "bad")
        self.health_score_metric.set_value(f"{d['health_score']:.0f}/100" if has_tracked else "—")
        set_text(self.fps_label, f"Frame rate: {d['fps']:.1f} FPS")
        set_text(self.profile_label, f"Profile: {d['profile']}")
        set_text(self.face_state_label, f"Face tracking: {d['face_count']} visible" if d["face_detected"] else "Face tracking: not detected")
        self.history_widget.set_values(d["posture_history"])
        self._update_distance_badge(d)

        heading, detail, color, summary, skey = OVERALL_STATUS.get(status, OVERALL_UNKNOWN)
        names = ", ".join(b["short_label"] for b in d["active_behaviours"][:2])
        fmt = dict(names=names, bad=bad, cal=cal, good=good_pct)
        heading_txt, detail_txt = heading.format(**fmt), detail.format(**fmt)
        for widget, text in ((self.overall_status, heading_txt), (self.posture_status_label, heading_txt),
                             (self.status_detail, detail_txt), (self.posture_description, detail_txt),
                             (self.history_summary, summary.format(**fmt))):
            set_text(widget, text)
        set_color(self.overall_status, pal[color])
        set_color(self.posture_status_label, pal[color])
        set_prop(self.status_card, "status", skey)
        self.posture_calibration_progress.setValue(cal)
        self.posture_confidence_bar.setValue(int(clamp(conf * 100, 0, 100)))
        set_text(self.bad_duration_label, f"Active posture issue duration: {bad:.1f}s")

        tag = f" P{d['selected_person_slot'] + 1}" if two_person else ""
        set_text(self.good_calibration_button, f"S · {'Re-record' if d['good_calibrated'] else 'Record'}{tag} upright")
        events_text = "\n".join(
            (f"• [P{e['person_slot']} #{e['person_id']}] " if two_person else "• ")
            + f"{e['behaviour_name']} ({e['duration_seconds']}s, conf {int(e['confidence'] * 100)}%, {e['resolution']})"
            for e in d["recent_events"])
        set_text(self.recent_events_label, events_text or "No posture events recorded yet.")
        self._update_zoom_panel(d, pal)

    def _update_zoom_panel(self, d, pal):
        fmt = lambda v: "—" if v is None else f"{v:.1f} px"
        self.iris_metric.set_value(fmt(d["iris_distance"]))
        self.baseline_metric.set_value(fmt(d["iris_baseline"]))
        self.target_zoom_metric.set_value(f"{d['zoom_target']:.0f}%")
        self.current_zoom_metric.set_value(f"{int(d['zoom_percentage'])}%")
        self.zoom_calibration_progress.setValue(int(d["zoom_calibration_progress"] * 100))
        key = ("calibrating" if d["zoom_calibrating"] else "noface" if not d["face_detected"]
               else "paused" if not d["zoom_enabled"] else d["zoom_direction"])
        heading, desc, color = ZOOM_STATUS[key]
        set_text(self.zoom_status_label, heading)
        set_color(self.zoom_status_label, pal[color])
        set_text(self.zoom_description, desc)

    def _on_fatal_error(self, message):
        LOGGER.error("Fatal vision error: %s", message)
        self.engine_indicator.setText("●  ERROR")
        set_prop(self.engine_indicator, "state", "error")
        self.video_panel.set_live_state("error")
        QMessageBox.critical(self, "Vision engine error",
                             "The camera processing engine encountered an unrecoverable error:\n\n"
                             f"{message}\n\nMore information is available in:\n{LOG_DIR / 'application.log'}")

    def _show_about(self):
        muted = THEMES.get(self.theme_combo.currentText(), THEMES["Dark"])["muted"]
        QMessageBox.about(
            self, f"About {APP_NAME}",
            f"<h2>{APP_NAME}</h2><p style='margin-top:4px;'>Version {APP_VERSION}</p>"
            "<p>A local, privacy-friendly posture coach, 30-day posture reporter, and hands-free distance zoom controller.</p><hr>"
            f"<p><b>Author</b><br>{AUTHOR_NAME}<br><span style='color:{muted};'>Designer &amp; Developer</span></p>"
            "<p>Powered by OpenCV, MediaPipe, NumPy, SQLite, PyAutoGUI and Qt.</p>"
            f"<p style='color:{muted};font-size:12px;'>© {AUTHOR_NAME}. All rights reserved.</p>")

    def _apply_theme(self, theme):
        palette = THEMES.get(theme, THEMES["Dark"])
        app = QApplication.instance()
        if app is not None:
            app.setPalette(build_app_palette(theme))
            app.setStyleSheet(QSS.substitute(palette, accent=BRAND_ACCENT, good=BRAND_GOOD, bad=BRAND_BAD, iris=BRAND_IRIS))
        self.history_widget.apply_palette(palette)
        self.report_chart.apply_palette(palette)
        if self._report_dialog is not None:
            self._report_dialog.apply_theme(palette)
        if self._last_meta is not None:
            self._update_dashboard(self._last_meta)

    def closeEvent(self, event):
        self.break_timer.stop()
        self.report_timer.stop()
        self.settings.setValue("window_width", self.width())
        self.settings.setValue("window_height", self.height())
        self.settings.sync()
        if self.worker.isRunning():
            self.statusBar().showMessage("Shutting down vision engine…")
            self.worker.stop()
            if not self.worker.wait(3000):
                LOGGER.warning("Vision worker did not stop in time; terminating")
                self.worker.terminate()
                self.worker.wait(1000)
        self.worker.analytics_store.close()
        LOGGER.info("Application closed")
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    icon = Path(__file__).resolve().parent / "icon.png"
    if icon.exists():
        app.setWindowIcon(QIcon(str(icon)))
    window = MainWindow()
    window.show()
    LOGGER.info("%s %s started", APP_NAME, APP_VERSION)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
