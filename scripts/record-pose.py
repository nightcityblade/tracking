#!/usr/bin/env python3
"""
Process sample video with MediaPipe PoseLandmarker and create a demo GIF.
Mimics the JS pose.js behavior: 1€ Filter smoothing, stable person ID tracking,
multi-joint matching, confidence-weighted drawing.
"""
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path
import subprocess
import tempfile
import shutil
import math

ROOT = Path(__file__).resolve().parent.parent
VIDEO = ROOT / "assets" / "sample-child.mp4"
OUTPUT = ROOT / "assets" / "demo-monitor.gif"

# Match JS skeleton connections
SKELETON = [
    (11, 12), (11, 23), (12, 24), (23, 24),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (23, 25), (25, 27), (24, 26), (26, 28),
]

MAJOR_JOINTS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
MATCH_JOINTS = [0, 11, 12, 23, 24, 27, 28]

PERSON_COLORS = [
    {"line": (80, 185, 63), "joint": (255, 166, 88), "hip": (102, 113, 248)},
    {"line": (255, 168, 210), "joint": (87, 166, 255), "hip": (150, 100, 255)},
    {"line": (79, 213, 255), "joint": (101, 138, 255), "hip": (250, 180, 129)},
]


# ── 1€ Filter (Python port matching JS filters.js) ──

class LowPassFilter:
    def __init__(self):
        self._s = 0.0
        self.has_last_raw = False
        self.last_raw = 0.0

    def filter(self, value, alpha):
        self.last_raw = value
        if not self.has_last_raw:
            self.has_last_raw = True
            self._s = value
        else:
            self._s = alpha * value + (1 - alpha) * self._s
        return self._s


class OneEuroFilter:
    def __init__(self, freq=30.0, min_cutoff=1.0, beta=0.007, d_cutoff=1.0):
        self.freq = freq
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_filt = LowPassFilter()
        self._dx_filt = LowPassFilter()
        self._last_time = None

    def _alpha(self, cutoff):
        te = 1.0 / self.freq
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / te)

    def filter(self, x, timestamp):
        if self._last_time is not None and timestamp != self._last_time:
            self.freq = 1.0 / (timestamp - self._last_time)
        self._last_time = timestamp

        prev_x = self._x_filt.last_raw if self._x_filt.has_last_raw else x
        dx = (x - prev_x) * self.freq

        edx = self._dx_filt.filter(dx, self._alpha(self.d_cutoff))
        cutoff = self.min_cutoff + self.beta * abs(edx)

        return self._x_filt.filter(x, self._alpha(cutoff))

    def reset(self):
        self._x_filt = LowPassFilter()
        self._dx_filt = LowPassFilter()
        self._last_time = None


# ── Person Tracker (matches JS _matchPersons logic) ──

class PersonTracker:
    def __init__(self):
        self.next_id = 1
        self.persons = {}  # id → {hipX, hipY, velX, velY, landmarks, last_seen, filters}
        self.max_match_dist = 0.20
        self.stale_timeout_ms = 1500

    def _hip_center(self, lm):
        return (
            (lm[23].x + lm[24].x) / 2,
            (lm[23].y + lm[24].y) / 2,
        )

    def _create_person(self):
        return {
            "hipX": 0, "hipY": 0, "velX": 0, "velY": 0,
            "landmarks": None, "last_seen": 0,
            "filters": [
                {"x": OneEuroFilter(30, 1.0, 0.007, 1.0),
                 "y": OneEuroFilter(30, 1.0, 0.007, 1.0)}
                for _ in range(33)
            ],
        }

    def _person_distance(self, det_lm, person):
        if person["landmarks"] is None:
            hx, hy = self._hip_center(det_lm)
            dx = hx - person["hipX"]
            dy = hy - person["hipY"]
            return math.sqrt(dx * dx + dy * dy)

        total_dist = 0
        total_weight = 0
        for j in MATCH_JOINTS:
            det = det_lm[j]
            trk = person["landmarks"][j]
            vis = min(det.visibility, trk["visibility"])
            if vis < 0.3:
                continue
            dx = det.x - trk["x"]
            dy = det.y - trk["y"]
            total_dist += vis * math.sqrt(dx * dx + dy * dy)
            total_weight += vis
        return total_dist / total_weight if total_weight > 0 else float("inf")

    def _smooth_landmarks(self, person, raw_lm, ts_sec):
        smoothed = []
        for i, lm in enumerate(raw_lm):
            f = person["filters"][i]
            smoothed.append({
                "x": f["x"].filter(lm.x, ts_sec),
                "y": f["y"].filter(lm.y, ts_sec),
                "z": lm.z,
                "visibility": lm.visibility,
            })
        return smoothed

    def update(self, all_landmarks, ts_ms):
        detections = []
        for lm in all_landmarks:
            hx, hy = self._hip_center(lm)
            detections.append({"lm": lm, "hipX": hx, "hipY": hy})

        matched = [None] * len(detections)
        used_ids = set()

        # Build distance pairs with velocity prediction
        pairs = []
        for di, det in enumerate(detections):
            for pid, person in self.persons.items():
                joint_dist = self._person_distance(det["lm"], person)
                pred_x = person["hipX"] + person["velX"]
                pred_y = person["hipY"] + person["velY"]
                dx = det["hipX"] - pred_x
                dy = det["hipY"] - pred_y
                pred_dist = math.sqrt(dx * dx + dy * dy)
                dist = joint_dist * 0.7 + pred_dist * 0.3
                if dist < self.max_match_dist:
                    pairs.append((di, pid, dist))

        pairs.sort(key=lambda p: p[2])
        for di, pid, _ in pairs:
            if matched[di] is not None or pid in used_ids:
                continue
            matched[di] = pid
            used_ids.add(pid)

        result = []
        ts_sec = ts_ms / 1000.0

        for di, det in enumerate(detections):
            pid = matched[di]
            if pid is None:
                pid = self.next_id
                self.next_id += 1
                self.persons[pid] = self._create_person()

            person = self.persons[pid]

            # Reset filters if occluded > 500ms
            if person["last_seen"] > 0 and (ts_ms - person["last_seen"]) > 500:
                for f in person["filters"]:
                    f["x"].reset()
                    f["y"].reset()

            smoothed = self._smooth_landmarks(person, det["lm"], ts_sec)
            sh_x = (smoothed[23]["x"] + smoothed[24]["x"]) / 2
            sh_y = (smoothed[23]["y"] + smoothed[24]["y"]) / 2

            person["velX"] = sh_x - person["hipX"]
            person["velY"] = sh_y - person["hipY"]
            person["hipX"] = sh_x
            person["hipY"] = sh_y
            person["landmarks"] = smoothed
            person["last_seen"] = ts_ms

            result.append({"id": pid, "landmarks": smoothed})

        # Remove stale
        stale = [
            pid for pid, p in self.persons.items()
            if pid not in used_ids
            and not any(r["id"] == pid for r in result)
            and (ts_ms - p["last_seen"]) > self.stale_timeout_ms
        ]
        for pid in stale:
            del self.persons[pid]

        return result


# ── Drawing ──

def valid_lm(lm):
    return 0.01 < lm["x"] < 0.99 and 0.01 < lm["y"] < 0.99 and lm["visibility"] > 0.5


def draw_skeleton(frame, landmarks, person_idx):
    h, w = frame.shape[:2]
    colors = PERSON_COLORS[person_idx % len(PERSON_COLORS)]

    # Dark outline pass
    for a, b in SKELETON:
        pa, pb = landmarks[a], landmarks[b]
        if not valid_lm(pa) or not valid_lm(pb):
            continue
        pt1 = (int(pa["x"] * w), int(pa["y"] * h))
        pt2 = (int(pb["x"] * w), int(pb["y"] * h))
        vis = max(0.3, min(pa["visibility"], pb["visibility"]))
        # Approximate opacity with blending
        overlay = frame.copy()
        cv2.line(overlay, pt1, pt2, (0, 0, 0), 8, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.6 * vis, frame, 1 - 0.6 * vis, 0, frame)

    # Colored line pass
    for a, b in SKELETON:
        pa, pb = landmarks[a], landmarks[b]
        if not valid_lm(pa) or not valid_lm(pb):
            continue
        pt1 = (int(pa["x"] * w), int(pa["y"] * h))
        pt2 = (int(pb["x"] * w), int(pb["y"] * h))
        vis = max(0.3, min(pa["visibility"], pb["visibility"]))
        overlay = frame.copy()
        cv2.line(overlay, pt1, pt2, colors["line"], 4, cv2.LINE_AA)
        cv2.addWeighted(overlay, vis, frame, 1 - vis, 0, frame)

    # Joint dots
    for idx in MAJOR_JOINTS:
        p = landmarks[idx]
        if not valid_lm(p):
            continue
        pt = (int(p["x"] * w), int(p["y"] * h))
        vis = max(0.3, p["visibility"])
        # Dark outline
        overlay = frame.copy()
        cv2.circle(overlay, pt, 8, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.5 * vis, frame, 1 - 0.5 * vis, 0, frame)
        # Colored fill
        overlay = frame.copy()
        cv2.circle(overlay, pt, 6, colors["joint"], -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, vis, frame, 1 - vis, 0, frame)

    # Hip center
    lh, rh = landmarks[23], landmarks[24]
    if valid_lm(lh) and valid_lm(rh):
        hx = int((lh["x"] + rh["x"]) / 2 * w)
        hy = int((lh["y"] + rh["y"]) / 2 * h)
        cv2.circle(frame, (hx, hy), 11, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(frame, (hx, hy), 9, colors["hip"], -1, cv2.LINE_AA)


def draw_ui_overlay(frame, fps, num_people, confidence):
    h, w = frame.shape[:2]
    panel_w = 220
    overlay = frame.copy()
    cv2.rectangle(overlay, (w - panel_w, 0), (w, h), (13, 17, 23), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

    x = w - panel_w + 15
    font = cv2.FONT_HERSHEY_SIMPLEX

    items = [
        ("MONITOR", 0.6, (200, 200, 200), 30),
        ("Status: Active", 0.45, (63, 185, 80), 60),
        (f"FPS: {fps}", 0.45, (200, 200, 200), 90),
        (f"People: {num_people}", 0.45, (200, 200, 200), 115),
        (f"Confidence: {confidence:.0%}", 0.45, (200, 200, 200), 140),
    ]

    for text, scale, color, y_off in items:
        cv2.putText(frame, text, (x, y_off), font, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (x, y_off), font, scale, color, 1, cv2.LINE_AA)


def main():
    print(f"Video: {VIDEO}")
    assert VIDEO.exists(), f"Video not found: {VIDEO}"

    # Download heavy model if not cached
    model_path = ROOT / "scripts" / "pose_landmarker_heavy.task"
    if not model_path.exists():
        print("Downloading pose_landmarker_heavy model...")
        import urllib.request
        url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
        urllib.request.urlretrieve(url, str(model_path))
        print(f"Downloaded to {model_path}")

    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=VisionRunningMode.VIDEO,
        num_poses=5,
        min_pose_detection_confidence=0.6,
        min_pose_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    landmarker = PoseLandmarker.create_from_options(options)
    tracker = PersonTracker()

    cap = cv2.VideoCapture(str(VIDEO))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Source: {int(cap.get(cv2.CAP_PROP_FRAME_COUNT))} frames @ {src_fps:.1f} fps")

    target_fps = 5
    duration_sec = 8
    frame_interval = max(1, int(src_fps / target_fps))
    max_output_frames = duration_sec * target_fps

    tmpdir = tempfile.mkdtemp(prefix="pose-frames-")
    frames_written = 0
    frame_idx = 0

    while cap.isOpened() and frames_written < max_output_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))

            result = landmarker.detect_for_video(mp_image, ts_ms)

            # Filter low-visibility poses
            good_poses = [
                lm for lm in result.pose_landmarks
                if sum(p.visibility for p in lm) / len(lm) > 0.6
            ]

            # Track and smooth
            tracked = tracker.update(good_poses, ts_ms)

            # Draw smoothed skeletons
            for t in tracked:
                draw_skeleton(frame, t["landmarks"], t["id"])

            avg_conf = 0
            if tracked:
                avg_conf = sum(
                    sum(l["visibility"] for l in t["landmarks"]) / len(t["landmarks"])
                    for t in tracked
                ) / len(tracked)

            draw_ui_overlay(frame, target_fps, len(tracked), avg_conf)

            out_path = f"{tmpdir}/frame_{frames_written:04d}.png"
            cv2.imwrite(out_path, frame)
            frames_written += 1

            if frames_written % 20 == 0:
                print(f"  {frames_written}/{max_output_frames} frames (people={len(tracked)})")

        frame_idx += 1

    cap.release()
    landmarker.close()
    print(f"Processed {frames_written} frames")

    print("Converting to GIF...")
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-framerate", str(target_fps),
            "-i", f"{tmpdir}/frame_%04d.png",
            "-vf", "scale=480:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3",
            str(OUTPUT),
        ],
        check=True,
        capture_output=True,
    )

    size_mb = OUTPUT.stat().st_size / 1024 / 1024
    print(f"Done! {OUTPUT} ({size_mb:.1f} MB)")

    shutil.rmtree(tmpdir)


if __name__ == "__main__":
    main()
