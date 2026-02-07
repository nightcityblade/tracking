#!/usr/bin/env python3
"""
Process sample video with MediaPipe PoseLandmarker and create a demo GIF.
Mimics the JS skeleton drawing style (dark outline + colored lines + joint dots).
"""
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path
import subprocess
import tempfile
import shutil

ROOT = Path(__file__).resolve().parent.parent
VIDEO = ROOT / "assets" / "sample-child.mp4"
OUTPUT = ROOT / "assets" / "demo-monitor.gif"

# Match JS skeleton connections
SKELETON = [
    (11, 12),  # L_SHOULDER - R_SHOULDER
    (11, 23),  # L_SHOULDER - L_HIP
    (12, 24),  # R_SHOULDER - R_HIP
    (23, 24),  # L_HIP - R_HIP
    (11, 13),  # L_SHOULDER - L_ELBOW
    (13, 15),  # L_ELBOW - L_WRIST
    (12, 14),  # R_SHOULDER - R_ELBOW
    (14, 16),  # R_ELBOW - R_WRIST
    (23, 25),  # L_HIP - L_KNEE
    (25, 27),  # L_KNEE - L_ANKLE
    (24, 26),  # R_HIP - R_KNEE
    (26, 28),  # R_KNEE - R_ANKLE
]

MAJOR_JOINTS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]

PERSON_COLORS = [
    {"line": (80, 185, 63), "joint": (255, 166, 88), "hip": (102, 113, 248)},
    {"line": (255, 168, 210), "joint": (87, 166, 255), "hip": (150, 100, 255)},
    {"line": (79, 213, 255), "joint": (101, 138, 255), "hip": (250, 180, 129)},
]


def valid(lm, idx, w, h):
    p = lm[idx]
    x, y, vis = p.x, p.y, p.visibility
    return 0.01 < x < 0.99 and 0.01 < y < 0.99 and vis > 0.5


def draw_skeleton(frame, lm, person_idx):
    h, w = frame.shape[:2]
    colors = PERSON_COLORS[person_idx % len(PERSON_COLORS)]

    # Dark outline pass
    for a, b in SKELETON:
        if not valid(lm, a, w, h) or not valid(lm, b, w, h):
            continue
        pt1 = (int(lm[a].x * w), int(lm[a].y * h))
        pt2 = (int(lm[b].x * w), int(lm[b].y * h))
        cv2.line(frame, pt1, pt2, (0, 0, 0), 8, cv2.LINE_AA)

    # Colored line pass
    for a, b in SKELETON:
        if not valid(lm, a, w, h) or not valid(lm, b, w, h):
            continue
        pt1 = (int(lm[a].x * w), int(lm[a].y * h))
        pt2 = (int(lm[b].x * w), int(lm[b].y * h))
        cv2.line(frame, pt1, pt2, colors["line"], 4, cv2.LINE_AA)

    # Joint dots
    for idx in MAJOR_JOINTS:
        if not valid(lm, idx, w, h):
            continue
        pt = (int(lm[idx].x * w), int(lm[idx].y * h))
        cv2.circle(frame, pt, 8, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(frame, pt, 6, colors["joint"], -1, cv2.LINE_AA)

    # Hip center
    if valid(lm, 23, w, h) and valid(lm, 24, w, h):
        hx = int((lm[23].x + lm[24].x) / 2 * w)
        hy = int((lm[23].y + lm[24].y) / 2 * h)
        cv2.circle(frame, (hx, hy), 11, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(frame, (hx, hy), 9, colors["hip"], -1, cv2.LINE_AA)


def draw_ui_overlay(frame, fps, num_people, confidence):
    """Draw a simple status panel on the right side."""
    h, w = frame.shape[:2]
    panel_w = 220
    overlay = frame.copy()
    cv2.rectangle(overlay, (w - panel_w, 0), (w, h), (13, 17, 23), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

    x = w - panel_w + 15
    font = cv2.FONT_HERSHEY_SIMPLEX

    items = [
        ("MONITOR", None, 0.6, (200, 200, 200), 30),
        (f"Status: Active", None, 0.45, (63, 185, 80), 60),
        (f"FPS: {fps}", None, 0.45, (200, 200, 200), 90),
        (f"People: {num_people}", None, 0.45, (200, 200, 200), 115),
        (f"Confidence: {confidence:.0%}", None, 0.45, (200, 200, 200), 140),
    ]

    for text, _, scale, color, y_off in items:
        cv2.putText(frame, text, (x, y_off), font, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (x, y_off), font, scale, color, 1, cv2.LINE_AA)


def main():
    print(f"Video: {VIDEO}")
    assert VIDEO.exists(), f"Video not found: {VIDEO}"

    # Initialize MediaPipe
    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(ROOT / "scripts" / "pose_landmarker_heavy.task")
            if (ROOT / "scripts" / "pose_landmarker_heavy.task").exists()
            else None,
        ),
        running_mode=VisionRunningMode.VIDEO,
        num_poses=5,
        min_pose_detection_confidence=0.6,
        min_pose_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    # Download heavy model if not cached
    model_path = ROOT / "scripts" / "pose_landmarker_heavy.task"
    if not model_path.exists():
        print("Downloading pose_landmarker_heavy model...")
        import urllib.request
        url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
        urllib.request.urlretrieve(url, str(model_path))
        print(f"Downloaded to {model_path}")

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=VisionRunningMode.VIDEO,
        num_poses=5,
        min_pose_detection_confidence=0.6,
        min_pose_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    landmarker = PoseLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(str(VIDEO))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Source: {total_frames} frames @ {src_fps:.1f} fps")

    # Sample ~8 seconds at 5fps from the video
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
            # Convert for MediaPipe
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))

            result = landmarker.detect_for_video(mp_image, ts_ms)

            # Filter low-visibility poses
            good_poses = []
            for lm in result.pose_landmarks:
                avg_vis = sum(p.visibility for p in lm) / len(lm)
                if avg_vis > 0.5:
                    good_poses.append(lm)

            # Draw skeletons
            for i, lm in enumerate(good_poses):
                draw_skeleton(frame, lm, i)

            avg_conf = 0
            if good_poses:
                avg_conf = sum(
                    sum(p.visibility for p in lm) / len(lm) for lm in good_poses
                ) / len(good_poses)

            draw_ui_overlay(frame, target_fps, len(good_poses), avg_conf)

            out_path = f"{tmpdir}/frame_{frames_written:04d}.png"
            cv2.imwrite(out_path, frame)
            frames_written += 1

            if frames_written % 20 == 0:
                print(f"  {frames_written}/{max_output_frames} frames (people={len(good_poses)})")

        frame_idx += 1

    cap.release()
    landmarker.close()
    print(f"Processed {frames_written} frames")

    # Convert to GIF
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
