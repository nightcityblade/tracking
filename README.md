# Browser Attention Lab

**Privacy-first gaze & mouse heatmaps that run entirely in your browser.**

Visualize *where people pay attention* on a page — using webcam-based gaze tracking, face landmarks, and mouse movement — with **no backend, no build step, and no framework**.

[**▶ Live Demo**](https://rsasaki0109.github.io/tracking/) · [Source](https://github.com/rsasaki0109/tracking) · MIT

![Face Tracking Demo](assets/demo-face.gif)

## Why this exists

Most attention-tracking tools require external services, native apps, paid analytics, or dedicated eye-tracking hardware.

Browser Attention Lab is a lightweight, open-source alternative for:

- UX prototype reviews
- HCI / human-computer-interaction experiments
- Webcam tracking demos
- Learning MediaPipe, WebGazer, and Canvas heatmaps
- Privacy-sensitive experiments where video should stay local

It's intentionally written as **readable vanilla JS** so you can copy a piece (the heatmap engine, the calibration UX, the gaze heuristic) into your own prototype.

## Features

| Mode | What it does | Best for |
|---|---|---|
| **Face Gaze Heatmap** | Estimates gaze direction from MediaPipe FaceLandmarker (478 landmarks) iris position + head pose, with optional per-user 9-point calibration | quick demos → calibrate for accuracy |
| **Calibrated Gaze Tracking** | WebGazer.js + 5-point click calibration + 1€ Filter smoothing | more interactive gaze experiments |
| **Mouse Heatmap** | Records mouse movement and renders attention heatmaps | UX prototype analysis |
| **Multi-person Pose Monitor** *(bonus)* | PoseLandmarker skeletons, stable IDs, safe-zones, inactivity/fall heuristics | browser CV demo / safety-zone prototype |

## Privacy

This app is designed to run **client-side** in the browser.

- No application server is required.
- Webcam frames are processed locally by the browser.
- It runs from static hosting such as GitHub Pages.
- Third-party model/library assets (MediaPipe, WebGazer) may be downloaded by the browser depending on your configuration.

## Browser and device compatibility

The project does not include an automated browser/device test matrix yet, so the table below documents compatibility from the current implementation and demo assets rather than claiming exhaustive manual verification.

| Mode | Chrome / Edge | Firefox | Safari | Desktop | Mobile / tablet | Camera or pointer input | GPU / CPU delegate |
|---|---|---|---|---|---|---|---|
| **Face Gaze Heatmap** | Expected on modern Chromium browsers with ES modules, `getUserMedia`, and MediaPipe Tasks Vision support | Expected when MediaPipe Tasks Vision and camera APIs are available | Expected when MediaPipe Tasks Vision and camera APIs are available | Designed for desktop/laptop webcams | May run on capable mobile browsers; accuracy and performance can vary with camera placement and device speed | Webcam permission, or the bundled demo video | Tries MediaPipe `GPU` first, then falls back to `CPU` |
| **Calibrated Gaze Tracking** | Expected when WebGazer.js can load and access a webcam | Expected when WebGazer.js can load and access a webcam | Expected when WebGazer.js can load and access a webcam | Best suited to desktop/laptop browsers with a stable front-facing webcam | Not ideal for mobile because WebGazer accuracy depends on stable camera/screen geometry | Webcam permission + calibration clicks | WebGazer handles its own browser-side processing; no project-level GPU/CPU delegate switch |
| **Mouse Heatmap** | Expected | Expected | Expected | Supported for mouse-based UX review | Supports touch movement sampling for touchscreens | Mouse, trackpad, or touch input; no webcam needed | Not applicable |
| **Multi-person Pose Monitor** | Expected on modern Chromium browsers with ES modules, `getUserMedia`, and MediaPipe Tasks Vision support | Expected when MediaPipe Tasks Vision and camera APIs are available | Expected when MediaPipe Tasks Vision and camera APIs are available | Designed for desktop/laptop webcams or demo video playback | May run on capable mobile browsers; heavier pose model can be performance-sensitive | Webcam permission, or the bundled demo video | Tries MediaPipe `GPU` first, then falls back to `CPU` |

For webcam modes, browser privacy rules usually require HTTPS or `localhost` before camera permission is available.

## Limitations

This is an **experimental** browser-based tracking toolkit.

- Gaze estimation is **approximate** and is *not* a replacement for dedicated eye-tracking hardware.
- The child-safety / fall-detection features are **prototypes**, not certified safety or medical systems.
- Results vary by lighting, camera position, glasses, browser, and device performance.

## Run locally

Serve the directory with any static HTTP server:

```bash
python3 -m http.server 8080
```

Then open `http://localhost:8080`.

- **Face Tracking** — webcam permission, or use the bundled demo video
- **Gaze Tracking** — webcam + 5-point calibration
- **Mouse Tracking** — works immediately, no permission
- **Pose Monitor** — Camera (webcam) or Demo (sample video)

## Tech stack

- **MediaPipe Tasks Vision** `@0.10.3` — FaceLandmarker / PoseLandmarker
- **WebGazer.js** — browser-based eye tracking via webcam
- Vanilla JS / CSS — no frameworks, no build step
- Canvas 2D heatmap with gaussian blur + color palette
- 1€ Filter for adaptive smoothing & outlier rejection
- Web Audio API for alert sounds
- GPU delegate with CPU fallback

## File structure

```
├── index.html            # Landing + face/gaze/mouse demo
├── monitor.html          # Multi-person pose monitor
├── css/style.css         # Shared styles
├── js/
│   ├── app.js            # Main app (face/mouse/gaze)
│   ├── face.js           # FaceLandmarker + gaze estimation
│   ├── gaze.js           # WebGazer eye tracking + calibration
│   ├── mouse.js          # Mouse tracker
│   ├── filters.js        # 1€ Filter smoothing
│   ├── heatmap.js        # Canvas heatmap engine
│   ├── pose.js           # PoseLandmarker + anomaly detection
│   └── monitor-app.js    # Monitor UI controller
└── assets/               # Demo videos + GIFs
```

## License

MIT — see [LICENSE](LICENSE).
