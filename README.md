# Tracking

Real-time tracking & visualization tools running entirely in the browser.

## Features

### Face Tracking + Gaze Heatmap

MediaPipe FaceLandmarker (478 landmarks) to estimate gaze direction from iris position and head pose. Gaze points are rendered as a real-time heatmap overlay with timelapse playback.

![Face Tracking Demo](assets/demo-face.gif)

### Gaze Tracking (WebGazer)

WebGazer.js-based eye tracking with 5-point click calibration. Uses 1€ Filter for adaptive smoothing and outlier rejection. Implicit learning from every click improves accuracy over time.

![Gaze Tracking Demo](assets/demo-gaze.gif)

### Mouse Tracking + Heatmap

Records mouse movement and visualizes attention patterns as a heatmap. Same heatmap engine as face tracking.

### Child Safety Monitor (Multi-Person)

MediaPipe PoseLandmarker with **multi-person tracking** (up to 5 people). Each person gets a distinct color skeleton overlay. Includes anomaly detection:

- **Fall Detection** -- body height collapse or nose below knees
- **Inactivity Alert** -- configurable timeout (5-120s)
- **Zone Departure** -- drag-to-set safe zone with visual boundary

![Child Monitor Demo](assets/demo-monitor.gif)

## Tech Stack

- **MediaPipe Tasks Vision** `@0.10.3` (FaceLandmarker / PoseLandmarker)
- **WebGazer.js** -- browser-based eye tracking via webcam
- Vanilla JS / CSS -- no frameworks, no build step
- Canvas 2D heatmap with gaussian blur + color palette
- Web Audio API for alert sounds
- GPU delegate with CPU fallback

## Usage

Serve the directory with any static HTTP server:

```bash
python3 -m http.server 8080
```

Then open `http://localhost:8080` in a browser.

- **Face Tracking**: requires webcam permission (or use demo video)
- **Gaze Tracking**: requires webcam, includes 5-point calibration
- **Mouse Tracking**: works immediately
- **Child Monitor**: use Camera (webcam) or Demo (sample video)

## File Structure

```
├── index.html            # Landing page
├── monitor.html          # Child safety monitor page
├── css/style.css         # Shared styles
├── js/
│   ├── app.js            # Main app (face/mouse mode)
│   ├── face.js           # FaceLandmarker + gaze estimation
│   ├── gaze.js           # WebGazer eye tracking + calibration
│   ├── mouse.js          # Mouse tracker
│   ├── heatmap.js        # Canvas heatmap engine
│   ├── pose.js           # PoseLandmarker + anomaly detection
│   └── monitor-app.js    # Monitor UI controller
├── assets/
│   ├── sample-child.mp4  # Pose demo video
│   └── sample-face.mp4   # Face demo video
└── test.html             # Face tracking test page
```

## License

MIT
