/**
 * Face tracking module using MediaPipe Tasks Vision (FaceLandmarker).
 * - 478 face landmarks including iris
 * - Gaze estimation from iris + head pose
 * - 1€ Filter smoothing
 */
import { OneEuroFilter } from './filters.js';

let FaceLandmarkerCls, FilesetResolverCls;

export class FaceTracker {
  /**
   * @param {(x: number, y: number) => void} onGaze
   * @param {HTMLCanvasElement} meshCanvas
   */
  constructor(onGaze, meshCanvas) {
    this._onGaze = onGaze;
    this._meshCanvas = meshCanvas;
    this._meshCtx = meshCanvas.getContext('2d');
    this._active = false;
    this._ready = false;
    this._video = null;
    this._stream = null;
    this._faceLandmarker = null;
    this._animId = null;
    this.pointCount = 0;
    this.status = 'idle';

    this._filterX = new OneEuroFilter(30, 1.5, 0.004, 1.0);
    this._filterY = new OneEuroFilter(30, 1.5, 0.004, 1.0);

    this._gazeScaleX = 3.0;
    this._gazeScaleY = 1.2;
    this._headScaleX = 1.8;
    this._headScaleY = 3.0;

    // Eye-openness ratio below this is treated as a blink: skip gaze update
    // so closed-eye frames don't inject garbage points into the heatmap.
    this._eyeOpenThreshold = 0.12;
    // Last processed video frame time — avoids re-running inference on a frame
    // we already analysed (camera ~30fps vs rAF up to 60fps).
    this._lastVideoTime = -1;
  }

  async load() {
    if (this._ready) return;
    this.status = 'loading';

    const vision = await import(
      'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/vision_bundle.mjs'
    );
    FaceLandmarkerCls = vision.FaceLandmarker;
    FilesetResolverCls = vision.FilesetResolver;

    const filesetResolver = await FilesetResolverCls.forVisionTasks(
      'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/wasm'
    );

    // Try GPU first, fall back to CPU
    try {
      this._faceLandmarker = await FaceLandmarkerCls.createFromOptions(filesetResolver, {
        baseOptions: {
          modelAssetPath:
            'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
          delegate: 'GPU',
        },
        runningMode: 'VIDEO',
        numFaces: 1,
      });
    } catch {
      this._faceLandmarker = await FaceLandmarkerCls.createFromOptions(filesetResolver, {
        baseOptions: {
          modelAssetPath:
            'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
          delegate: 'CPU',
        },
        runningMode: 'VIDEO',
        numFaces: 1,
      });
    }

    this._ready = true;
    this.status = 'idle';
  }

  async start() {
    if (!this._ready) await this.load();
    this._active = true;
    this.pointCount = 0;
    this.status = 'tracking';

    this._filterX = new OneEuroFilter(30, 1.5, 0.004, 1.0);
    this._filterY = new OneEuroFilter(30, 1.5, 0.004, 1.0);

    this._video = document.createElement('video');
    this._video.setAttribute('playsinline', '');
    this._video.style.display = 'none';
    document.body.appendChild(this._video);

    this._stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480, facingMode: 'user' },
    });

    this._video.srcObject = this._stream;
    await this._video.play();

    this._lastTimestamp = -1;
    this._lastVideoTime = -1;
    this._processFrame();
  }

  /** Start with a video URL instead of camera */
  async startWithVideo(videoUrl) {
    if (!this._ready) await this.load();
    this._active = true;
    this.pointCount = 0;
    this.status = 'tracking';

    this._filterX = new OneEuroFilter(30, 1.5, 0.004, 1.0);
    this._filterY = new OneEuroFilter(30, 1.5, 0.004, 1.0);

    this._video = document.createElement('video');
    this._video.setAttribute('playsinline', '');
    this._video.muted = true;
    this._video.loop = true;
    this._video.style.display = 'none';
    document.body.appendChild(this._video);

    this._video.src = videoUrl;
    await this._video.play();

    this._lastTimestamp = -1;
    this._lastVideoTime = -1;
    this._processFrame();
  }

  _processFrame() {
    if (!this._active) return;

    // Only run inference when the video has actually advanced to a new frame.
    // The wall-clock timestamp still feeds MediaPipe (it requires a monotonic
    // increasing value), but the currentTime guard skips duplicate frames.
    if (this._video.readyState >= 2 && this._video.currentTime !== this._lastVideoTime) {
      this._lastVideoTime = this._video.currentTime;
      const now = performance.now();
      if (now > this._lastTimestamp) {
        try {
          const results = this._faceLandmarker.detectForVideo(this._video, now);
          this._onResults(results);
        } catch {
          // Ignore transient detection errors
        }
        this._lastTimestamp = now;
      }
    }

    this._animId = requestAnimationFrame(() => this._processFrame());
  }

  stop() {
    this._active = false;
    this.status = 'idle';

    if (this._animId) {
      cancelAnimationFrame(this._animId);
      this._animId = null;
    }
    if (this._stream) {
      this._stream.getTracks().forEach(t => t.stop());
      this._stream = null;
    }
    if (this._video) {
      this._video.remove();
      this._video = null;
    }

    this._meshCtx.clearRect(0, 0, this._meshCanvas.width, this._meshCanvas.height);
  }

  reset() {
    this.pointCount = 0;
  }

  _onResults(results) {
    if (!this._active) return;

    // Reassign the backing store only when the element size changes — setting
    // canvas.width/height every frame forces a full buffer reallocation and clear.
    const targetW = this._meshCanvas.clientWidth * 2;
    const targetH = this._meshCanvas.clientHeight * 2;
    if (this._meshCanvas.width !== targetW || this._meshCanvas.height !== targetH) {
      this._meshCanvas.width = targetW;
      this._meshCanvas.height = targetH;
    }
    const cw = this._meshCanvas.width;
    const ch = this._meshCanvas.height;
    const ctx = this._meshCtx;
    ctx.clearRect(0, 0, cw, ch);

    if (!results.faceLandmarks || results.faceLandmarks.length === 0) return;

    const landmarks = results.faceLandmarks[0];
    this._drawMesh(ctx, landmarks, cw, ch);

    const gaze = this._estimateGaze(landmarks);
    if (!gaze) return;

    const now = performance.now() / 1000;
    const fx = this._filterX.filter(gaze.x, now);
    const fy = this._filterY.filter(gaze.y, now);

    this.pointCount++;
    this._onGaze(fx, fy);
  }

  _estimateGaze(lm) {
    const leftIris  = lm[468];
    const rightIris = lm[473];
    if (!leftIris || !rightIris) return null;

    // Eye corners
    const LEI = lm[133], LEO = lm[33];
    const REI = lm[362], REO = lm[263];

    const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);

    // Iris X ratio within eye (clamped — an iris "outside" the corners is noise)
    const lw = LEO.x - LEI.x;
    const rw = REO.x - REI.x;
    const lRatioX = lw !== 0 ? clamp01((leftIris.x - LEI.x) / lw) : 0.5;
    const rRatioX = rw !== 0 ? clamp01((rightIris.x - REI.x) / rw) : 0.5;
    const irisX = ((lRatioX + rRatioX) / 2 - 0.5) * 2;

    // Iris Y ratio within eye
    const LET = lm[159], LEB = lm[145];
    const RET = lm[386], REB = lm[374];
    const lh = LEB.y - LET.y;
    const rh = REB.y - RET.y;
    const lRatioY = lh > 0 ? clamp01((leftIris.y - LET.y) / lh) : 0.5;
    const rRatioY = rh > 0 ? clamp01((rightIris.y - RET.y) / rh) : 0.5;
    const irisY = ((lRatioY + rRatioY) / 2 - 0.5) * 2;

    // Blink rejection: eye openness = vertical opening relative to eye width.
    // During a blink the lids collapse and the iris Y ratio becomes meaningless,
    // so we drop the frame instead of recording a spurious gaze point.
    const openL = Math.abs(lw) > 0 ? Math.abs(lh) / Math.abs(lw) : 1;
    const openR = Math.abs(rw) > 0 ? Math.abs(rh) / Math.abs(rw) : 1;
    if ((openL + openR) / 2 < this._eyeOpenThreshold) return null;

    // Head pose
    const nose = lm[1], chin = lm[152], forehead = lm[10];
    const lCheek = lm[234], rCheek = lm[454];

    const faceW = rCheek.x - lCheek.x;
    const headYaw = faceW > 0 ? ((nose.x - lCheek.x) / faceW - 0.5) * 2 : 0;

    const faceH = chin.y - forehead.y;
    const headPitch = faceH > 0 ? ((nose.y - forehead.y) / faceH - 0.62) * 2 : 0;

    const sw = window.innerWidth;
    const sh = window.innerHeight;

    const gazeX = sw / 2
      + (-irisX) * this._gazeScaleX * sw / 2
      + (-headYaw) * this._headScaleX * sw / 2;

    const gazeY = sh / 2
      + irisY * this._gazeScaleY * sh / 2
      + headPitch * this._headScaleY * sh / 2;

    return {
      x: Math.max(0, Math.min(sw, gazeX)),
      y: Math.max(0, Math.min(sh, gazeY)),
    };
  }

  _drawMesh(ctx, landmarks, w, h) {
    ctx.strokeStyle = 'rgba(88, 166, 255, 0.3)';
    ctx.lineWidth = 1;
    const FACE_OVAL = [
      10,338,297,332,284,251,389,356,454,323,361,288,
      397,365,379,378,400,377,152,148,176,149,150,136,
      172,58,132,93,234,127,162,21,54,103,67,109,10
    ];
    ctx.beginPath();
    for (let i = 0; i < FACE_OVAL.length; i++) {
      const p = landmarks[FACE_OVAL[i]];
      if (i === 0) ctx.moveTo(p.x * w, p.y * h);
      else ctx.lineTo(p.x * w, p.y * h);
    }
    ctx.stroke();

    ctx.strokeStyle = 'rgba(63, 185, 80, 0.7)';
    ctx.lineWidth = 1.5;
    const LEFT_EYE  = [33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246,33];
    const RIGHT_EYE = [263,249,390,373,374,380,381,382,362,398,384,385,386,387,388,466,263];
    for (const eye of [LEFT_EYE, RIGHT_EYE]) {
      ctx.beginPath();
      for (let i = 0; i < eye.length; i++) {
        const p = landmarks[eye[i]];
        if (i === 0) ctx.moveTo(p.x * w, p.y * h);
        else ctx.lineTo(p.x * w, p.y * h);
      }
      ctx.stroke();
    }

    ctx.fillStyle = 'rgba(210, 168, 255, 0.9)';
    for (const idx of [468, 473]) {
      const p = landmarks[idx];
      if (!p) continue;
      ctx.beginPath();
      ctx.arc(p.x * w, p.y * h, 4, 0, Math.PI * 2);
      ctx.fill();
    }

    // Dense point cloud — fillRect avoids a beginPath()/arc() per point, which
    // is ~468 path allocations every frame. Visually identical at this size.
    ctx.fillStyle = 'rgba(88, 166, 255, 0.15)';
    const n = Math.min(landmarks.length, 468);
    for (let i = 0; i < n; i++) {
      const p = landmarks[i];
      ctx.fillRect(p.x * w - 1, p.y * h - 1, 2, 2);
    }
  }
}
