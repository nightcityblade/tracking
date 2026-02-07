/**
 * Pose monitoring module using MediaPipe Tasks Vision (PoseLandmarker).
 * - 33 body landmarks (nose, shoulders, hips, knees, ankles, etc.)
 * - Skeleton visualization
 * - Anomaly detection: fall, inactivity, zone departure
 */

let PoseLandmarkerCls, FilesetResolverCls;

/* ── Landmark indices ── */
const LM = {
  NOSE: 0,
  L_SHOULDER: 11, R_SHOULDER: 12,
  L_ELBOW: 13, R_ELBOW: 14,
  L_WRIST: 15, R_WRIST: 16,
  L_HIP: 23, R_HIP: 24,
  L_KNEE: 25, R_KNEE: 26,
  L_ANKLE: 27, R_ANKLE: 28,
};

/* ── Skeleton connections for drawing ── */
const SKELETON = [
  // Torso
  [LM.L_SHOULDER, LM.R_SHOULDER],
  [LM.L_SHOULDER, LM.L_HIP],
  [LM.R_SHOULDER, LM.R_HIP],
  [LM.L_HIP, LM.R_HIP],
  // Left arm
  [LM.L_SHOULDER, LM.L_ELBOW],
  [LM.L_ELBOW, LM.L_WRIST],
  // Right arm
  [LM.R_SHOULDER, LM.R_ELBOW],
  [LM.R_ELBOW, LM.R_WRIST],
  // Left leg
  [LM.L_HIP, LM.L_KNEE],
  [LM.L_KNEE, LM.L_ANKLE],
  // Right leg
  [LM.R_HIP, LM.R_KNEE],
  [LM.R_KNEE, LM.R_ANKLE],
];

export class PoseMonitor {
  /**
   * @param {object} callbacks
   * @param {(landmarks: object[], ctx: CanvasRenderingContext2D) => void} callbacks.onFrame
   * @param {(type: string, detail: string) => void} callbacks.onAlert
   */
  constructor(callbacks) {
    this._onFrame = callbacks.onFrame || (() => {});
    this._onAlert = callbacks.onAlert || (() => {});
    this._active = false;
    this._ready = false;
    this._video = null;
    this._stream = null;
    this._poseLandmarker = null;
    this._animId = null;
    this._lastTimestamp = -1;
    this.status = 'idle';
    this.fps = 0;
    this.confidence = 0;

    // Anomaly detection state
    this._baselineHeight = null;    // body height when standing
    this._heightSamples = [];       // for computing baseline
    this._prevLandmarks = null;
    this._inactiveStart = null;     // timestamp when movement stopped
    this._fallCooldown = 0;         // prevent rapid re-alerts

    // Settings
    this.fallEnabled = true;
    this.inactivityEnabled = true;
    this.inactivitySeconds = 30;
    this.zoneEnabled = false;
    this.safeZone = { x: 0.1, y: 0.1, w: 0.8, h: 0.8 }; // normalized

    // FPS counter
    this._frameCount = 0;
    this._fpsTime = performance.now();
  }

  async load() {
    if (this._ready) return;
    this.status = 'loading';

    const vision = await import(
      'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/vision_bundle.mjs'
    );
    PoseLandmarkerCls = vision.PoseLandmarker;
    FilesetResolverCls = vision.FilesetResolver;

    const filesetResolver = await FilesetResolverCls.forVisionTasks(
      'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/wasm'
    );

    try {
      this._poseLandmarker = await PoseLandmarkerCls.createFromOptions(filesetResolver, {
        baseOptions: {
          modelAssetPath:
            'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
          delegate: 'GPU',
        },
        runningMode: 'VIDEO',
        numPoses: 1,
      });
    } catch {
      this._poseLandmarker = await PoseLandmarkerCls.createFromOptions(filesetResolver, {
        baseOptions: {
          modelAssetPath:
            'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
          delegate: 'CPU',
        },
        runningMode: 'VIDEO',
        numPoses: 1,
      });
    }

    this._ready = true;
    this.status = 'idle';
  }

  async start() {
    if (!this._ready) await this.load();
    this._active = true;
    this.status = 'monitoring';

    this._resetState();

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
    this._processFrame();
  }

  /** Start with a video URL instead of camera */
  async startWithVideo(videoUrl) {
    if (!this._ready) await this.load();
    this._active = true;
    this.status = 'monitoring';

    this._resetState();

    this._video = document.createElement('video');
    this._video.setAttribute('playsinline', '');
    this._video.muted = true;
    this._video.loop = true;
    this._video.style.display = 'none';
    document.body.appendChild(this._video);

    this._video.src = videoUrl;
    await this._video.play();

    this._lastTimestamp = -1;
    this._processFrame();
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
  }

  getVideo() {
    return this._video;
  }

  _resetState() {
    this._baselineHeight = null;
    this._heightSamples = [];
    this._prevLandmarks = null;
    this._inactiveStart = null;
    this._fallCooldown = 0;
  }

  _processFrame() {
    if (!this._active) return;

    if (this._video.readyState >= 2) {
      const now = performance.now();
      if (now > this._lastTimestamp) {
        try {
          const results = this._poseLandmarker.detectForVideo(this._video, now);
          this._handleResults(results, now);
        } catch {
          // Ignore transient errors
        }
        this._lastTimestamp = now;
      }

      // FPS
      this._frameCount++;
      const elapsed = performance.now() - this._fpsTime;
      if (elapsed > 500) {
        this.fps = Math.round(this._frameCount / (elapsed / 1000));
        this._frameCount = 0;
        this._fpsTime = performance.now();
      }
    }

    this._animId = requestAnimationFrame(() => this._processFrame());
  }

  _handleResults(results, now) {
    if (!results.landmarks || results.landmarks.length === 0) {
      this.confidence = 0;
      this._onFrame(null, null);
      return;
    }

    const lm = results.landmarks[0];
    this.confidence = this._avgVisibility(lm);

    // Anomaly detection
    this._detectFall(lm, now);
    this._detectInactivity(lm, now);
    this._detectZoneDeparture(lm);

    this._prevLandmarks = lm;
    this._onFrame(lm, results);
  }

  _avgVisibility(lm) {
    let sum = 0;
    for (const p of lm) sum += (p.visibility || 0);
    return sum / lm.length;
  }

  /* ── Fall Detection ── */
  _detectFall(lm, now) {
    if (!this.fallEnabled) return;
    if (now < this._fallCooldown) return;

    const nose = lm[LM.NOSE];
    const lAnkle = lm[LM.L_ANKLE];
    const rAnkle = lm[LM.R_ANKLE];
    const lKnee = lm[LM.L_KNEE];
    const rKnee = lm[LM.R_KNEE];

    const ankleY = (lAnkle.y + rAnkle.y) / 2;
    const kneeY = (lKnee.y + rKnee.y) / 2;
    const bodyHeight = Math.abs(ankleY - nose.y);

    // Build baseline from first 60 frames (~2s)
    if (this._heightSamples.length < 60) {
      this._heightSamples.push(bodyHeight);
      if (this._heightSamples.length === 60) {
        this._heightSamples.sort((a, b) => a - b);
        // Use 75th percentile as standing baseline
        this._baselineHeight = this._heightSamples[Math.floor(60 * 0.75)];
      }
      return;
    }

    // Check 1: Body height collapsed to <60% of baseline
    const heightRatio = bodyHeight / this._baselineHeight;
    // Check 2: Nose below knees (inverted body)
    const noseBelow = nose.y > kneeY;

    if (heightRatio < 0.6 || noseBelow) {
      this._onAlert('fall', `転倒検知 (体高比: ${(heightRatio * 100).toFixed(0)}%)`);
      this._fallCooldown = now + 5000; // 5s cooldown
    }
  }

  /* ── Inactivity Detection ── */
  _detectInactivity(lm, now) {
    if (!this.inactivityEnabled) return;
    if (!this._prevLandmarks) return;

    // Sum of movement across key landmarks
    const keys = [LM.NOSE, LM.L_SHOULDER, LM.R_SHOULDER, LM.L_HIP, LM.R_HIP];
    let totalMove = 0;
    for (const k of keys) {
      const dx = lm[k].x - this._prevLandmarks[k].x;
      const dy = lm[k].y - this._prevLandmarks[k].y;
      totalMove += Math.sqrt(dx * dx + dy * dy);
    }

    const threshold = 0.005; // normalized movement threshold per frame
    if (totalMove < threshold) {
      if (!this._inactiveStart) this._inactiveStart = now;
      const elapsed = (now - this._inactiveStart) / 1000;
      if (elapsed >= this.inactivitySeconds) {
        this._onAlert('inactivity', `${Math.floor(elapsed)}秒間動きなし`);
        this._inactiveStart = now; // reset to avoid spam
      }
    } else {
      this._inactiveStart = null;
    }
  }

  /* ── Zone Departure Detection ── */
  _detectZoneDeparture(lm) {
    if (!this.zoneEnabled) return;

    const hipX = (lm[LM.L_HIP].x + lm[LM.R_HIP].x) / 2;
    const hipY = (lm[LM.L_HIP].y + lm[LM.R_HIP].y) / 2;

    const z = this.safeZone;
    if (hipX < z.x || hipX > z.x + z.w || hipY < z.y || hipY > z.y + z.h) {
      this._onAlert('zone', 'エリア外に出ました');
    }
  }

  /* ── Skeleton Drawing ── */
  drawSkeleton(ctx, lm, w, h) {
    // Connections
    ctx.strokeStyle = 'rgba(63, 185, 80, 0.8)';
    ctx.lineWidth = 3;
    for (const [a, b] of SKELETON) {
      const pa = lm[a], pb = lm[b];
      if ((pa.visibility || 0) < 0.3 || (pb.visibility || 0) < 0.3) continue;
      ctx.beginPath();
      ctx.moveTo(pa.x * w, pa.y * h);
      ctx.lineTo(pb.x * w, pb.y * h);
      ctx.stroke();
    }

    // Joints
    ctx.fillStyle = 'rgba(88, 166, 255, 0.9)';
    for (let i = 0; i < 33; i++) {
      const p = lm[i];
      if ((p.visibility || 0) < 0.3) continue;
      ctx.beginPath();
      ctx.arc(p.x * w, p.y * h, 5, 0, Math.PI * 2);
      ctx.fill();
    }

    // Hip center (for zone tracking)
    const hipX = (lm[LM.L_HIP].x + lm[LM.R_HIP].x) / 2;
    const hipY = (lm[LM.L_HIP].y + lm[LM.R_HIP].y) / 2;
    ctx.fillStyle = 'rgba(248, 129, 102, 0.9)';
    ctx.beginPath();
    ctx.arc(hipX * w, hipY * h, 8, 0, Math.PI * 2);
    ctx.fill();
  }

  /* ── Safe Zone Drawing ── */
  drawSafeZone(ctx, w, h) {
    if (!this.zoneEnabled) return;
    const z = this.safeZone;
    ctx.strokeStyle = 'rgba(248, 129, 102, 0.6)';
    ctx.lineWidth = 2;
    ctx.setLineDash([8, 4]);
    ctx.strokeRect(z.x * w, z.y * h, z.w * w, z.h * h);
    ctx.setLineDash([]);

    ctx.fillStyle = 'rgba(248, 129, 102, 0.15)';
    ctx.fillRect(z.x * w, z.y * h, z.w * w, z.h * h);
  }
}
