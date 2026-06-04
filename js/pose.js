/**
 * Pose monitoring module using MediaPipe Tasks Vision (PoseLandmarker).
 * - 33 body landmarks per person (nose, shoulders, hips, knees, ankles, etc.)
 * - Multi-person skeleton visualization with distinct colors
 * - 1€ Filter temporal smoothing per landmark
 * - Stable person ID tracking with velocity prediction
 * - Anomaly detection: fall, inactivity, zone departure (per person)
 */
import { OneEuroFilter } from './filters.js';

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

/* Joints used for multi-joint matching */
const MATCH_JOINTS = [
  LM.NOSE, LM.L_SHOULDER, LM.R_SHOULDER,
  LM.L_HIP, LM.R_HIP, LM.L_ANKLE, LM.R_ANKLE,
];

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

/* ── Per-person colors (skeleton line, joint, hip center) ── */
const PERSON_COLORS = [
  { line: '#3fb950', joint: '#58a6ff', hip: '#f87166', label: '#3fb950' },
  { line: '#d2a8ff', joint: '#ffa657', hip: '#ff6496', label: '#d2a8ff' },
  { line: '#ffd54f', joint: '#ff8a65', hip: '#81d4fa', label: '#ffd54f' },
  { line: '#4dd0e1', joint: '#ba68c8', hip: '#ffb74d', label: '#4dd0e1' },
  { line: '#ff8a80', joint: '#81c784', hip: '#90a4ae', label: '#ff8a80' },
];

export class PoseMonitor {
  /**
   * @param {object} callbacks
   * @param {(tracked: Array<{id, landmarks}>, results: object) => void} callbacks.onFrame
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
    this._lastVideoTime = -1;
    this.status = 'idle';
    this.fps = 0;
    this.confidence = 0;
    this.numPeople = 0;

    // Person tracking with stable IDs
    this._nextPersonId = 1;
    this._trackedPersons = new Map();
    this._maxMatchDist = 0.20; // normalized — max combined distance for matching
    this._staleTimeoutMs = 1500; // remove person after 1.5s unseen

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
            'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task',
          delegate: 'GPU',
        },
        runningMode: 'VIDEO',
        numPoses: 5,
        minPoseDetectionConfidence: 0.6,
        minPosePresenceConfidence: 0.6,
        minTrackingConfidence: 0.6,
      });
    } catch {
      this._poseLandmarker = await PoseLandmarkerCls.createFromOptions(filesetResolver, {
        baseOptions: {
          modelAssetPath:
            'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task',
          delegate: 'CPU',
        },
        runningMode: 'VIDEO',
        numPoses: 5,
        minPoseDetectionConfidence: 0.6,
        minPosePresenceConfidence: 0.6,
        minTrackingConfidence: 0.6,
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
    this._lastVideoTime = -1;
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
    this._lastVideoTime = -1;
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

  /* ── Person Tracking ── */

  _resetState() {
    this._trackedPersons = new Map();
    this._nextPersonId = 1;
  }

  /** Create a fresh person record with filters and anomaly state */
  _createPersonRecord() {
    return {
      hipX: 0, hipY: 0,
      velX: 0, velY: 0,
      landmarks: null,
      lastSeen: 0,
      filters: Array.from({ length: 33 }, () => ({
        x: new OneEuroFilter(30, 1.0, 0.007, 1.0),
        y: new OneEuroFilter(30, 1.0, 0.007, 1.0),
      })),
      anomaly: {
        baselineHeight: null, heightSamples: [],
        prevLandmarks: null, inactiveStart: null, fallCooldown: 0,
        wasInsideZone: true,
        movementWindow: [],
      },
    };
  }

  /** Compute hip center (normalized coords) */
  _hipCenter(lm) {
    return {
      x: (lm[LM.L_HIP].x + lm[LM.R_HIP].x) / 2,
      y: (lm[LM.L_HIP].y + lm[LM.R_HIP].y) / 2,
    };
  }

  /** Apply per-landmark 1€ filtering. Returns smoothed landmark array. */
  _smoothLandmarks(person, raw, now) {
    const ts = now / 1000;
    return raw.map((lm, i) => {
      const f = person.filters[i];
      return {
        x: f.x.filter(lm.x, ts),
        y: f.y.filter(lm.y, ts),
        z: lm.z,
        visibility: lm.visibility,
      };
    });
  }

  /** Weighted multi-joint distance between a detection and a tracked person. */
  _personDistance(detLandmarks, person) {
    if (!person.landmarks) {
      const dHip = this._hipCenter(detLandmarks);
      const dx = dHip.x - person.hipX;
      const dy = dHip.y - person.hipY;
      return Math.sqrt(dx * dx + dy * dy);
    }

    let totalDist = 0;
    let totalWeight = 0;

    for (const j of MATCH_JOINTS) {
      const det = detLandmarks[j];
      const trk = person.landmarks[j];
      const vis = Math.min(det.visibility || 0, trk.visibility || 0);
      if (vis < 0.3) continue;

      const dx = det.x - trk.x;
      const dy = det.y - trk.y;
      totalDist += vis * Math.sqrt(dx * dx + dy * dy);
      totalWeight += vis;
    }

    return totalWeight > 0 ? totalDist / totalWeight : Infinity;
  }

  /**
   * Match current detections to tracked persons.
   * Uses multi-joint distance + velocity prediction with greedy assignment.
   * Returns array of { id, landmarks } (smoothed).
   */
  _matchPersons(allLandmarks, now) {
    const detections = allLandmarks.map(lm => ({ lm, hip: this._hipCenter(lm) }));
    const matched = new Array(detections.length).fill(null);
    const usedIds = new Set();

    // Build distance pairs with velocity-predicted positions
    const pairs = [];
    for (let di = 0; di < detections.length; di++) {
      for (const [pid, person] of this._trackedPersons) {
        // Multi-joint distance (primary)
        const jointDist = this._personDistance(detections[di].lm, person);

        // Velocity-predicted hip distance (secondary)
        const predX = person.hipX + person.velX;
        const predY = person.hipY + person.velY;
        const dx = detections[di].hip.x - predX;
        const dy = detections[di].hip.y - predY;
        const predDist = Math.sqrt(dx * dx + dy * dy);

        const dist = jointDist * 0.7 + predDist * 0.3;

        if (dist < this._maxMatchDist) {
          pairs.push([di, pid, dist]);
        }
      }
    }

    // Greedy: sort by distance, assign closest pairs first
    pairs.sort((a, b) => a[2] - b[2]);
    for (const [di, pid] of pairs) {
      if (matched[di] !== null || usedIds.has(pid)) continue;
      matched[di] = pid;
      usedIds.add(pid);
    }

    // Update matched and create new persons for unmatched detections
    const result = [];
    for (let di = 0; di < detections.length; di++) {
      let pid = matched[di];
      if (pid === null) {
        pid = this._nextPersonId++;
        this._trackedPersons.set(pid, this._createPersonRecord());
      }

      const person = this._trackedPersons.get(pid);

      // Reset filters if person was occluded for > 500ms
      const timeSinceLastSeen = now - person.lastSeen;
      if (person.lastSeen > 0 && timeSinceLastSeen > 500) {
        for (const f of person.filters) {
          f.x.reset();
          f.y.reset();
        }
      }

      // Smooth landmarks
      const smoothed = this._smoothLandmarks(person, detections[di].lm, now);
      const smoothedHip = this._hipCenter(smoothed);

      // Update velocity before storing new position
      const prevHipX = person.hipX;
      const prevHipY = person.hipY;
      person.velX = smoothedHip.x - prevHipX;
      person.velY = smoothedHip.y - prevHipY;

      person.hipX = smoothedHip.x;
      person.hipY = smoothedHip.y;
      person.landmarks = smoothed;
      person.lastSeen = now;
      result.push({ id: pid, landmarks: smoothed });
    }

    // Remove stale persons not seen recently
    for (const [pid, person] of this._trackedPersons) {
      if (!usedIds.has(pid) && !result.some(r => r.id === pid)) {
        if (now - person.lastSeen > this._staleTimeoutMs) {
          this._trackedPersons.delete(pid);
        }
      }
    }

    return result;
  }

  /* ── Frame Processing ── */

  _processFrame() {
    if (!this._active) return;

    if (this._video.readyState >= 2 && this._video.currentTime !== this._lastVideoTime) {
      this._lastVideoTime = this._video.currentTime;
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
      this.numPeople = 0;
      this._onFrame(null, results);
      return;
    }

    // Filter out low-confidence poses (average visibility < 0.6)
    const allLandmarks = results.landmarks.filter(lm => this._avgVisibility(lm) > 0.6);
    this.numPeople = allLandmarks.length;

    if (allLandmarks.length === 0) {
      this.confidence = 0;
      this._onFrame(null, results);
      return;
    }

    // Average confidence across all detected people
    let totalConf = 0;
    for (const lm of allLandmarks) totalConf += this._avgVisibility(lm);
    this.confidence = totalConf / allLandmarks.length;

    // Match detections to tracked persons (stable IDs + smoothing)
    const tracked = this._matchPersons(allLandmarks, now);

    // Per-person anomaly detection using stable IDs
    for (const { id, landmarks } of tracked) {
      const person = this._trackedPersons.get(id);
      const ps = person.anomaly;
      const label = tracked.length > 1 ? `Person ${id}: ` : '';

      this._detectFall(landmarks, now, ps, label);
      this._detectInactivity(landmarks, now, ps, label);
      this._detectZoneDeparture(landmarks, ps, label);

      ps.prevLandmarks = landmarks;
    }

    this._onFrame(tracked, results);
  }

  _avgVisibility(lm) {
    let sum = 0;
    for (const p of lm) sum += (p.visibility || 0);
    return sum / lm.length;
  }

  /* ── Fall Detection (per person) ── */
  _detectFall(lm, now, ps, label) {
    if (!this.fallEnabled) return;
    if (now < ps.fallCooldown) return;

    const nose = lm[LM.NOSE];
    const lAnkle = lm[LM.L_ANKLE];
    const rAnkle = lm[LM.R_ANKLE];
    const lKnee = lm[LM.L_KNEE];
    const rKnee = lm[LM.R_KNEE];

    const ankleY = (lAnkle.y + rAnkle.y) / 2;
    const kneeY = (lKnee.y + rKnee.y) / 2;
    const bodyHeight = Math.abs(ankleY - nose.y);

    // Build baseline from first 60 frames (~2s)
    if (ps.heightSamples.length < 60) {
      ps.heightSamples.push(bodyHeight);
      if (ps.heightSamples.length === 60) {
        ps.heightSamples.sort((a, b) => a - b);
        ps.baselineHeight = ps.heightSamples[Math.floor(60 * 0.75)];
      }
      return;
    }

    const heightRatio = bodyHeight / ps.baselineHeight;
    const noseBelow = nose.y > kneeY;

    if (heightRatio < 0.6 || noseBelow) {
      this._onAlert('fall', `${label}転倒検知 (体高比: ${(heightRatio * 100).toFixed(0)}%)`);
      ps.fallCooldown = now + 5000;
    }
  }

  /* ── Inactivity Detection (per person, windowed average) ── */
  _detectInactivity(lm, now, ps, label) {
    if (!this.inactivityEnabled) return;
    if (!ps.prevLandmarks) return;

    const keys = [LM.NOSE, LM.L_SHOULDER, LM.R_SHOULDER, LM.L_HIP, LM.R_HIP];
    let totalMove = 0;
    for (const k of keys) {
      const dx = lm[k].x - ps.prevLandmarks[k].x;
      const dy = lm[k].y - ps.prevLandmarks[k].y;
      totalMove += Math.sqrt(dx * dx + dy * dy);
    }

    // Windowed average movement (15 frames ≈ 0.5s)
    ps.movementWindow.push(totalMove);
    if (ps.movementWindow.length > 15) {
      ps.movementWindow.shift();
    }

    const avgMove = ps.movementWindow.reduce((a, b) => a + b, 0)
                    / ps.movementWindow.length;

    // Lower threshold since smoothed landmarks have much less jitter
    const threshold = 0.002;
    if (avgMove < threshold) {
      if (!ps.inactiveStart) ps.inactiveStart = now;
      const elapsed = (now - ps.inactiveStart) / 1000;
      if (elapsed >= this.inactivitySeconds) {
        this._onAlert('inactivity', `${label}${Math.floor(elapsed)}秒間動きなし`);
        ps.inactiveStart = now;
      }
    } else {
      ps.inactiveStart = null;
    }
  }

  /* ── Zone Departure Detection (transition-based, per person) ── */
  _detectZoneDeparture(lm, ps, label) {
    if (!this.zoneEnabled) return;

    const hipX = (lm[LM.L_HIP].x + lm[LM.R_HIP].x) / 2;
    const hipY = (lm[LM.L_HIP].y + lm[LM.R_HIP].y) / 2;

    const z = this.safeZone;
    const inside = hipX >= z.x && hipX <= z.x + z.w &&
                   hipY >= z.y && hipY <= z.y + z.h;

    if (!inside && ps.wasInsideZone) {
      this._onAlert('zone', `${label}エリア外に出ました`);
    }
    ps.wasInsideZone = inside;
  }

  /* ── Skeleton Drawing (per person with distinct colors, confidence-weighted) ── */
  drawSkeleton(ctx, lm, w, h, personIdx = 0) {
    const colors = PERSON_COLORS[personIdx % PERSON_COLORS.length];

    // Filter out landmarks with low visibility or clearly invalid positions
    const valid = (p) => p.x > 0.01 && p.x < 0.99 && p.y > 0.01 && p.y < 0.99 && (p.visibility || 0) > 0.5;

    // Dark outline pass (for contrast against bright backgrounds)
    ctx.save();
    ctx.lineCap = 'round';
    for (const [a, b] of SKELETON) {
      const pa = lm[a], pb = lm[b];
      if (!valid(pa) || !valid(pb)) continue;
      const vis = Math.max(0.3, Math.min(pa.visibility || 0, pb.visibility || 0));
      ctx.strokeStyle = `rgba(0, 0, 0, ${0.6 * vis})`;
      ctx.lineWidth = 8;
      ctx.beginPath();
      ctx.moveTo(pa.x * w, pa.y * h);
      ctx.lineTo(pb.x * w, pb.y * h);
      ctx.stroke();
    }
    ctx.restore();

    // Colored line pass with glow
    ctx.save();
    ctx.shadowColor = colors.line;
    ctx.shadowBlur = 8;
    ctx.strokeStyle = colors.line;
    ctx.lineWidth = 4;
    ctx.lineCap = 'round';
    for (const [a, b] of SKELETON) {
      const pa = lm[a], pb = lm[b];
      if (!valid(pa) || !valid(pb)) continue;
      const vis = Math.max(0.3, Math.min(pa.visibility || 0, pb.visibility || 0));
      ctx.globalAlpha = vis;
      ctx.beginPath();
      ctx.moveTo(pa.x * w, pa.y * h);
      ctx.lineTo(pb.x * w, pb.y * h);
      ctx.stroke();
    }
    ctx.globalAlpha = 1.0;
    ctx.restore();

    // Joints with dark outline, confidence-weighted opacity
    const MAJOR_JOINTS = [
      LM.NOSE, LM.L_SHOULDER, LM.R_SHOULDER,
      LM.L_ELBOW, LM.R_ELBOW, LM.L_WRIST, LM.R_WRIST,
      LM.L_HIP, LM.R_HIP,
      LM.L_KNEE, LM.R_KNEE, LM.L_ANKLE, LM.R_ANKLE,
    ];
    for (const i of MAJOR_JOINTS) {
      const p = lm[i];
      if (!valid(p)) continue;
      const vis = Math.max(0.3, p.visibility || 0);
      ctx.fillStyle = `rgba(0, 0, 0, ${0.5 * vis})`;
      ctx.beginPath();
      ctx.arc(p.x * w, p.y * h, 8, 0, Math.PI * 2);
      ctx.fill();
      ctx.globalAlpha = vis;
      ctx.fillStyle = colors.joint;
      ctx.beginPath();
      ctx.arc(p.x * w, p.y * h, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.globalAlpha = 1.0;
    }

    // Hip center (for zone tracking)
    const hipX = (lm[LM.L_HIP].x + lm[LM.R_HIP].x) / 2;
    const hipY = (lm[LM.L_HIP].y + lm[LM.R_HIP].y) / 2;
    ctx.fillStyle = 'rgba(0, 0, 0, 0.5)';
    ctx.beginPath();
    ctx.arc(hipX * w, hipY * h, 11, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = colors.hip;
    ctx.beginPath();
    ctx.arc(hipX * w, hipY * h, 9, 0, Math.PI * 2);
    ctx.fill();

    // Person label (personIdx is now a stable person ID)
    if (this.numPeople > 1) {
      ctx.font = 'bold 16px sans-serif';
      ctx.fillStyle = colors.label;
      ctx.strokeStyle = '#0d1117';
      ctx.lineWidth = 3;
      ctx.strokeText(`P${personIdx}`, hipX * w + 14, hipY * h - 6);
      ctx.fillText(`P${personIdx}`, hipX * w + 14, hipY * h - 6);
    }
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
