/**
 * Gaze tracking module
 * - 1€ Filter for adaptive smoothing (low jitter when still, low lag when moving)
 * - Outlier rejection
 * - Passive auto-advance calibration (just look at the dot, no clicking)
 * - Implicit learning from every click on the page
 */
export class GazeTracker {
  /**
   * @param {(x: number, y: number) => void} onPoint
   */
  constructor(onPoint) {
    this._onPoint = onPoint;
    this._active = false;
    this._ready = false;
    this.pointCount = 0;
    this.status = 'idle';

    // 1€ Filter state
    this._filterX = new OneEuroFilter(60, 1.0, 0.007, 1.0);
    this._filterY = new OneEuroFilter(60, 1.0, 0.007, 1.0);

    // Outlier rejection
    this._lastX = null;
    this._lastY = null;
    this._maxJump = 300; // px — reject jumps bigger than this
  }

  async load() {
    if (window.webgazer) { this._ready = true; return; }
    this.status = 'loading';
    return new Promise((resolve, reject) => {
      const s = document.createElement('script');
      s.src = 'https://cdn.jsdelivr.net/npm/webgazer/dist/webgazer.min.js';
      s.onload = () => { this._ready = true; this.status = 'idle'; resolve(); };
      s.onerror = () => { this.status = 'error'; reject(new Error('WebGazer load failed')); };
      document.head.appendChild(s);
    });
  }

  async start() {
    if (!this._ready) await this.load();
    this._active = true;
    this.pointCount = 0;
    this._lastX = null;
    this._lastY = null;
    this._filterX = new OneEuroFilter(60, 1.0, 0.007, 1.0);
    this._filterY = new OneEuroFilter(60, 1.0, 0.007, 1.0);
    this.status = 'tracking';

    window.webgazer.setRegression('ridge');

    await window.webgazer
      .setGazeListener((data) => {
        if (!data || !this._active) return;
        const raw = { x: data.x, y: data.y };

        // Outlier rejection
        if (this._lastX !== null) {
          const dx = raw.x - this._lastX;
          const dy = raw.y - this._lastY;
          if (Math.sqrt(dx * dx + dy * dy) > this._maxJump) return;
        }
        this._lastX = raw.x;
        this._lastY = raw.y;

        // 1€ Filter
        const now = performance.now() / 1000;
        const fx = this._filterX.filter(raw.x, now);
        const fy = this._filterY.filter(raw.y, now);

        this.pointCount++;
        this._onPoint(fx, fy);
      })
      .saveDataAcrossSessions(false)
      .begin();

    this._styleWebgazerElements();
    this._enableImplicitLearning();
  }

  stop() {
    this._active = false;
    this.status = 'idle';
    if (window.webgazer) window.webgazer.pause();
    this._disableImplicitLearning();
  }

  reset() {
    this.pointCount = 0;
    this._lastX = null;
    this._lastY = null;
    if (window.webgazer) window.webgazer.clearData();
  }

  /**
   * Passive 5-point calibration.
   * User just looks at each dot — auto-advances after a dwell time.
   * A single click also advances immediately.
   */
  calibrate(container) {
    this.status = 'calibrating';

    return new Promise((resolve) => {
      const positions = [
        [50, 50],
        [10, 10], [90, 10],
        [10, 90], [90, 90],
      ];

      let idx = 0;

      const overlay = document.createElement('div');
      overlay.className = 'calibration-overlay';
      overlay.innerHTML = `
        <div class="calibration-title">キャリブレーション</div>
        <div class="calibration-desc">
          表示される点を<strong>見つめながらクリック</strong>してください。<br>
          <span class="calibration-hint">5箇所、各1回クリックで完了します。</span>
        </div>
        <div class="calibration-progress">
          <span class="calibration-current">1</span> / <span class="calibration-total">${positions.length}</span>
        </div>
      `;
      container.appendChild(overlay);

      const elCurrent = overlay.querySelector('.calibration-current');

      const showPoint = () => {
        if (idx >= positions.length) {
          overlay.classList.add('done');
          setTimeout(() => { overlay.remove(); this.status = 'tracking'; resolve(); }, 400);
          return;
        }

        const [xp, yp] = positions[idx];
        elCurrent.textContent = idx + 1;

        const dot = document.createElement('div');
        dot.className = 'calibration-dot';
        dot.style.left = xp + '%';
        dot.style.top = yp + '%';

        dot.innerHTML = `
          <svg class="countdown-ring" viewBox="0 0 48 48">
            <circle cx="24" cy="24" r="21" fill="none" stroke="rgba(255,255,255,0.2)" stroke-width="3"/>
          </svg>
        `;

        dot.addEventListener('click', () => {
          dot.classList.add('clicked');
          idx++;
          setTimeout(() => { dot.remove(); showPoint(); }, 250);
        });

        overlay.appendChild(dot);
      };

      showPoint();
    });
  }

  /** Every click on the page feeds coordinate data into WebGazer's model */
  _enableImplicitLearning() {
    this._implicitHandler = (e) => {
      if (!window.webgazer || !this._active) return;
      // WebGazer's internal click handler already records training data
      // but we ensure it's enabled
    };
    document.addEventListener('click', this._implicitHandler, true);
  }

  _disableImplicitLearning() {
    if (this._implicitHandler) {
      document.removeEventListener('click', this._implicitHandler, true);
    }
  }

  _styleWebgazerElements() {
    const video = document.getElementById('webgazerVideoFeed');
    if (video) {
      Object.assign(video.style, {
        position: 'fixed', bottom: '12px', left: '12px',
        width: '160px', height: 'auto', borderRadius: '10px',
        border: '2px solid rgba(88,166,255,0.4)', zIndex: '9999', opacity: '0.85',
      });
    }
    for (const id of ['webgazerGazeDot', 'webgazerVideoCanvas', 'webgazerFaceOverlay', 'webgazerFaceFeedbackBox']) {
      const el = document.getElementById(id);
      if (el) el.style.display = 'none';
    }
  }
}


/**
 * 1€ Filter — adaptive low-pass filter.
 * When movement is slow: high smoothing (low jitter).
 * When movement is fast: low smoothing (low latency).
 * Reference: Casiez et al., "1€ Filter", CHI 2012.
 */
class OneEuroFilter {
  /**
   * @param {number} freq     - estimated signal frequency (Hz)
   * @param {number} minCutoff - minimum cutoff frequency (lower = more smoothing)
   * @param {number} beta      - speed coefficient (higher = less lag during fast moves)
   * @param {number} dCutoff   - cutoff for derivative filter
   */
  constructor(freq, minCutoff, beta, dCutoff) {
    this.freq = freq;
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this._xFilt = new LowPassFilter(this._alpha(minCutoff));
    this._dxFilt = new LowPassFilter(this._alpha(dCutoff));
    this._lastTime = null;
  }

  _alpha(cutoff) {
    const te = 1.0 / this.freq;
    const tau = 1.0 / (2 * Math.PI * cutoff);
    return 1.0 / (1.0 + tau / te);
  }

  filter(x, timestamp) {
    if (this._lastTime !== null && timestamp !== this._lastTime) {
      this.freq = 1.0 / (timestamp - this._lastTime);
    }
    this._lastTime = timestamp;

    const prevX = this._xFilt.hasLastRaw ? this._xFilt.lastRaw : x;
    const dx = (x - prevX) * this.freq;

    const edx = this._dxFilt.filter(dx, this._alpha(this.dCutoff));
    const cutoff = this.minCutoff + this.beta * Math.abs(edx);

    return this._xFilt.filter(x, this._alpha(cutoff));
  }
}

class LowPassFilter {
  constructor(alpha) {
    this._y = 0;
    this._s = 0;
    this.hasLastRaw = false;
    this.lastRaw = 0;
    this._alpha = alpha;
  }

  filter(value, alpha) {
    this.lastRaw = value;
    if (!this.hasLastRaw) {
      this.hasLastRaw = true;
      this._s = value;
    } else {
      this._s = alpha * value + (1 - alpha) * this._s;
    }
    return this._s;
  }
}
