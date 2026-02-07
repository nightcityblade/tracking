/**
 * Shared signal processing filters.
 *
 * 1€ Filter — adaptive low-pass filter.
 * When movement is slow: high smoothing (low jitter).
 * When movement is fast: low smoothing (low latency).
 * Reference: Casiez et al., "1€ Filter", CHI 2012.
 */

export class LowPassFilter {
  constructor() {
    this._s = 0;
    this.hasLastRaw = false;
    this.lastRaw = 0;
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

export class OneEuroFilter {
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
    this._xFilt = new LowPassFilter();
    this._dxFilt = new LowPassFilter();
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

  reset() {
    this._xFilt = new LowPassFilter();
    this._dxFilt = new LowPassFilter();
    this._lastTime = null;
  }
}
