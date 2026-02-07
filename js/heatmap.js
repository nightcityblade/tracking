/**
 * Heatmap rendering engine
 * Draws gaussian-blurred points on a canvas with a configurable color gradient.
 */
export class Heatmap {
  /** @param {HTMLCanvasElement} canvas */
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.points = [];       // {x, y, t} accumulated data
    this.radius = 40;
    this.opacity = 0.6;
    this._dirty = true;

    // Off-screen buffer for intensity (grayscale)
    this._buf = document.createElement('canvas');
    this._bctx = this._buf.getContext('2d');

    // Pre-computed radial gradient stamp
    this._stamp = document.createElement('canvas');
    this._buildStamp();

    this.resize();
  }

  /* ── public ── */

  /** Add a single data point */
  addPoint(x, y) {
    this.points.push({ x, y, t: performance.now() });
    this._dirty = true;
  }

  /** Clear all data */
  clear() {
    this.points = [];
    this._dirty = true;
    this._clearCanvas();
  }

  /** Match canvas size to the window */
  resize() {
    const w = window.innerWidth;
    const h = window.innerHeight;
    this.canvas.width = w;
    this.canvas.height = h;
    this._buf.width = w;
    this._buf.height = h;
    this._dirty = true;
  }

  /** Set heatmap opacity (0–1) */
  setOpacity(v) {
    this.opacity = v;
    this._dirty = true;
  }

  /** Render full heatmap from this.points */
  draw() {
    if (!this._dirty) return;
    this._dirty = false;
    this._clearCanvas();
    if (this.points.length === 0) return;

    this._drawIntensity(this.points);
    this._colorize();
  }

  /**
   * Render only first `count` points (used for timelapse).
   */
  drawPartial(count) {
    this._clearCanvas();
    if (count <= 0) return;
    const subset = this.points.slice(0, count);
    this._drawIntensity(subset);
    this._colorize();
  }

  /* ── private ── */

  _clearCanvas() {
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    this._bctx.clearRect(0, 0, this._buf.width, this._buf.height);
  }

  /** Build a radial-gradient "stamp" image used to splat each point */
  _buildStamp() {
    const r = this.radius;
    const d = r * 2;
    this._stamp.width = d;
    this._stamp.height = d;
    const sctx = this._stamp.getContext('2d');
    const grad = sctx.createRadialGradient(r, r, 0, r, r, r);
    grad.addColorStop(0, 'rgba(0,0,0,1)');
    grad.addColorStop(1, 'rgba(0,0,0,0)');
    sctx.fillStyle = grad;
    sctx.fillRect(0, 0, d, d);
  }

  /** Draw intensity (grayscale) into the off-screen buffer */
  _drawIntensity(pts) {
    const ctx = this._bctx;
    const r = this.radius;
    ctx.globalAlpha = 0.08;   // controls per-point intensity build-up
    for (const p of pts) {
      ctx.drawImage(this._stamp, p.x - r, p.y - r);
    }
    ctx.globalAlpha = 1;
  }

  /** Read the grayscale buffer and map it to a colour palette */
  _colorize() {
    const w = this._buf.width;
    const h = this._buf.height;
    if (w === 0 || h === 0) return;

    const src = this._bctx.getImageData(0, 0, w, h);
    const dst = this.ctx.createImageData(w, h);
    const sd = src.data;
    const dd = dst.data;
    const palette = this._palette();

    for (let i = 0, len = sd.length; i < len; i += 4) {
      const alpha = sd[i + 3]; // intensity stored in alpha channel
      if (alpha === 0) continue;
      const off = alpha * 4;
      dd[i]     = palette[off];
      dd[i + 1] = palette[off + 1];
      dd[i + 2] = palette[off + 2];
      dd[i + 3] = Math.min(255, alpha * 2) * this.opacity;
    }

    this.ctx.putImageData(dst, 0, 0);
  }

  /** Generate a 256-entry RGBA colour palette (transparent → blue → green → yellow → red) */
  _palette() {
    if (this._paletteCache) return this._paletteCache;

    const c = document.createElement('canvas');
    c.width = 256;
    c.height = 1;
    const ctx = c.getContext('2d');
    const grad = ctx.createLinearGradient(0, 0, 256, 0);
    grad.addColorStop(0.0, 'rgba(0,0,0,0)');
    grad.addColorStop(0.15, '#0b3d91');
    grad.addColorStop(0.35, '#2196f3');
    grad.addColorStop(0.5,  '#4caf50');
    grad.addColorStop(0.65, '#ffeb3b');
    grad.addColorStop(0.85, '#ff9800');
    grad.addColorStop(1.0,  '#f44336');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 256, 1);
    this._paletteCache = ctx.getImageData(0, 0, 256, 1).data;
    return this._paletteCache;
  }
}
