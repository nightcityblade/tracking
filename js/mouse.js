/**
 * Mouse tracking module
 * Collects mouse coordinates at a throttled rate.
 */
export class MouseTracker {
  /**
   * @param {(x: number, y: number) => void} onPoint - callback for each sampled point
   */
  constructor(onPoint) {
    this._onPoint = onPoint;
    this._active = false;
    this._lastTime = 0;
    this._interval = 16; // ms (~60fps)
    this._handler = this._handleMove.bind(this);
    this.pointCount = 0;
  }

  start() {
    if (this._active) return;
    this._active = true;
    this.pointCount = 0;
    window.addEventListener('mousemove', this._handler);
    window.addEventListener('touchmove', this._handleTouch.bind(this), { passive: true });
  }

  stop() {
    this._active = false;
    window.removeEventListener('mousemove', this._handler);
  }

  reset() {
    this.pointCount = 0;
  }

  _handleMove(e) {
    const now = performance.now();
    if (now - this._lastTime < this._interval) return;
    this._lastTime = now;
    this.pointCount++;
    this._onPoint(e.clientX, e.clientY);
  }

  _handleTouch(e) {
    if (e.touches.length === 0) return;
    const t = e.touches[0];
    const now = performance.now();
    if (now - this._lastTime < this._interval) return;
    this._lastTime = now;
    this.pointCount++;
    this._onPoint(t.clientX, t.clientY);
  }
}
