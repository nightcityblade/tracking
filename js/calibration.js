/**
 * Per-user gaze calibration.
 *
 * The face-gaze heuristic maps eye/head features to the screen with fixed
 * magic constants, which can't account for how each person sits, their
 * inter-pupillary distance, or camera placement. This module instead *learns*
 * a per-user linear map from a short look-at-the-dots calibration.
 *
 * Model (one per axis):
 *   screen = w0*irisX + w1*irisY + w2*headYaw + w3*headPitch + w4
 *
 * Weights are fit by ridge-regularized least squares over all samples
 * collected during calibration (normal equations: (AᵀA + λI) w = Aᵀb).
 */

const FEATURE_DIM = 4;       // irisX, irisY, headYaw, headPitch
const DIM = FEATURE_DIM + 1; // + bias term

/** Solve a small dense linear system M x = b via Gaussian elimination with
 *  partial pivoting. M is mutated. Returns null if (near-)singular. */
function solveLinear(M, b) {
  const n = b.length;
  // Work on augmented copies so callers keep their data.
  const A = M.map(row => row.slice());
  const y = b.slice();

  for (let col = 0; col < n; col++) {
    // Partial pivot: find the largest magnitude in this column.
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(A[r][col]) > Math.abs(A[pivot][col])) pivot = r;
    }
    if (Math.abs(A[pivot][col]) < 1e-12) return null; // singular

    if (pivot !== col) {
      [A[pivot], A[col]] = [A[col], A[pivot]];
      [y[pivot], y[col]] = [y[col], y[pivot]];
    }

    // Eliminate below.
    for (let r = col + 1; r < n; r++) {
      const factor = A[r][col] / A[col][col];
      if (factor === 0) continue;
      for (let c = col; c < n; c++) A[r][c] -= factor * A[col][c];
      y[r] -= factor * y[col];
    }
  }

  // Back-substitution.
  const x = new Array(n).fill(0);
  for (let row = n - 1; row >= 0; row--) {
    let s = y[row];
    for (let c = row + 1; c < n; c++) s -= A[row][c] * x[c];
    x[row] = s / A[row][row];
  }
  return x;
}

export class LinearGazeModel {
  constructor() {
    this.wx = null;
    this.wy = null;
    this.calibrated = false;
  }

  /**
   * Fit the model from collected samples.
   * @param {Array<{f: number[], x: number, y: number}>} samples
   *        f = [irisX, irisY, headYaw, headPitch]; x,y are normalized targets (0..1)
   * @param {number} ridge - regularization strength (keeps collinear features stable)
   * @returns {boolean} whether a valid model was produced
   */
  fit(samples, ridge = 1e-3) {
    if (!samples || samples.length < DIM) {
      this.calibrated = false;
      return false;
    }

    // Accumulate normal equations AᵀA (DIM×DIM) and Aᵀb for each axis.
    const ATA = Array.from({ length: DIM }, () => new Array(DIM).fill(0));
    const ATx = new Array(DIM).fill(0);
    const ATy = new Array(DIM).fill(0);

    for (const s of samples) {
      const r = [s.f[0], s.f[1], s.f[2], s.f[3], 1];
      for (let i = 0; i < DIM; i++) {
        for (let j = 0; j < DIM; j++) ATA[i][j] += r[i] * r[j];
        ATx[i] += r[i] * s.x;
        ATy[i] += r[i] * s.y;
      }
    }

    // Ridge: add λ to the diagonal (do not regularize the bias term as hard).
    for (let i = 0; i < FEATURE_DIM; i++) ATA[i][i] += ridge;

    const wx = solveLinear(ATA, ATx);
    const wy = solveLinear(ATA, ATy);
    if (!wx || !wy) {
      this.calibrated = false;
      return false;
    }

    this.wx = wx;
    this.wy = wy;
    this.calibrated = true;
    return true;
  }

  /** Predict normalized screen position from a feature vector. */
  predict(f) {
    const r = [f[0], f[1], f[2], f[3], 1];
    let x = 0, y = 0;
    for (let i = 0; i < DIM; i++) {
      x += this.wx[i] * r[i];
      y += this.wy[i] * r[i];
    }
    return { x, y };
  }

  reset() {
    this.wx = null;
    this.wy = null;
    this.calibrated = false;
  }
}
