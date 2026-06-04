import { Heatmap } from './heatmap.js';
import { MouseTracker } from './mouse.js';
import { FaceTracker } from './face.js';
import { GazeTracker } from './gaze.js';

/* ── DOM refs ── */
const landing     = document.getElementById('landing');
const btnMouse    = document.getElementById('btn-mouse');
const btnFace     = document.getElementById('btn-face');
const btnFaceCal  = document.getElementById('btn-face-cal');
const btnWebgaze  = document.getElementById('btn-webgaze');
const controls    = document.getElementById('controls');
const demoContent = document.getElementById('demo-content');
const heatCanvas  = document.getElementById('heatmap-canvas');
const meshCanvas  = document.getElementById('mesh-canvas');

const elStatus      = document.getElementById('status-indicator');
const elMode        = document.getElementById('mode-value');
const elPoints      = document.getElementById('points-value');
const elFps         = document.getElementById('fps-value');
const opacitySlider = document.getElementById('opacity-slider');
const opacityValue  = document.getElementById('opacity-value');
const meshToggleRow = document.getElementById('mesh-toggle-row');
const btnMeshToggle = document.getElementById('btn-mesh-toggle');

const btnPause     = document.getElementById('btn-pause');
const btnClear     = document.getElementById('btn-clear');
const btnTimelapse = document.getElementById('btn-timelapse');
const btnBack      = document.getElementById('btn-back');

const timelapseBar  = document.getElementById('timelapse-bar');
const tlSlider      = document.getElementById('tl-slider');
const tlLabel       = document.getElementById('tl-label');
const btnTlPlay     = document.getElementById('tl-play');
const btnTlClose    = document.getElementById('tl-close');
const tlSpeedSlider = document.getElementById('tl-speed');

/* ── State ── */
let mode = null;        // 'mouse' | 'face' | 'gaze'
let paused = false;
let meshVisible = true;
let timelapseActive = false;
let tlPlaying = false;
let tlFrame = 0;
let tlSpeed = 5;
let frameCount = 0;
let lastFpsTime = performance.now();

/* ── Instances ── */
const heatmap = new Heatmap(heatCanvas);
const mouse   = new MouseTracker((x, y) => { if (!paused) heatmap.addPoint(x, y); });
const face    = new FaceTracker(
  (x, y) => { if (!paused) heatmap.addPoint(x, y); },
  meshCanvas,
);
const gaze    = new GazeTracker((x, y) => { if (!paused) heatmap.addPoint(x, y); });

/* ── Start modes ── */
btnMouse.addEventListener('click',   () => startMode('mouse'));
btnFace.addEventListener('click',    () => startMode('face'));
if (btnFaceCal) btnFaceCal.addEventListener('click', () => startMode('face', null, { calibrate: true }));
btnWebgaze.addEventListener('click', () => startMode('gaze'));

async function startMode(m, videoUrl, opts = {}) {
  mode = m === 'face-demo' ? 'face' : m;
  landing.classList.add('hidden');
  controls.classList.add('visible');
  demoContent.classList.add('visible');
  elStatus.classList.add('on');
  elStatus.classList.remove('off');

  if (m === 'mouse') {
    elMode.textContent = 'Mouse';
    meshToggleRow.style.display = 'none';
    mouse.start();
  } else if (m === 'gaze') {
    meshToggleRow.style.display = 'none';
    elMode.textContent = 'Loading...';
    try {
      await gaze.load();
      elMode.textContent = 'Calibrating...';
      await gaze.start();
      await gaze.calibrate(document.body);
      elMode.textContent = 'Gaze';
    } catch (e) {
      console.error('Gaze init failed:', e);
      mouse.start();
      mode = 'mouse';
      elMode.textContent = 'Mouse (fallback)';
    }
  } else {
    meshToggleRow.style.display = '';
    meshCanvas.classList.add('visible');
    elMode.textContent = 'Loading...';
    try {
      await face.load();
      if (videoUrl) {
        elMode.textContent = 'Demo...';
        await face.startWithVideo(videoUrl);
        elMode.textContent = 'Face (Demo)';
      } else {
        elMode.textContent = 'Camera...';
        await face.start();
        if (opts.calibrate) {
          elMode.textContent = 'Calibrating...';
          const ok = await face.calibrate(document.body);
          elMode.textContent = ok ? 'Face (Calibrated)' : 'Face';
        } else {
          elMode.textContent = 'Face';
        }
      }
    } catch (e) {
      console.error('Face init failed:', e);
      mouse.start();
      mode = 'mouse';
      elMode.textContent = 'Mouse (fallback)';
      meshToggleRow.style.display = 'none';
      meshCanvas.classList.remove('visible');
    }
  }

  requestAnimationFrame(renderLoop);
}

// Expose for programmatic demo triggering
window._startFaceDemo = (url) => startMode('face-demo', url);

/* ── Render loop ── */
function renderLoop() {
  frameCount++;
  const now = performance.now();
  if (now - lastFpsTime > 500) {
    const fps = Math.round(frameCount / ((now - lastFpsTime) / 1000));
    frameCount = 0;
    lastFpsTime = now;
    elFps.textContent = fps;
  }

  const count = mode === 'face' ? face.pointCount : mode === 'gaze' ? gaze.pointCount : mouse.pointCount;
  elPoints.textContent = count.toLocaleString();

  if (timelapseActive) {
    if (tlPlaying) {
      tlFrame = Math.min(tlFrame + tlSpeed, heatmap.points.length);
      tlSlider.value = tlFrame;
      tlLabel.textContent = `${tlFrame} / ${heatmap.points.length}`;
      if (tlFrame >= heatmap.points.length) tlPlaying = false;
    }
    heatmap.drawPartial(Math.floor(tlFrame));
  } else {
    heatmap.draw();
  }

  requestAnimationFrame(renderLoop);
}

/* ── Controls ── */
btnPause.addEventListener('click', () => {
  paused = !paused;
  btnPause.textContent = paused ? 'Resume' : 'Pause';
  btnPause.classList.toggle('active', paused);
  elStatus.classList.toggle('on', !paused);
  elStatus.classList.toggle('off', paused);
});

btnClear.addEventListener('click', () => {
  heatmap.clear();
  mouse.reset();
  face.reset();
  gaze.reset();
  elPoints.textContent = '0';
});

opacitySlider.addEventListener('input', () => {
  const v = opacitySlider.value / 100;
  heatmap.setOpacity(v);
  opacityValue.textContent = opacitySlider.value + '%';
  heatmap._dirty = true;
});

/* ── Mesh toggle ── */
btnMeshToggle.addEventListener('click', () => {
  meshVisible = !meshVisible;
  meshCanvas.classList.toggle('visible', meshVisible);
  btnMeshToggle.textContent = meshVisible ? 'ON' : 'OFF';
  btnMeshToggle.classList.toggle('active', meshVisible);
});

/* ── Timelapse ── */
btnTimelapse.addEventListener('click', () => {
  if (heatmap.points.length === 0) return;
  timelapseActive = true;
  paused = true;
  tlFrame = 0;
  tlSlider.max = heatmap.points.length;
  tlSlider.value = 0;
  tlLabel.textContent = `0 / ${heatmap.points.length}`;
  timelapseBar.classList.add('visible');
  btnTimelapse.classList.add('active');
});

tlSlider.addEventListener('input', () => {
  tlFrame = parseInt(tlSlider.value);
  tlLabel.textContent = `${tlFrame} / ${heatmap.points.length}`;
  tlPlaying = false;
  btnTlPlay.textContent = 'Play';
});

btnTlPlay.addEventListener('click', () => {
  if (tlFrame >= heatmap.points.length) tlFrame = 0;
  tlPlaying = !tlPlaying;
  btnTlPlay.textContent = tlPlaying ? 'Pause' : 'Play';
});

btnTlClose.addEventListener('click', closeTimelapse);

tlSpeedSlider.addEventListener('input', () => {
  tlSpeed = parseInt(tlSpeedSlider.value);
});

function closeTimelapse() {
  timelapseActive = false;
  tlPlaying = false;
  paused = false;
  timelapseBar.classList.remove('visible');
  btnTimelapse.classList.remove('active');
  btnPause.textContent = 'Pause';
  btnPause.classList.remove('active');
  elStatus.classList.add('on');
  elStatus.classList.remove('off');
  heatmap._dirty = true;
}

/* ── Back to landing ── */
btnBack.addEventListener('click', () => {
  mouse.stop();
  face.stop();
  gaze.stop();
  heatmap.clear();
  mouse.reset();
  face.reset();
  gaze.reset();
  closeTimelapse();
  paused = false;
  mode = null;
  meshVisible = true;
  controls.classList.remove('visible');
  demoContent.classList.remove('visible');
  meshCanvas.classList.remove('visible');
  meshToggleRow.style.display = 'none';
  landing.classList.remove('hidden');
});

/* ── Resize ── */
window.addEventListener('resize', () => heatmap.resize());
