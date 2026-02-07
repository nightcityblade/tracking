import { PoseMonitor } from './pose.js';

/* ── DOM refs ── */
const videoEl     = document.getElementById('camera-feed');
const overlayEl   = document.getElementById('overlay-canvas');
const overlayCtx  = overlayEl.getContext('2d');
const alertOverlay = document.getElementById('alert-overlay');
const alertText   = document.getElementById('alert-text');
const eventLog    = document.getElementById('event-log');

const elStatus     = document.getElementById('status-indicator');
const elStatusText = document.getElementById('status-text');
const elFps        = document.getElementById('fps-value');
const elConfidence = document.getElementById('confidence-value');
const elPeople     = document.getElementById('people-value');

const btnStart     = document.getElementById('btn-start');
const btnDemo      = document.getElementById('btn-demo');
const btnStop      = document.getElementById('btn-stop');
const btnBack      = document.getElementById('btn-back');

const chkFall      = document.getElementById('chk-fall');
const chkInactive  = document.getElementById('chk-inactive');
const chkZone      = document.getElementById('chk-zone');
const inactiveTime = document.getElementById('inactive-time');
const inactiveVal  = document.getElementById('inactive-val');
const btnSetZone   = document.getElementById('btn-set-zone');

/* ── State ── */
let running = false;
let alertTimeout = null;
let settingZone = false;
let zoneStart = null;

/* ── Monitor instance ── */
const monitor = new PoseMonitor({
  onFrame: (trackedPersons, results) => {
    const w = overlayEl.width;
    const h = overlayEl.height;
    overlayCtx.clearRect(0, 0, w, h);

    if (trackedPersons) {
      for (const { id, landmarks } of trackedPersons) {
        monitor.drawSkeleton(overlayCtx, landmarks, w, h, id);
      }
    }
    monitor.drawSafeZone(overlayCtx, w, h);

    // Update stats
    elFps.textContent = monitor.fps;
    elConfidence.textContent = (monitor.confidence * 100).toFixed(0) + '%';
    elPeople.textContent = monitor.numPeople;
  },

  onAlert: (type, detail) => {
    logEvent(type, detail);
    showAlert(detail);
    playBeep(type);
  },
});

/* ── Start / Stop ── */
btnStart.addEventListener('click', async () => {
  btnStart.disabled = true;
  elStatusText.textContent = 'Loading...';

  try {
    await monitor.start();
    running = true;

    // Mirror camera feed into visible video element
    const video = monitor.getVideo();
    videoEl.srcObject = video.srcObject;
    await videoEl.play();

    // Match overlay canvas to video size
    const resizeOverlay = () => {
      overlayEl.width = videoEl.clientWidth;
      overlayEl.height = videoEl.clientHeight;
    };
    resizeOverlay();
    window.addEventListener('resize', resizeOverlay);

    elStatus.classList.add('on');
    elStatus.classList.remove('off');
    elStatusText.textContent = 'Monitoring';
    btnStop.disabled = false;
  } catch (e) {
    elStatusText.textContent = 'Error: ' + e.message;
    btnStart.disabled = false;
  }
});

/* ── Demo (sample video) ── */
btnDemo.addEventListener('click', async () => {
  btnDemo.disabled = true;
  btnStart.disabled = true;
  elStatusText.textContent = 'Loading...';

  try {
    await monitor.startWithVideo('assets/sample-child.mp4');
    running = true;

    const video = monitor.getVideo();
    videoEl.src = video.src;
    videoEl.muted = true;
    videoEl.loop = true;
    await videoEl.play();

    const resizeOverlay = () => {
      overlayEl.width = videoEl.clientWidth;
      overlayEl.height = videoEl.clientHeight;
    };
    resizeOverlay();
    window.addEventListener('resize', resizeOverlay);

    elStatus.classList.add('on');
    elStatus.classList.remove('off');
    elStatusText.textContent = 'Demo Mode';
    btnStop.disabled = false;
  } catch (e) {
    elStatusText.textContent = 'Error: ' + e.message;
    btnDemo.disabled = false;
    btnStart.disabled = false;
  }
});

btnStop.addEventListener('click', () => {
  monitor.stop();
  running = false;
  videoEl.srcObject = null;
  overlayCtx.clearRect(0, 0, overlayEl.width, overlayEl.height);
  elStatus.classList.remove('on');
  elStatus.classList.add('off');
  elStatusText.textContent = 'Stopped';
  elFps.textContent = '—';
  elConfidence.textContent = '—';
  elPeople.textContent = '—';
  btnStart.disabled = false;
  btnDemo.disabled = false;
  btnStop.disabled = true;
});

btnBack.addEventListener('click', () => {
  if (running) monitor.stop();
  window.location.href = 'index.html';
});

/* ── Settings ── */
chkFall.addEventListener('change', () => { monitor.fallEnabled = chkFall.checked; });
chkInactive.addEventListener('change', () => { monitor.inactivityEnabled = chkInactive.checked; });
chkZone.addEventListener('change', () => {
  monitor.zoneEnabled = chkZone.checked;
  btnSetZone.disabled = !chkZone.checked;
});

inactiveTime.addEventListener('input', () => {
  monitor.inactivitySeconds = parseInt(inactiveTime.value);
  inactiveVal.textContent = inactiveTime.value + 's';
});

/* ── Safe Zone drag ── */
btnSetZone.addEventListener('click', () => {
  settingZone = true;
  btnSetZone.textContent = 'Drag on video...';
  btnSetZone.classList.add('active');
  overlayEl.classList.add('zone-setting');
});

overlayEl.addEventListener('mousedown', (e) => {
  if (!settingZone) return;
  const rect = overlayEl.getBoundingClientRect();
  zoneStart = {
    x: (e.clientX - rect.left) / rect.width,
    y: (e.clientY - rect.top) / rect.height,
  };
});

overlayEl.addEventListener('mouseup', (e) => {
  if (!settingZone || !zoneStart) return;
  const rect = overlayEl.getBoundingClientRect();
  const endX = (e.clientX - rect.left) / rect.width;
  const endY = (e.clientY - rect.top) / rect.height;

  monitor.safeZone = {
    x: Math.min(zoneStart.x, endX),
    y: Math.min(zoneStart.y, endY),
    w: Math.abs(endX - zoneStart.x),
    h: Math.abs(endY - zoneStart.y),
  };

  settingZone = false;
  zoneStart = null;
  btnSetZone.textContent = 'Set Zone';
  btnSetZone.classList.remove('active');
  overlayEl.classList.remove('zone-setting');
});

/* ── Alert display ── */
function showAlert(msg) {
  alertText.textContent = msg;
  alertOverlay.classList.add('visible');
  if (alertTimeout) clearTimeout(alertTimeout);
  alertTimeout = setTimeout(() => {
    alertOverlay.classList.remove('visible');
  }, 3000);
}

/* ── Event log ── */
function logEvent(type, detail) {
  const time = new Date().toLocaleTimeString('ja-JP', { hour12: false });
  const typeLabel = { fall: 'FALL', inactivity: 'INACTIVE', zone: 'ZONE' }[type] || type;
  const entry = document.createElement('div');
  entry.className = 'log-entry log-' + type;
  entry.innerHTML = `<span class="log-time">${time}</span><span class="log-type">${typeLabel}</span><span class="log-detail">${detail}</span>`;
  eventLog.prepend(entry);

  // Keep max 50 entries
  while (eventLog.children.length > 50) eventLog.removeChild(eventLog.lastChild);
}

/* ── Audio alert ── */
const audioCtx = new (window.AudioContext || window.webkitAudioContext)();

function playBeep(type) {
  const freq = type === 'fall' ? 880 : type === 'zone' ? 660 : 440;
  const duration = type === 'fall' ? 0.5 : 0.3;
  const count = type === 'fall' ? 3 : 1;

  for (let i = 0; i < count; i++) {
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    osc.frequency.value = freq;
    gain.gain.value = 0.3;
    const start = audioCtx.currentTime + i * (duration + 0.1);
    osc.start(start);
    gain.gain.exponentialRampToValueAtTime(0.001, start + duration);
    osc.stop(start + duration);
  }
}
