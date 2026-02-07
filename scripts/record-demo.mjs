#!/usr/bin/env node
/**
 * Record monitor demo page as a series of screenshots, then convert to GIF.
 * Usage: node scripts/record-demo.mjs
 */
import puppeteer from 'puppeteer';
import { execSync } from 'child_process';
import { mkdirSync, rmSync } from 'fs';
import { createServer } from 'http';
import { readFileSync, existsSync } from 'fs';
import { resolve, extname, join } from 'path';

const ROOT = resolve(import.meta.dirname, '..');
const FRAMES_DIR = '/tmp/demo-frames';
const OUTPUT_GIF = resolve(ROOT, 'assets/demo-monitor.gif');

const MIME = {
  '.html': 'text/html', '.js': 'application/javascript', '.mjs': 'application/javascript',
  '.css': 'text/css', '.mp4': 'video/mp4', '.png': 'image/png', '.gif': 'image/gif',
  '.json': 'application/json', '.svg': 'image/svg+xml', '.wasm': 'application/wasm',
};

// Simple static file server
function startServer(port) {
  return new Promise((res) => {
    const server = createServer((req, resp) => {
      let filePath = join(ROOT, decodeURIComponent(req.url.split('?')[0]));
      if (filePath.endsWith('/')) filePath += 'index.html';
      if (!existsSync(filePath)) { resp.writeHead(404); resp.end(); return; }
      const ext = extname(filePath);
      const headers = { 'Content-Type': MIME[ext] || 'application/octet-stream' };
      // COOP/COEP headers for SharedArrayBuffer (needed by some WASM)
      headers['Cross-Origin-Opener-Policy'] = 'same-origin';
      headers['Cross-Origin-Embedder-Policy'] = 'require-corp';
      resp.writeHead(200, headers);
      resp.end(readFileSync(filePath));
    });
    server.listen(port, () => res(server));
  });
}

async function main() {
  // Prep
  rmSync(FRAMES_DIR, { recursive: true, force: true });
  mkdirSync(FRAMES_DIR, { recursive: true });

  const PORT = 8765;
  const server = await startServer(PORT);
  console.log(`Server on :${PORT}`);

  const browser = await puppeteer.launch({
    headless: 'new',
    args: [
      '--no-sandbox',
      '--disable-setuid-sandbox',
      '--disable-web-security',
      '--autoplay-policy=no-user-gesture-required',
      '--use-fake-ui-for-media-stream',
      '--use-fake-device-for-media-stream',
      '--enable-webgl',
      '--use-gl=swiftshader',
      '--enable-gpu-rasterization',
      '--ignore-gpu-blocklist',
    ],
  });

  const page = await browser.newPage();
  await page.setViewport({ width: 1280, height: 720 });

  // Log console messages for debugging
  page.on('console', msg => {
    const type = msg.type();
    if (type === 'error' || type === 'warning') {
      console.log(`[BROWSER ${type}] ${msg.text()}`);
    }
  });
  page.on('pageerror', err => console.log(`[PAGE ERROR] ${err.message}`));

  // Navigate to monitor page
  await page.goto(`http://localhost:${PORT}/monitor.html`, { waitUntil: 'networkidle0', timeout: 90000 });
  console.log('Page loaded');

  // Wait for MediaPipe to load, then click Demo button
  await page.waitForSelector('#btn-demo:not([disabled])', { timeout: 90000 });
  console.log('Clicking Demo...');
  await page.click('#btn-demo');

  // Wait for demo to initialize
  await page.waitForFunction(
    () => document.getElementById('status-text')?.textContent?.includes('Demo'),
    { timeout: 90000 }
  );
  console.log('Demo mode active');

  // Wait for skeleton detection to kick in (check people count > 0)
  console.log('Waiting for pose detection...');
  try {
    await page.waitForFunction(
      () => {
        const el = document.getElementById('people-value');
        return el && parseInt(el.textContent) > 0;
      },
      { timeout: 30000 }
    );
    console.log('Pose detected!');
  } catch {
    console.log('WARNING: No pose detected within timeout, recording anyway...');
    // Check current status
    const status = await page.evaluate(() => ({
      fps: document.getElementById('fps-value')?.textContent,
      people: document.getElementById('people-value')?.textContent,
      confidence: document.getElementById('confidence-value')?.textContent,
      status: document.getElementById('status-text')?.textContent,
    }));
    console.log('Current status:', JSON.stringify(status));
  }

  // Extra settling time
  await new Promise(r => setTimeout(r, 2000));
  console.log('Recording frames...');

  // Capture frames for ~8 seconds at ~5fps
  const DURATION_MS = 8000;
  const INTERVAL_MS = 200; // 5fps
  const totalFrames = Math.floor(DURATION_MS / INTERVAL_MS);

  for (let i = 0; i < totalFrames; i++) {
    const path = `${FRAMES_DIR}/frame_${String(i).padStart(4, '0')}.png`;
    await page.screenshot({ path, clip: { x: 0, y: 0, width: 1280, height: 720 } });
    if (i % 10 === 0) {
      const people = await page.evaluate(() => document.getElementById('people-value')?.textContent);
      const fps = await page.evaluate(() => document.getElementById('fps-value')?.textContent);
      console.log(`  Frame ${i + 1}/${totalFrames} (people=${people}, fps=${fps})`);
    }
    await new Promise(r => setTimeout(r, INTERVAL_MS));
  }

  console.log(`Captured ${totalFrames} frames`);

  await browser.close();
  server.close();

  // Convert to GIF with ffmpeg
  console.log('Converting to GIF...');
  execSync(
    `ffmpeg -y -framerate 5 -i ${FRAMES_DIR}/frame_%04d.png -vf "scale=640:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer" ${OUTPUT_GIF}`,
    { stdio: 'inherit' }
  );

  const size = (execSync(`stat -c%s ${OUTPUT_GIF}`).toString().trim() / 1024 / 1024).toFixed(1);
  console.log(`Done! ${OUTPUT_GIF} (${size} MB)`);

  // Cleanup frames
  rmSync(FRAMES_DIR, { recursive: true, force: true });
}

main().catch(e => { console.error(e); process.exit(1); });
