// Generates docs/data/prefilled-memory-queue.bin - the asset behind
// debug.html's "Start from pre-filled queue" checkbox (see main.js's
// PREFILLED_MEMORY_PATH and worker-engine.js's 'loadMemory' handler).
//
// Runs the REAL concealer (the actual worker-engine.js Worker, same
// denoiser Worker, same VAD) inside a real Chrome tab via Puppeteer - not
// a reimplementation - against one utterance file per speaker from a
// VCTK-style corpus (speaker_id/*.flac or .wav), taking the LAST file per
// speaker directory. For each speaker in turn, audio is fed in
// continuously (exactly like switching mic input mid-session - no
// per-speaker reset) until the concealer's memory first reaches the next
// target count (1, then 2, then 3, ...), at which point memory is trimmed
// down to strictly that many entries (every already-locked entry kept
// as-is, plus exactly the newest candidate just added, labeled with that
// speaker's id) before moving to the next speaker file. If one speaker's
// file alone doesn't produce a new candidate, feeding just continues into
// the next speaker's file without resetting anything - a given final slot
// isn't guaranteed to map 1:1 to one file, by design. Stops once MEMORY_MAXLEN
// slots are filled or speakers run out, whichever comes first.
//
// See harness.html's own header for how it talks to the real worker/
// denoiser Workers, and memory-io.js for the on-disk format.
//
// Usage: node generate_prefill.mjs
// Requires: puppeteer-core + a local Chrome/Chromium (set CHROME_PATH
// below), ffmpeg on PATH, and python3 (for the local static server).
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { execFileSync, spawn } from 'child_process';
import puppeteer from 'puppeteer-core';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '../..');
const { serializeMemory, deserializeMemory } = await import(path.join(REPO_ROOT, 'docs/js/memory-io.js'));

// --- Configuration - adjust for a different corpus/run ---
const SPEAKER_CORPUS_DIR = process.env.PREFILL_CORPUS_DIR
  || '/media/user/EXTbackup/Downloads/SOS-1SP/ebr-none-sar-none/pan_0'; // speaker_id/*.flac subdirectories
const CHROME_PATH = process.env.CHROME_PATH || '/usr/bin/google-chrome';
const MEMORY_MAXLEN = 100; // mirrors worker-engine.js's concealerConfig.memory_maxlen
const PORT = 8743;
const OUT_PATH = path.join(REPO_ROOT, 'docs/data/prefilled-memory-queue.bin');

// Temporary, served-from-docs/ copies - removed in the finally block below.
// (Workers' own relative imports resolve against the WORKER script's own
// URL regardless of the harness page's location, but the harness page's
// own fetch()es of the speaker wavs need same-origin - simplest is putting
// both under docs/ while the local server is up.)
const HARNESS_DEST = path.join(REPO_ROOT, 'docs/_prefill_harness.html');
const SPEAKERS_DEST = path.join(REPO_ROOT, 'docs/_prefill_speakers');

function convertSpeakerFiles() {
  fs.mkdirSync(SPEAKERS_DEST, { recursive: true });
  const speakerDirs = fs.readdirSync(SPEAKER_CORPUS_DIR).sort();
  for (const spk of speakerDirs) {
    const spkPath = path.join(SPEAKER_CORPUS_DIR, spk);
    if (!fs.statSync(spkPath).isDirectory()) continue;
    const files = fs.readdirSync(spkPath).sort();
    if (files.length === 0) continue;
    const lastFile = files[files.length - 1]; // highest sentence-range per speaker
    execFileSync('ffmpeg', [
      '-y', '-loglevel', 'error',
      '-i', path.join(spkPath, lastFile),
      '-ac', '1', '-ar', '48000', '-acodec', 'pcm_s16le',
      path.join(SPEAKERS_DEST, `${spk}.wav`),
    ]);
  }
  return speakerDirs.filter((spk) => fs.existsSync(path.join(SPEAKERS_DEST, `${spk}.wav`))).sort();
}

async function main() {
  console.log(`[gen] converting speaker files from ${SPEAKER_CORPUS_DIR} ...`);
  const speakerIds = convertSpeakerFiles();
  const targetMax = Math.min(MEMORY_MAXLEN, speakerIds.length);
  console.log(`[gen] ${speakerIds.length} speakers available, target ${targetMax}`);

  fs.copyFileSync(path.join(__dirname, 'harness.html'), HARNESS_DEST);
  const server = spawn('python3', ['-m', 'http.server', String(PORT)], { cwd: REPO_ROOT, stdio: 'ignore' });
  await new Promise((r) => setTimeout(r, 800));

  const browser = await puppeteer.launch({
    executablePath: CHROME_PATH,
    headless: 'new',
    args: ['--no-sandbox', '--autoplay-policy=no-user-gesture-required'],
  });
  try {
    const page = await browser.newPage();
    page.on('console', (msg) => console.log('[page]', msg.text()));
    page.on('pageerror', (err) => console.error('[pageerror]', err));

    await page.goto(`http://localhost:${PORT}/docs/_prefill_harness.html`, { waitUntil: 'load', timeout: 30000 });
    const sr = await page.evaluate(() => window.__init());
    console.log(`[gen] worker initialized, sr=${sr}`);

    let lockedCount = 0;
    let speakerIdx = 0;
    while (lockedCount < targetMax && speakerIdx < speakerIds.length) {
      const target = lockedCount + 1;
      const speakerId = speakerIds[speakerIdx];
      const wavUrl = `./_prefill_speakers/${speakerId}.wav`;
      process.stdout.write(`[gen] target=${target} speaker=${speakerId} ... `);
      const result = await page.evaluate((url, t) => window.__feedUntil(url, t), wavUrl, target);
      if (result.reachedTarget) {
        const b64 = await page.evaluate(() => window.__exportMemory());
        const buf = Buffer.from(b64, 'base64');
        const arrBuf = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
        const memory = deserializeMemory(arrBuf);
        // Identify "already locked" by voiceName being set (every raw
        // candidate out of _feedMemory starts at '') rather than assuming
        // the already-locked ones are still the first `lockedCount`
        // positions - robust to the concealer's own internal eviction
        // reordering things, which is why setMemoryMaxlen below disables
        // that eviction in the first place (belt and suspenders).
        const alreadyLocked = memory.filter((e) => e.voiceName);
        const freshCandidates = memory.filter((e) => !e.voiceName);
        if (alreadyLocked.length !== lockedCount || freshCandidates.length < 1) {
          throw new Error(`unexpected memory shape: alreadyLocked=${alreadyLocked.length} (expected ${lockedCount}), fresh=${freshCandidates.length}`);
        }
        const newest = freshCandidates[freshCandidates.length - 1];
        newest.voiceName = speakerId;
        const trimmed = alreadyLocked.concat([newest]);
        const outB64 = Buffer.from(serializeMemory(trimmed)).toString('base64');
        await page.evaluate((b) => window.__loadMemory(b), outB64);
        lockedCount = target;
        console.log(`locked (${lockedCount}/${targetMax})`);
      } else {
        console.log('no new clip from this file, continuing into next speaker');
      }
      speakerIdx += 1;
    }

    console.log(`[gen] done: locked ${lockedCount}/${targetMax} using ${speakerIdx} of ${speakerIds.length} speaker files`);

    const finalB64 = await page.evaluate(() => window.__exportMemory());
    fs.mkdirSync(path.dirname(OUT_PATH), { recursive: true });
    fs.writeFileSync(OUT_PATH, Buffer.from(finalB64, 'base64'));
    console.log(`[gen] wrote ${OUT_PATH}`);
  } finally {
    await browser.close();
    server.kill();
    fs.rmSync(HARNESS_DEST, { force: true });
    fs.rmSync(SPEAKERS_DEST, { recursive: true, force: true });
  }
}

main();
