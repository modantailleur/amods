// Generates docs/data/prefilled-memory-queue-debug-voice.bin - the asset
// behind debug.html's "Start from pre-filled queue (debug voice only)"
// checkbox (see main.js's DEBUG_PREFILLED_MEMORY_PATH/listener). Unlike
// generate_prefill.mjs's sibling output (one representative clip per
// speaker, across many speakers), this is ALL the same speaker - p225, the
// female voice heard in docs/audios/test.wav (the "debug" replay source;
// confirmed by ear, not derivable from the corpus itself - there's no
// metadata anywhere tying test.wav back to a VCTK speaker id).
//
// Reuses harness.html completely unmodified: just __init() once, then
// __feedUntil() every one of p225's corpus files in turn, continuously -
// exactly like switching mic input mid-session, same as
// generate_prefill.mjs's own feeding - with the real memory_maxlen=100 cap
// LEFT ENABLED this time (unlike generate_prefill.mjs, which disables it
// via 'setMemoryMaxlen' so its own Node-side per-speaker trimming can
// decide what survives). There's only one speaker here, so there's nothing
// to manually trim between files - the concealer's own real memory
// eviction logic is exactly what should decide which of her utterances end
// up kept, same as it would during an actual 14-minute live session of
// just her talking. __feedUntil(url, 100) is called with the real target
// (100) on every file - it naturally stops early the moment memory first
// reaches that, same early-stop behavior generate_prefill.mjs relies on,
// just without the one-new-entry-then-trim dance afterward.
//
// voiceName is relabeled 'p225' on every final entry below (overwriting
// whatever _feedMemory left it as - unsupervised memory-building has no
// way to know her real id on its own) purely for debug.html's memory-queue
// dot labels - cosmetic only, same as generate_prefill.mjs's own labeling.
//
// Usage: node generate_prefill_debug_voice.mjs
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

// --- Configuration ---
const SPEAKER_DIR = process.env.PREFILL_DEBUG_SPEAKER_DIR
  || '/media/user/EXTbackup/Downloads/SOS-1SP/ebr-none-sar-none/pan_0/p225'; // *.flac, all the same speaker
const VOICE_NAME = process.env.PREFILL_DEBUG_SPEAKER_ID || 'p225';
const CHROME_PATH = process.env.CHROME_PATH || '/usr/bin/google-chrome';
const MEMORY_MAXLEN = 100; // mirrors worker-engine.js's concealerConfig.memory_maxlen
const PORT = 8746;
const OUT_PATH = path.join(REPO_ROOT, 'docs/data/prefilled-memory-queue-debug-voice.bin');

// Temporary, served-from-docs/ copies - removed in the finally block below
// (see generate_prefill.mjs's own HARNESS_DEST/SPEAKERS_DEST comment for
// why both need to live under docs/ while the local server is up).
const HARNESS_DEST = path.join(REPO_ROOT, 'docs/_prefill_harness.html');
const FILES_DEST = path.join(REPO_ROOT, 'docs/_prefill_debug_voice_files');

function convertSpeakerFiles() {
  fs.mkdirSync(FILES_DEST, { recursive: true });
  const files = fs.readdirSync(SPEAKER_DIR).filter((f) => f.endsWith('.flac')).sort();
  const outNames = [];
  for (const f of files) {
    const outName = f.replace(/\.flac$/, '.wav');
    execFileSync('ffmpeg', [
      '-y', '-loglevel', 'error',
      '-i', path.join(SPEAKER_DIR, f),
      '-ac', '1', '-ar', '48000', '-acodec', 'pcm_s16le',
      path.join(FILES_DEST, outName),
    ]);
    outNames.push(outName);
  }
  return outNames;
}

async function main() {
  console.log(`[gen] converting ${VOICE_NAME}'s files from ${SPEAKER_DIR} ...`);
  const fileNames = convertSpeakerFiles();
  console.log(`[gen] ${fileNames.length} files, target memory_maxlen=${MEMORY_MAXLEN}`);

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
    // Unlike generate_prefill.mjs, the real memory_maxlen (100, set by
    // worker-engine.js's own init() from concealerConfig) is left as-is -
    // see this file's own header for why.

    let reachedTarget = false;
    for (let i = 0; i < fileNames.length && !reachedTarget; i++) {
      const url = `./_prefill_debug_voice_files/${fileNames[i]}`;
      process.stdout.write(`[gen] feeding ${fileNames[i]} (${i + 1}/${fileNames.length}) ... `);
      // eslint-disable-next-line no-await-in-loop
      const result = await page.evaluate((u, t) => window.__feedUntil(u, t), url, MEMORY_MAXLEN);
      reachedTarget = result.reachedTarget;
      console.log(reachedTarget ? `reached target (${MEMORY_MAXLEN})` : 'continuing');
    }

    const finalB64 = await page.evaluate(() => window.__exportMemory());
    const buf = Buffer.from(finalB64, 'base64');
    const arrBuf = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
    // __feedUntil stops the instant progress first reaches MEMORY_MAXLEN,
    // which can be mid-way through the live concealer's own next eviction
    // cycle (see its own 'up to 7 new candidates per cycle' comment in
    // generate_prefill.mjs) - trimmed back down to exactly MEMORY_MAXLEN
    // here rather than left however many (slightly) over it happened to
    // land on, same as that script's own per-step trimming.
    const memory = deserializeMemory(arrBuf).slice(0, MEMORY_MAXLEN);
    for (const entry of memory) entry.voiceName = VOICE_NAME;
    console.log(`[gen] done: ${memory.length}/${MEMORY_MAXLEN} entries, all labeled '${VOICE_NAME}'`);

    fs.mkdirSync(path.dirname(OUT_PATH), { recursive: true });
    fs.writeFileSync(OUT_PATH, Buffer.from(serializeMemory(memory)));
    console.log(`[gen] wrote ${OUT_PATH}`);
  } finally {
    await browser.close();
    server.kill();
    fs.rmSync(HARNESS_DEST, { force: true });
    fs.rmSync(FILES_DEST, { recursive: true, force: true });
  }
}

main();
