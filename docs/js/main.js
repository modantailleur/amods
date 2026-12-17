// Main-thread glue: mic capture, AudioWorkletNode <-> Worker relay, idle
// mic-level preview, Ping, and UI wiring. Mirrors amods.gui as closely as
// the Web Audio API allows - see per-feature notes below for where it
// can't be identical (input-latency reporting, etc). Deliberately has no
// output-latency control: AudioContext's latencyHint is only a hint browsers
// are free to ignore or coarsely quantize, and even where honored it only
// affects the hardware output buffer (tens of ms) - nowhere near this app's
// actual latency sources (chunk size, VAD windows, concealer clip duration),
// so it wouldn't give users the PortAudio-style control amods.gui's
// equivalent slider does.
import { applyFade } from './audio-utils.js';
import { DENOISER_MODEL_PATHS } from './denoiser-models.js';
import { installDebugLogRelay } from './debug-log.js';
import { SpectrogramView, drawSpectrogramAxis } from './spectrogram.js';
import { VadTraceView } from './vad-trace.js';
import { RECORDED_NOISE_COLORS } from './recorded-noise-colors.js';

// Set by debug.html (never by index.html) before this module loads. Gates
// every debug-only feature below so the production page never wires any of
// it up - on index.html, #debug-start-stop-btn etc. simply don't exist in the DOM.
const DEBUG_MODE = window.DEBUG_MODE === true;
const DEBUG_AUDIO_PATH = './audios/test.wav';
// "Start from pre-filled queue" (debug.html's Concealer section) - a
// batch of real memory entries (see memory-io.js's format) generated
// offline, one clip per speaker, so testing the concealer doesn't need to
// first talk long enough to fill memory_maxlen's worth of real clips from
// scratch. See tools/prefill-memory/ for how this file was generated.
const PREFILLED_MEMORY_PATH = './data/prefilled-memory-queue.bin';
// "Start from pre-filled queue (debug voice only)" - same format/loading
// mechanism as PREFILLED_MEMORY_PATH above, but every entry is the SAME
// speaker (p225) - the female voice heard in DEBUG_AUDIO_PATH itself, so
// replaying the debug audio starts with a memory already full of nothing
// but her own voice instead of needing minMemoryToConceal's worth of her
// speech to accumulate live first. Takes priority over PREFILLED_MEMORY_PATH
// when both checkboxes are checked (see loadPrefilledMemory below) - only
// one queue is ever actually loaded. See
// tools/prefill-memory/generate_prefill_debug_voice.mjs for how this file
// was generated (identifying her as p225 in that script's own corpus was
// done by ear, not derivable from the corpus/test.wav themselves).
const DEBUG_PREFILLED_MEMORY_PATH = './data/prefilled-memory-queue-debug-voice.bin';

// Streams every console.log/warn/error from here on to a local terminal tool
// (run `node scripts/debug-log-server.mjs`) instead of requiring DevTools +
// copy-paste - see debug-log.js. worker-engine.js installs its own copy of
// this (gated on cfg.debugTelemetry) since a Worker has its own separate
// console; this call only covers the main thread's half.
if (DEBUG_MODE) installDebugLogRelay('main');

const CHUNK_SIZE_AT_48K = 2400; // 50ms, matches stream_config.buffer_duration in the Python default config

// "Speaker mode"'s EchoCanceller works on smaller slices of mic input than
// the rest of the pipeline (VAD, concealer selection, noise calibration -
// see worker-engine.js's handleAecChunk and stream.js's processChunk) so it
// can start cancelling a given slice of audio sooner, without changing the
// cadence anything else runs at. 5 equal slices of CHUNK_SIZE_AT_48K each
// (480 samples = 10ms @ 48kHz) - see worklet-processor.js's own comment on
// aecChunkSize for where this actually gets used.
const AEC_CAPTURE_SUBDIVISIONS = 5;

// How much history each spectrogram's fixed pixel width shows - a "zoom"
// setting (SpectrogramView.setTimeScale), not a resolution one: the
// Worker still produces one new column per chunk either way regardless
// of this value.
const SPECTROGRAM_TARGET_SECONDS = 2;
// Spacing between each labeled/unlabeled tick on the axis ruler below
// every spectrogram (see spectrogram.js's drawSpectrogramAxis) - purely a
// labeling-density choice, independent of SPECTROGRAM_TARGET_SECONDS
// itself. Minor ticks are the finer 100ms ruler marks (unlabeled, just
// for reading small gaps like onset latency by eye); major ticks are the
// labeled "-Ns" ticks.
const SPECTROGRAM_TICK_INTERVAL_SECONDS = 0.5;
const SPECTROGRAM_MINOR_TICK_INTERVAL_SECONDS = 0.1;

// "Ping" test tone - same constants as amods.gui (PING_FREQUENCY_HZ etc.).
const PING_FREQUENCY_HZ = 440.0;
const PING_DURATION_S = 0.7;
const PING_FADE_S = 0.05;
const PING_AMPLITUDE = 0.4;

// Matches amods.gui's LEVEL_METER_DB_RANGE exactly.
const LEVEL_METER_DB_MIN = -55.0;
const LEVEL_METER_DB_MAX = -5.0;

const els = {
  expertViewToggle: document.getElementById('expert-view-toggle'),
  startStopBtn: document.getElementById('start-stop-btn'),
  stopBtn: document.getElementById('stop-btn'),
  micSelect: document.getElementById('mic-select'),
  speakerSelect: document.getElementById('speaker-select'),
  inLevelFill: document.getElementById('in-level-fill'),
  outLevelFill: document.getElementById('out-level-fill'),
  pingBtn: document.getElementById('ping-btn'),
  feedbackWarning: document.getElementById('feedback-warning'),
  outputSinkWarning: document.getElementById('output-sink-warning'),
  speakerModeToggle: document.getElementById('speaker-mode-toggle'),
  triggerIntervalSelect: document.getElementById('trigger-interval-select'),
  vadTypeSelect: document.getElementById('vad-type-select'),
  concealingRate: document.getElementById('concealing-rate'),
  concealingRateValue: document.getElementById('concealing-rate-value'),
  concealerMemoryRate: document.getElementById('concealer-memory-rate'),
  concealerMemoryRateValue: document.getElementById('concealer-memory-rate-value'),
  concealingSmoothness: document.getElementById('concealing-smoothness'),
  concealingSmoothnessValue: document.getElementById('concealing-smoothness-value'),
  concealingOverlap: document.getElementById('concealing-overlap'),
  concealingOverlapValue: document.getElementById('concealing-overlap-value'),
  concealerBedStrategySelect: document.getElementById('concealer-bed-strategy-select'),
  concealerRankDecay: document.getElementById('concealer-rank-decay'),
  concealerRankDecayValue: document.getElementById('concealer-rank-decay-value'),
  concealerBedSpread: document.getElementById('concealer-bed-spread'),
  concealerBedSpreadValue: document.getElementById('concealer-bed-spread-value'),
  concealerBedRatio: document.getElementById('concealer-bed-ratio'),
  concealerBedRatioValue: document.getElementById('concealer-bed-ratio-value'),
  concealerEchoDecay: document.getElementById('concealer-echo-decay'),
  concealerEchoDecayValue: document.getElementById('concealer-echo-decay-value'),
  concealerEchoVadGatedToggle: document.getElementById('concealer-echo-vad-gated-toggle'),
  concealerEchoVadFade: document.getElementById('concealer-echo-vad-fade'),
  concealerEchoVadFadeValue: document.getElementById('concealer-echo-vad-fade-value'),
  concealerEchoRandomDelayToggle: document.getElementById('concealer-echo-random-delay-toggle'),
  concealerEchoDelayFixed: document.getElementById('concealer-echo-delay-fixed'),
  concealerEchoDelayFixedValue: document.getElementById('concealer-echo-delay-fixed-value'),
  concealerEchoDelayMin: document.getElementById('concealer-echo-delay-min'),
  concealerEchoDelayMax: document.getElementById('concealer-echo-delay-max'),
  concealerEchoDelayFill: document.getElementById('concealer-echo-delay-fill'),
  concealerEchoDelayValue: document.getElementById('concealer-echo-delay-value'),
  concealerBlurLevel: document.getElementById('concealer-blur-level'),
  concealerBlurLevelValue: document.getElementById('concealer-blur-level-value'),
  concealerBlurKernelBins: document.getElementById('concealer-blur-kernel-bins'),
  concealerBlurKernelBinsValue: document.getElementById('concealer-blur-kernel-bins-value'),
  concealerBlurPhaseRandom: document.getElementById('concealer-blur-phase-random'),
  concealerBlurPhaseRandomValue: document.getElementById('concealer-blur-phase-random-value'),
  concealerSeriesStartToggle: document.getElementById('concealer-series-start-toggle'),
  concealerLevelSmoothingToggle: document.getElementById('concealer-level-smoothing-toggle'),
  prefillMemoryToggle: document.getElementById('prefill-memory-toggle'),
  prefillDebugVoiceToggle: document.getElementById('prefill-debug-voice-toggle'),
  concealerEnabledToggle: document.getElementById('concealer-enabled-toggle'),
  noiseEnabledToggle: document.getElementById('noise-enabled-toggle'),
  noiseTypeSelect: document.getElementById('noise-type-select'),
  noiseVadTypeSelect: document.getElementById('noise-vad-type-select'),
  noiseLevel: document.getElementById('noise-level'),
  noiseLevelValue: document.getElementById('noise-level-value'),
  noiseLevelSensitivity: document.getElementById('noise-level-sensitivity'),
  noiseLevelSensitivityValue: document.getElementById('noise-level-sensitivity-value'),
  noiseLevelPurity: document.getElementById('noise-level-purity'),
  noiseLevelPurityValue: document.getElementById('noise-level-purity-value'),
  matchSourceToggle: document.getElementById('match-source-toggle'),
  concealingNoiseSensitivity: document.getElementById('concealing-noise-sensitivity'),
  concealingNoiseSensitivityValue: document.getElementById('concealing-noise-sensitivity-value'),
  concealingNoisePurity: document.getElementById('concealing-noise-purity'),
  concealingNoisePurityValue: document.getElementById('concealing-noise-purity-value'),
  concLevel: document.getElementById('conc-level'),
  concLevelValue: document.getElementById('conc-level-value'),
  denoiserSelect: document.getElementById('denoiser-select'),
  loadingMessage: document.getElementById('loading-message'),
  loadingProgress: document.getElementById('loading-progress'),
  loadingProgressFill: document.getElementById('loading-progress-fill'),
  status: document.getElementById('status'),
  progress: document.getElementById('progress'),
  latency: document.getElementById('latency'),
  echoCalibrationRow: document.getElementById('echo-calibration-row'),
  echoCalibrationCountdown: document.getElementById('echo-calibration-countdown'),
  echoCalibrationProgressFill: document.getElementById('echo-calibration-progress-fill'),
  debugStartStopBtn: document.getElementById('debug-start-stop-btn'),
  debugStopBtn: document.getElementById('debug-stop-btn'),
  debugStatus: document.getElementById('debug-status'),
  debugProgress: document.getElementById('debug-progress'),
  debugProgressFill: document.getElementById('debug-progress-fill'),
  downloadLogsBtn: document.getElementById('download-logs-btn'),
  clearLogsBtn: document.getElementById('clear-logs-btn'),
  listenOriginalToggle: document.getElementById('listen-original-toggle'),
  listenConcealerToggle: document.getElementById('listen-concealer-toggle'),
  listenNoiseToggle: document.getElementById('listen-noise-toggle'),
  vizEnabledToggle: document.getElementById('viz-enabled-toggle'),
  debugEnabledToggle: document.getElementById('debug-enabled-toggle'),
  specMicCanvas: document.getElementById('spec-mic'),
  specMicAxisCanvas: document.getElementById('spec-mic-axis'),
  specMicAecCanvas: document.getElementById('spec-mic-aec'),
  specMicAecAxisCanvas: document.getElementById('spec-mic-aec-axis'),
  vadTraceCanvas: document.getElementById('vad-trace'),
  vadTraceAxisCanvas: document.getElementById('vad-trace-axis'),
  specConcealerCanvas: document.getElementById('spec-concealer'),
  specConcealerAxisCanvas: document.getElementById('spec-concealer-axis'),
  specNoiseCanvas: document.getElementById('spec-noise'),
  specNoiseAxisCanvas: document.getElementById('spec-noise-axis'),
  vizRtVad: document.getElementById('viz-rt-vad'),
  vizSelection: document.getElementById('viz-selection'),
  vizSelectionDot: document.getElementById('viz-selection-dot'),
  vizDenoise: document.getElementById('viz-denoise'),
  vizMemVad: document.getElementById('viz-mem-vad'),
  vizCandidates: document.getElementById('viz-candidates'),
  vizMemoryDots: document.getElementById('viz-memory-dots'),
  vizMemoryCount: document.getElementById('viz-memory-count'),
  vizMemorySeriesStartToggle: document.getElementById('viz-memory-series-start-toggle'),
  levelMeterSourceFill: document.getElementById('level-meter-source-fill'),
  levelMeterConcealerFill: document.getElementById('level-meter-concealer-fill'),
  levelMeterDiffFill: document.getElementById('level-meter-diff-fill'),
};

// debug.html's "Visualization" spectrograms - index.html has no canvases
// for these (specMicCanvas etc. are all null there), so this stays null
// and the worker's own specAnalyzers never even get constructed (see
// worker-engine.js's init()) - a plain production session pays nothing
// for this feature either side of the postMessage boundary.
// specMicAec shows the actual AEC3-processed mic signal (see echo-
// canceller.js) - genuinely distinct from specMic's raw signal, computed by
// its own SpectrogramAnalyzer in worker-engine.js and sent as its own
// 'specFrame' field (msg.micAec), only while Speaker mode is on (see
// updateSpeakerModeDependentVisibility for the matching row-visibility
// toggle, and worker-engine.js's createSpecAnalyzers for why the analyzer
// itself isn't even constructed while Speaker mode is off).
const specViews = DEBUG_MODE && els.specMicCanvas
  ? {
      mic: new SpectrogramView(els.specMicCanvas),
      micAec: els.specMicAecCanvas ? new SpectrogramView(els.specMicAecCanvas) : null,
      concealer: new SpectrogramView(els.specConcealerCanvas),
      noise: new SpectrogramView(els.specNoiseCanvas),
    }
  : null;

// "Voice activity" trace (see vad-trace.js) - shares specViews' DEBUG_MODE
// gate and timebase, but driven off the separate 'rtVad' message below
// (not specFrame), same as the vizRtVad dot it sits alongside.
const vadTraceView = DEBUG_MODE && els.vadTraceCanvas ? new VadTraceView(els.vadTraceCanvas) : null;

// Rows in their actual top-to-bottom DOM order - feeds
// updateSpectrogramAxisVisibility below, which keeps the tick ruler shown
// on only whichever of these is currently the bottom-most VISIBLE row
// (they'd all show the exact same ruler otherwise, since every row shares
// the same totalSeconds/intervals).
const specAxisRows = specViews
  ? [
      { row: els.specMicCanvas.closest('.spectrogram-row'), axis: els.specMicAxisCanvas },
      { row: els.specMicAecCanvas ? els.specMicAecCanvas.closest('.spectrogram-row') : null, axis: els.specMicAecAxisCanvas },
      { row: vadTraceView ? els.vadTraceCanvas.closest('.spectrogram-row') : null, axis: els.vadTraceAxisCanvas },
      { row: els.specConcealerCanvas.closest('.spectrogram-row'), axis: els.specConcealerAxisCanvas },
      { row: els.specNoiseCanvas.closest('.spectrogram-row'), axis: els.specNoiseAxisCanvas },
    ]
  : [];

let audioContext = null; // the real session's AudioContext (Start/Stop)
let micStream = null;
let sourceNode = null;
let workletNode = null;
let worker = null;
let denoiserWorker = null; // separate Worker/thread for denoiser inference - see denoiser-proxy.js for why it can't share worker-engine.js's thread
let running = false; // a session (mic or debug replay) exists - true whether it's actively playing OR paused; only stop() clears it
let paused = false; // the existing session's AudioContext is suspended (see pause() and play()'s resume branch) - the worker/concealer/memory queue stay fully alive and untouched, only real-time chunk delivery halts
let activeSource = null; // 'mic' | 'debug' | null (idle) - which source currently feeds the one shared engine; see connectSource()
// "Download logs" (debug.html only - index.html has no live level meter to
// log, just the Concealer level fader's own fixed gain setting) - a
// rolling history of Source/Concealer dB samples kept in localStorage
// (key SESSION_LOG_STORAGE_KEY below) so it survives a page refresh,
// across as many separate play-throughs as fit under the byte cap -
// "started"/"paused"/"resumed"/"stopped" rows mark where one run ends and
// the next begins within that one rolling CSV. Persisted synchronously on
// every push (see pushSessionLogRow) rather than batched: even at the full
// byte cap, JSON.stringify-ing and writing a few MB once a second is a
// few ms on a background setInterval, nowhere near enough to disturb the
// real-time audio path (which runs on its own Worker/AudioWorklet thread
// regardless).
//
// ~43 bytes for a typical per-second row as it's actually PERSISTED (see
// persistSessionLog below - a compact 4-element array, not an object with
// its field names repeated every row: `["2026-...Z",-45.7,-50.5,""]`, not
// `{"timestamp":"2026-...Z","sourceDb":-45.7,...}`, roughly half the
// size) - used only to turn the byte cap below into a cheap row-count cap
// (checking .length on every push, rather than re-serializing the whole
// array just to measure it); event rows are rare (4 per play-through) and
// negligible against the rest, so this approximation stays close enough
// for a soft cap like this.
const SESSION_LOG_AVG_ROW_BYTES = 43;
// ~24h of continuous 1-sample/second logging - comfortably inside every
// major browser's localStorage quota (5-10MB/origin), so this is nowhere
// close to "overloading the cache" even once full. Oldest rows drop first
// once the cap is reached (see pushSessionLogRow) - a rolling day of
// history, not a hard stop.
const SESSION_LOG_BYTE_LIMIT = 3 * 1024 * 1024; // 3 MiB =~ 24h @ 1 row/s
const SESSION_LOG_MAX_ROWS = Math.floor(SESSION_LOG_BYTE_LIMIT / SESSION_LOG_AVG_ROW_BYTES);
const SESSION_LOG_STORAGE_KEY = 'amods.sessionLog';

// Stored as compact [timestamp, sourceDb, concealerDb, event] arrays, not
// {timestamp, sourceDb, concealerDb, event} objects - see
// SESSION_LOG_AVG_ROW_BYTES above for why. The rest of the code (push/
// download) works with the named-field object shape; only the localStorage
// boundary itself needs to care about the compact encoding.
function loadSessionLog() {
  try {
    const raw = localStorage.getItem(SESSION_LOG_STORAGE_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    if (!Array.isArray(parsed)) return [];
    return parsed.map(([timestamp, sourceDb, concealerDb, event]) => ({ timestamp, sourceDb, concealerDb, event }));
  } catch {
    return []; // corrupted/absent/blocked (e.g. private browsing) - start clean rather than throw
  }
}

function persistSessionLog() {
  try {
    const compact = sessionLog.map((row) => [row.timestamp, row.sourceDb, row.concealerDb, row.event]);
    localStorage.setItem(SESSION_LOG_STORAGE_KEY, JSON.stringify(compact));
  } catch (e) {
    console.warn('Could not persist session log to localStorage:', e);
  }
}

let sessionLog = loadSessionLog();
updateLogButtonsDisabled(); // may already hold rows restored from a previous page load
let sessionLogTimer = null;
let lastSourceDb = null;
let lastConcealerDb = null;
// modelsReady flips once preloadModels() finishes (success or failure - see
// its own catch, which still allows starting so the worker can retry) -
// combined with noisePreloadPending below (see preloadNoiseIfNeeded) by
// refreshStartButtonsDisabled() to decide whether Start can be pressed yet.
let modelsReady = false;
// True while a recorded noise color's audio file is being downloaded ahead
// of Start, because Noise is toggled on - see preloadNoiseIfNeeded(). Stays
// false for white/pink/speechShaped (nothing to download) and whenever
// Noise is off, so toggling Noise off never has to wait on anything.
let noisePreloadPending = false;
let noisePreloadToken = 0; // bumps on every preloadNoiseIfNeeded() call - lets a stale in-flight fetch for a since-abandoned selection recognize it's been superseded and not clobber the current one's state/UI when it resolves
// True while onnxruntime-web + silero_vad.onnx are being downloaded ahead
// of Start, because either VAD dropdown (Concealer's "VAD" or Noise's own)
// is set to Silero - see preloadSileroIfNeeded(). Stays false for "TEN VAD"
// (statically bundled already, nothing to fetch) on both dropdowns.
let sileroPreloadPending = false;
let sileroPreloadToken = 0; // same reasoning as noisePreloadToken above
// "Decision interval" (Audio devices section) - how many samples make up
// one chunk for this session, read once from els.triggerIntervalSelect in
// ensureEngine (same fixed-for-the-session treatment as speakerModeToggle),
// defaulting to CHUNK_SIZE_AT_48K's own 50ms value. Everything downstream
// that used to assume CHUNK_SIZE_AT_48K directly (the worklet's own
// accumulation size, the AEC subdivision, the config sent to the worker,
// the spectrogram's columns-per-second, the "in" latency readout) reads
// this instead, so picking a smaller interval actually shrinks all of them
// together, not just the number shown in the dropdown.
let currentChunkSize = CHUNK_SIZE_AT_48K;
let debugMode = false; // true while the current session's input is DEBUG_AUDIO_PATH instead of the mic - kept in sync with activeSource === 'debug' for any other code still reading it
let debugElapsedTimer = null;

// Idle mic-level preview + Ping share this lightweight context, separate
// from the real session's - mirrors amods.gui's separate "idle input
// monitor" vs. the real Stream.
let previewContext = null;
let previewSource = null;
let previewAnalyser = null;
let previewRafId = null;
let pingActive = false;

function rateToThreshold(rateStr) {
  return Math.round((1.0 - parseFloat(rateStr)) * 10) / 10;
}

// "Concealing purity" is the concealer's own memory-branch VAD threshold,
// and unlike "Concealing likelihood" (where a higher slider value should
// make the VAD MORE readily call something speech, hence rateToThreshold's
// 1-rate inversion), a higher purity value is meant to mean "stricter/more
// conservative about what gets stored" - which for vad-silero.js's
// speechRatio > threshold pass rule means a HIGHER threshold, not a lower
// one. So this maps the slider value straight to the threshold, no
// inversion (see the "concealing purity" investigation in conversation
// history for why the inherited 1-rate mapping was wrong for this slider).
function purityToThreshold(rateStr) {
  return Math.round(parseFloat(rateStr) * 10) / 10;
}

function dbToMultiplier(dbStr) {
  return Math.pow(10, parseFloat(dbStr) / 20);
}

// "Concealing smoothness" is the fade-in/fade-out duration applied to every
// concealer clip when it's split off and stored into memory (see
// granspeechmask.js's _feedMemory) - a longer fade softens the clip's edges
// more (smoother, but shaves more off the start/end), a shorter one leaves
// them more abrupt. Maps the slider's 0..1 range onto 50ms..125ms in
// seconds, matching GranSpeechMask's own fade_duration units.
function smoothnessToFadeDuration(rateStr) {
  return 0.05 + parseFloat(rateStr) * 0.075;
}

// "Envelope sensitivity" (the SpeechShapedNoise background bed's own
// EMA time constant - see speech-shaped-noise.js's
// SpeechShapedNoise.setSensitivitySeconds; only affects the speech-shaped
// color specifically, unused by white/pink - NOT the same thing as the
// generic "Sensitivity" slider below) is a 0..1 slider like the others,
// higher = more sensitive/reactive - maps onto 10s (slider 0, slowest/
// least reactive) down to 0.2s (slider 1, fastest/most reactive), inverted
// from the underlying seconds value.
function sensitivityToSeconds(rateStr) {
  return 10 - parseFloat(rateStr) * 9.8;
}

// "Sensitivity" - generic, common to every noise color (unlike "Speech-
// shaped sensitivity" above) - the EMA time constant (see
// level-tracker.js's own header for the full mechanism) controlling how
// reactively the Noise bed's overall LEVEL follows the live source
// signal's loudness over time. Same 0..1 slider convention, higher = more
// reactive - maps onto 60s (slider 0, slowest) down to 1s (slider 1,
// fastest), inverted from the underlying seconds value, same direction as
// sensitivityToSeconds above.
function noiseLevelSensitivityToSeconds(rateStr) {
  return 60 - parseFloat(rateStr) * 59;
}

// "Noise level" is a dB fader exactly like "Concealer level" (see
// dbToMultiplier above) - no separate mapping needed, and unlike before,
// no longer scaled by Concealer level's own multiplier either (see
// stream.js's noiseGain - explicit request that the two be independent).

// "Concealing overlap" has exactly 3 discrete stops (not a continuous
// range) - each is the [min, max] ms window before a new concealer clip can
// be selected after the previous one starts (see granspeechmask.js's
// concealingMinTimeoutRatio/concealingMaxTimeoutRatio, read live inside
// getConcealer() every time a clip is chosen). Lower stops let a new clip
// start sooner, overlapping more with the previous one still playing out.
// concealer_duration is a fixed 300ms for every clip (see worker-engine.js's
// concealerConfig), so these line up on quarters of that: expressed as
// ratios (the unit concealingMinTimeoutRatio/-MaxTimeoutRatio already use)
// they're exactly 0.25/0.5, 0.5/0.75, 0.75/1.0.
const CONCEALER_DURATION_MS = 300;
// Ordered to match the slider left-to-right: position 1 (value 0) is the
// LEAST overlap (225-300ms), position 3 (value 1) is the MOST (75-150ms).
const CONCEALING_OVERLAP_STOPS = [
  { minMs: 225, maxMs: 300 },
  { minMs: 150, maxMs: 225 },
  { minMs: 75, maxMs: 150 },
];

// The slider itself is a 0..1 range (step 0.5, matching the rest of the
// concealer controls' 0..1 convention) rather than a raw 0/1/2 index - 0,
// 0.5, and 1 map onto the 3 stops above.
function overlapStop(rateStr) {
  const index = Math.round(parseFloat(rateStr) * 2);
  return CONCEALING_OVERLAP_STOPS[index] ?? CONCEALING_OVERLAP_STOPS[1];
}

function overlapStopRatios(rateStr) {
  const stop = overlapStop(rateStr);
  return { minRatio: stop.minMs / CONCEALER_DURATION_MS, maxRatio: stop.maxMs / CONCEALER_DURATION_MS };
}

function levelFromRms(rms) {
  const db = 20 * Math.log10(rms + 1e-9);
  const level = ((db - LEVEL_METER_DB_MIN) / (LEVEL_METER_DB_MAX - LEVEL_METER_DB_MIN)) * 100;
  return Math.max(0, Math.min(100, level));
}

function selectedMicId() {
  return els.micSelect.value || null;
}

function selectedSpeakerId() {
  return els.speakerSelect.value || null;
}

// ── Same-device warning (mirrors amods.gui._update_warnings, minus the
// "built-in device name" heuristic - browser device labels don't reliably
// expose that the way ALSA hw: names do) ─────────────────────────────────
function updateWarnings() {
  const micId = selectedMicId();
  const spkId = selectedSpeakerId();
  if (micId && spkId && micId === spkId) {
    els.feedbackWarning.textContent =
      'Warning: same device selected for mic and speaker - this can cause audio feedback (howling) once concealing starts, or fail to open for simultaneous input+output on some systems.';
  } else {
    els.feedbackWarning.textContent = '';
  }
}

// ── Idle mic-level preview ────────────────────────────────────────────────
async function ensurePreviewContext() {
  if (!previewContext) previewContext = new AudioContext();
  if (previewContext.state === 'suspended') {
    try { await previewContext.resume(); } catch { /* needs a user gesture in some browsers - best effort */ }
  }
  return previewContext;
}

async function startInputPreview() {
  if (previewSource || pingActive) return;
  const micId = selectedMicId();
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        deviceId: micId ? { exact: micId } : undefined,
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
        channelCount: 1,
      },
    });
    const ctx = await ensurePreviewContext();
    previewSource = ctx.createMediaStreamSource(stream);
    previewSource._rawStream = stream;
    previewAnalyser = ctx.createAnalyser();
    previewAnalyser.fftSize = 1024;
    previewSource.connect(previewAnalyser);
    pollPreviewLevel();
  } catch {
    // Best-effort preview only, same as amods.gui's own idle monitor - if
    // the device can't be opened here (e.g. busy elsewhere), just leave
    // the bar flat.
    els.inLevelFill.style.width = '0%';
  }
}

function pollPreviewLevel() {
  if (!previewAnalyser) return;
  const buf = new Float32Array(previewAnalyser.fftSize);
  previewAnalyser.getFloatTimeDomainData(buf);
  let sumSq = 0;
  for (let i = 0; i < buf.length; i++) sumSq += buf[i] * buf[i];
  els.inLevelFill.style.width = `${levelFromRms(Math.sqrt(sumSq / buf.length))}%`;
  previewRafId = requestAnimationFrame(pollPreviewLevel);
}

function stopInputPreview() {
  if (previewRafId) cancelAnimationFrame(previewRafId);
  previewRafId = null;
  if (previewSource) {
    previewSource.disconnect();
    previewSource._rawStream.getTracks().forEach((t) => t.stop());
    previewSource = null;
  }
  previewAnalyser = null;
  els.inLevelFill.style.width = '0%';
}

function restartInputPreview() {
  stopInputPreview();
  startInputPreview();
}

// ── Ping ──────────────────────────────────────────────────────────────────
async function onPing() {
  if (pingActive) return;
  const deviceOut = selectedSpeakerId();
  if (els.speakerSelect.options.length === 0) {
    els.status.textContent = 'Select a speaker first.';
    return;
  }
  pingActive = true;
  els.pingBtn.disabled = true;
  // Release the idle mic monitor for the duration of the test tone, same
  // simultaneous-input+output rationale as amods.gui.
  stopInputPreview();

  try {
    const ctx = await ensurePreviewContext();
    if (deviceOut && typeof ctx.setSinkId === 'function') {
      try {
        await ctx.setSinkId(deviceOut);
      } catch (e) {
        els.outputSinkWarning.textContent = `Could not switch output device for Ping: ${e.message}`;
      }
    }

    const sr = ctx.sampleRate;
    const n = Math.floor(sr * PING_DURATION_S);
    const tone = new Float32Array(n);
    for (let i = 0; i < n; i++) tone[i] = PING_AMPLITUDE * Math.sin((2 * Math.PI * PING_FREQUENCY_HZ * i) / sr);
    const fadeSize = Math.max(1, Math.floor(sr * PING_FADE_S));
    const faded = applyFade(tone, fadeSize); // same raised-cosine fade as every concealer clip

    const buffer = ctx.createBuffer(1, n, sr);
    buffer.copyToChannel(faded, 0);

    const analyser = ctx.createAnalyser();
    analyser.fftSize = 1024;
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(analyser);
    analyser.connect(ctx.destination);

    const levelBuf = new Float32Array(analyser.fftSize);
    let animating = true;
    (function animate() {
      if (!animating) return;
      analyser.getFloatTimeDomainData(levelBuf);
      let sumSq = 0;
      for (let i = 0; i < levelBuf.length; i++) sumSq += levelBuf[i] * levelBuf[i];
      els.outLevelFill.style.width = `${levelFromRms(Math.sqrt(sumSq / levelBuf.length))}%`;
      requestAnimationFrame(animate);
    })();

    await new Promise((resolve) => {
      source.onended = resolve;
      source.start();
    });
    animating = false;
  } catch (e) {
    els.status.textContent = `Could not play test tone: ${e.message}`;
  } finally {
    els.outLevelFill.style.width = '0%';
    pingActive = false;
    els.pingBtn.disabled = false;
    startInputPreview();
  }
}

// ── Devices ───────────────────────────────────────────────────────────────
async function populateDevices() {
  try {
    const tmp = await navigator.mediaDevices.getUserMedia({ audio: true });
    tmp.getTracks().forEach((t) => t.stop());
  } catch (e) {
    els.status.textContent = `Microphone permission is required: ${e.message}`;
    return;
  }
  // Preserve the current picks across a refresh (see the devicechange
  // listener below) where possible - rebuilding the <select> options would
  // otherwise silently reset back to whatever device happens to be first,
  // even if the one the user had chosen is still available afterward.
  const prevMic = els.micSelect.value;
  const prevSpeaker = els.speakerSelect.value;
  const devices = await navigator.mediaDevices.enumerateDevices();
  els.micSelect.innerHTML = '';
  els.speakerSelect.innerHTML = '';
  for (const d of devices) {
    if (d.kind === 'audioinput') {
      const opt = document.createElement('option');
      opt.value = d.deviceId;
      opt.textContent = d.label || `Microphone ${els.micSelect.length + 1}`;
      els.micSelect.appendChild(opt);
    } else if (d.kind === 'audiooutput') {
      const opt = document.createElement('option');
      opt.value = d.deviceId;
      opt.textContent = d.label || `Speaker ${els.speakerSelect.length + 1}`;
      els.speakerSelect.appendChild(opt);
    }
  }
  if ([...els.micSelect.options].some((o) => o.value === prevMic)) els.micSelect.value = prevMic;
  if ([...els.speakerSelect.options].some((o) => o.value === prevSpeaker)) els.speakerSelect.value = prevSpeaker;
  if (els.speakerSelect.length === 0) {
    els.outputSinkWarning.textContent =
      'This browser did not report any output devices separately (audiooutput enumeration/setSinkId support varies by browser) - audio will play on the system default speaker.';
  }
  updateWarnings();
  startInputPreview();
}

// Re-list devices live when one connects/disconnects (e.g. Bluetooth
// headphones pairing after the page is already open) - without this, the
// dropdowns only ever reflect whatever was plugged in at page load, since
// populateDevices() below otherwise only ever runs once. Some platforms
// (notably Chrome on Android - see populateDevices' own audiooutput-warning
// message above) only ever expose a single generic "Default" entry per kind
// regardless of how many physical devices are actually connected, which is a
// platform/browser limitation this listener can't work around - it only
// helps when the browser WOULD have reported the device, just didn't know
// about it yet.
navigator.mediaDevices.addEventListener('devicechange', () => {
  populateDevices().catch((e) => {
    els.status.textContent = `Could not refresh audio devices: ${e.message}`;
  });
});

// ── Default-configuration preload ───────────────────────────────────────────
// Fetches every asset the DEFAULT configuration actually needs on page load
// purely to warm the browser's HTTP cache, so that when the user presses
// Start, worker-engine.js's/denoiser-worker.js's own fetches of these same
// URLs resolve from cache instead of hitting the network - that's what was
// making the first Start after opening the page slow, especially for the
// ~50MB denoiser. The Start button stays disabled (see its `disabled`
// attribute in index.html) until this finishes. Deliberately NOT exhaustive
// - anything only needed for a non-default choice (Silero VAD, a recorded
// Noise color) is preloaded lazily instead, gated the same way, only once
// that choice is actually made - see preloadSileroIfNeeded/
// preloadNoiseIfNeeded below for why (mainly: Silero's onnxruntime-web+wasm
// alone is ~11MB, not worth every visitor paying for before ever asking).
// DENOISER_MODEL_PATHS' values are written relative to docs/js/ (that's
// where denoiser-worker.js itself resolves them from) - fetch() here
// resolves relative to the page (docs/) instead, hence the '../' -> './'
// swap. Deriving this from DENOISER_MODEL_PATHS.int8 instead of
// hardcoding the filename is what's needed for this to stay in sync
// automatically whenever that mapping changes (this list previously drifted
// out of sync with it, silently preloading the wrong model file). fbdedm
// (the dropdown's other real option) shares that exact same model file (see
// denoiser-models.js) - just an extra JS pre-processing step, no separate
// model - so there's nothing more to preload for it either.
// PREFILLED_MEMORY_PATH/DEBUG_PREFILLED_MEMORY_PATH (debug.html only - see
// their own declarations above) are included here rather than left to
// loadPrefilledMemory()'s on-check fetch, since debug.html's whole point is
// switching between them/toggling them on and off while testing - both are
// small enough to just always have ready, unlike the Silero/recorded-noise
// case above.
const PRELOAD_URLS = [
  './vendor/ten-vad/ten_vad.wasm',
  DENOISER_MODEL_PATHS.int8.replace(/^\.\.\//, './'),
  ...(DEBUG_MODE ? [PREFILLED_MEMORY_PATH, DEBUG_PREFILLED_MEMORY_PATH] : []),
];

async function preloadModels() {
  const totalPerFile = new Array(PRELOAD_URLS.length).fill(0);
  const loadedPerFile = new Array(PRELOAD_URLS.length).fill(0);

  function updateProgressBar() {
    const total = totalPerFile.reduce((a, b) => a + b, 0);
    if (total <= 0) return; // no Content-Length known yet for any file
    const loaded = loadedPerFile.reduce((a, b) => a + b, 0);
    const pct = Math.min(100, (loaded / total) * 100);
    els.loadingProgressFill.style.width = `${pct}%`;
  }

  try {
    await Promise.all(
      PRELOAD_URLS.map(async (url, i) => {
        const response = await fetch(url);
        if (!response.ok) throw new Error(`${response.status} ${response.statusText} (${url})`);
        totalPerFile[i] = Number(response.headers.get('content-length')) || 0;

        if (!response.body) {
          // Streaming response bodies aren't supported here - fall back to
          // an all-at-once wait with no incremental progress for this file.
          await response.arrayBuffer();
          loadedPerFile[i] = totalPerFile[i];
          updateProgressBar();
          return;
        }

        // fetch()'s own promise resolves once response headers arrive, not
        // once the body finishes downloading - reading the stream out (via
        // a reader instead of response.arrayBuffer(), to get incremental
        // byte counts for the progress bar) is what actually waits for
        // (and caches) the full file.
        const reader = response.body.getReader();
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          loadedPerFile[i] += value.length;
          updateProgressBar();
        }
      })
    );
    if (!noisePreloadPending && !sileroPreloadPending) { els.loadingMessage.hidden = true; els.loadingProgress.hidden = true; }
  } catch (e) {
    els.loadingMessage.textContent = `Could not preload the default configuration: ${e.message}. You can still press ▶ to load it then.`;
    if (!noisePreloadPending && !sileroPreloadPending) els.loadingProgress.hidden = true;
  } finally {
    modelsReady = true;
    refreshStartButtonsDisabled();
  }
}

// Warms the browser's own HTTP cache for a recorded "Noise controls" color
// (see RECORDED_NOISE_COLORS/recorded-noise-generator.js) BEFORE Start is
// pressed, whenever Noise is toggled on and the selected type is one of
// those real clips (white/pink/speechShaped are synthesized, nothing to
// download). Without this, the exact same fetch() only happened lazily
// inside the worker's own RecordedNoiseGenerator once a session was already
// running - fine for switching types/toggling Noise mid-session (noise
// just plays silence for a moment while it loads), but meant Start could be
// pressed, and the algorithm could start concealing, before the file
// backing an already-enabled Noise was even requested. Gates
// noisePreloadPending (see refreshStartButtonsDisabled) for exactly as long
// as the download takes - reusing it for its own fetch here still means
// the worker's later fetch resolves instantly from cache rather than
// hitting the network again, same reasoning as preloadModels() above.
// Only called while idle (see this function's own two callers below) -
// once a session is already running, the existing lazy/non-blocking worker
// load is enough and this is skipped entirely.
async function preloadNoiseIfNeeded() {
  const entry = els.noiseEnabledToggle.checked ? RECORDED_NOISE_COLORS[els.noiseTypeSelect.value] : null;
  const token = ++noisePreloadToken; // lets a stale call recognize a newer one has since taken over, and not clobber its state/UI when this one resolves

  if (!entry) {
    noisePreloadPending = false;
    refreshStartButtonsDisabled();
    return;
  }

  noisePreloadPending = true;
  refreshStartButtonsDisabled();
  els.loadingMessage.textContent = `Downloading "${entry.label}" noise sound…`;
  els.loadingMessage.hidden = false;
  els.loadingProgress.hidden = false;
  els.loadingProgressFill.style.width = '0%';

  try {
    const response = await fetch(entry.audioPath);
    if (!response.ok) throw new Error(`${response.status} ${response.statusText} (${entry.audioPath})`);
    const total = Number(response.headers.get('content-length')) || 0;
    if (response.body && total > 0) {
      const reader = response.body.getReader();
      let loaded = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        loaded += value.length;
        if (token === noisePreloadToken) els.loadingProgressFill.style.width = `${Math.min(100, (loaded / total) * 100)}%`;
      }
    } else {
      await response.arrayBuffer();
    }
    if (token !== noisePreloadToken) return; // superseded meanwhile - whichever call replaced this one owns noisePreloadPending/the loading UI now
    noisePreloadPending = false;
    // Only hide if no sibling preload (model preload at page load, or a
    // concurrent Silero download) still needs the loading UI shown - see
    // preloadModels'/preloadSileroIfNeeded's own matching checks.
    if (modelsReady && !sileroPreloadPending) { els.loadingMessage.hidden = true; els.loadingProgress.hidden = true; }
  } catch (e) {
    console.error(`[preloadNoiseIfNeeded] failed to preload ${entry.audioPath}`, e);
    if (token !== noisePreloadToken) return;
    noisePreloadPending = false;
    els.loadingMessage.textContent = `Could not preload the noise sound: ${e.message}. You can still press ▶ to load it then.`;
    if (modelsReady && !sileroPreloadPending) els.loadingProgress.hidden = true;
  } finally {
    if (token === noisePreloadToken) refreshStartButtonsDisabled();
  }
}

// Same idea as preloadNoiseIfNeeded above, but for the two "VAD" dropdowns
// (Concealer's own "VAD" and Noise controls' own "VAD") - onnxruntime-web
// + its wasm backend + silero_vad.onnx (~13MB total, see worker-engine.js's
// needsSilero) are only fetched, and Start only gated, once either
// dropdown is actually set to Silero; left at the default "TEN VAD" on
// both, nothing here ever runs. Shares one gate (sileroPreloadPending)
// across both dropdowns since worker-engine.js itself loads the whole
// onnxruntime-web/model pair exactly once per session regardless of
// whether one or both cfg.vadType/cfg.noiseVadType end up being 'silero'.
const SILERO_PRELOAD_URLS = ['./vendor/ort.min.mjs', './vendor/ort-wasm-simd-threaded.mjs', './vendor/ort-wasm-simd-threaded.wasm', './models/silero_vad.onnx'];

async function preloadSileroIfNeeded() {
  const needed = els.vadTypeSelect.value === 'silero' || (els.noiseVadTypeSelect && els.noiseVadTypeSelect.value === 'silero');
  const token = ++sileroPreloadToken;

  if (!needed) {
    sileroPreloadPending = false;
    refreshStartButtonsDisabled();
    return;
  }

  sileroPreloadPending = true;
  refreshStartButtonsDisabled();
  els.loadingMessage.textContent = 'Downloading Silero VAD…';
  els.loadingMessage.hidden = false;
  els.loadingProgress.hidden = false;
  els.loadingProgressFill.style.width = '0%';

  const totalPerFile = new Array(SILERO_PRELOAD_URLS.length).fill(0);
  const loadedPerFile = new Array(SILERO_PRELOAD_URLS.length).fill(0);
  function updateProgressBar() {
    const total = totalPerFile.reduce((a, b) => a + b, 0);
    if (total <= 0 || token !== sileroPreloadToken) return;
    const loaded = loadedPerFile.reduce((a, b) => a + b, 0);
    els.loadingProgressFill.style.width = `${Math.min(100, (loaded / total) * 100)}%`;
  }

  try {
    await Promise.all(
      SILERO_PRELOAD_URLS.map(async (url, i) => {
        const response = await fetch(url);
        if (!response.ok) throw new Error(`${response.status} ${response.statusText} (${url})`);
        totalPerFile[i] = Number(response.headers.get('content-length')) || 0;
        if (!response.body) {
          await response.arrayBuffer();
          loadedPerFile[i] = totalPerFile[i];
          updateProgressBar();
          return;
        }
        const reader = response.body.getReader();
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          loadedPerFile[i] += value.length;
          updateProgressBar();
        }
      })
    );
    if (token !== sileroPreloadToken) return; // superseded meanwhile - whichever call replaced this one owns sileroPreloadPending/the loading UI now
    sileroPreloadPending = false;
    if (modelsReady && !noisePreloadPending) { els.loadingMessage.hidden = true; els.loadingProgress.hidden = true; }
  } catch (e) {
    console.error('[preloadSileroIfNeeded] failed to preload Silero VAD', e);
    if (token !== sileroPreloadToken) return;
    sileroPreloadPending = false;
    els.loadingMessage.textContent = `Could not preload Silero VAD: ${e.message}. You can still press ▶ to load it then.`;
    if (modelsReady && !noisePreloadPending) els.loadingProgress.hidden = true;
  } finally {
    if (token === sileroPreloadToken) refreshStartButtonsDisabled();
  }
}

// ── Speaker mode (acoustic echo cancellation for speaker use) ──────────────
// Problem: this app is normally used with headphones, so the concealer/
// noise audio it plays never reaches the mic. Over real speakers, it does -
// the mic picks the played audio back up, which (same path, same delay
// every loop) is exactly a Larsen/howling feedback loop, and worse, can
// recursively feed the concealer its own output as if it were fresh speech.
//
// An earlier version of this feature tried to coax the BROWSER's own
// built-in echo canceller into handling this (the getUserMedia
// `echoCancellation` constraint), via a local RTCPeerConnection-loopback
// workaround for Chromium specifically (which otherwise never applies that
// constraint to Web Audio API output at all). That approach is GONE now,
// replaced with an explicit, non-browser echo canceller we call directly -
// see echo-canceller.js's own header for the full citation/explanation and
// why (the browser's own black-box version gave no way to inspect, measure,
// or debug what it was doing once it looked like it wasn't working).
// Actual processing now lives in stream.js's processChunk (worker-side,
// via the EchoCanceller class) - this file only reads the
// "speaker-mode-toggle" checkbox (speakerModeToggle) and sends it along at
// session init (see ensureEngine's cfg below) and in connectSource's mic
// constraints comment.

// ── Start / Pause / Stop ────────────────────────────────────────────────
// The debug source (DEBUG_AUDIO_PATH, see connectSource() below): instead of
// opening the mic, decodes that file into an AudioBuffer and feeds it into
// the exact same AudioWorkletNode graph via an AudioBufferSourceNode. This is
// deliberately NOT any kind of offline/batch decode - an AudioBufferSourceNode
// connected to a live, running AudioContext plays out at the context's own
// real-time rate, exactly like a live MediaStreamSource would, so a 2-minute
// file takes 2 real minutes and exercises every real-time code path (VAD
// timing, the queue/staleness logic in worker-engine.js, etc.) rather than
// skipping past them.
// Sets up everything SHARED regardless of source (AudioContext, worklet,
// worker, denoiser worker, the worker's one-time 'init' - which is what
// creates its GranSpeechMask concealer and its empty memory queue) - runs
// exactly once, on the idle->running transition. Deliberately does NOT touch
// the audio source (mic vs debug file) - see connectSource() for that -
// so that switching sources later (mic <-> debug replay) never re-runs this
// and never re-sends 'init', which is what lets the memory queue survive a
// source switch instead of starting over empty.
async function ensureEngine() {
  if (running) return;

  // Fresh spectrograms for a genuinely new engine session - this guard
  // (just like the worker/AudioContext construction below it) only ever
  // runs once per Start press, not on every connectSource source switch.
  if (specViews) {
    specViews.mic.clear();
    if (specViews.micAec) specViews.micAec.clear();
    specViews.concealer.clear();
    specViews.noise.clear();
  }
  if (vadTraceView) vadTraceView.clear();

  audioContext = new AudioContext();
  const sr = audioContext.sampleRate;

  // "Decision interval" (Audio devices section) - fixed for the session,
  // same reasoning as speakerModeOn just below (read once here, not
  // touched again until the next Start - see currentChunkSize's own
  // declaration for what downstream this feeds).
  const triggerIntervalMs = els.triggerIntervalSelect ? parseInt(els.triggerIntervalSelect.value, 10) : 50;
  currentChunkSize = Math.round((triggerIntervalMs / 50) * CHUNK_SIZE_AT_48K);

  // Each chunk is currentChunkSize SAMPLES, not a fixed duration - its
  // actual length in time depends on the real device sample rate (see
  // CHUNK_SIZE_AT_48K's own comment), so columns-per-second needs sr to
  // be known precisely rather than assumed. SPECTROGRAM_TARGET_SECONDS
  // (how much total time each spectrogram's fixed pixel width should
  // show - a "zoom" setting, not a resolution one: the Worker still
  // produces one new column per chunk either way, see worker-engine.js)
  // is set once here, not touched again per redraw.
  if (specViews) {
    const columnsPerSecond = sr / currentChunkSize;
    specViews.mic.setTimeScale(columnsPerSecond, SPECTROGRAM_TARGET_SECONDS);
    if (specViews.micAec) specViews.micAec.setTimeScale(columnsPerSecond, SPECTROGRAM_TARGET_SECONDS);
    specViews.concealer.setTimeScale(columnsPerSecond, SPECTROGRAM_TARGET_SECONDS);
    specViews.noise.setTimeScale(columnsPerSecond, SPECTROGRAM_TARGET_SECONDS);
    // Drawn once here, not per-chunk like pushColumn above - see
    // drawSpectrogramAxis's own comment for why that's what keeps these
    // ticks fixed in place while the spectrogram above them scrolls.
    if (els.specMicAxisCanvas) drawSpectrogramAxis(els.specMicAxisCanvas, SPECTROGRAM_TARGET_SECONDS, SPECTROGRAM_TICK_INTERVAL_SECONDS, SPECTROGRAM_MINOR_TICK_INTERVAL_SECONDS);
    if (els.specMicAecAxisCanvas) drawSpectrogramAxis(els.specMicAecAxisCanvas, SPECTROGRAM_TARGET_SECONDS, SPECTROGRAM_TICK_INTERVAL_SECONDS, SPECTROGRAM_MINOR_TICK_INTERVAL_SECONDS);
    if (els.specConcealerAxisCanvas) drawSpectrogramAxis(els.specConcealerAxisCanvas, SPECTROGRAM_TARGET_SECONDS, SPECTROGRAM_TICK_INTERVAL_SECONDS, SPECTROGRAM_MINOR_TICK_INTERVAL_SECONDS);
    if (els.specNoiseAxisCanvas) drawSpectrogramAxis(els.specNoiseAxisCanvas, SPECTROGRAM_TARGET_SECONDS, SPECTROGRAM_TICK_INTERVAL_SECONDS, SPECTROGRAM_MINOR_TICK_INTERVAL_SECONDS);
  }
  // Same timebase as specViews above, so this trace's blocks line up
  // directly under "Source"/"Source (echo-canceled)" - independent of
  // specViews itself (see vadTraceView's own comment on why it's driven
  // off 'rtVad' rather than 'specFrame').
  if (vadTraceView) {
    const columnsPerSecond = sr / currentChunkSize;
    vadTraceView.setTimeScale(columnsPerSecond, SPECTROGRAM_TARGET_SECONDS);
    if (els.vadTraceAxisCanvas) drawSpectrogramAxis(els.vadTraceAxisCanvas, SPECTROGRAM_TARGET_SECONDS, SPECTROGRAM_TICK_INTERVAL_SECONDS, SPECTROGRAM_MINOR_TICK_INTERVAL_SECONDS);
  }

  // Fixed for the session, same as the rest of "Speaker mode" (see
  // setControlsEnabled) - read once here, not touched again until the next
  // Start. 0 (Speaker mode off) disables worklet-processor.js's finer-
  // grained capture tap entirely - see its own aecChunkSize comment.
  const speakerModeOn = Boolean(els.speakerModeToggle && els.speakerModeToggle.checked);
  const aecChunkSize = speakerModeOn ? Math.round(currentChunkSize / AEC_CAPTURE_SUBDIVISIONS) : 0;

  await audioContext.audioWorklet.addModule('./js/worklet-processor.js');
  workletNode = new AudioWorkletNode(audioContext, 'concealer-worklet-processor', {
    numberOfInputs: 1,
    numberOfOutputs: 1,
    outputChannelCount: [1],
    processorOptions: { chunkSize: currentChunkSize, outputRingSize: sr * 2, aecChunkSize },
  });

  worker = new Worker('./js/worker-engine.js', { type: 'module' });
  let latestTiming = { avgMs: 0, maxMs: 0 };
  worker.onmessage = (event) => {
    const msg = event.data;
    if (msg.type === 'play') {
      workletNode.port.postMessage({ type: 'play', playMix: msg.playMix }, [msg.playMix.buffer]);
    } else if (msg.type === 'status') {
      latestTiming = msg.timing;
      // The worker's own status loop keeps ticking every 500ms regardless of
      // pause() (it's a separate thread, unaffected by the main-thread
      // AudioContext being suspended) - skip applying it to the UI while
      // paused so "Paused" isn't immediately overwritten back to "Running".
      // Nothing is actually changing underneath during a pause anyway (no
      // new chunks are reaching the worker), so there's nothing lost by not
      // re-rendering it.
      if (!paused) {
        updateStatus(msg.status, msg.timing);
        updateEchoCalibrationUI(msg.echoCalibration);
        if (DEBUG_MODE && msg.debug) updateConcealerViz(msg.debug);
      }
    } else if (msg.type === 'error') {
      els.status.textContent = `Engine error: ${msg.message}`;
    } else if (msg.type === 'ready') {
      // "Start from pre-filled queue"/"...(debug voice only)" are each a
      // persistent intent, not a one-shot action - if either is checked,
      // every fresh engine (including after a Stop/Play, since stop() tears
      // the whole worker down and a new one starts with an empty memory)
      // starts with a pre-filled set already in place. That fetch/load
      // itself happened earlier, in ensureEngine() below, bundled straight
      // into the 'init' message this 'ready' is the reply to - NOT here,
      // which used to race the engine already processing live audio on an
      // empty memory queue for however long that fetch took. See its own
      // listeners further below for the "already running, queue has clips"
      // confirm-then-swap case - unrelated to this 'ready' handler.
      els.status.textContent = 'Running';
    } else if (msg.type === 'denoiseRequest') {
      // Relay to the separate denoiser worker (see below) rather than
      // handling it here - the whole point is that this heavy inference
      // must never run on worker-engine.js's own thread.
      if (denoiserWorker) denoiserWorker.postMessage(msg, [msg.y.buffer]);
      else worker.postMessage({ type: 'denoiseError', id: msg.id, message: 'denoiser worker not available' });
    } else if (msg.type === 'debugMemoryClip' && DEBUG_MODE) {
      playDebugMemoryClip(msg.clip, msg.sr);
    } else if (msg.type === 'rtVad' && DEBUG_MODE) {
      // Sent every chunk (~50ms), not on the ~500ms status-poll cadence
      // everything else in updateConcealerViz runs on - see worker-engine.js's
      // drainQueue. Updated directly here (not gated on `paused` the way
      // updateStatus/updateConcealerViz are) since drainQueue itself simply
      // doesn't run while paused, so this naturally freezes on its own.
      if (els.vizRtVad) els.vizRtVad.classList.toggle('viz-block-active', Boolean(msg.voiceActive));
      if (vadTraceView) vadTraceView.pushValue(Boolean(msg.voiceActive));
    } else if (msg.type === 'specFrame' && specViews) {
      // Same "every chunk, not gated on paused" reasoning as rtVad above -
      // drainQueue stops producing these on its own once paused.
      // msg.onset/msg.seriesStart (see worker-engine.js's drainQueue/
      // stream.js's concealerOnset/concealerSeriesStart) - only the
      // "Concealer" row gets the vertical marker, since that's the one
      // row where "a concealer was just sent" is itself the event being
      // marked. seriesStart draws in a different color (see
      // spectrogram.js's SpectrogramView.pushColumn) so a series boundary
      // reads differently from a mid-series continuation at a glance.
      specViews.mic.pushColumn(msg.mic);
      if (specViews.micAec && msg.micAec) specViews.micAec.pushColumn(msg.micAec);
      specViews.concealer.pushColumn(msg.concealer, { onset: msg.onset, seriesStart: msg.seriesStart });
      specViews.noise.pushColumn(msg.noise);
    } else if (msg.type === 'levelFrame') {
      // Separate from specFrame above - the level meters now live in the
      // Concealer panel, not Visualization, and keep updating even while
      // Visualization (specViews) is off (see worker-engine.js's drainQueue).
      updateLevelMeters(msg.sourceLevelDb, msg.concealerLevelDb);
    }
  };
  workletNode.port.onmessage = (event) => {
    const msg = event.data;
    if (msg.type === 'chunk') {
      worker.postMessage({ type: 'chunk', chunk: msg.chunk }, [msg.chunk.buffer]);
    } else if (msg.type === 'aecChunk') {
      // "Speaker mode"'s finer-grained capture tap - see worklet-processor.js's
      // own aecInputBuf comment and worker-engine.js's handleAecChunk. Only
      // ever sent instead of (never alongside) 'chunk' above.
      worker.postMessage({ type: 'aecChunk', chunk: msg.chunk }, [msg.chunk.buffer]);
    } else if (msg.type === 'levels') {
      els.inLevelFill.style.width = `${msg.in}%`;
      els.outLevelFill.style.width = `${msg.out}%`;
    }
  };

  // Denoiser inference runs in its own dedicated Worker (its own OS
  // thread), never on worker-engine.js's - a single Worker has only one
  // thread, so even a "fire and forget" call to the denoiser there would
  // still block real-time chunk processing for as long as inference takes
  // (measured: up to ~1s). This is the fix for that; see
  // denoiser-proxy.js's header comment for the full explanation.
  const denoiserPath = DENOISER_MODEL_PATHS[els.denoiserSelect.value]; // undefined for "none"
  if (denoiserPath) {
    denoiserWorker = new Worker('./js/denoiser-worker.js', { type: 'module' });
    denoiserWorker.onmessage = (event) => {
      const msg = event.data;
      if (msg.type === 'denoiseResult' || msg.type === 'denoiseError') {
        worker.postMessage(msg, msg.result ? [msg.result.buffer] : []);
      } else if (msg.type === 'error') {
        els.status.textContent = `Denoiser failed to load: ${msg.message}`;
        worker.postMessage({ type: 'denoiserInitError', message: msg.message });
      }
    };
    denoiserWorker.postMessage({ type: 'init', path: denoiserPath, sr });
  }

  // "Start from pre-filled queue"/"...(debug voice only)" (debug.html
  // only) - fetched HERE, before 'init' is even sent, and bundled straight
  // into that same message below as a Transferable (initialMemoryBuffer)
  // so worker-engine.js's init() can populate the concealer's memory
  // synchronously, before it ever posts back 'ready' - i.e. before the
  // engine can process a single real-time chunk. This used to instead
  // fetch AFTER 'ready' (see the 'ready' message handler above), racing
  // the engine already starting to process live audio on an empty memory
  // queue for however long that fetch took - fine on a fast/warm-cache
  // connection, not guaranteed on a slower one.
  let initialMemoryBuffer = null;
  if (DEBUG_MODE) {
    const useDebugVoice = Boolean(els.prefillDebugVoiceToggle && els.prefillDebugVoiceToggle.checked);
    const toggle = useDebugVoice ? els.prefillDebugVoiceToggle : els.prefillMemoryToggle;
    try {
      initialMemoryBuffer = await fetchPrefilledMemoryBuffer();
    } catch (e) {
      if (toggle) toggle.checked = false;
      els.status.textContent = `Failed to load the pre-filled memory queue: ${e.message}`;
    }
  }

  worker.postMessage({
    type: 'init',
    initialMemoryBuffer,
    config: {
      sr,
      vadType: els.vadTypeSelect.value, // 'ten' (default) or 'silero' - see worker-engine.js's init()
      denoiserEnabled: Boolean(denoiserPath),
      // "FbdeDM" - same FbDM model as the plain denoiser option (see
      // denoiser-models.js), plus the de-esser pre-processing step (see
      // deesser.js), run first in granspeechmask.js's _feedMemory.
      deEsserEnabled: els.denoiserSelect.value === 'fbdedm',
      concealingThreshold: rateToThreshold(els.concealingRate.value),
      concealerMemoryThreshold: purityToThreshold(els.concealerMemoryRate.value),
      fadeDuration: smoothnessToFadeDuration(els.concealingSmoothness.value),
      concealingOverlapMinRatio: overlapStopRatios(els.concealingOverlap.value).minRatio,
      concealingOverlapMaxRatio: overlapStopRatios(els.concealingOverlap.value).maxRatio,
      // "Rank decay" (debug.html only, 'rank' bed strategy only - see
      // granspeechmask.js's getConcealer/_rankWeights) - null-safe since
      // index.html has no such control, same reasoning as speakerModeEnabled
      // below. Defaults to 0.05 - decorrelated from concealerBedSpread
      // below, each bed strategy keeping its own independent knob/default.
      concealerRankDecay: els.concealerRankDecay ? parseFloat(els.concealerRankDecay.value) : 0.05,
      // "Bed strategy" dropdown (debug.html only - see granspeechmask.js's
      // _rankWeightedPicks/_primaryBedPicks) - null-safe like
      // concealerRankDecay above. Defaults to 'bed' (with concealerBedSpread
      // 15 clips and concealerBedRatio 0.15, i.e. close to but not exactly
      // its own slider's +13dB rounded default - see concealerDbToBedRatio
      // below) - settled on after tuning this extensively via debug.html
      // as the real production default, not just a debug-only experiment.
      concealerBedStrategy: els.concealerBedStrategySelect ? els.concealerBedStrategySelect.value : 'bed',
      // "Bed spread" (debug.html only, 'bed' bed strategy only - see
      // granspeechmask.js's _primaryBedPicks) - a plain clip count, not a
      // 0-1 fraction of the live memory queue's own size. Null-safe like
      // concealerRankDecay above. Defaults to 15 - decorrelated from
      // concealerRankDecay above.
      concealerBedSpread: els.concealerBedSpread ? parseFloat(els.concealerBedSpread.value) : 15,
      // "Concealer/Bed ratio (dB)" (debug.html only, 'bed' bed strategy
      // only - see granspeechmask.js's _primaryBedWeights) - null-safe like
      // concealerRankDecay above. The slider itself is in dB, rounded to
      // whole numbers (see bedRatioDbToRatio's own comment for why);
      // worker-engine.js/granspeechmask.js still take the underlying plain
      // 0-1 ratio unchanged, so it's converted here (concealerDbToBedRatio,
      // not bedRatioDbToRatio directly - see its own comment for the sign
      // flip between the two). Defaults to +13dB (ratio ~0.1389) - a
      // deliberate rounding of the previous plain-ratio default (0.15, i.e.
      // 12.6dB concealer-relative) for a cleaner slider default, not a
      // re-tune - see concealerBedStrategy just above.
      concealerBedRatio: els.concealerBedRatio ? concealerDbToBedRatio(parseFloat(els.concealerBedRatio.value)) : 0.15,
      // "Echo decay"/"Random delay"/"Echo delay (s)"/"Echo delay range (s)"
      // (debug.html only - see concealer-echo.js) - null-safe like
      // concealerRankDecay above. Defaults to 0.3 decay, Random delay
      // unchecked (the cheap fixed-interval comb filter - see concealer-
      // echo.js's own header), fixed delay 0.3s - settled on after tuning
      // this via debug.html, same as the bed strategy defaults above.
      concealerEchoDecay: els.concealerEchoDecay ? parseFloat(els.concealerEchoDecay.value) : 0.3,
      concealerEchoVadGated: els.concealerEchoVadGatedToggle ? els.concealerEchoVadGatedToggle.checked : true,
      concealerEchoVadFadeSeconds: els.concealerEchoVadFade ? parseFloat(els.concealerEchoVadFade.value) : 0.3,
      concealerEchoRandomDelay: Boolean(els.concealerEchoRandomDelayToggle && els.concealerEchoRandomDelayToggle.checked),
      concealerEchoDelaySeconds: els.concealerEchoDelayFixed ? parseFloat(els.concealerEchoDelayFixed.value) : 0.3,
      concealerEchoMinDelaySeconds: els.concealerEchoDelayMin ? parseFloat(els.concealerEchoDelayMin.value) : 0.3,
      concealerEchoMaxDelaySeconds: els.concealerEchoDelayMax ? parseFloat(els.concealerEchoDelayMax.value) : 0.3,
      // "Spectral blur"/"Blur kernel"/"Phase randomization" sliders
      // (debug.html only, 'wiener' bed strategy only - see
      // concealer-noise.js's spectralBlurConcealer) - null-safe like
      // concealerRankDecay above. Defaults to 0.7 - an explicit opt-in
      // effect (only applies under the 'wiener' bed strategy), tuned by
      // ear once selected, same as the bed strategy/echo defaults above.
      concealerBlurLevel: els.concealerBlurLevel ? parseFloat(els.concealerBlurLevel.value) : 0.7,
      concealerBlurKernelBins: els.concealerBlurKernelBins ? parseFloat(els.concealerBlurKernelBins.value) : 6,
      concealerBlurPhaseRandom: els.concealerBlurPhaseRandom ? parseFloat(els.concealerBlurPhaseRandom.value) : 0,
      // "Peak-first alignment" checkbox (debug.html only - see
      // granspeechmask.js's pendingSeriesStart/getConcealer) - null-safe
      // like concealerRankDecay above. On by default - settled on after
      // tuning this via debug.html, same as the bed strategy defaults above.
      concealerSeriesStartEnabled: els.concealerSeriesStartToggle ? els.concealerSeriesStartToggle.checked : true,
      // "Level smoothing" checkbox (debug.html only - see
      // granspeechmask.js's levelSmoothingEnabled/getConcealer) - null-safe
      // like concealerRankDecay above. Off by default: unchecked uses only
      // the most recent ~300ms of pendingVoice to decide a concealer clip's
      // playback level (checked restores the pre-existing ~1800ms chunked/
      // gated average) - settled on after comparing the two via the
      // real-pipeline onset figures (300ms window measured consistently
      // lower cost than the old 1800ms average at every onset tested).
      concealerLevelSmoothingEnabled: els.concealerLevelSmoothingToggle ? els.concealerLevelSmoothingToggle.checked : false,
      // Master on/off toggles next to the "Concealer"/"Noise" sur-titles
      // - see stream.js's own comment on concealerEnabled/noiseEnabled
      // for how these differ from the debug-only listen toggles.
      concealerEnabled: els.concealerEnabledToggle.checked,
      noiseEnabled: els.noiseEnabledToggle.checked,
      // The "Noise controls" background bed - which color (see
      // noise-generators.js/speech-shaped-noise.js), its own "Noise
      // level" dB fader (independent of "Concealer level" - explicit
      // request that the two no longer share one control), and the
      // speech-shaped color's own "sensitivity" in seconds (unused by
      // white/pink).
      noiseType: els.noiseTypeSelect.value,
      // The dedicated VAD used only to gate SpeechShapedNoise's calibration
      // input behind "Envelope purity" below (see stream.js's
      // processChunk) - intentionally a SEPARATE dropdown/model instance
      // from "VAD" above (Concealer's own), same "never share a session"
      // reasoning as sourceVad/concealerVad (see worker-engine.js's init()).
      noiseVadType: els.noiseVadTypeSelect.value,
      concealingNoiseLevel: dbToMultiplier(els.noiseLevel.value),
      // Generic "Sensitivity" (every noise color, see level-tracker.js) -
      // separate from concealingNoiseSensitivity below, which is the
      // speech-shaped-only spectral one.
      noiseLevelSensitivitySeconds: noiseLevelSensitivityToSeconds(els.noiseLevelSensitivity.value),
      // Generic "Voice focus" (every noise color, see level-tracker.js and
      // stream.js's processChunk) - 0 = level-tracking VAD gating off
      // entirely (the source level average updates unconditionally, the
      // original/default behavior); separate from "Envelope purity"
      // below, which only gates the speechShaped color's calibration input.
      noiseLevelPurity: purityToThreshold(els.noiseLevelPurity.value),
      // "Match source" checkbox (recorded colors only - water/fxWater,
      // see stream.js's processChunk) - pitch-shifts the active recorded
      // loop to track the live source's spectral centroid.
      matchSource: els.matchSourceToggle.checked,
      concealingNoiseSensitivity: sensitivityToSeconds(els.concealingNoiseSensitivity.value),
      // "Envelope purity" (0-0.9, 0 = VAD gating off entirely - feed
      // the noise generator unconditionally, the original/default
      // behavior) - only the speechShaped color's calibration input is
      // ever gated by this; white/pink ignore feed()'s content outright.
      noiseShapedPurity: purityToThreshold(els.concealingNoisePurity.value),
      concMultiplier: dbToMultiplier(els.concLevel.value),
      // Full volume, not silenced - listenOriginal below is now what decides
      // whether the original mic signal is audible at all (see stream.js's
      // playSum), same role conc_multiplier already plays for the concealer
      // track. Muting it here too, on top of that, would make the "Original
      // audio" toggle turn it on at volume zero - exactly the bug that made
      // toggling it produce no audible change until this was fixed.
      monitorGain: 1.0,
      debugTelemetry: DEBUG_MODE,
      // Master on/off for the "Visualization" panel - see worker-engine.js's
      // own comment on vizEnabled/specAnalyzers for why this is a real
      // disconnect (frees the three SpectrogramAnalyzers' rolling buffers/
      // mel filterbanks, ~1.1MB, and stops the per-chunk FFT+filterbank
      // work entirely), not just a hidden display. Only meaningful when
      // debugTelemetry is true - index.html has no vizEnabledToggle at all.
      vizEnabled: els.vizEnabledToggle ? els.vizEnabledToggle.checked : false,
      // "Speaker mode" - see this file's own section above ensureEngine for
      // why, and echo-canceller.js for the actual algorithm. Constructs/
      // skips the worker's EchoCanceller instance (see worker-engine.js's
      // init()); real production feature, present on both index.html and
      // debug.html - not a debugTelemetry-gated concern like vizEnabled above.
      speakerModeEnabled: Boolean(els.speakerModeToggle && els.speakerModeToggle.checked),
      // So worker-engine.js's handleAecChunk knows how large a block to
      // reassemble from the finer-grained aecChunk slices before handing
      // it to the rest of the pipeline - see that function's own comment.
      chunkSize: currentChunkSize,
      // Always the safe production default here, regardless of what the
      // debug toggles currently show - this engine is shared by BOTH mic and
      // debug sessions (see connectSource()), and ensureEngine() runs once,
      // before we even know which source is about to connect. connectSource
      // itself sends the real, source-aware setListenOriginal/
      // setListenConcealer values immediately after this, for whichever
      // source actually ends up connected first.
      listenOriginal: false,
      listenConcealer: true,
      listenNoise: true,
    },
  }, initialMemoryBuffer ? [initialMemoryBuffer] : []);

  workletNode.connect(audioContext.destination);

  const deviceOut = selectedSpeakerId();
  if (deviceOut && typeof audioContext.setSinkId === 'function') {
    try {
      await audioContext.setSinkId(deviceOut);
    } catch (e) {
      els.outputSinkWarning.textContent = `Could not switch output device: ${e.message}`;
    }
  }
}

// Tears down whichever source (mic or debug file) is currently feeding
// workletNode, if any, then connects `newSource` instead. Never touches
// worker/concealer/memory - that's what lets switching between mic and debug
// replay preserve the memory queue instead of restarting it empty (the
// concealer has no idea its audio's origin changed mid-stream, same as it
// wouldn't notice you switching microphones).
async function connectSource(newSource) {
  if (debugElapsedTimer) {
    clearInterval(debugElapsedTimer);
    debugElapsedTimer = null;
  }
  if (sourceNode) {
    if (typeof sourceNode.stop === 'function') {
      try {
        sourceNode.stop(); // AudioBufferSourceNode (debug) only - MediaStreamAudioSourceNode has no stop()
      } catch {
        // Already ended naturally (onended already fired) - harmless.
      }
    }
    sourceNode.disconnect();
    sourceNode = null;
  }
  if (micStream) {
    micStream.getTracks().forEach((t) => t.stop());
    micStream = null;
  }
  if (els.debugStatus) els.debugStatus.textContent = '';
  if (els.debugProgress) els.debugProgress.hidden = true;
  if (els.debugProgressFill) els.debugProgressFill.style.width = '0%';

  if (newSource === 'debug') {
    const response = await fetch(DEBUG_AUDIO_PATH);
    if (!response.ok) throw new Error(`${response.status} ${response.statusText} (${DEBUG_AUDIO_PATH})`);
    const arrayBuffer = await response.arrayBuffer();
    let audioBuffer = await audioContext.decodeAudioData(arrayBuffer);
    // Force mono, taking only the first channel - matches the mic path,
    // which requests channelCount: 1 from getUserMedia explicitly. Without
    // this, a stereo debug file's default channel handling when connected to
    // workletNode (channelCountMode "max", not forced down to 1) is up to
    // the browser rather than something we control, so a stereo file could
    // behave differently from the mono debug file this was tested with.
    // Rebuilding a genuinely single-channel buffer removes that ambiguity
    // entirely, regardless of how many channels the source file has.
    if (audioBuffer.numberOfChannels > 1) {
      const mono = audioContext.createBuffer(1, audioBuffer.length, audioBuffer.sampleRate);
      mono.copyToChannel(audioBuffer.getChannelData(0), 0);
      audioBuffer = mono;
    }
    sourceNode = audioContext.createBufferSource();
    sourceNode.buffer = audioBuffer;
    sourceNode.connect(workletNode);
    sourceNode.start();
    const startedSourceNode = sourceNode;
    sourceNode.onended = () => {
      // Natural end of the file - same cleanup as pressing a Stop button,
      // but only if debug is STILL the active source and this is still the
      // current node: switching away already replaced sourceNode before
      // this could fire, and a stale onended from the node that switch just
      // discarded shouldn't tear down whatever's now playing instead.
      if (running && activeSource === 'debug' && sourceNode === startedSourceNode) stop();
    };
    const totalS = audioBuffer.duration;
    const startedAt = audioContext.currentTime;
    if (els.debugProgress) els.debugProgress.hidden = false;
    debugElapsedTimer = setInterval(() => {
      const elapsedS = Math.min(totalS, audioContext.currentTime - startedAt);
      if (els.debugStatus) els.debugStatus.textContent = `${elapsedS.toFixed(0)}s / ${totalS.toFixed(0)}s`;
      if (els.debugProgressFill) els.debugProgressFill.style.width = `${(elapsedS / totalS) * 100}%`;
    }, 500);
  } else {
    const micDeviceId = selectedMicId();
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        deviceId: micDeviceId ? { exact: micDeviceId } : undefined,
        // Always unprocessed (matches VAD/level analysis's own need for a
        // flat, unmodified signal) - "Speaker mode"'s echo cancellation is
        // now done ourselves, explicitly, in stream.js's processChunk (see
        // echo-canceller.js), not via this constraint.
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
        channelCount: 1,
      },
    });
    sourceNode = audioContext.createMediaStreamSource(micStream);
    sourceNode.connect(workletNode);
  }

  activeSource = newSource;
  debugMode = newSource === 'debug'; // kept in sync for any other code still reading it

  // The "Source track"/"Concealer track"/"Noise track" playback toggles
  // only exist in debug.html's DOM and are meant to apply ONLY to debug
  // replay - the mic path must always sound exactly like production,
  // regardless of whatever those checkboxes currently show (they're
  // debug.html-only controls with no equivalent/visibility on index.html,
  // so there'd be no way to even notice or fix an unwanted mic-path
  // change if this weren't enforced). Explicitly re-asserting the right
  // value HERE, on every source switch, is what makes that true rather
  // than merely "true until you touch a checkbox while mic is active" -
  // see the toggles' own change listeners, which mirror this same
  // reasoning for the live-adjustment case. Production's real value for
  // "Noise track" is true (unlike the other two) - the noise bed is
  // always meant to be audible in production when its own level is above
  // zero; only debug replay defaults it off for A/B comparison.
  if (worker) {
    if (newSource === 'debug') {
      worker.postMessage({ type: 'setListenOriginal', value: els.listenOriginalToggle?.checked ?? false });
      worker.postMessage({ type: 'setListenConcealer', value: els.listenConcealerToggle?.checked ?? true });
      worker.postMessage({ type: 'setListenNoise', value: els.listenNoiseToggle?.checked ?? false });
    } else {
      worker.postMessage({ type: 'setListenOriginal', value: false });
      worker.postMessage({ type: 'setListenConcealer', value: true });
      worker.postMessage({ type: 'setListenNoise', value: true });
    }
  }
}

// Entry point for both transport rows' Play button. From idle, this is a
// full cold start (ensureEngine() + connectSource()). While a session is
// already running, clicking the INACTIVE source's Play switches to it
// in-place (see connectSource's docstring for why that's memory-preserving)
// and, since picking a different source to listen to implies wanting to
// actually hear it, also resumes if the engine was paused.
async function play(newSource) {
  setAllTransportButtonsDisabled(true);
  els.status.textContent = running
    ? `Switching to ${newSource === 'debug' ? 'debug replay' : 'mic'}…`
    : (newSource === 'debug' ? 'Starting debug replay…' : 'Starting…');

  stopInputPreview();
  if (pingActive) return; // Ping's own finally{} will restore state; don't fight it

  try {
    if (!running) {
      await ensureEngine();
      running = true;
      paused = false;
      setControlsEnabled(false);
      pushSessionLogRow('started'); // appends to the rolling log, not a fresh one - see its own declaration above
      startSessionLogSampling();
      await connectSource(newSource);
    } else {
      if (paused) {
        audioContext.resume();
        paused = false;
        pushSessionLogRow('resumed');
        startSessionLogSampling();
      }
      if (activeSource !== newSource) await connectSource(newSource);
    }
  } finally {
    updateStartStopUI();
  }
}

// Tears down EVERYTHING (worker terminated - and with it, the concealer and
// its whole memory queue - AudioContext closed, mic released, debug source
// stopped) regardless of which source was active. Either transport's Stop
// button calls this same function: there is only one shared engine/memory
// queue underneath both, so there's no such thing as stopping "just" the mic
// side or "just" the debug side - stopping resets both at once.
function stop() {
  setAllTransportButtonsDisabled(true);
  stopSessionLogSampling();
  // stop() only ever runs while running is true (both Stop buttons guard
  // on it before calling this) - no need to check the log has anything in
  // it first, unlike back when it reset to empty on every Start.
  pushSessionLogRow('stopped');
  if (debugElapsedTimer) {
    clearInterval(debugElapsedTimer);
    debugElapsedTimer = null;
  }
  if (worker) {
    worker.postMessage({ type: 'stop' });
    worker.terminate();
    worker = null;
  }
  if (denoiserWorker) {
    denoiserWorker.terminate();
    denoiserWorker = null;
  }
  if (workletNode) {
    workletNode.port.postMessage({ type: 'stop' });
    workletNode.disconnect();
    workletNode = null;
  }
  if (sourceNode) {
    if (typeof sourceNode.stop === 'function') {
      try {
        sourceNode.stop(); // AudioBufferSourceNode (debug) only - MediaStreamAudioSourceNode has no stop()
      } catch {
        // Already ended naturally (onended already fired) - harmless.
      }
    }
    sourceNode.disconnect();
    sourceNode = null;
  }
  if (micStream) {
    micStream.getTracks().forEach((t) => t.stop());
    micStream = null;
  }
  if (audioContext) {
    audioContext.close();
    audioContext = null;
  }
  running = false;
  paused = false;
  activeSource = null;
  debugMode = false;
  els.status.textContent = 'Idle — press ▶ to begin';
  els.progress.textContent = '—';
  els.latency.textContent = '—';
  els.inLevelFill.style.width = '0%';
  els.outLevelFill.style.width = '0%';
  updateEchoCalibrationUI(null);
  if (els.debugStatus) els.debugStatus.textContent = '';
  if (els.debugProgress) els.debugProgress.hidden = true;
  if (els.debugProgressFill) els.debugProgressFill.style.width = '0%';
  resetConcealerViz();
  setControlsEnabled(true);
  updateStartStopUI();
  startInputPreview();
}

// Pause suspends the EXISTING session's AudioContext - unlike stop(), the
// worker, its GranSpeechMask concealer, and everything in its memory queue
// stay fully alive and untouched throughout. Suspending an AudioContext
// halts every node's processing (the worklet's process() calls stop firing,
// so no more 'chunk' messages reach the worker - see worklet-processor.js),
// including a debug-mode AudioBufferSourceNode's playback position, which
// freezes and resumes exactly where it left off - there's no native pause()
// on that node type, so suspending the whole context is the standard way to
// achieve it. The mic stream itself (if any) stays open throughout, so
// resuming needs no new getUserMedia permission prompt and no re-creating
// the worker/concealer from scratch. (Resuming from a pause with the SAME
// source still active is handled inline in play() above, alongside the
// switch-source case - there's no separate resume() since "press this
// source's Play button" covers both.)
function pause() {
  if (!running || paused || !audioContext) return;
  audioContext.suspend();
  paused = true;
  stopSessionLogSampling();
  pushSessionLogRow('paused');
  els.status.textContent = 'Paused';
  updateStartStopUI();
}

// Combines modelsReady, noisePreloadPending, and sileroPreloadPending (see
// their own declarations above) into the two Start buttons' disabled
// state. Only called from idle paths (preloadModels()'s finally,
// updateStartStopUI's !running branch, preloadNoiseIfNeeded/
// preloadSileroIfNeeded below) - once running, updateStartStopUI's own
// per-source pause/resume/switch logic governs disabled instead.
function refreshStartButtonsDisabled() {
  const disabled = !modelsReady || noisePreloadPending || sileroPreloadPending;
  els.startStopBtn.disabled = disabled;
  if (DEBUG_MODE && els.debugStartStopBtn) els.debugStartStopBtn.disabled = disabled;
}

function setAllTransportButtonsDisabled(disabled) {
  els.startStopBtn.disabled = disabled;
  els.stopBtn.disabled = disabled;
  if (DEBUG_MODE && els.debugStartStopBtn) els.debugStartStopBtn.disabled = disabled;
  if (DEBUG_MODE && els.debugStopBtn) els.debugStopBtn.disabled = disabled;
}

// Mic and debug replay are two independent Play/Pause+Stop transports (see
// index.html's/debug.html's .transport-row markup) sharing the ONE engine
// above. Only one source can be actively PLAYING at a time - while one is,
// the other's Play button is fully disabled (not just relabeled), so you
// can't switch out from under whichever source you're actively listening
// to by accident. Pausing the active one un-disables the other: with
// neither actively playing, either Play button is fair game - the active
// source's resumes it, the other's switches to it (see play(), which also
// auto-resumes in that case, since choosing a different source to listen to
// implies wanting to actually hear it). Either Stop button is always
// enabled together and tears down the one shared engine entirely,
// regardless of which source was active.
function updateStartStopUI() {
  if (!running) {
    els.startStopBtn.textContent = '▶';
    els.startStopBtn.title = 'Start';
    els.startStopBtn.setAttribute('aria-label', 'Start');
    els.stopBtn.disabled = true;
    if (DEBUG_MODE && els.debugStartStopBtn) {
      els.debugStartStopBtn.textContent = '▶';
      els.debugStartStopBtn.title = 'Start debug replay';
      els.debugStartStopBtn.setAttribute('aria-label', 'Start debug replay');
    }
    if (DEBUG_MODE && els.debugStopBtn) els.debugStopBtn.disabled = true;
    refreshStartButtonsDisabled(); // both Start buttons - gated on modelsReady/noisePreloadPending, see that function
    return;
  }

  els.stopBtn.disabled = false;
  if (DEBUG_MODE && els.debugStopBtn) els.debugStopBtn.disabled = false;

  const micActive = activeSource === 'mic';
  if (micActive) {
    els.startStopBtn.disabled = false;
    if (paused) {
      els.startStopBtn.textContent = '▶';
      els.startStopBtn.title = 'Resume';
      els.startStopBtn.setAttribute('aria-label', 'Resume');
    } else {
      els.startStopBtn.textContent = '⏸';
      els.startStopBtn.title = 'Pause';
      els.startStopBtn.setAttribute('aria-label', 'Pause');
    }
  } else {
    // Debug replay is the active source - mic's button only comes alive
    // once that's paused (see this function's own docstring above).
    els.startStopBtn.textContent = '▶';
    els.startStopBtn.title = paused ? 'Switch to mic' : 'Pause debug replay first to switch to mic';
    els.startStopBtn.setAttribute('aria-label', 'Switch to mic');
    els.startStopBtn.disabled = !paused;
  }

  if (DEBUG_MODE && els.debugStartStopBtn) {
    const debugActive = activeSource === 'debug';
    if (debugActive) {
      els.debugStartStopBtn.disabled = false;
      if (paused) {
        els.debugStartStopBtn.textContent = '▶';
        els.debugStartStopBtn.title = 'Resume';
        els.debugStartStopBtn.setAttribute('aria-label', 'Resume');
      } else {
        els.debugStartStopBtn.textContent = '⏸';
        els.debugStartStopBtn.title = 'Pause';
        els.debugStartStopBtn.setAttribute('aria-label', 'Pause');
      }
    } else {
      els.debugStartStopBtn.textContent = '▶';
      els.debugStartStopBtn.title = paused ? 'Switch to debug replay' : 'Pause mic first to switch to debug replay';
      els.debugStartStopBtn.setAttribute('aria-label', 'Switch to debug replay');
      els.debugStartStopBtn.disabled = !paused;
    }
  }
}

function setControlsEnabled(enabled) {
  els.micSelect.disabled = !enabled;
  els.speakerSelect.disabled = !enabled;
  els.denoiserSelect.disabled = !enabled;
  els.vadTypeSelect.disabled = !enabled; // same reasoning as denoiserSelect - the backend is fixed for a session's lifetime, no live-switching mid-session
  els.noiseVadTypeSelect.disabled = !enabled; // same reasoning - the noise-purity VAD's backend is also fixed for a session's lifetime
  if (els.speakerModeToggle) els.speakerModeToggle.disabled = !enabled; // same reasoning - the worker's EchoCanceller instance is constructed once at session init() (see worker-engine.js), not live-switchable mid-session
  if (els.triggerIntervalSelect) els.triggerIntervalSelect.disabled = !enabled; // same reasoning - the worklet/worker's chunk size is fixed at session init() (currentChunkSize), not live-switchable mid-session
  els.pingBtn.disabled = !enabled;
  // Concealing rate, concealer memory rate, concealing smoothness,
  // concealing overlap, concealing noise, and concealer level stay enabled
  // while running - they're live-adjustable (see the worker message
  // handlers below), same as the Python GUI.
}

// ── Latency display: in + out + algo, mirrors amods.gui._refresh_status ──
function updateStatus(status, timing) {
  if (status.target != null) {
    els.progress.textContent = `${status.progress} / ${status.target}`;
  } else {
    els.progress.textContent = String(status.progress);
  }
  if (!status.ready) {
    els.status.textContent = `Waiting for memory to warm up (${status.progress}/${status.threshold}) before concealing starts`;
  } else {
    els.status.textContent = 'Running';
  }

  // Output latency: AudioContext.outputLatency is a live, more accurate
  // estimate where supported; baseLatency is the spec-guaranteed minimum,
  // used as a fallback.
  const outLatencyS = audioContext ? (audioContext.outputLatency ?? audioContext.baseLatency ?? 0) : 0;
  const outMs = outLatencyS * 1000;

  // Input latency: the Web Audio API has no direct equivalent of
  // PortAudio's input_stream.latency, but the mic->worker handoff has a
  // real, always-known contribution of its own - the worklet only forwards
  // a chunk once currentChunkSize samples have accumulated (see its own
  // "Decision interval" comment - this shrinks along with it, which is the
  // whole point of that control). On top of that, MediaStreamTrack.
  // getSettings().latency reports the browser/OS's own hardware capture
  // latency where available (reliability varies a lot by platform - e.g.
  // often unpopulated for real devices on Linux), so it's added in only
  // when present rather than assumed to be 0.
  const bufferMs = audioContext ? (currentChunkSize / audioContext.sampleRate) * 1000 : 0;
  const track = micStream ? micStream.getAudioTracks()[0] : null;
  const settings = track && track.getSettings ? track.getSettings() : {};
  const hwLatencyMs = typeof settings.latency === 'number' ? settings.latency * 1000 : 0;
  const inMs = bufferMs + hwLatencyMs;

  const totalMs = inMs + outMs + timing.avgMs;
  els.latency.textContent =
    `~${totalMs.toFixed(0)} ms  (in ${inMs.toFixed(0)} ms + out ${outMs.toFixed(0)} ms + algo ` +
    `${timing.avgMs.toFixed(1)}/${timing.maxMs.toFixed(1)} ms avg/max)`;
}

// Present on both index.html and debug.html (a real production concern,
// not a debug-only one) - shows while stream.js's Concealer ramp is active
// (see its own CONCEALER_RAMP_SECONDS comment), hidden the rest of the
// time (calibration === null: Speaker mode off, ramp not started yet
// because Concealer hasn't had anything to play, or already finished).
function updateEchoCalibrationUI(calibration) {
  if (!els.echoCalibrationRow) return;
  if (!calibration) {
    els.echoCalibrationRow.hidden = true;
    return;
  }
  els.echoCalibrationRow.hidden = false;
  const seconds = Math.max(1, Math.ceil(calibration.remainingS));
  if (els.echoCalibrationCountdown) els.echoCalibrationCountdown.textContent = `${seconds}s`;
  if (els.echoCalibrationProgressFill) {
    els.echoCalibrationProgressFill.style.width = `${Math.round(calibration.progressFraction * 100)}%`;
  }
}

// ── Concealer visualization (DEBUG_MODE only) ──────────────────────────────
// Purely illustrative - reflects worker-engine.js's periodic debugSnapshot()
// (see granspeechmask.js/stream.js), never drives any actual behavior. The
// underlying computation (memVadSeq/memVadDurationMs) is untouched by any
// of this - these constants and timeouts only control how long the display
// keeps something visible, not how long anything actually takes.
const MEM_VAD_MIN_PULSE_MS = 400; // the memory branch's own VAD step is usually much faster than the 500ms poll interval - without a floor here it would almost never visibly appear at all
const CANDIDATES_DISPLAY_MS = 800; // how long a candidate slot stays colored before reverting to its empty look, not how long the slot itself exists (it always exists)
// How long the memory queue's "grow past its normal slot count, then snap
// back" eviction animation runs - see renderMemoryTransition below. Matches
// viz-enter-pop/viz-exit-shrink's own CSS animation duration so the visual
// growth/shrink and the actual DOM collapse happen at the same moment.
const EVICT_TRANSITION_MS = 700;
// nConcealerBeforeDenoise's current value (ceil(pendingVoiceMaxDuration /
// concealer_duration) = ceil(2/0.3), both fixed in worker-engine.js's
// concealerConfig) - shown before any real telemetry exists so the row is
// never empty, corrected from debug.candidateSlots once a cycle actually
// reports it (in case those constants ever change).
const CANDIDATE_SLOTS_DEFAULT = 7;
// memory_maxlen's current value (worker-engine.js's concealerConfig) - same
// "shown by default, corrected once real telemetry exists" reasoning as
// CANDIDATE_SLOTS_DEFAULT above.
const MEMORY_SLOTS_DEFAULT = 100;
let lastSeenMemVadSeq = 0; // 0 means "no cycle observed yet" - matches GranSpeechMask's own starting value, so the very first status poll after Start never fires a spurious pulse
let lastSeenFeedCycleSeq = 0;
let lastKnownCandidateSlots = CANDIDATE_SLOTS_DEFAULT;
let lastKnownMemorySlots = MEMORY_SLOTS_DEFAULT;
// How many of the memory queue's most-recently-added entries to force green
// (mirroring the candidates row's own green) until greenFlashUntil - set
// together whenever a cycle adds anything, read on every render below.
let memoryFlashCount = 0;
let memoryFlashUntil = 0;
// The memory-dots block below re-renders (full innerHTML replace) on every
// ~500ms status tick, not just once when a flash starts - and CANDIDATES_
// DISPLAY_MS (800ms) outlives a single tick, so without this flag the same
// entries would get their entering animation class re-applied to freshly-
// recreated elements on the next tick too, restarting the CSS animation from
// scratch (visible as the dots growing twice in a row instead of once). Set
// true right after the first render that includes the flash (which may be
// the eviction-transition render below, if this cycle evicted anything, or
// otherwise the plain per-tick render), cleared whenever a new flash window
// begins.
let memoryFlashAnimated = false;
// debug.memory always reflects the post-merge state - by the time a cycle's
// evicted entries show up here, GranSpeechMask has already dropped them from
// its own array, so there is no "real" data left to animate them with. This
// holds the previous tick's debug.memory (captured at the end of every tick,
// below) purely so that WHEN an eviction is detected, we still have each
// evicted entry's actual last-seen classification (cooldown/tooCloseToBuffer)
// to render it fading out with, rather than guessing. Feed cycles are spaced
// seconds apart in practice (far more than the ~500ms poll interval), so
// "previous tick" reliably means "just before this cycle's merge".
let previousMemorySnapshot = [];
// Sitting at Date.now() + EVICT_TRANSITION_MS while an eviction's grow/shrink
// animation (see renderMemoryTransition) is on screen - the plain per-tick
// render at the bottom of updateConcealerViz backs off until this passes, so
// it doesn't collapse the transitional (over-100) view before the animation
// has had a chance to play.
let evictTransitionUntil = 0;

function renderDots(container, dotSpecs) {
  if (!container) return;
  container.innerHTML = dotSpecs
    .map(({ cls, title, index }) => {
      // Only memory-queue dots that correspond to a real, currently-live
      // memory entry carry `index` (see classifyMemoryEntry) - that's what
      // makes them clickable (see the delegated click listener below) and
      // everything else (empty/reserved slots, entries mid-eviction-fade-out)
      // inert, since there'd be nothing live left to play for those.
      const dataAttr = index != null ? ` data-mem-index="${index}"` : '';
      return `<span class="viz-dot ${cls}" title="${title || ''}"${dataAttr}></span>`;
    })
    .join('');
}

function emptyCandidateDots(count) {
  return Array.from({ length: count }, () => ({ cls: 'viz-dot-empty', title: 'empty slot' }));
}

function emptyMemoryDots(count) {
  return Array.from({ length: count }, () => ({ cls: 'viz-dot-empty', title: 'empty slot' }));
}

// A cycle can add at most candidateSlots entries (that's every candidate
// passing VAD), and evicts exactly that many once the queue is full - so the
// queue's rendered DOM element count needs to be able to reach maxlen +
// candidateSlots without ever growing the number of flex-wrapped rows versus
// what's shown at rest. Rendering that many elements at ALL times (idle,
// normal, mid-transition), padding with invisible-but-space-reserving
// placeholders wherever the real content doesn't fill it, keeps the
// rectangle's row count constant - so a transition never pops a new row into
// existence only to have it vanish again once eviction finishes.
function reservedMemoryDots(count) {
  return Array.from({ length: Math.max(0, count) }, () => ({ cls: 'viz-dot-reserved', title: '' }));
}

function classifyMemoryEntry(entry, i, debug) {
  // i is -1 for entries rendered from previousMemorySnapshot mid-eviction
  // (see renderMemoryTransition's evictedSpecs) - those have already been
  // dropped from the concealer's real memory array by the time we see them,
  // so there's no live index left to request playback for.
  const index = i >= 0 ? i : undefined;
  // An entry can be actively selected more than once at a time - see
  // granspeechmask.js's activeSelections comment: concealingCountdown can
  // expire before a clip's own audio has finished draining out of
  // pendingConc, letting a new selection genuinely overlap a still-playing
  // one in the real output mix, not just replace it.
  if (debug?.selectedIndices?.includes(i)) return { cls: 'viz-dot-blue', title: 'currently active - click to play', index };
  if (entry.cooldown > 0) return { cls: 'viz-dot-orange', title: `on hold - reused ${entry.cooldown} cycles ago - click to play`, index };
  if (entry.tooCloseToBuffer) return { cls: 'viz-dot-orange', title: 'on hold - too close to the live buffer - click to play', index };
  return { cls: 'viz-dot-neutral', title: 'available - click to play', index };
}

// The queue's normal, fixed-slot-count render - used both on every plain
// status tick and as the "snap back to size" step right after an eviction's
// transition animation finishes (see renderMemoryTransition).
function renderMemoryQueue(debug) {
  const memory = debug.memory || [];
  lastKnownMemorySlots = debug.memoryMaxlen || lastKnownMemorySlots;
  const flashing = Date.now() < memoryFlashUntil;
  const flashFromIndex = memory.length - memoryFlashCount;
  const animateThisRender = flashing && !memoryFlashAnimated;
  const candidateSlots = debug.candidateSlots || lastKnownCandidateSlots;
  const slots = Array.from({ length: lastKnownMemorySlots }, (_, i) => {
    if (i >= memory.length) return { cls: 'viz-dot-empty', title: 'empty slot' };
    if (flashing && i >= flashFromIndex) {
      const enterClass = animateThisRender ? ' viz-dot-entering' : '';
      return { cls: `viz-dot-green${enterClass}`, title: 'just added to memory - click to play', index: i };
    }
    return classifyMemoryEntry(memory[i], i, debug);
  });
  renderDots(els.vizMemoryDots, [...slots, ...reservedMemoryDots(candidateSlots)]);
  if (animateThisRender) memoryFlashAnimated = true;
}

// Plays the "grow past the normal slot count, then snap back" animation: the
// entries actually being evicted (their last-known look, from
// previousMemorySnapshot) render fading out at the far left, at the same
// moment the newly-added entries pop in at the far right - past the queue's
// normal end, not in place of anything - so the queue is visibly longer
// (maxlen + evictedSpecs.length dots) for EVICT_TRANSITION_MS. Once that
// timer fires, renderMemoryQueue's normal fixed-length render takes over
// again; since post-merge memory is exactly evictedSpecs-stripped-from-the-
// front, the remaining dots are already in their final resting positions -
// removing the (by-then invisible) faded-out prefix just closes the gap.
function renderMemoryTransition(evictedSpecs, debug) {
  const memory = debug.memory || [];
  const flashFromIndex = memory.length - memoryFlashCount;
  const exitingSpecs = evictedSpecs.map(({ cls, title }) => ({ cls: `${cls} viz-dot-exiting`, title }));
  const newSpecs = memory.map((entry, i) => {
    if (i >= flashFromIndex) return { cls: 'viz-dot-green viz-dot-entering', title: 'just added to memory - click to play', index: i };
    return classifyMemoryEntry(entry, i, debug);
  });
  // Same total element count as the normal render (maxlen + candidateSlots) -
  // just with fewer reserved placeholders this time, since evictedSpecs is
  // temporarily occupying part of that reserved room instead of sitting idle.
  const candidateSlots = debug.candidateSlots || lastKnownCandidateSlots;
  const reserved = reservedMemoryDots(candidateSlots - exitingSpecs.length);
  renderDots(els.vizMemoryDots, [...exitingSpecs, ...newSpecs, ...reserved]);
  memoryFlashAnimated = true; // the entering pop-in for the new tail already played above - the follow-up renderMemoryQueue call must not replay it
}

// Adds the active class right away, then removes it after durationMs -
// restarting the timer if called again before the previous one fired, so
// back-to-back pulses don't cut each other's display time short.
function pulseActive(el, durationMs) {
  if (!el) return;
  el.classList.add('viz-block-active');
  clearTimeout(el.__pulseTimeout);
  el.__pulseTimeout = setTimeout(() => el.classList.remove('viz-block-active'), durationMs);
}

// Like pulseActive, but for a row of dots: shows dotSpecs immediately, then
// reverts to idleSpecs after durationMs - "reverts to", not "clears to
// nothing", so the slots themselves are always present (see
// CANDIDATE_SLOTS_DEFAULT above) and only their fill ever changes.
function pulseDots(container, dotSpecs, durationMs, idleSpecs) {
  if (!container) return;
  renderDots(container, dotSpecs);
  clearTimeout(container.__pulseTimeout);
  container.__pulseTimeout = setTimeout(() => renderDots(container, idleSpecs), durationMs);
}

// Both rows are "there by default", even before Start is ever pressed -
// not tied to any worker message.
if (DEBUG_MODE && els.vizCandidates) renderDots(els.vizCandidates, emptyCandidateDots(lastKnownCandidateSlots));
if (DEBUG_MODE && els.vizMemoryDots) {
  renderDots(els.vizMemoryDots, [...emptyMemoryDots(lastKnownMemorySlots), ...reservedMemoryDots(lastKnownCandidateSlots)]);
  // Delegated (not per-dot) since renderDots fully replaces the container's
  // children on every render - a listener attached to an individual <span>
  // would be gone the next time this queue re-renders. Only dots carrying
  // data-mem-index (see classifyMemoryEntry/renderDots) are live memory
  // entries; clicking an empty/reserved/fading-out one does nothing.
  els.vizMemoryDots.addEventListener('click', (event) => {
    const dot = event.target.closest('[data-mem-index]');
    if (!dot || !worker) return;
    const seriesStart = Boolean(els.vizMemorySeriesStartToggle && els.vizMemorySeriesStartToggle.checked);
    worker.postMessage({ type: 'debugPlayMemoryClip', index: Number(dot.dataset.memIndex), seriesStart });
  });
}

// Debug-visualization only - plays a stored memory clip's actual audio
// (clicked from the memory queue above) directly to the speakers, bypassing
// the whole real-time worklet/mixing pipeline entirely - this is just a
// one-shot preview, not something that should touch pendingConc/recording.
// A dedicated context, separate from the real session's audioContext (same
// idea as previewContext for the idle mic-level meter/Ping below) - reusing
// audioContext directly would mean a click while paused silently produces no
// sound, since a suspended AudioContext doesn't render ANY node's output,
// including a freshly started one. This one is never suspended by pause(),
// so clicking a memory dot plays it regardless of whether the main session
// is running, paused, or (once memory has any entries) even stopped.
let debugPlaybackContext = null;

function playDebugMemoryClip(clip, clipSr) {
  if (!debugPlaybackContext) debugPlaybackContext = new AudioContext();
  if (debugPlaybackContext.state === 'suspended') debugPlaybackContext.resume();
  const buffer = debugPlaybackContext.createBuffer(1, clip.length, clipSr);
  buffer.copyToChannel(clip, 0);
  const src = debugPlaybackContext.createBufferSource();
  src.buffer = buffer;
  // Same gain a real concealer insertion would get in the live pipeline
  // (see conc_multiplier in worker-engine.js/stream.js) - so a clip that
  // sounds too loud/quiet here reflects how it'd actually sound if picked
  // as a real concealer, not just its own raw recorded level.
  const gain = debugPlaybackContext.createGain();
  gain.gain.value = dbToMultiplier(els.concLevel.value);
  src.connect(gain);
  gain.connect(debugPlaybackContext.destination);
  src.start();
}

// "Source"/"Concealer" level meter + their difference (debug.html only -
// in the Concealer panel, below "Concealer level"'s own fader - see
// worker-engine.js's drainQueue/level-tracker.js's rmsToDb). Three
// vertical bars read against a fixed dB-tick scale (see .level-meter-axis
// in style.css) instead of a live-updating number - deliberately no
// per-chunk text readout, since exact precision isn't the point, just a
// quick visual compare. sourceDb/concealerDb are dBFS, already floored at
// -60 (see rmsToDb) - METER_MIN_DB here just needs to match that floor so
// a bar bottoms out EMPTY exactly at true silence, not partway down it.
// Difference gets its own smaller +/-12dB scale (DIFF_MAX_DB) rather than
// sharing -60..0, since a typical gap is much smaller than that whole
// range and would otherwise read as a near-empty bar every time. Unlike
// the other two (always bottom-anchored), the diff bar is centered on 0
// (see .level-meter-diff-center in style.css) and grows up (Concealer
// louder) or down (Source louder) from there - its color reinforces the
// same direction rather than being the only way to read it.
const METER_MIN_DB = -60;
const METER_MAX_DB = 0;
const DIFF_MAX_DB = 12;
// Below this, the two levels are close enough that calling one "louder"
// would just be noise-floor jitter, not a real difference - the diff bar
// reads as neutral gray instead of flickering green/blue at a near-0 Δ.
const METER_DIFF_FLAT_DB = 0.5;
function dbToMeterPct(db) {
  const clamped = Math.min(METER_MAX_DB, Math.max(METER_MIN_DB, db));
  return ((clamped - METER_MIN_DB) / (METER_MAX_DB - METER_MIN_DB)) * 100;
}
function updateLevelMeters(sourceDb, concealerDb) {
  if (typeof sourceDb !== 'number' || typeof concealerDb !== 'number') return;
  lastSourceDb = sourceDb;
  lastConcealerDb = concealerDb;
  if (els.levelMeterSourceFill) els.levelMeterSourceFill.style.height = `${dbToMeterPct(sourceDb)}%`;
  if (els.levelMeterConcealerFill) els.levelMeterConcealerFill.style.height = `${dbToMeterPct(concealerDb)}%`;

  const diffDb = concealerDb - sourceDb;
  // Same green/blue as the Source/Concealer fills above, so the diff
  // bar's color reads as "which one is ahead right now" rather than an
  // abstract +/-.
  const color = diffDb > METER_DIFF_FLAT_DB ? '#3b82f6' : diffDb < -METER_DIFF_FLAT_DB ? '#22c55e' : '#6b7280';
  if (els.levelMeterDiffFill) {
    const halfPct = (Math.min(DIFF_MAX_DB, Math.abs(diffDb)) / DIFF_MAX_DB) * 50;
    els.levelMeterDiffFill.style.background = color;
    els.levelMeterDiffFill.style.height = `${halfPct}%`;
    if (diffDb >= 0) {
      // Concealer louder - grows up from the center line.
      els.levelMeterDiffFill.style.top = 'auto';
      els.levelMeterDiffFill.style.bottom = '50%';
    } else {
      // Source louder - grows down from the center line.
      els.levelMeterDiffFill.style.bottom = 'auto';
      els.levelMeterDiffFill.style.top = '50%';
    }
  }
}

// Shared by both buttons - there's nothing to download OR clear once the
// log is empty, so they're always enabled/disabled together.
function updateLogButtonsDisabled() {
  const empty = sessionLog.length === 0;
  if (els.downloadLogsBtn) els.downloadLogsBtn.disabled = empty;
  if (els.clearLogsBtn) els.clearLogsBtn.disabled = empty;
}

// One CSV row: an ISO timestamp (explicit, unambiguous even across a
// download opened much later), the latest known Source/Concealer dB
// readings (blank if none have arrived yet - e.g. a "started" row logged
// before the first 'levelFrame'), and an event name for lifecycle rows
// ('' for the plain once-a-second samples in between).
function pushSessionLogRow(event) {
  sessionLog.push({
    timestamp: new Date().toISOString(),
    sourceDb: lastSourceDb,
    concealerDb: lastConcealerDb,
    event: event || '',
  });
  while (sessionLog.length > SESSION_LOG_MAX_ROWS) sessionLog.shift(); // oldest rows first - see SESSION_LOG_BYTE_LIMIT's own comment
  updateLogButtonsDisabled();
  persistSessionLog();
}

function startSessionLogSampling() {
  stopSessionLogSampling();
  sessionLogTimer = setInterval(() => pushSessionLogRow(''), 1000);
}

// Also called on pause (no new levels worth sampling while frozen) and
// stop/unload - setInterval otherwise keeps firing forever.
function stopSessionLogSampling() {
  if (sessionLogTimer) {
    clearInterval(sessionLogTimer);
    sessionLogTimer = null;
  }
}

// No field here (ISO timestamp, a plain decimal, or one of the four fixed
// event names below) can ever contain a comma, so plain unquoted CSV stays
// valid while reading cleaner in a text editor than quoted fields would.
function downloadSessionLog() {
  if (sessionLog.length === 0) return;
  const rows = sessionLog.map((row) => [
    row.timestamp,
    row.sourceDb === null ? '' : row.sourceDb.toFixed(1),
    row.concealerDb === null ? '' : row.concealerDb.toFixed(1),
    row.event,
  ].join(','));
  const csv = [`timestamp,source_db,concealer_db,event`, ...rows].join('\n');
  const blob = new Blob([csv], { type: 'text/csv' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  // Timestamped by download time, not the oldest row's - the log is now a
  // rolling multi-day history (see SESSION_LOG_BYTE_LIMIT), not one
  // play-through's worth, so "when this file was produced" is the more
  // useful name than "when its oldest surviving row happened to be".
  a.download = `amods-session-log-${new Date().toISOString().replace(/[:.]/g, '-')}.csv`;
  a.click();
  URL.revokeObjectURL(url);
}

// Permanent, no undo - confirm first, same as any other one-click delete.
// Only the stored log is affected: lastSourceDb/lastConcealerDb (and so
// the live meter itself) are untouched, and a session already running
// keeps sampling into the now-empty log right on its next tick.
function clearSessionLog() {
  if (sessionLog.length === 0) return;
  if (!window.confirm('Clear the stored session log? This cannot be undone.')) return;
  sessionLog = [];
  updateLogButtonsDisabled();
  persistSessionLog();
}

if (els.downloadLogsBtn) els.downloadLogsBtn.addEventListener('click', downloadSessionLog);
if (els.clearLogsBtn) els.clearLogsBtn.addEventListener('click', clearSessionLog);

function updateConcealerViz(debug) {
  // vizRtVad is NOT updated here anymore - it now reacts live to the
  // worker's own dedicated per-chunk 'rtVad' message (see worker.onmessage
  // above) instead of this ~500ms poll, so it visibly lights up/off at
  // real detection speed (~50ms) rather than in up-to-500ms-late steps.

  // The block's own status dot (purple, like every other block) says "the
  // concealing branch is active"; the separate blue dot after the label
  // specifically says "and a memory entry is currently selected" - same
  // color and same timing (both driven by this one `concealing` value) as
  // that entry's own blue dot in the memory queue below, to visually tie
  // the two together.
  const selectedIndices = debug.selectedIndices || [];
  const concealing = selectedIndices.length > 0;
  if (els.vizSelection) els.vizSelection.classList.toggle('viz-block-active', concealing);
  if (els.vizSelectionDot) {
    els.vizSelectionDot.className = `viz-dot ${concealing ? 'viz-dot-blue' : 'viz-dot-empty'}`;
    els.vizSelectionDot.title = concealing
      ? `memory index #${selectedIndices.join(', #')} ${selectedIndices.length > 1 ? 'are' : 'is'} active`
      : 'no clip currently active';
  }

  // The denoise pass is fast enough in practice that a live elapsed-time
  // readout isn't worth the label-width juggling it used to require - the
  // status dot lighting up for exactly as long as denoiseRunning is true is
  // enough on its own to show when it starts and ends.
  if (els.vizDenoise) els.vizDenoise.classList.toggle('viz-block-active', Boolean(debug.denoiseRunning));

  // A new feed cycle starting is when we first know how many candidates
  // there will be (candidateSlots is a fixed constant, not counted after
  // the fact). The slots themselves are already visible by default (see
  // module init above) - this just makes sure they're back to empty/white
  // right as a new cycle begins, in case stale colors from a previous
  // cycle's display window are still showing.
  if (debug.feedCycleSeq != null && debug.feedCycleSeq > lastSeenFeedCycleSeq) {
    lastSeenFeedCycleSeq = debug.feedCycleSeq;
    lastKnownCandidateSlots = debug.candidateSlots || lastKnownCandidateSlots;
    if (els.vizCandidates) clearTimeout(els.vizCandidates.__pulseTimeout);
    renderDots(els.vizCandidates, emptyCandidateDots(lastKnownCandidateSlots));
  }

  // Unlike denoising (which genuinely takes long enough to poll mid-flight),
  // the memory branch's VAD step is over almost instantly - polling for
  // "is it running right now" would essentially never catch it. Instead,
  // memVadSeq incrementing at all tells us a cycle just completed, and we
  // pulse the indicator + candidates for a floor duration regardless of how
  // fast the real step was.
  if (debug.memVadSeq != null && debug.memVadSeq > lastSeenMemVadSeq) {
    lastSeenMemVadSeq = debug.memVadSeq;
    const candidates = debug.lastCandidates || [];
    pulseActive(els.vizMemVad, Math.max(debug.memVadDurationMs || 0, MEM_VAD_MIN_PULSE_MS));
    pulseDots(
      els.vizCandidates,
      candidates.map((passed) => ({
        cls: passed ? 'viz-dot-green' : 'viz-dot-red',
        title: passed ? 'passed - added to memory' : 'failed - discarded',
      })),
      CANDIDATES_DISPLAY_MS,
      emptyCandidateDots(candidates.length || lastKnownCandidateSlots)
    );

    // Candidates that passed VAD get pushed onto the end of memory (see
    // GranSpeechMask._feedMemory's merge step - new entries are always
    // appended, and any trimming to stay within memory_maxlen only ever
    // removes from the front) - so the last N = (passed count) entries are
    // exactly this cycle's newly-added ones. Flash them green too, for the
    // same duration as the candidates row, so it reads as "these candidates
    // became these memory entries" rather than two unrelated color changes.
    const addedCount = candidates.filter(Boolean).length;
    if (addedCount > 0) {
      memoryFlashCount = addedCount;
      memoryFlashUntil = Date.now() + CANDIDATES_DISPLAY_MS;
      memoryFlashAnimated = false;
      // debug.memory already reflects the post-merge state - if it was
      // already at capacity, adding addedCount entries while staying at
      // that same capacity necessarily evicted addedCount entries from the
      // front (see the comment above: trimming only ever removes from the
      // front). If it wasn't full yet, nothing was evicted, just grown - the
      // plain per-tick render below already handles that case (entries just
      // pop in at the tail, the queue itself isn't at its limit yet).
      const maxlen = debug.memoryMaxlen || lastKnownMemorySlots;
      const evictCount = (debug.memory || []).length >= maxlen ? addedCount : 0;
      if (evictCount > 0) {
        const evictedSpecs = previousMemorySnapshot
          .slice(0, evictCount)
          .map((entry) => classifyMemoryEntry(entry, -1, null)); // -1/null: these positions have already shifted out of the new array, so "currently selected" can't apply to them
        clearTimeout(els.vizMemoryDots.__evictTimeout);
        renderMemoryTransition(evictedSpecs, debug);
        evictTransitionUntil = Date.now() + EVICT_TRANSITION_MS;
        els.vizMemoryDots.__evictTimeout = setTimeout(() => {
          evictTransitionUntil = 0;
          renderMemoryQueue(debug);
        }, EVICT_TRANSITION_MS);
      }
    }
  }

  // While an eviction's grow/shrink transition is showing (see above), skip
  // the plain fixed-slot render - it would otherwise immediately overwrite
  // the transitional (over-limit) view with the collapsed one before the
  // animation has had a chance to play. The scheduled setTimeout above (or,
  // if nothing is evicting, this tick's own call right here) takes over once
  // it's safe to.
  if (Date.now() >= evictTransitionUntil) renderMemoryQueue(debug);
  // Captured AFTER this tick's own merge-detection block above (if any) has
  // already read it, so it always holds "memory just before the next merge" -
  // see its declaration for why that's exactly what an eviction render needs.
  previousMemorySnapshot = debug.memory || [];
  if (els.vizMemoryCount) els.vizMemoryCount.textContent = `${(debug.memory || []).length} / ${debug.memoryMaxlen ?? '—'}`;
}

function resetConcealerViz() {
  if (!DEBUG_MODE) return;
  lastSeenMemVadSeq = 0; // so a fresh session's first real cycle pulses again, rather than being mistaken for a repeat of the last session's
  lastSeenFeedCycleSeq = 0;
  memoryFlashCount = 0;
  memoryFlashUntil = 0;
  memoryFlashAnimated = false;
  previousMemorySnapshot = [];
  evictTransitionUntil = 0;
  if (els.vizMemoryDots) clearTimeout(els.vizMemoryDots.__evictTimeout);
  if (els.vizRtVad) els.vizRtVad.classList.remove('viz-block-active');
  if (els.vizSelection) els.vizSelection.classList.remove('viz-block-active');
  if (els.vizSelectionDot) {
    els.vizSelectionDot.className = 'viz-dot viz-dot-empty';
    els.vizSelectionDot.title = 'no clip currently active';
  }
  if (els.vizDenoise) els.vizDenoise.classList.remove('viz-block-active');
  if (els.vizMemVad) {
    els.vizMemVad.classList.remove('viz-block-active');
    clearTimeout(els.vizMemVad.__pulseTimeout);
  }
  if (els.vizCandidates) clearTimeout(els.vizCandidates.__pulseTimeout);
  renderDots(els.vizCandidates, emptyCandidateDots(lastKnownCandidateSlots)); // slots stay visible even when idle/stopped - see module init above
  renderDots(els.vizMemoryDots, [...emptyMemoryDots(lastKnownMemorySlots), ...reservedMemoryDots(lastKnownCandidateSlots)]);
  if (els.vizMemoryCount) els.vizMemoryCount.textContent = '';
}

// ── Event wiring ──────────────────────────────────────────────────────────
els.startStopBtn.addEventListener('click', () => {
  if (running && activeSource === 'mic' && !paused) {
    pause();
  } else {
    // Covers idle (cold start), paused-on-mic (resume), and paused-on-debug
    // (switch to mic + auto-resume) - see play()'s own docstring. This
    // button is disabled by updateStartStopUI() whenever debug is actively
    // (unpaused) playing, so that case never reaches here.
    play('mic').catch((e) => {
      els.status.textContent = `Failed to start: ${e.message}`;
      updateStartStopUI();
    });
  }
});

els.stopBtn.addEventListener('click', () => {
  if (running) stop();
});

if (DEBUG_MODE && els.debugStartStopBtn) {
  els.debugStartStopBtn.addEventListener('click', () => {
    if (running && activeSource === 'debug' && !paused) {
      pause();
    } else {
      play('debug').catch((e) => {
        els.status.textContent = `Failed to start debug replay: ${e.message}`;
        updateStartStopUI();
      });
    }
  });
}

// Keyboard shortcuts - Space/Enter mirror startStopBtn's pause/play halves
// individually (not a toggle, unlike the button's own click handler above)
// so each key always does one thing. +/- and p/m step a slider by exactly
// one of its own `step` increments and dispatch a real 'input' event so
// the slider's existing listener (which formats its label and posts the
// live worker update) runs unchanged - no duplicated logic. Ignored while
// focus is in a form control, so typing/native slider-arrow-key handling
// and button space/enter activation aren't double-handled.
function stepSlider(el, direction) {
  if (!el) return;
  const step = parseFloat(el.step) || 1;
  const min = parseFloat(el.min);
  const max = parseFloat(el.max);
  const next = Math.min(max, Math.max(min, parseFloat(el.value) + direction * step));
  if (next === parseFloat(el.value)) return;
  el.value = next;
  el.dispatchEvent(new Event('input'));
}

window.addEventListener('keydown', (e) => {
  const tag = (e.target && e.target.tagName) || '';
  if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || tag === 'BUTTON') return;

  if (e.key === ' ') {
    if (running && activeSource === 'mic' && !paused) {
      e.preventDefault();
      pause();
    }
  } else if (e.key === 'Enter') {
    if (!(running && activeSource === 'mic' && !paused)) {
      e.preventDefault();
      play('mic').catch((err) => {
        els.status.textContent = `Failed to start: ${err.message}`;
        updateStartStopUI();
      });
    }
  } else if (e.key === '+' || e.key === '=') {
    e.preventDefault();
    stepSlider(els.concLevel, 1);
  } else if (e.key === '-') {
    e.preventDefault();
    stepSlider(els.concLevel, -1);
  } else if (e.key === 'p' || e.key === 'P') {
    e.preventDefault();
    stepSlider(els.concealingRate, 1);
  } else if (e.key === 'm' || e.key === 'M') {
    e.preventDefault();
    stepSlider(els.concealingRate, -1);
  }
});

if (DEBUG_MODE && els.debugStopBtn) {
  els.debugStopBtn.addEventListener('click', () => {
    if (running) stop();
  });
}

els.pingBtn.addEventListener('click', () => onPing());

els.micSelect.addEventListener('change', () => {
  updateWarnings();
  restartInputPreview();
});
els.speakerSelect.addEventListener('change', () => updateWarnings());

// Simple view shows this as a percentage ("50 %") rather than the raw
// 0.1-0.9 value expert view uses - friendlier for the one slider a
// non-expert user actually sees, without changing what's stored/sent to
// the worker (still the raw value either way). Also called from
// updateExpertViewVisibility() so switching views reformats the text
// immediately, without waiting for the next drag.
function updateConcealingRateValueText() {
  if (document.body.classList.contains('simple-view')) {
    const pct = Math.round(parseFloat(els.concealingRate.value) * 100);
    els.concealingRateValue.textContent = `${pct} %`;
  } else {
    els.concealingRateValue.textContent = els.concealingRate.value;
  }
}

els.concealingRate.addEventListener('input', () => {
  const threshold = rateToThreshold(els.concealingRate.value);
  updateConcealingRateValueText();
  if (worker && running) worker.postMessage({ type: 'setConcealingThreshold', value: threshold });
});

els.concealerMemoryRate.addEventListener('input', () => {
  const threshold = purityToThreshold(els.concealerMemoryRate.value);
  els.concealerMemoryRateValue.textContent = els.concealerMemoryRate.value;
  if (worker && running) worker.postMessage({ type: 'setConcealerMemoryThreshold', value: threshold });
});

els.concealingSmoothness.addEventListener('input', () => {
  const fadeDuration = smoothnessToFadeDuration(els.concealingSmoothness.value);
  els.concealingSmoothnessValue.textContent = els.concealingSmoothness.value;
  if (worker && running) worker.postMessage({ type: 'setFadeDuration', value: fadeDuration });
});

els.concealingOverlap.addEventListener('input', () => {
  const { minRatio, maxRatio } = overlapStopRatios(els.concealingOverlap.value);
  els.concealingOverlapValue.textContent = els.concealingOverlap.value;
  if (worker && running) worker.postMessage({ type: 'setConcealingOverlap', minRatio, maxRatio });
});

// "Bed strategy" dropdown - debug.html only (see granspeechmask.js's
// _rankWeightedPicks/_primaryBedPicks/_singlePrimaryPick). Switches which
// of "Rank decay" ('rank') vs. "Bed spread"/"Concealer/Bed ratio" ('bed')
// vs. "Spectral blur"/"Blur kernel"/"Phase randomization" ('wiener')
// below actually apply - .rank-strategy-dependent/.bed-strategy-dependent/
// .wiener-strategy-dependent rows are only relevant while their own
// strategy is selected, same hidden-not-removed treatment as
// updateNoiseTypeDependentVisibility's own rows.
function updateBedStrategyDependentVisibility() {
  const strategy = els.concealerBedStrategySelect ? els.concealerBedStrategySelect.value : 'bed';
  document.querySelectorAll('.rank-strategy-dependent').forEach((row) => {
    row.classList.toggle('is-hidden', strategy !== 'rank');
  });
  document.querySelectorAll('.bed-strategy-dependent').forEach((row) => {
    row.classList.toggle('is-hidden', strategy !== 'bed');
  });
  document.querySelectorAll('.wiener-strategy-dependent').forEach((row) => {
    row.classList.toggle('is-hidden', strategy !== 'wiener');
  });
}

if (DEBUG_MODE && els.concealerBedStrategySelect) {
  updateBedStrategyDependentVisibility();
  els.concealerBedStrategySelect.addEventListener('change', () => {
    updateBedStrategyDependentVisibility();
    if (worker && running) {
      worker.postMessage({ type: 'setConcealerBedStrategy', value: els.concealerBedStrategySelect.value });
    }
  });
}

// "Rank decay" slider - debug.html only, 'rank' bed strategy only (see
// granspeechmask.js's getConcealer/_rankWeights). 0 is exactly the plain
// single-best-match behavior - there is no separate on/off switch, this IS
// the control. Decorrelated from "Bed spread" below - each bed strategy
// keeps its own independent knob/default.
if (DEBUG_MODE && els.concealerRankDecay) {
  els.concealerRankDecay.addEventListener('input', () => {
    els.concealerRankDecayValue.textContent = els.concealerRankDecay.value;
    if (worker && running) {
      worker.postMessage({ type: 'setConcealerRankDecay', value: parseFloat(els.concealerRankDecay.value) });
    }
  });
}

// "Bed spread" slider - debug.html only, 'bed' bed strategy only (see
// granspeechmask.js's _primaryBedPicks). A plain clip COUNT, not a 0-1
// fraction of the live memory queue's own size, so it means the same
// absolute bed width regardless of how full memory is. 0 is exactly "no
// bed at all" (collapses to the single on-hold primary pick); the count
// is clamped to however many eligible clips actually remain, so a high
// value just means "as many as are available" once memory is smaller
// than that. Decorrelated from "Rank decay" above.
if (DEBUG_MODE && els.concealerBedSpread) {
  els.concealerBedSpread.addEventListener('input', () => {
    els.concealerBedSpreadValue.textContent = els.concealerBedSpread.value;
    if (worker && running) {
      worker.postMessage({ type: 'setConcealerBedSpread', value: parseFloat(els.concealerBedSpread.value) });
    }
  });
}

// granspeechmask.js's own bedRatioDb default (the TOTAL dB range
// _primaryBedWeights' crossfade spans, split evenly below/above the
// ratio=0.5 equal-power midpoint - see its own comment) - mirrored here,
// NOT read live from there, since it isn't exposed as a live-settable
// field at all (unlike concealer_bed_ratio itself below), so if that
// internal default is ever changed, this needs updating by hand to match.
const BED_RATIO_DB_RANGE = 36;
// Inverts granspeechmask.js's own db = (ratio - 0.5) * BED_RATIO_DB_RANGE -
// see "Concealer/Bed ratio (dB)"'s own listener just below for why this
// exists: the slider shows/accepts dB directly (the quantity that's
// actually perceptually meaningful - see its own comment for why 0.15
// alone doesn't read as "the bed is 12.6dB down"), but setConcealerBedRatio/
// concealerBedRatio above still expect the plain 0-1 ratio unchanged. Takes
// BED-relative dB (ratio=0/"no bed" sits at db=-18, ratio=1/"only bed" at
// db=+18) - that's granspeechmask.js's own direction, but the inverse of
// what the slider itself shows/accepts (see concealerDbToBedRatio below).
function bedRatioDbToRatio(db) {
  return Math.min(Math.max(db / BED_RATIO_DB_RANGE + 0.5, 0), 1);
}

// The slider is labeled (and now, after a user-reported mixup, actually
// behaves as) "Concealer/Bed ratio" - CONCEALER-relative dB, positive
// meaning the concealer is louder - which is the opposite sign from
// granspeechmask.js's own bed-relative math above. Negating here is the
// one place that difference lives, so bedRatioDbToRatio itself can stay a
// faithful mirror of granspeechmask.js's formula.
function concealerDbToBedRatio(concealerDb) {
  return bedRatioDbToRatio(-concealerDb);
}

// "Concealer/Bed ratio (dB)" slider - debug.html only, 'bed' bed strategy
// only (see granspeechmask.js's _primaryBedWeights). Concealer-relative,
// matching its own label literally: +18dB (ratio 0) is exactly "no bed"
// regardless of Bed spread, -18dB (ratio 1) is "only bed" (the primary
// pick stays selected/on hold, just silent) - 0dB is the equal-power
// midpoint. (A user reported the original -18..+18 direction as backwards
// for a "Concealer/Bed ratio" label - negative read as "concealer is
// quieter", the opposite of what the math actually did - concealerDbToBedRatio
// below is the fix: same underlying ratio/behavior at the same default,
// just flipped to match the label.) Shown/entered directly in dB
// (converted to the underlying 0-1 ratio via concealerDbToBedRatio) since
// that's the quantity _primaryBedWeights' crossfade is actually shaped
// on - the raw ratio alone reads as a plain linear mix (e.g. "15%"), which
// isn't what it means (ratio 0.15 is actually "concealer 12.6dB up", not
// "15% bed").
if (DEBUG_MODE && els.concealerBedRatio) {
  els.concealerBedRatio.addEventListener('input', () => {
    const db = parseFloat(els.concealerBedRatio.value);
    els.concealerBedRatioValue.textContent = `${db >= 0 ? '+' : ''}${els.concealerBedRatio.value} dB`;
    if (worker && running) {
      worker.postMessage({ type: 'setConcealerBedRatio', value: concealerDbToBedRatio(db) });
    }
  });
}

// "Echo decay"/"Echo delay range" - debug.html only (see concealer-
// echo.js). Decay 0 (default) is exactly no echo at all, regardless of
// delay. Applied only to the concealer track, in stream.js's processChunk.
if (DEBUG_MODE && els.concealerEchoDecay) {
  els.concealerEchoDecay.addEventListener('input', () => {
    els.concealerEchoDecayValue.textContent = els.concealerEchoDecay.value;
    if (worker && running) worker.postMessage({ type: 'setConcealerEchoDecay', value: parseFloat(els.concealerEchoDecay.value) });
  });
}

// "Only echo while voice detected" checkbox - debug.html only, checked by
// default (see concealer-echo.js's process()/vadGated for the fade-out this
// drives). Random delay dependent only through the shared
// echo-fixed-delay-dependent row-hiding above, not through this listener.
// Also shows/hides "Echo fade duration (s)" below (echo-vad-gated-dependent) -
// that slider only matters while BOTH this is checked AND Random delay is
// unchecked (vadGated has no effect on the randomDelay path at all - see
// concealer-echo.js's own header), hence checking isRandom here too rather
// than leaving that half to updateEchoDelayModeVisibility's own
// echo-fixed-delay-dependent handling below, which would otherwise fight
// over the same is-hidden class on this row if both classes were applied.
function updateEchoVadGatedDependentVisibility() {
  const gated = Boolean(els.concealerEchoVadGatedToggle && els.concealerEchoVadGatedToggle.checked);
  const isRandom = Boolean(els.concealerEchoRandomDelayToggle && els.concealerEchoRandomDelayToggle.checked);
  document.querySelectorAll('.echo-vad-gated-dependent').forEach((row) => {
    row.classList.toggle('is-hidden', !gated || isRandom);
  });
}
if (DEBUG_MODE && els.concealerEchoVadGatedToggle) {
  updateEchoVadGatedDependentVisibility();
  els.concealerEchoVadGatedToggle.addEventListener('change', () => {
    updateEchoVadGatedDependentVisibility();
    if (worker && running) {
      worker.postMessage({ type: 'setConcealerEchoVadGated', value: els.concealerEchoVadGatedToggle.checked });
    }
  });
}

// "Echo fade duration (s)" slider - debug.html only, shown only while "Only
// echo while voice detected" is checked (see concealer-echo.js's
// process()/vadFadeSeconds) - same live-read treatment as
// concealerEchoDecay above.
if (DEBUG_MODE && els.concealerEchoVadFade) {
  els.concealerEchoVadFade.addEventListener('input', () => {
    els.concealerEchoVadFadeValue.textContent = els.concealerEchoVadFade.value;
    if (worker && running) {
      worker.postMessage({ type: 'setConcealerEchoVadFadeSeconds', value: parseFloat(els.concealerEchoVadFade.value) });
    }
  });
}

// "Random delay" checkbox - debug.html only (see concealer-echo.js's own
// header for the two mechanisms this switches between). Unchecked
// (default) shows "Echo delay (s)" (single grip, the cheap fixed-interval
// comb filter) and hides "Echo delay range (s)"; checked is the reverse -
// same hidden-not-removed treatment as updateBedStrategyDependentVisibility's
// own rows.
function updateEchoDelayModeVisibility() {
  const isRandom = Boolean(els.concealerEchoRandomDelayToggle && els.concealerEchoRandomDelayToggle.checked);
  document.querySelectorAll('.echo-fixed-delay-dependent').forEach((row) => {
    row.classList.toggle('is-hidden', isRandom);
  });
  document.querySelectorAll('.echo-random-delay-dependent').forEach((row) => {
    row.classList.toggle('is-hidden', !isRandom);
  });
}
if (DEBUG_MODE && els.concealerEchoRandomDelayToggle) {
  updateEchoDelayModeVisibility();
  els.concealerEchoRandomDelayToggle.addEventListener('change', () => {
    updateEchoDelayModeVisibility();
    // "Echo fade duration (s)"'s own visibility also depends on isRandom - see
    // updateEchoVadGatedDependentVisibility's own comment.
    updateEchoVadGatedDependentVisibility();
    if (worker && running) {
      worker.postMessage({ type: 'setConcealerEchoRandomDelay', value: els.concealerEchoRandomDelayToggle.checked });
    }
  });
}

// "Echo delay (s)" slider - debug.html only, single grip, Random delay
// unchecked only (see concealer-echo.js's process()).
if (DEBUG_MODE && els.concealerEchoDelayFixed) {
  els.concealerEchoDelayFixed.addEventListener('input', () => {
    els.concealerEchoDelayFixedValue.textContent = els.concealerEchoDelayFixed.value;
    if (worker && running) {
      worker.postMessage({ type: 'setConcealerEchoDelay', value: parseFloat(els.concealerEchoDelayFixed.value) });
    }
  });
}

// Dual-grip "Echo delay range" slider (debug.html only - see .dual-range in
// style.css and concealer-echo.js) - two overlapping native range inputs,
// each independently draggable by its own thumb; this just keeps them from
// crossing (clamping the one just moved against the other's current value,
// rather than letting them swap identity), repaints the fill bar between
// them, and pushes each grip's own value live. Random delay only - see
// concealer-echo.js's own header.
function updateEchoDelayRangeUI() {
  if (!els.concealerEchoDelayMin || !els.concealerEchoDelayMax) return;
  const lo = parseFloat(els.concealerEchoDelayMin.min);
  const hi = parseFloat(els.concealerEchoDelayMin.max);
  const min = parseFloat(els.concealerEchoDelayMin.value);
  const max = parseFloat(els.concealerEchoDelayMax.value);
  const pct = (v) => ((v - lo) / (hi - lo)) * 100;
  if (els.concealerEchoDelayFill) {
    els.concealerEchoDelayFill.style.left = `${pct(min)}%`;
    els.concealerEchoDelayFill.style.width = `${Math.max(0, pct(max) - pct(min))}%`;
  }
  if (els.concealerEchoDelayValue) els.concealerEchoDelayValue.textContent = `${min.toFixed(2)}–${max.toFixed(2)}`;
}
if (DEBUG_MODE && els.concealerEchoDelayMin && els.concealerEchoDelayMax) {
  updateEchoDelayRangeUI(); // initial paint - the fill bar has no static CSS default, only this sets its actual position/width
  els.concealerEchoDelayMin.addEventListener('input', () => {
    if (parseFloat(els.concealerEchoDelayMin.value) > parseFloat(els.concealerEchoDelayMax.value)) {
      els.concealerEchoDelayMin.value = els.concealerEchoDelayMax.value;
    }
    updateEchoDelayRangeUI();
    if (worker && running) worker.postMessage({ type: 'setConcealerEchoMinDelay', value: parseFloat(els.concealerEchoDelayMin.value) });
  });
  els.concealerEchoDelayMax.addEventListener('input', () => {
    if (parseFloat(els.concealerEchoDelayMax.value) < parseFloat(els.concealerEchoDelayMin.value)) {
      els.concealerEchoDelayMax.value = els.concealerEchoDelayMin.value;
    }
    updateEchoDelayRangeUI();
    if (worker && running) worker.postMessage({ type: 'setConcealerEchoMaxDelay', value: parseFloat(els.concealerEchoDelayMax.value) });
  });
}

// "Spectral blur"/"Blur kernel"/"Phase randomization" sliders -
// debug.html only, 'wiener' bed strategy's own parameters (see
// concealer-noise.js's spectralBlurConcealer and granspeechmask.js's
// getConcealer wiener branch) - only relevant while "Wiener filter" is the
// selected bed strategy (see updateBedStrategyDependentVisibility above).
// Blur level 0 (default) is exactly no effect at all, regardless of the
// other two; kernel bins and phase randomization only matter once level is
// raised above 0.
if (DEBUG_MODE && els.concealerBlurLevel) {
  els.concealerBlurLevel.addEventListener('input', () => {
    els.concealerBlurLevelValue.textContent = els.concealerBlurLevel.value;
    if (worker && running) worker.postMessage({ type: 'setConcealerBlurLevel', value: parseFloat(els.concealerBlurLevel.value) });
  });
}
if (DEBUG_MODE && els.concealerBlurKernelBins) {
  els.concealerBlurKernelBins.addEventListener('input', () => {
    els.concealerBlurKernelBinsValue.textContent = els.concealerBlurKernelBins.value;
    if (worker && running) {
      worker.postMessage({ type: 'setConcealerBlurKernelBins', value: parseFloat(els.concealerBlurKernelBins.value) });
    }
  });
}
if (DEBUG_MODE && els.concealerBlurPhaseRandom) {
  els.concealerBlurPhaseRandom.addEventListener('input', () => {
    els.concealerBlurPhaseRandomValue.textContent = els.concealerBlurPhaseRandom.value;
    if (worker && running) {
      worker.postMessage({ type: 'setConcealerBlurPhaseRandom', value: parseFloat(els.concealerBlurPhaseRandom.value) });
    }
  });
}

// "Peak-first alignment" checkbox - debug.html only (see
// granspeechmask.js's pendingSeriesStart/getConcealer). Off by default -
// an explicit opt-in A/B toggle to test its effect on perceived masking
// latency, not a tuned production default like the controls above.
if (DEBUG_MODE && els.concealerSeriesStartToggle) {
  els.concealerSeriesStartToggle.addEventListener('change', () => {
    if (worker && running) {
      worker.postMessage({ type: 'setConcealerSeriesStartEnabled', value: els.concealerSeriesStartToggle.checked });
    }
  });
}

// "Level smoothing" checkbox - debug.html only (see granspeechmask.js's
// levelSmoothingEnabled/getConcealer). Off by default - unchecked uses only
// the most recent ~300ms of pendingVoice to pick a concealer clip's
// playback level; checked restores the pre-existing ~1800ms chunked/gated
// average.
if (DEBUG_MODE && els.concealerLevelSmoothingToggle) {
  els.concealerLevelSmoothingToggle.addEventListener('change', () => {
    if (worker && running) {
      worker.postMessage({ type: 'setConcealerLevelSmoothingEnabled', value: els.concealerLevelSmoothingToggle.checked });
    }
  });
}

// "Start from pre-filled queue"/"...(debug voice only)" - debug.html only.
// Fetches whichever path currently applies (DEBUG_PREFILLED_MEMORY_PATH
// takes priority over PREFILLED_MEMORY_PATH when both checkboxes are
// checked - only ONE queue is ever actually loaded, never merged), raw
// bytes only (see memory-io.js's format) - deciding what to DO with them is
// left to each caller: ensureEngine() below bundles them straight into a
// brand new session's 'init' message, loadPrefilledMemory() further down
// posts them to an ALREADY RUNNING session's worker instead. Returns null
// if neither checkbox is checked.
async function fetchPrefilledMemoryBuffer() {
  const useDebugVoice = Boolean(els.prefillDebugVoiceToggle && els.prefillDebugVoiceToggle.checked);
  const useRegular = Boolean(els.prefillMemoryToggle && els.prefillMemoryToggle.checked);
  if (!useDebugVoice && !useRegular) return null;
  const path = useDebugVoice ? DEBUG_PREFILLED_MEMORY_PATH : PREFILLED_MEMORY_PATH;
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${response.status} ${response.statusText} (${path})`);
  return response.arrayBuffer();
}

// Loads whichever queue fetchPrefilledMemoryBuffer() picks into an ALREADY
// RUNNING worker's memory - the "checking/re-checking a box while a session
// is already up" case (see confirmAndLoadPrefilledMemory below, its only
// caller). ensureEngine() does NOT go through here for a brand new session -
// see its own comment for why - so this posting a separate 'loadMemory'
// message is specifically the live-swap path, not the startup one.
async function loadPrefilledMemory() {
  const useDebugVoice = Boolean(els.prefillDebugVoiceToggle && els.prefillDebugVoiceToggle.checked);
  const toggle = useDebugVoice ? els.prefillDebugVoiceToggle : els.prefillMemoryToggle;
  try {
    const buffer = await fetchPrefilledMemoryBuffer();
    if (!buffer) return;
    worker.postMessage({ type: 'loadMemory', buffer }, [buffer]);
  } catch (e) {
    toggle.checked = false;
    window.alert(`Failed to load the pre-filled memory queue: ${e.message}`);
  }
}

// Shared "confirm overwrite if a live session already has clips, then
// load" behavior for BOTH checkboxes below - identical either way (what
// actually gets loaded is entirely loadPrefilledMemory's own decision).
async function confirmAndLoadPrefilledMemory(toggle) {
  if (!worker || !running) return; // recorded as intent only - see the checkboxes' own shared comment below
  // previousMemorySnapshot (see the concealer-visualization section
  // below) already tracks the live memory array from the last 'status'
  // tick - reading it here avoids a round-trip to the worker just to
  // learn how many clips are currently in memory.
  const currentCount = previousMemorySnapshot.length;
  if (currentCount > 0) {
    const ok = window.confirm(
      `The memory queue already has ${currentCount} clip${currentCount === 1 ? '' : 's'} in it. `
      + 'Empty it and replace it with the pre-filled set?',
    );
    if (!ok) {
      toggle.checked = false;
      return;
    }
  }
  await loadPrefilledMemory();
}

// Each checkbox itself IS the persistent setting - checking it before a
// session exists (or after Stop, for the next one) just records the
// intent, actually loaded once the worker signals 'ready' (see
// worker.onmessage above), so a session always starts with it already in
// place rather than requiring a re-check every time. Unchecking is always a
// no-op on a queue already loaded (there's no "un-load" to go back to) - it
// only cancels the intent for the next fresh start. Checking it while a
// session is already running loads immediately instead, confirming first
// if doing so would blow away clips the live session has already
// accumulated. Checking either box while the other is ALSO checked still
// only loads ONE queue (debug voice wins - see loadPrefilledMemory).
if (DEBUG_MODE && els.prefillMemoryToggle) {
  els.prefillMemoryToggle.addEventListener('change', () => {
    if (els.prefillMemoryToggle.checked) confirmAndLoadPrefilledMemory(els.prefillMemoryToggle);
  });
}
if (DEBUG_MODE && els.prefillDebugVoiceToggle) {
  els.prefillDebugVoiceToggle.addEventListener('change', () => {
    if (els.prefillDebugVoiceToggle.checked) confirmAndLoadPrefilledMemory(els.prefillDebugVoiceToggle);
  });
}

els.noiseLevel.addEventListener('input', () => {
  const value = dbToMultiplier(els.noiseLevel.value);
  els.noiseLevelValue.textContent = `${parseFloat(els.noiseLevel.value) >= 0 ? '+' : ''}${els.noiseLevel.value} dB`;
  if (worker && running) worker.postMessage({ type: 'setConcealingNoiseLevel', value });
});

els.noiseLevelSensitivity.addEventListener('input', () => {
  const value = noiseLevelSensitivityToSeconds(els.noiseLevelSensitivity.value);
  els.noiseLevelSensitivityValue.textContent = els.noiseLevelSensitivity.value;
  if (worker && running) worker.postMessage({ type: 'setNoiseLevelSensitivity', value });
});

els.noiseLevelPurity.addEventListener('input', () => {
  const value = purityToThreshold(els.noiseLevelPurity.value);
  els.noiseLevelPurityValue.textContent = els.noiseLevelPurity.value;
  if (worker && running) worker.postMessage({ type: 'setNoiseLevelPurity', value });
});

els.matchSourceToggle.addEventListener('change', () => {
  if (worker && running) worker.postMessage({ type: 'setMatchSource', value: els.matchSourceToggle.checked });
});

els.concealingNoiseSensitivity.addEventListener('input', () => {
  const value = sensitivityToSeconds(els.concealingNoiseSensitivity.value);
  els.concealingNoiseSensitivityValue.textContent = els.concealingNoiseSensitivity.value;
  if (worker && running) worker.postMessage({ type: 'setConcealingNoiseSensitivity', value });
});

els.concealingNoisePurity.addEventListener('input', () => {
  const value = purityToThreshold(els.concealingNoisePurity.value);
  els.concealingNoisePurityValue.textContent = els.concealingNoisePurity.value;
  if (worker && running) worker.postMessage({ type: 'setNoiseShapedPurity', value });
});

// Envelope sensitivity/purity only apply to the speechShaped color -
// hidden (visibility, not display - see style.css's own comment) whenever
// white/pink/water is selected, so the panel's height never changes and
// nothing below it shifts when switching types. "VAD" (noiseVadType) is
// NOT in this group despite configuring the same noiseVad instance that
// backs "Envelope purity" above - it also backs the generic "Voice focus"
// slider now, which applies to every color, so it stays visible always.
// ".noise-recorded-dependent" is the mirror image - "Match source" only
// applies to a color backed by a real recording (any entry in
// RECORDED_NOISE_COLORS, see recorded-noise-colors.js and stream.js's own
// use of that same registry), hidden for every other (synthesized) color.
function updateNoiseTypeDependentVisibility() {
  const noiseType = els.noiseTypeSelect.value;
  const isSpeechShaped = noiseType === 'speechShaped';
  const isRecorded = Boolean(RECORDED_NOISE_COLORS[noiseType]);
  document.querySelectorAll('.noise-type-dependent').forEach((row) => {
    row.classList.toggle('is-hidden', !isSpeechShaped);
  });
  document.querySelectorAll('.noise-recorded-dependent').forEach((row) => {
    row.classList.toggle('is-hidden', !isRecorded);
  });
}

// Every RECORDED_NOISE_COLORS entry gets its own <option>, injected here
// rather than hardcoded in index.html/debug.html - adding a new recorded
// color (water, fxWater, bubbles, or a future one) is then purely a
// registry entry, no HTML edit needed.
for (const [value, { label }] of Object.entries(RECORDED_NOISE_COLORS)) {
  const option = document.createElement('option');
  option.value = value;
  option.textContent = label;
  els.noiseTypeSelect.appendChild(option);
}

updateNoiseTypeDependentVisibility();

els.noiseTypeSelect.addEventListener('change', () => {
  updateNoiseTypeDependentVisibility();
  if (worker && running) worker.postMessage({ type: 'setConcealingNoiseType', value: els.noiseTypeSelect.value });
  if (!running) preloadNoiseIfNeeded(); // idle only - a running session's worker loads its own copy lazily/non-blockingly instead, see that function's own header
});

// Neither dropdown live-switches mid-session (both disabled while running -
// see setControlsEnabled), so unlike noiseTypeSelect above there's no
// worker.postMessage branch here, purely the preload gate.
els.vadTypeSelect.addEventListener('change', () => {
  if (!running) preloadSileroIfNeeded();
});
if (els.noiseVadTypeSelect) {
  els.noiseVadTypeSelect.addEventListener('change', () => {
    if (!running) preloadSileroIfNeeded();
  });
}

els.concLevel.addEventListener('input', () => {
  const mult = dbToMultiplier(els.concLevel.value);
  els.concLevelValue.textContent = `${parseFloat(els.concLevel.value) >= 0 ? '+' : ''}${els.concLevel.value} dB`;
  if (worker && running) worker.postMessage({ type: 'setConcMultiplier', value: mult });
});

// Collapses (display: none, see style.css) everything that's only
// meaningful while its section is on - Concealer/Noise controls+level
// panels on both pages, plus (debug.html only, .concealer-dependent/
// .noise-dependent elements simply don't exist on index.html) the
// matching spectrogram row and the concealing/memory-branch viz sections.
// Unlike updateNoiseTypeDependentVisibility above, no space is reserved -
// the toggle can flip back on any time, so there's no "stays the same
// shape" case to preserve a gap for.
// "Expert view" pill (see index.html's/debug.html's own markup comment) -
// hides every .expert-only element (everything in Concealer controls
// except "Concealing likelihood", plus the whole Noise/Visualization/Debug
// section-groups) via a DEDICATED modifier class (.simple-hidden, not the
// shared .is-hidden every other *DependentVisibility function here uses) -
// several .expert-only rows (e.g. the bed-strategy-dependent ones) are
// ALSO independently toggled by one of those other functions, and two
// functions fighting over one shared class on the same element is exactly
// the bug a once-shared .echo-vad-gated-dependent.is-hidden row hit (see
// this project's own git history) - a class only this function ever
// touches can't collide with those no matter how it's combined. Hiding is
// purely cosmetic - every hidden control's underlying value keeps applying
// exactly as before, there's just no UI left to change it - EXCEPT the
// Concealer/Noise master toggles just below (see this function's own
// forced-state branch): simple view has no UI left to switch either of
// those (Concealer's own .section-header - toggle-switch AND title, not
// worth a lone unswitchable "Concealer" heading - is .expert-only; Noise's
// is moot, its whole section-group already is), so simple view pins them
// to the
// one sensible state instead of leaving whatever expert view last left
// them at - Concealer is the whole point of this app, Noise an advanced
// add-on, so simple view always wants the former on and the latter off.
function updateExpertViewVisibility() {
  const expert = Boolean(els.expertViewToggle && els.expertViewToggle.checked);
  document.querySelectorAll('.expert-only').forEach((el) => {
    el.classList.toggle('simple-hidden', !expert);
  });
  // Lets style.css retighten the Concealer panel-row's layout ONLY in
  // simple view (see its own .simple-view rules) - with most of
  // .concealer-controls-panel's rows hidden, only "Concealing likelihood"
  // is left, far shorter than .concealer-level-panel's fader (plus, on
  // debug.html, its level meters), which otherwise left a lot of dead
  // white space below that one row (panel-row's default align-items:
  // stretch matches the taller panel's height).
  document.body.classList.toggle('simple-view', !expert);
  // Simple view turns "Concealing likelihood" into a vertical slider next
  // to "Concealer level"'s own fader (see style.css's .simple-view rules) -
  // reuses the exact same mechanism that fader already relies on
  // (.vertical-fader's CSS plus the "orient" attribute Firefox still wants
  // alongside it) rather than a second, parallel way to rotate a slider.
  if (els.concealingRate) {
    els.concealingRate.classList.toggle('vertical-fader', !expert);
    if (!expert) els.concealingRate.setAttribute('orient', 'vertical');
    else els.concealingRate.removeAttribute('orient');
  }
  updateConcealingRateValueText();
  if (!expert) {
    // .checked + a dispatched 'change' reuses each toggle's own existing
    // listener (visibility + live worker update if a session is running)
    // instead of duplicating that logic here - same pattern as the
    // keyboard shortcuts' stepSlider further up.
    if (els.concealerEnabledToggle && !els.concealerEnabledToggle.checked) {
      els.concealerEnabledToggle.checked = true;
      els.concealerEnabledToggle.dispatchEvent(new Event('change'));
    }
    if (els.noiseEnabledToggle && els.noiseEnabledToggle.checked) {
      els.noiseEnabledToggle.checked = false;
      els.noiseEnabledToggle.dispatchEvent(new Event('change'));
    }
  }
  updateSpectrogramAxisVisibility(); // DEBUG_MODE only - a no-op call otherwise, see that function's own guard
}

function updateConcealerDependentVisibility() {
  const enabled = els.concealerEnabledToggle.checked;
  document.querySelectorAll('.concealer-dependent').forEach((el) => {
    el.classList.toggle('is-hidden', !enabled);
  });
  updateSpectrogramAxisVisibility();
}

function updateNoiseDependentVisibility() {
  const enabled = els.noiseEnabledToggle.checked;
  document.querySelectorAll('.noise-dependent').forEach((el) => {
    el.classList.toggle('is-hidden', !enabled);
  });
  updateSpectrogramAxisVisibility();
}

// Keeps the tick ruler (see spectrogram.js's drawSpectrogramAxis) shown on
// only the bottom-most row that's actually visible right now, among
// specAxisRows' own top-to-bottom order - re-run from every visibility
// toggle that could change which row that is (concealer/noise/speaker-mode/
// viz master toggles below). row.offsetParent === null is the standard
// cheap way to ask "is this hidden by itself or any ancestor's display:
// none" without walking the ancestor chain by hand.
function updateSpectrogramAxisVisibility() {
  let lastVisibleAxis = null;
  for (const { row, axis } of specAxisRows) {
    if (!row || !axis) continue;
    if (row.offsetParent !== null) lastVisibleAxis = axis;
    axis.classList.add('is-hidden');
  }
  if (lastVisibleAxis) lastVisibleAxis.classList.remove('is-hidden');
}

// The "Visualization" panel's own master toggle (debug.html only -
// els.vizEnabledToggle is null on index.html, which has no such element).
// Collapses the whole panel body, independent of (and layered on top of)
// updateConcealerDependentVisibility/updateNoiseDependentVisibility above -
// those two keep working on whichever of Concealer/Noise's own rows are
// inside it whenever this is visible.
function updateVizDependentVisibility() {
  const enabled = Boolean(els.vizEnabledToggle && els.vizEnabledToggle.checked);
  document.querySelectorAll('.viz-dependent').forEach((el) => {
    el.classList.toggle('is-hidden', !enabled);
  });
  updateSpectrogramAxisVisibility();
}

// The "Debug" panel's own master toggle (debug.html only, same reasoning
// as vizEnabledToggle above - els.debugEnabledToggle is null on
// index.html, which has no such element or panel at all).
function updateDebugDependentVisibility() {
  const enabled = Boolean(els.debugEnabledToggle && els.debugEnabledToggle.checked);
  document.querySelectorAll('.debug-dependent').forEach((el) => {
    el.classList.toggle('is-hidden', !enabled);
  });
}

// The "Source (echo-canceled)" spectrogram row (debug.html only, see
// specViews' own comment on why it shows the same column as "Source" -
// there's no separate pre-AEC signal to show instead) - visible only
// while Speaker mode is actually on, so it never implies AEC is active
// when it isn't.
function updateSpeakerModeDependentVisibility() {
  const enabled = Boolean(els.speakerModeToggle && els.speakerModeToggle.checked);
  document.querySelectorAll('.speaker-mode-dependent').forEach((el) => {
    el.classList.toggle('is-hidden', !enabled);
  });
  updateSpectrogramAxisVisibility();
}

updateConcealerDependentVisibility();
updateNoiseDependentVisibility();
if (DEBUG_MODE && els.vizEnabledToggle) updateVizDependentVisibility();
if (DEBUG_MODE && els.debugEnabledToggle) updateDebugDependentVisibility();
if (DEBUG_MODE && els.speakerModeToggle) updateSpeakerModeDependentVisibility();

// Master on/off toggles next to the "Concealer"/"Noise" sur-titles -
// present on both index.html and debug.html, unlike the debug-only
// listen toggles below, so no DEBUG_MODE gate here.
els.concealerEnabledToggle.addEventListener('change', () => {
  updateConcealerDependentVisibility();
  if (worker && running) worker.postMessage({ type: 'setConcealerEnabled', value: els.concealerEnabledToggle.checked });
});

els.noiseEnabledToggle.addEventListener('change', () => {
  updateNoiseDependentVisibility();
  if (worker && running) worker.postMessage({ type: 'setNoiseEnabled', value: els.noiseEnabledToggle.checked });
  if (!running) preloadNoiseIfNeeded(); // idle only - see that function's own header
});

if (DEBUG_MODE && els.speakerModeToggle) {
  // Visualization-only - Speaker mode itself is read fresh at session start
  // (ensureEngine()/connectSource()) and disabled while running (see
  // setControlsEnabled), so this listener's only job is keeping the
  // "Source (echo-canceled)" row's visibility in sync with the checkbox.
  els.speakerModeToggle.addEventListener('change', updateSpeakerModeDependentVisibility);
}

if (DEBUG_MODE && els.vizEnabledToggle) {
  els.vizEnabledToggle.addEventListener('change', () => {
    updateVizDependentVisibility();
    if (worker && running) worker.postMessage({ type: 'setVizEnabled', value: els.vizEnabledToggle.checked });
  });
}

if (DEBUG_MODE && els.debugEnabledToggle) {
  els.debugEnabledToggle.addEventListener('change', () => {
    updateDebugDependentVisibility();
    // Real disconnection, same principle as Concealer/Noise/Visualization:
    // unlike those, the Debug replay feature has no persistent background
    // resource to free (its AudioBuffer is only ever decoded on-demand,
    // inside connectSource(), and already gets released whenever the
    // session stops or switches source - see connectSource's own comment)
    // - the one thing that CAN be left running is an actual in-progress
    // debug replay, so stop() it immediately if that's what's currently
    // playing (identical to pressing the existing Stop button - debugStopBtn
    // already just calls stop() unconditionally, see its own listener).
    // Collapsing the panel (updateDebugDependentVisibility above) already
    // makes its Start/Stop buttons unreachable, so no new debug replay can
    // be started while off.
    if (!els.debugEnabledToggle.checked && running && activeSource === 'debug') stop();
  });
}

if (DEBUG_MODE && els.listenOriginalToggle) {
  els.listenOriginalToggle.addEventListener('change', () => {
    // Only live-applies while debug replay is the ACTIVE source - toggling
    // this while mic is active would otherwise leak into the mic path (see
    // connectSource's matching reasoning); it'll simply take effect next
    // time debug becomes active instead.
    if (worker && running && activeSource === 'debug') {
      worker.postMessage({ type: 'setListenOriginal', value: els.listenOriginalToggle.checked });
    }
  });
}

if (DEBUG_MODE && els.listenConcealerToggle) {
  els.listenConcealerToggle.addEventListener('change', () => {
    if (worker && running && activeSource === 'debug') {
      worker.postMessage({ type: 'setListenConcealer', value: els.listenConcealerToggle.checked });
    }
  });
}

if (DEBUG_MODE && els.listenNoiseToggle) {
  els.listenNoiseToggle.addEventListener('change', () => {
    if (worker && running && activeSource === 'debug') {
      worker.postMessage({ type: 'setListenNoise', value: els.listenNoiseToggle.checked });
    }
  });
}

populateDevices().catch((e) => {
  els.status.textContent = `Could not list audio devices: ${e.message}`;
});
preloadModels();
preloadNoiseIfNeeded(); // no-op unless Noise starts checked (e.g. a future saved-settings restore) - see that function's own header
preloadSileroIfNeeded(); // no-op unless a VAD dropdown starts on Silero (same reasoning) - see that function's own header

// Run AFTER every listener above (notably concealerEnabledToggle's/
// noiseEnabledToggle's own) is attached - updateExpertViewVisibility's
// forced-state branch dispatches 'change' on those two, which needs them
// already wired to do anything.
updateExpertViewVisibility();
if (els.expertViewToggle) {
  els.expertViewToggle.addEventListener('change', updateExpertViewVisibility);
}
