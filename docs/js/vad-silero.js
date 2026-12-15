// Port of SileroVAD in src/amods/models/vad.py, using the raw ONNX graph
// (silero_vad.onnx) via onnxruntime-web instead of the silero-vad PyPI
// package. The graph takes `input` [batch, sequence] + a recurrent `state`
// [2, batch, 128] tensor that must be carried across calls (the PyPI
// package hides this bookkeeping inside its own model wrapper; here it's
// done explicitly, since we're calling the graph directly).
import { resampleLinear } from './resample.js';

const VAD_SR = 16000; // Silero VAD's fixed sampling rate
const FRAME_SIZE = 512; // samples per frame at 16kHz
// "Decision interval" (debug.html/index.html's Audio devices section) - see
// `windowed` below for the full picture; same role as vad-ten.js's own
// WINDOW_SECONDS.
const WINDOW_SECONDS = 0.05;

export class SileroVAD {
  /**
   * @param {ort.InferenceSession} session - loaded from silero_vad.onnx
   * @param {object} opts - { logitThreshold, sr, name, debug, windowed }
   * See vad-ten.js's own constructor/predict() comments for the full
   * rationale behind `windowed` (default false) - this class mirrors that
   * design exactly, just with FRAME_SIZE/the ONNX session's recurrent
   * `state` tensor in place of HOP_SIZE/the WASM handle.
   */
  constructor(session, { logitThreshold = null, sr = 16000, name = '?', debug = false, windowed = false } = {}) {
    this.session = session;
    this.sr = sr;
    this.logitThreshold = logitThreshold;
    this.name = name; // DIAGNOSTIC - see predict()'s [VADDIAG] logging below
    this.debug = debug; // DIAGNOSTIC gate - only worker-engine.js's debugTelemetry (i.e. debug.html) sessions pass true, so index.html never logs any of this
    this.windowed = windowed;
    // Only meaningful while windowed - see predict()'s own comment.
    this._leftover = new Float32Array(0);
    this._historyFrames = Math.max(1, Math.round((WINDOW_SECONDS * VAD_SR) / FRAME_SIZE));
    this._probHistory = [];
    this.__callCount = 0; // DIAGNOSTIC
    // Health-summary stats - ALWAYS tracked (not gated behind `debug` above),
    // since worker-engine.js's periodic [HEALTH] log runs on every session,
    // index.html included. Mirrors vad-ten.js's identical fields/popStats()
    // exactly, so worker-engine.js can call .popStats() on whichever backend
    // is active without caring which one it is.
    this._statsCalls = 0;
    this._statsTrueCount = 0;
    this._statsRatioSum = 0;
    this._statsRatioMax = 0;
    this._resetState();
  }

  _resetState() {
    // [2, batch=1, 128], matches the graph's `state` input shape.
    this.state = new ort.Tensor('float32', new Float32Array(2 * 1 * 128), [2, 1, 128]);
  }

  /**
   * Runs one FRAME_SIZE frame through the ONNX graph, advancing this.state,
   * and returns its raw speech probability. Shared by both predict() paths
   * below (note: unlike some public silero_vad.onnx exports, this graph's
   * only inputs are `input` and `state` (verified via onnx.load) - no `sr`
   * tensor, since it's fixed to 16kHz at export time).
   */
  async _processFrame(frame) {
    const inputTensor = new ort.Tensor('float32', Float32Array.from(frame), [1, FRAME_SIZE]);
    const feeds = { input: inputTensor, state: this.state };
    const results = await this.session.run(feeds);
    this.state = results.stateN;
    return results.output.data[0];
  }

  /**
   * x: Float32Array of audio in [-1, 1] at this.sr.
   * Returns bool (speech?) based on mean(frame_is_speech) > logitThreshold,
   * or the raw speech ratio if logitThreshold is null - matching the
   * Python wrapper's contract exactly.
   *
   * Two modes (see this.windowed, set once at construction) - mirrors
   * vad-ten.js's predict() exactly; see its own comment for the full
   * rationale (recurrent `state` must never see the same real audio twice,
   * which is what a naive overlapping-window call would do).
   */
  async predict(x) {
    if (!this.windowed) {
      if (x.length === 0) return false;
      let audio = x;
      if (this.sr !== VAD_SR) audio = resampleLinear(audio, this.sr, VAD_SR);
      // Cut from the beginning if not an exact multiple of FRAME_SIZE, same
      // as the Python wrapper (keeps the most recent, freshest audio).
      const remainder = audio.length % FRAME_SIZE;
      const trimmed = remainder !== 0 ? audio.subarray(remainder) : audio;
      const nFrames = Math.floor(trimmed.length / FRAME_SIZE);
      if (nFrames === 0) return this.logitThreshold !== null ? false : 0.0;
      let sum = 0;
      for (let f = 0; f < nFrames; f++) {
        sum += await this._processFrame(trimmed.subarray(f * FRAME_SIZE, (f + 1) * FRAME_SIZE));
      }
      return this._finish(sum / nFrames);
    }

    let audio = x;
    if (x.length > 0 && this.sr !== VAD_SR) audio = resampleLinear(audio, this.sr, VAD_SR);
    const combined = new Float32Array(this._leftover.length + audio.length);
    combined.set(this._leftover);
    combined.set(audio, this._leftover.length);
    const nFrames = Math.floor(combined.length / FRAME_SIZE);
    this._leftover = combined.slice(nFrames * FRAME_SIZE);
    for (let f = 0; f < nFrames; f++) {
      const prob = await this._processFrame(combined.subarray(f * FRAME_SIZE, (f + 1) * FRAME_SIZE));
      this._probHistory.push(prob);
      if (this._probHistory.length > this._historyFrames) this._probHistory.shift();
    }
    const speechRatio = this._probHistory.length > 0
      ? this._probHistory.reduce((a, b) => a + b, 0) / this._probHistory.length
      : 0;
    return this._finish(speechRatio);
  }

  /** Shared tail of both predict() paths - health stats + diagnostic logging, then the bool/ratio result. */
  _finish(speechRatio) {
    const result = this.logitThreshold !== null ? speechRatio > this.logitThreshold : speechRatio;

    // Health-summary stats - always updated, see the constructor's note.
    this._statsCalls++;
    this._statsRatioSum += speechRatio;
    if (speechRatio > this._statsRatioMax) this._statsRatioMax = speechRatio;
    if (result === true) this._statsTrueCount++;

    // DIAGNOSTIC (debug.html only - see this.debug above) - see
    // docs/js/debug-log.js/scripts/debug-log-server.mjs for where this ends
    // up (browser console + a local terminal, tagged by realm). Sampled (not
    // every call) to stay readable: every 20th call, or any call worth
    // noticing (speechRatio approaching/crossing a typical threshold). This
    // is what caught the shared-InferenceSession bug (see worker-engine.js's
    // sourceVadSession/concealerVadSession comment) - kept in place since
    // debugging VAD behavior live is an ongoing need, not a one-off.
    if (this.debug) {
      this.__callCount++;
      if (this.__callCount % 20 === 0 || speechRatio > 0.3) {
        console.error(`[VADDIAG ${this.name}] call#${this.__callCount} speechRatio=${speechRatio.toFixed(4)} threshold=${this.logitThreshold} stateSample=${this.state.data[0].toFixed(4)}`);
      }
    }
    return result;
  }

  /**
   * Read-and-reset health stats since the last call - see the constructor's
   * note. Consumed by worker-engine.js's periodic always-on [HEALTH] log.
   */
  popStats() {
    const calls = this._statsCalls;
    const stats = {
      calls,
      trueRate: calls > 0 ? this._statsTrueCount / calls : null,
      avgRatio: calls > 0 ? this._statsRatioSum / calls : null,
      maxRatio: this._statsRatioMax,
    };
    this._statsCalls = 0;
    this._statsTrueCount = 0;
    this._statsRatioSum = 0;
    this._statsRatioMax = 0;
    return stats;
  }
}
