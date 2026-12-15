// Port of TenVAD in src/amods/models/vad.py, using the official TEN VAD
// WebAssembly build (vendored at docs/vendor/ten-vad/, from
// https://github.com/TEN-framework/ten-vad's lib/Web output - Apache 2.0,
// with an additional-conditions clause; see that repo's LICENSE/NOTICES.
// "Powered by ten-vad", per that license's suggested attribution).
//
// ten_vad.js only exports the raw C API (createVADModule -> a WASM module
// exposing _ten_vad_create/_ten_vad_process/_ten_vad_destroy, compiled with
// EMSCRIPTEN_KEEPALIVE, not C++/Embind bindings) - there is no shipped
// high-level JS wrapper (the project's own ten_vad.d.ts documents the shape
// of one, but that class isn't actually in ten_vad.js). The class below is
// that wrapper, written against the raw API directly per ten_vad.h's
// documented contract.
import createVADModule from '../vendor/ten-vad/ten_vad.js';
import { resampleLinear } from './resample.js';

const VAD_SR = 16000; // TEN VAD's fixed sampling rate (see the .py wrapper's own vad_sr)
const HOP_SIZE = 256; // matches src/amods/models/vad.py's TenVAD(hop_size=256)
// "Decision interval" (debug.html/index.html's Audio devices section) - see
// `windowed` below for the full picture.
const WINDOW_SECONDS = 0.05;

export class TenVAD {
  /**
   * @param {object} opts - { logitThreshold, sr, name, debug, windowed }
   * `windowed` (default false): opts into a continuous, cross-call trailing
   * average of the last ~WINDOW_SECONDS worth of hop probabilities, backed
   * by a leftover-sample buffer that also carries across calls - see
   * predict()'s own comment for why this exists and why it's opt-in rather
   * than this class's only mode. Only worker-engine.js's sourceVad/noiseVad
   * (the real-time, per-trigger-chunk instances - see stream.js's
   * processChunk) pass this; concealerVad (used on complete, independent
   * memory candidate clips, never on a live trigger-chunk stream - see
   * granspeechmask.js's _feedMemory) deliberately keeps the original
   * per-call-only behavior, where carrying anything across calls would mean
   * leaking a few stale samples/probabilities from one candidate clip's
   * tail into an unrelated NEXT candidate's own VAD decision.
   */
  constructor({ logitThreshold = null, sr = 16000, name = '?', debug = false, windowed = false } = {}) {
    this.sr = sr;
    this.logitThreshold = logitThreshold;
    this.name = name; // DIAGNOSTIC - see predict()'s [VADDIAG] logging below
    this.debug = debug; // DIAGNOSTIC gate - only worker-engine.js's debugTelemetry (i.e. debug.html) sessions pass true, so index.html never logs any of this
    this.windowed = windowed;
    // Only meaningful while windowed - see predict()'s own comment.
    this._leftover = new Float32Array(0);
    this._historyHops = Math.max(1, Math.round((WINDOW_SECONDS * VAD_SR) / HOP_SIZE));
    this._probHistory = [];
    this.__callCount = 0; // DIAGNOSTIC
    // Health-summary stats - ALWAYS tracked (not gated behind `debug` above),
    // since worker-engine.js's periodic [HEALTH] log (see its own comment)
    // runs on every session, index.html included. Cheap running totals only
    // - no per-call console output here, unlike the debug-only [VADDIAG]
    // logging. See popStats().
    this._statsCalls = 0;
    this._statsTrueCount = 0; // only meaningful when logitThreshold is set, which it always is here
    this._statsRatioSum = 0;
    this._statsRatioMax = 0;
    this.module = null;
    this.handle = 0;
    this._audioPtr = 0;
    this._probPtr = 0;
    this._flagPtr = 0;
    // predict() awaits this, so any call before init actually finishes just
    // waits rather than racing the WASM module's own async instantiation.
    this._ready = this._init();
  }

  async _init() {
    // A FRESH WASM module instance per TenVAD instance, deliberately never
    // shared between two instances (e.g. worker-engine.js's sourceVad and
    // concealerVad) even though this API looks fully stateless/parameterized
    // via explicit handles - vad-silero.js's own SileroVAD instances shared
    // one onnxruntime-web InferenceSession under the same "it's just passed
    // explicit tensors, should be safe" assumption, and that turned out to
    // silently corrupt one of them the moment both were ever in play at
    // once. Instantiating this ~283KB wasm module twice is a trivial cost
    // next to repeating that bug.
    this.module = await createVADModule();
    const handlePtr = this.module._malloc(4);
    const rc = this.module._ten_vad_create(handlePtr, HOP_SIZE, 0.0);
    // getValue()/setValue() aren't actually exported by this build (despite
    // the project's own ten_vad.d.ts documenting them as if they were -
    // that file is manually maintained and describes an intended wrapper
    // shape, not this specific build's real exports) - read the raw HEAP32
    // view directly instead. handlePtr is byte-addressed; HEAP32 is a
    // 4-byte-per-element view of the same buffer, hence >> 2.
    this.handle = this.module.HEAP32[handlePtr >> 2];
    this.module._free(handlePtr);
    if (rc !== 0 || !this.handle) throw new Error('ten_vad_create failed');

    // Reusable scratch buffers - predict() runs many times per second, so
    // allocating fresh int16/float/int buffers on every call would churn
    // the WASM heap for no reason.
    this._audioPtr = this.module._malloc(HOP_SIZE * 2); // int16 samples
    this._probPtr = this.module._malloc(4); // float* out_probability
    this._flagPtr = this.module._malloc(4); // int* out_flag (unused - see predict())
  }

  /**
   * Runs one HOP_SIZE frame through the WASM model and returns its raw
   * speech probability. Shared by both predict() paths below.
   */
  _processHop(frame) {
    const base = this._audioPtr >> 1; // int16 element index, not byte offset
    // Re-read HEAP16 fresh every frame (not hoisted above any caller's loop)
    // - if the WASM instance's memory ever grows (Emscripten's
    // ALLOW_MEMORY_GROWTH reallocates the whole buffer when it does), a
    // reference captured before that point would silently point at a
    // detached, stale buffer.
    const heap16 = this.module.HEAP16;
    for (let i = 0; i < HOP_SIZE; i++) {
      // float [-1,1] -> int16, matching the Python wrapper's
      // `np.clip(x, -1, 1)` then `(x * 32767).astype('int16')` exactly
      // (astype truncates toward zero, hence Math.trunc here, not round).
      const s = Math.max(-1, Math.min(1, frame[i]));
      heap16[base + i] = Math.trunc(s * 32767);
    }
    const rc = this.module._ten_vad_process(this.handle, this._audioPtr, HOP_SIZE, this._probPtr, this._flagPtr);
    if (rc !== 0) throw new Error('ten_vad_process failed');
    // HEAPF32 is a 4-byte-per-element view of the same buffer as the
    // byte-addressed _probPtr, hence >> 2 (see the constructor's HEAP32 note).
    return this.module.HEAPF32[this._probPtr >> 2];
  }

  /**
   * x: Float32Array of audio in [-1, 1] at this.sr.
   * Returns bool (speech?) based on mean(frame_is_speech) > logitThreshold,
   * or the raw speech ratio if logitThreshold is null - matching the
   * Python wrapper's contract exactly (and SileroVAD's, for drop-in parity).
   *
   * Two modes (see this.windowed, set once at construction):
   *
   * - Default (concealerVad): each call is self-contained - resample, trim
   *   any remainder from the FRONT (same convention as vad-silero.js/the
   *   Python wrapper - keeps the most recent, freshest audio), run every
   *   complete hop this call's own audio contains, and average just those.
   *   Nothing carries to the next call. Correct for concealerVad because
   *   each call is a complete, independent candidate clip, not a slice of
   *   one continuous stream (see granspeechmask.js's _feedMemory) - there
   *   is no "next call" this one should feed into.
   *
   * - windowed (sourceVad/noiseVad): real-time callers can pass arbitrarily
   *   small per-call chunks (see stream.js's processChunk and the "Reaction
   *   interval" control in main.js) - far smaller, in the extreme, than one
   *   HOP_SIZE. The model's own hidden state (this.handle) is a STREAMING,
   *   cross-call recurrent state, advanced by exactly one real hop of audio
   *   per _ten_vad_process call - so a hop must never be fed through it
   *   more than once, or be skipped. Trimming-from-front like the default
   *   path would silently DISCARD unprocessed audio every call once chunks
   *   get small (worse the smaller the chunk), and - critically - letting
   *   two overlapping calls' hops both pass through _ten_vad_process would
   *   feed the SAME real audio through the model's recurrent state twice,
   *   corrupting it (confirmed directly: feeding an overlapping 50ms
   *   sliding window through plain per-call predict() every 10ms collapsed
   *   sourceVad's trueRate from ~0.63 to ~0.07 on the same test audio - the
   *   state was being driven by stale, already-seen hops, not fresh ones).
   *   Instead: this._leftover carries any not-yet-complete-hop remainder
   *   across calls (every sample is fed through the model in order, exactly
   *   once, regardless of how unevenly the caller chunks it), and each
   *   newly-completed hop's own probability is pushed onto this._probHistory,
   *   a FIFO capped at this._historyHops (≈WINDOW_SECONDS worth) - the
   *   reported speechRatio is always that history's own average, which is
   *   what gives "the VAD always sees ~50ms, but reacts as often as the
   *   chunk size allows": a call with too little new audio for even one
   *   full hop yet just reports the existing history unchanged, rather than
   *   a vacuous "no speech".
   */
  async predict(x) {
    await this._ready;
    if (!this.windowed) {
      if (x.length === 0) return this.logitThreshold !== null ? false : 0.0;
      let audio = x;
      if (this.sr !== VAD_SR) audio = resampleLinear(audio, this.sr, VAD_SR);
      const remainder = audio.length % HOP_SIZE;
      const trimmed = remainder !== 0 ? audio.subarray(remainder) : audio;
      const nFrames = Math.floor(trimmed.length / HOP_SIZE);
      if (nFrames === 0) return this.logitThreshold !== null ? false : 0.0;
      let sum = 0;
      for (let f = 0; f < nFrames; f++) {
        sum += this._processHop(trimmed.subarray(f * HOP_SIZE, (f + 1) * HOP_SIZE));
      }
      return this._finish(sum / nFrames);
    }

    let audio = x;
    if (x.length > 0 && this.sr !== VAD_SR) audio = resampleLinear(audio, this.sr, VAD_SR);
    const combined = new Float32Array(this._leftover.length + audio.length);
    combined.set(this._leftover);
    combined.set(audio, this._leftover.length);
    const nFrames = Math.floor(combined.length / HOP_SIZE);
    this._leftover = combined.slice(nFrames * HOP_SIZE);
    for (let f = 0; f < nFrames; f++) {
      const prob = this._processHop(combined.subarray(f * HOP_SIZE, (f + 1) * HOP_SIZE));
      this._probHistory.push(prob);
      if (this._probHistory.length > this._historyHops) this._probHistory.shift();
    }
    // No new complete hop yet (chunk smaller than one hop, or not enough
    // leftover+new audio to finish one) - report the trailing average
    // unchanged rather than a vacuous "no speech"; empty history (right at
    // startup, before even one hop's worth of audio has arrived) falls back
    // to 0, same cold-start behavior as the non-windowed path above.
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

    // DIAGNOSTIC (debug.html only - see this.debug above) - mirrors
    // vad-silero.js's own [VADDIAG] logging exactly, same reasoning: this is
    // what caught the shared-session bug there, and debugging VAD behavior
    // live is an ongoing need, not a one-off.
    if (this.debug) {
      this.__callCount++;
      if (this.__callCount % 20 === 0 || speechRatio > 0.3) {
        console.error(`[VADDIAG ${this.name}] call#${this.__callCount} speechRatio=${speechRatio.toFixed(4)} threshold=${this.logitThreshold}`);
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
