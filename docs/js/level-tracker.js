// Continuously tracks "how loud is this signal, roughly over the last N
// seconds" for the Noise bed's new "Sensitivity" slider (see stream.js's
// own comment on noiseLevelSensitivitySeconds) - used once for the live
// source signal and once for the noise generator's own raw output, then
// their ratio scales the noise's level to follow the source's loudness
// over time (see stream.js's processChunk).
//
// Reuses the same K-weighting + gating approach as granspeechmask.js's
// energy-matching (see k-weighting.js and gatedMeanSquare's own header
// comments there) rather than a plain flat RMS, for the same reasons: a
// stretch that's mostly silence plus one brief loud burst shouldn't drag
// the measured level down to "mostly silent", and all frequencies
// shouldn't count equally toward perceived loudness.
//
// Unlike granspeechmask.js's one-shot measurements (a single stored clip,
// or a single ~2s snapshot of recent history), this runs continuously for
// the life of a session, updated once per real-time chunk - so instead of
// gating a single big buffer in one pass, each chunk is K-weighted through
// a PERSISTENT filter (see k-weighting.js's StreamingKWeighting - carries
// its own history correctly across calls, so its startup transient only
// ever happens once, not every chunk) and pushed into a small (~100ms)
// rolling buffer, which IS re-gated (via granspeechmask.js's own
// gatedMeanSquare, unchanged) every chunk - cheap, since it's a short,
// fixed-size buffer, not the long history. That short-term gated reading
// is then smoothed over time, by default via an EMA (exponential moving
// average) - see setTimeConstant's own comment for why EMA instead of a
// literal multi-second rolling buffer: a sensitivity slider's whole 1-60s
// range costs the exact same (one float) either way, with no large
// buffer to maintain regardless of how slow/long the chosen time
// constant is. debug.html's level meters opt into a second mode instead
// (see the constructor's leqWindowSeconds/update()'s own comment) - a
// true linear running average over a real ring buffer, matching a sound
// level meter's Leq (long-term/environmental reading) rather than its
// Fast/Slow (sub-second, reacts to every syllable) needle, which is what
// those meters are actually meant to show.
//
// Both modes' TIME-AVERAGING methodology (only that - not the frequency
// weighting, which is K-weighting here, not the standard's A-weighting;
// and not an absolute SPL calibration, see rmsToDb's own comment) is
// modeled on IEC 61672-1's two measurement classes, per two secondary
// sources quoting it (the primary standard text is paywalled, so this is
// NOT independently verified against it directly):
// - NTI Audio, "Fast / Slow / Impulse time weighting - what do they
//   mean?" (https://www.nti-audio.com/en/know-how/fast-slow-impulse-time-weighting-what-do-they-mean):
//   "The IEC 61672-1 standard describes two different time weightings,
//   Fast (F) and Slow (S)" - t=125ms for F, t=1s for S (the default EMA
//   mode's setTimeConstant values are chosen to match these).
// - Svantek Academy, "Leq - Equivalent Continuous Sound Level"
//   (https://svantek.com/academy/leq-equivalent-continuous-sound-level/):
//   "The definition from IEC 61672-1 for the equivalent continuous sound
//   level (Leq)... the term inside the logarithm represents the time
//   average of the square of the sound pressure over the time period T"
//   - "Leq is linear means it doesn't incorporate a time weighting like
//   'slow' or 'fast'" (this is exactly the EMA-vs-ring-buffer distinction
//   leqWindowSeconds switches between). That same source also notes real
//   meters' Leq integration period is normally user-selected and much
//   longer (e.g. "1 minute or 1 hour") than this module's own default -
//   see worker-engine.js's LEVEL_METER_LEQ_WINDOW_SECONDS for why a live
//   debug meter instead uses a much shorter, NOT standard-derived, window.
import { StreamingKWeighting } from './k-weighting.js';
import { gatedMeanSquare } from './granspeechmask.js';

const HOP_SECONDS = 0.05; // matches this app's real-time chunk cadence (CHUNK_SIZE_AT_48K @ 48kHz) - the EMA is updated once per chunk, not per sample
// Short enough to be cheap (a few hundred samples, not multiple seconds),
// long enough to contain several of gatedMeanSquare's own 20ms sub-windows
// so its "exclude the quiet ones" gating has enough windows to work with
// (GATE_WINDOW_MS=20 in granspeechmask.js - 100ms gives 5 of them).
const SHORT_WINDOW_SECONDS = 0.1;

export class LevelTracker {
  /**
   * leqWindowSeconds (optional): switches this tracker from its default
   * EMA behavior (see setTimeConstant) to a true Leq-style linear running
   * average of power over the last leqWindowSeconds - see update()'s own
   * comment for why that's a different thing from a longer EMA. Only
   * debug.html's "Source"/"Concealer" level meters pass this; every other
   * caller (noise auto-level-matching, Voice focus) omits it and keeps
   * its existing EMA behavior completely unchanged.
   */
  constructor(sr, { leqWindowSeconds } = {}) {
    this.sr = sr;
    this.kWeighting = new StreamingKWeighting(sr);
    this.windowSize = Math.max(1, Math.round(sr * SHORT_WINDOW_SECONDS));
    this.window = new Float64Array(this.windowSize); // rolling - holds the most recent windowSize K-weighted samples
    this.windowFilled = 0; // how much of `window` has real audio yet (ramps up to windowSize once, then stays there)
    this.levelMeanSq = 0; // the tracked level itself - mean-square (power), not RMS, so it can be updated by a plain weighted-average of other mean-square values
    this.emaAlpha = 1; // set by setTimeConstant below; 1 (no smoothing at all) until that's actually called; unused in Leq mode
    // Leq mode's own ring buffer of recent short-term mean-squares (one
    // slot per update() call, i.e. per HOP_SECONDS) - null/unused unless
    // leqWindowSeconds was actually passed in.
    this.leqWindowSize = leqWindowSeconds ? Math.max(1, Math.round(leqWindowSeconds / HOP_SECONDS)) : null;
    this.leqRing = this.leqWindowSize ? new Float64Array(this.leqWindowSize) : null;
    this.leqRingPos = 0;
    this.leqRingFilled = 0;
    this.leqRingSum = 0;
  }

  /** seconds: the EMA's time constant (see this module's own header - NOT a literal window length, see the LevelTracker-wide comment for why). Clamped the same way SpeechShapedNoise.setSensitivitySeconds is. Has no effect in Leq mode (see the constructor's leqWindowSeconds). */
  setTimeConstant(seconds) {
    const clamped = Math.max(0.05, seconds);
    this.emaAlpha = 1 - Math.exp(-HOP_SECONDS / clamped);
  }

  /**
   * Runs the window-feeding + short-term gated measurement that both
   * update() and updateGated() below need, but stops short of committing
   * it to the EMA - callers decide whether/how to do that themselves.
   * Always advances the rolling window regardless of that decision, so
   * the window's own content never falls behind the real audio.
   */
  _measure(x) {
    const weighted = this.kWeighting.process(x);
    // Shift the rolling window left by weighted.length, zero-filling the
    // tail, then copy the new samples in - same ring-buffer-via-shift
    // technique as speech-shaped-noise.js's own texture buffer.
    const n = weighted.length;
    if (n >= this.windowSize) {
      this.window.set(weighted.subarray(n - this.windowSize));
      this.windowFilled = this.windowSize;
    } else {
      this.window.copyWithin(0, n);
      this.window.set(weighted, this.windowSize - n);
      this.windowFilled = Math.min(this.windowSize, this.windowFilled + n);
    }
    // Only gate over the portion that's actually real audio so far (early
    // on, right after construction, the rest of `window` is still zero-
    // filled padding, which would otherwise count as "silence" and get
    // gated out anyway, but there's no reason to feed gatedMeanSquare more
    // than what's real).
    const active = this.windowFilled === this.windowSize ? this.window : this.window.subarray(this.windowSize - this.windowFilled);
    return gatedMeanSquare(active, this.sr);
  }

  /** Feed one chunk of audio (Float32Array, mono, at this.sr) - call exactly once per real-time chunk. */
  update(x) {
    const shortTermMeanSq = this._measure(x);
    if (this.leqRing) {
      // Leq mode: a true LINEAR running average of power over the ring
      // buffer's window - every slot counts equally once the buffer has
      // filled, unlike the EMA below where older chunks are discounted
      // exponentially and in principle never fully drop out. This is what
      // makes it read like a real sound level meter's Leq (long-term,
      // steady background level) rather than its Fast/Slow needle (which
      // reacts within a fraction of a second to every syllable) - see
      // level-tracker.js's own header and worker-engine.js's
      // LEVEL_METER_LEQ_WINDOW_SECONDS for why that's what the
      // "Source"/"Concealer" meters want.
      const old = this.leqRing[this.leqRingPos];
      this.leqRing[this.leqRingPos] = shortTermMeanSq;
      this.leqRingPos = (this.leqRingPos + 1) % this.leqWindowSize;
      this.leqRingSum += shortTermMeanSq - old;
      this.leqRingFilled = Math.min(this.leqWindowSize, this.leqRingFilled + 1);
      this.levelMeanSq = this.leqRingSum / this.leqRingFilled;
      return;
    }
    this.levelMeanSq += this.emaAlpha * (shortTermMeanSq - this.levelMeanSq);
  }

  /**
   * Like update(), but asymmetric: a chunk that would pull the level DOWN
   * is always accepted (so it keeps decaying freely toward whatever's
   * actually quiet, e.g. real silence/room noise once speech stops), while
   * a chunk that would push it UP is only accepted when speechDetected is
   * true. This is "Voice focus"'s mechanism (see stream.js's processChunk) -
   * unlike an earlier version of this gate that simply froze the average
   * outright on non-speech chunks (which never let it fall at all, since
   * a frozen value never decays on its own), letting falls through
   * unconditionally is what actually pulls the tracked level down during
   * real silence, while still refusing to let ambient noise/false
   * triggers inflate it back up.
   */
  updateGated(x, speechDetected) {
    const shortTermMeanSq = this._measure(x);
    const candidate = this.levelMeanSq + this.emaAlpha * (shortTermMeanSq - this.levelMeanSq);
    if (candidate <= this.levelMeanSq || speechDetected) {
      this.levelMeanSq = candidate;
    }
  }

  /** Current smoothed level, as RMS (not mean-square/power) - directly comparable to another LevelTracker's own getRms() for a ratio. */
  getRms() {
    return Math.sqrt(this.levelMeanSq);
  }
}

/**
 * Converts an RMS reading (0..1, full-scale) to dBFS (20*log10(rms)) -
 * used by debug.html's "Source"/"Concealer" level meters (see
 * worker-engine.js's drainQueue) to turn a LevelTracker's getRms() into
 * something displayable. Floored at floorDb rather than returning
 * -Infinity for true silence - a live meter needs a finite number to map
 * onto a bar's fill percentage anyway, and -60dB reads fine as "silent" on
 * a digital meter (there's no acoustic reference level in a browser audio
 * pipeline to calibrate an absolute SPL floor against, so this is dBFS,
 * not a calibrated sonometer's dB SPL).
 */
export function rmsToDb(rms, floorDb = -60) {
  if (rms <= 0) return floorDb;
  return Math.max(floorDb, 20 * Math.log10(rms));
}
