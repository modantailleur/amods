// Port of GranSpeechMask (granspeechmask.py) + the memory/matching parts of
// GranSpeechMaskCM (base.py) it inherits. Runs inside a dedicated Worker
// (see worker-engine.js), not the audio thread, so async ONNX calls here
// (VAD, denoiser) are fine even though they briefly block that worker.
//
// Deliberately NOT ported, since the GUI this is modeled on never enables
// them (concealer_config always sets random_reverse: false, and
// max_len_strat/distance_type are never set in configs/concealer/default.yaml,
// so they stay at their "queue"/"cosine" defaults):
//   - random_reverse / ReverseAM (playing a clip time-reversed)
//   - max_len_strat="diversity_marginal_gain" and distance_type="p-correlation"
// If either is ever wanted for the web build, port them from
// src/amods/models/adversary.py and base.py's
// _compute_swap_marginal_gain/_compute_correlation_matrix at that point.
import { applyFade, applyFadeIn, applyFadeOut } from './audio-utils.js';
import { featureExtractor } from './mel.js';
import { deEss } from './deesser.js';
import { applyConcealingNoise, spectralBlurConcealer } from './concealer-noise.js';
import { applyKWeighting } from './k-weighting.js';
import { findMaxEnergyIndex, rotateToIndex } from './series-start.js';

// "First concealer of series" (see getConcealer's own pendingSeriesStart
// comment) - the fixed fade-in length used ONLY for that alternate clip,
// deliberately NOT tied to fadeDuration/"Concealing smoothness" (a long
// smoothness-controlled fade-in would undercut the whole point of moving
// the clip's peak energy to sample 0), and the total width of the
// click-removing crossfade at the rotation's own internal seam (see
// series-start.js's rotateToIndex).
const SERIES_START_FADE_IN_MS = 10;
const SERIES_START_JUNCTION_FADE_MS = 10;

const GATE_WINDOW_MS = 20;
const GATE_RELATIVE_THRESHOLD_DB = -20;

// _rankWeights calibration: targeting "the clip at the 10th-percentile rank
// is this.rankWeightDb below rank 0 at rankDecay 0.1, and the clip at the
// 90th-percentile rank is this.rankWeightDb below rank 0 at rankDecay 0.9"
// (see _rankWeights/this.rankWeightDb below) solves to
// percentile(rankDecay) = rankDecay itself - using the symmetric family
// percentile(s) = s^P/(s^P + (1-s)^P) (which always has
// percentile(1-s) = 1-percentile(s), so the rankDecay=0.1 condition alone
// also fixes rankDecay=0.9), solving 0.1^P/(0.1^P+0.9^P) = 0.10 gives P = 1
// exactly - i.e. no separate exponent/pow is needed at all, the target rank
// is just rankDecay * (count-1).

/**
 * Mean-square energy computed only over "active" sub-windows of x (20ms
 * windows whose own level is within GATE_RELATIVE_THRESHOLD_DB of the
 * loudest window), ignoring quieter/silent stretches entirely rather than
 * averaging them in - the same gating principle broadcast loudness
 * standards (EBU R128/ITU-R BS.1770) use, applied here for the same
 * reason: a clip that's mostly silence plus one brief loud burst (a lone
 * consonant or "s"/"sh") has a tiny flat average, dominated by the silent
 * majority - used as a level reference, that makes getConcealer's own
 * energy-normalization step scale the WHOLE clip up to match normal
 * speech, blowing that one brief burst up far louder than real speech
 * ever gets. Gating measures "how loud is this clip where it's actually
 * making sound" instead, which is what the normalization should have been
 * matching against all along.
 *
 * x is expected to ALREADY be K-weighted (see k-weighting.js and this
 * module's own callers below) - this function itself only does the
 * windowing/gating math, agnostic to whether what it's handed is raw or
 * pre-filtered. Matching the real standards' own order of operations
 * (filter first, gate second) this way is also what lets a caller filter a
 * longer buffer ONCE, continuously, before slicing it into gated
 * sub-windows - see liveGatedMeanSquare's own comment for why that
 * ordering matters.
 */
export function gatedMeanSquare(x, sr) {
  const winSize = Math.max(1, Math.round((sr * GATE_WINDOW_MS) / 1000));
  if (x.length <= winSize) {
    let sum = 0;
    for (let i = 0; i < x.length; i++) sum += x[i] * x[i];
    return x.length > 0 ? sum / x.length : 0;
  }

  const nWindows = Math.ceil(x.length / winSize);
  const windowMeanSq = new Float64Array(nWindows);
  let peakMeanSq = 0;
  for (let w = 0; w < nWindows; w++) {
    const start = w * winSize;
    const end = Math.min(x.length, start + winSize);
    let sum = 0;
    for (let i = start; i < end; i++) sum += x[i] * x[i];
    const meanSq = sum / (end - start);
    windowMeanSq[w] = meanSq;
    if (meanSq > peakMeanSq) peakMeanSq = meanSq;
  }

  // Power-domain threshold - GATE_RELATIVE_THRESHOLD_DB is a conventional
  // (amplitude/RMS) dB figure, hence /10 here rather than /20 (power is
  // amplitude squared, so a dB value halves in the exponent when applied
  // to power instead of amplitude).
  const threshold = peakMeanSq * 10 ** (GATE_RELATIVE_THRESHOLD_DB / 10);
  let gatedSum = 0;
  let gatedCount = 0;
  for (let w = 0; w < nWindows; w++) {
    if (windowMeanSq[w] >= threshold) {
      gatedSum += windowMeanSq[w];
      gatedCount++;
    }
  }
  // gatedCount is always >= 1 - the window defining peakMeanSq always
  // passes its own threshold - but guarded anyway for clarity.
  return gatedCount > 0 ? gatedSum / gatedCount : peakMeanSq;
}

/**
 * Like gatedMeanSquare, but for a buffer much longer than the clip it's
 * being energy-matched against (the ~2s live pendingVoice window vs. a
 * single ~300ms concealer clip, in getConcealer below). gatedMeanSquare's
 * own gate threshold is relative to whatever the single loudest moment in
 * whatever it's handed happens to be - gating the WHOLE 2s buffer in one
 * pass measures "how loud is this relative to an outlier peak that could
 * have occurred anywhere across 2 whole seconds", not "how loud is this at
 * the SAME time scale as the clip it's being compared to" - those aren't
 * the same question, and a longer window is statistically more likely to
 * contain a more extreme peak purely by having more chances to.
 * Splitting the live buffer into clip-sized chunks first, gating each one
 * on its own terms, then averaging keeps both sides of the comparison at
 * the same time scale. Averages the chunks' RMS values (not their
 * mean-square/power), since averaging power would weight louder chunks
 * disproportionately more than a plain "how loud does each chunk sound,
 * on average" should; returns that average squared back, so callers can
 * keep using Math.sqrt(...) on the result the same way as with
 * gatedMeanSquare's own return value. If x doesn't divide evenly into
 * chunkSize, the leftover is dropped from the START (the oldest audio),
 * keeping only the most recent whole chunks.
 *
 * K-weighted (see k-weighting.js) ONCE here, across the whole of x, BEFORE
 * any chunking happens below - not per-chunk inside the loop. applyKWeighting
 * is a stateful IIR filter (each output sample depends on the ones before
 * it), so filtering each chunk independently would re-trigger its startup
 * transient at every chunk boundary instead of just once at x's true start,
 * subtly distorting every chunk's own gated measurement except the first.
 */
function liveGatedMeanSquare(x, sr, chunkSize) {
  const weighted = applyKWeighting(x, sr);
  if (weighted.length < chunkSize) return gatedMeanSquare(weighted, sr);
  const nChunks = Math.floor(weighted.length / chunkSize);
  const start = weighted.length - nChunks * chunkSize;
  let rmsSum = 0;
  for (let c = 0; c < nChunks; c++) {
    const chunk = weighted.slice(start + c * chunkSize, start + (c + 1) * chunkSize);
    rmsSum += Math.sqrt(gatedMeanSquare(chunk, sr));
  }
  const avgRms = rmsSum / nChunks;
  return avgRms * avgRms;
}

export class GranSpeechMask {
  /**
   * @param {number} sr - audio sample rate this instance operates at.
   * @param {object} config - see each field below for the Python config key it matches.
   * @param {object} deps - { denoiser: DnsDenoiser|null, vad: SileroVAD } - the concealer's *own* VAD (config's concealer_vad_config), not the source VAD.
   */
  constructor(sr, config, deps) {
    this.sr = sr;
    this.config = config;
    this.denoiser = deps.denoiser; // null if config.denoise is false
    this.vad = deps.vad;

    this.memoryMaxlen = config.memory_maxlen;
    this.minMemoryToConceal = config.min_memory_to_conceal ?? 20;
    this.maxCountdownReuse = config.max_countdown_reuse;
    this.maxConcealerDistanceToBuffer = config.max_concealer_distance_to_buffer;
    this.concealerDuration = config.concealer_duration;
    this.concealingMinTimeoutRatio = config.concealing_min_timeout_ratio;
    this.concealingMaxTimeoutRatio = config.concealing_max_timeout_ratio;
    this.fadeDuration = config.fade_duration;
    this.isStream = config.is_stream ?? true;
    this.pendingConcMaxSize = config.pending_conc_max_size;
    this.freezeLearning = config.freeze_learning ?? false;
    this.decisionWin = config.decision_win ?? 0.3;
    this.denoise = config.denoise ?? true;
    this.deEss = config.de_ess ?? false; // "FbdeDM" - see deesser.js, applied before denoising below
    this.concealingNoise = config.concealing_noise ?? 0; // see concealer-noise.js, applied after the VAD pass below, before storing
    // "Rank decay" (0-1, live-tunable via worker-engine.js's
    // 'setConcealerRankDecay') - 'rank' bedStrategy only (see
    // getConcealer/_rankWeights below). There is no separate on/off switch,
    // rankDecay IS the control - 0 collapses to exactly upstream amods' own
    // single-best-match behavior. Decorrelated from bedSpread below (each
    // bed strategy gets its own independent knob/default) even though both
    // ultimately feed _rankWeights' targetRank math.
    this.rankDecay = config.concealer_rank_decay ?? 0.05;
    // dB gap _rankWeights targets between rank 0 and the rank at the
    // rankDecay-th percentile of the eligible queue (see _rankWeights) -
    // bigger = steeper falloff, so more of the eligible queue gets
    // audibly sidelined rather than mixed in at a comparable level.
    this.rankWeightDb = config.concealer_rank_weight_db ?? 36;
    // "Bed spread" (a plain clip COUNT, not a 0-1 fraction - see
    // _primaryBedPicks' own comment for why - live-tunable via worker-
    // engine.js's 'setConcealerBedSpread') - 'bed' bedStrategy only (see
    // _primaryBedPicks below) - how many of the remaining eligible queue
    // (after the on-hold primary pick) joins the flat-weighted bed group,
    // independent of how large the live memory queue itself is. Defaults
    // to 15 - decorrelated from rankDecay above, each bed strategy keeping
    // its own independent knob/default.
    this.bedSpread = config.concealer_bed_spread ?? 15;
    // "Bed strategy" dropdown - which of the three schemes getConcealer
    // uses to turn `eligible` into `picks`: 'rank' (_rankWeightedPicks, see
    // _rankWeights' own docstring) spreads weight smoothly across every
    // rank at once; 'bed' (default, _primaryBedPicks) instead always plays
    // exactly one on-hold primary pick plus a flat-weighted "bed" group
    // mixed in underneath it, sized and balanced by this.bedSpread/
    // this.bedRatio below; 'wiener' plays only the single primary pick
    // (same as 'bed' with bedSpread 0 - no bed group, this.bedSpread/
    // this.bedRatio below are unused in this mode) but spectrally blurs
    // that pick's own audio instead, via this.blurLevel/blurKernelBins/
    // blurPhaseRandom below (see getConcealer's own wiener branch and
    // concealer-noise.js's spectralBlurConcealer). Live-tunable via
    // worker-engine.js's 'setConcealerBedStrategy'.
    this.bedStrategy = config.concealer_bed_strategy ?? 'bed';
    // 'bed' bedStrategy only (see _primaryBedWeights) - the primary-vs-bed
    // power balance, 0 = no bed at all (regardless of this.bedSpread), 1 =
    // only bed (the primary pick is still selected/put on hold, just
    // silent). Live-tunable via 'setConcealerBedRatio'. Defaults to 0.15,
    // same reasoning as bedSpread/bedStrategy above.
    this.bedRatio = config.concealer_bed_ratio ?? 0.15;
    // dB range _primaryBedWeights crossfades the primary/bed power balance
    // over, between bedRatio's hard 0/1 endpoints - same role/magnitude as
    // rankWeightDb above, just for a plain two-way split instead of N
    // ranks.
    this.bedRatioDb = config.concealer_bed_ratio_db ?? 36;
    // "Spectral blur" controls (debug.html only - see concealer-noise.js's
    // spectralBlurConcealer) - 'wiener' bedStrategy only, encapsulating
    // that mode's own parameters the same way bedSpread/bedRatio above
    // encapsulate 'bed's. A FREQUENCY-axis-only STFT blur (never temporal -
    // tried and judged to sound worse) applied to the single primary
    // pick's audio in getConcealer, not at storage time. blurLevel is the
    // wet/dry mix (0 = no effect at all, same hard "off" meaning as
    // bedSpread/bedRatio's own 0 endpoints); blurKernelBins is the
    // Gaussian kernel's sigma in FFT bins ("the kernel of the
    // convolution"); blurPhaseRandom is how much of each bin's phase gets
    // replaced by a random angle (0..1, defaults to 0 - original phase
    // kept). Only applies under the 'wiener' bed strategy, so blurLevel
    // defaulting to 0.7 (not 0) is still a no-op unless that strategy is
    // actually selected. Live-tunable via worker-engine.js's
    // 'setConcealerBlurLevel'/'setConcealerBlurKernelBins'/
    // 'setConcealerBlurPhaseRandom'.
    this.blurLevel = config.concealer_blur_level ?? 0.7;
    this.blurKernelBins = config.concealer_blur_kernel_bins ?? 6;
    this.blurPhaseRandom = config.concealer_blur_phase_random ?? 0;
    // "Peak-first alignment" checkbox (debug.html only) -
    // see getConcealer's own pendingSeriesStart comment for the full
    // picture. On by default - settled on after tuning this via
    // debug.html, same as the bed strategy defaults above. Live-tunable via
    // worker-engine.js's 'setConcealerSeriesStartEnabled'.
    this.seriesStartEnabled = config.concealer_series_start_enabled ?? true;
    // "Concealer level smoothing (s)" slider (debug.html only) - see
    // getConcealer's own liveMeanSq comment for the full picture. Defaults
    // to 4.0s (the best cost/stability trade-off found by sweeping this
    // time constant against the old ~1800ms chunked average and various
    // shorter window lengths - see cost_vs_stability analysis): the fast
    // ~300ms-window per-pick level gets smoothed through an EMA with this
    // many seconds' time constant, reducing pick-to-pick level variance
    // without reintroducing the old chunked average's onset-undershoot bug
    // - see getConcealer's own comment for why. 0 disables smoothing
    // entirely (the raw ~300ms level, unsmoothed). Live-tunable via
    // worker-engine.js's 'setConcealerLevelSmoothingTimeConstant'.
    this.levelSmoothingTimeConstant = config.concealer_level_smoothing_time_constant ?? 4.0;
    // Internal EMA state (not user-facing, no config key) - levelEmaDb
    // starts null ("no reference yet"): getConcealer's own comment covers
    // why the very first pick of a session adopts its own level outright.
    this._levelEmaDb = null;
    this._levelEmaSamplesSinceLastPick = 0;

    this.concealerSize = Math.trunc(sr * this.concealerDuration);
    this.fadeSize = Math.trunc(sr * this.fadeDuration);

    this.memory = []; // [{clip: Float32Array, feat: Float64Array, cooldown: number, voiceName: string, seriesStartClip: Float32Array, seriesStartFeat: Float64Array}]
    this.pendingVoice = []; // rolling window, plain array of samples (see module docstring in the .py for why streaming mode never clears this)
    this.pendingVoiceMaxDuration = 2; // seconds
    this.nConcealerBeforeDenoise = Math.ceil(this.pendingVoiceMaxDuration / this.concealerDuration);

    this.curSizeBeforeUpdateMemory = 0;
    this.stopProcessing = false;
    this.curConcealing = false;
    this.concealingCountdown = 0;
    // True exactly while the NEXT successful getConcealer pick would be the
    // first one since the last real silence - see refresh() below (real
    // silence is the only thing that sets this back to true) and
    // getConcealer (which consumes/clears it the moment it's used). Stays
    // true here and in refresh()/releaseMemory() regardless of
    // seriesStartEnabled, so the series boundary itself is always tracked
    // correctly even while the feature is toggled off.
    this.pendingSeriesStart = true;
    // JS-port-only divergence from upstream amods (see the .py's own
    // new_voice_since_feed, which instead requires pendingVoiceMaxDuration
    // worth of CUMULATIVE voice-active audio - possibly spread across
    // arbitrarily long silent gaps - before ever feeding memory). That
    // design lets pendingVoice (a plain rolling last-N-seconds window) drift
    // out of sync with what the counter is actually counting: audio spoken
    // long enough ago can scroll out of pendingVoice before the cumulative
    // total finally crosses the threshold, so the clips that actually get
    // fed may contain none of the speech that triggered the feed.
    //
    // Instead: the moment source VAD detects voice after being idle, a
    // pending-speech window starts and always completes exactly
    // pendingVoiceMaxDuration later, counting every sample from then on
    // (voice or silence - see update()/refresh()) rather than only
    // voice-active ones. Since that's the same duration pendingVoice itself
    // spans, the fed clip is guaranteed to actually contain the voice that
    // started the window. It also bounds worst-case denoiser load to "at
    // most once per pendingVoiceMaxDuration of audio that contains any
    // speech at all", rather than running arbitrarily rarely (as above) or,
    // if instead triggered unconditionally on a timer, arbitrarily often
    // across long stretches of pure silence/noise.
    this.pendingSpeechActive = false;
    this.pendingSpeechSamples = 0;
    // Tracks whether genuinely NEW voice activity (not just elapsed time -
    // pendingSpeechSamples keeps counting through silence too once active,
    // by design) happened while a feed was already in flight, and how many
    // samples (voice or silence) have passed since that new onset - see
    // update()/_feedMemory's finally block. Without this, _feedMemory's own
    // cleanup has no way to tell "the 2s window that just fired naturally
    // ran a little over into the async gap before finally() got to run" (no
    // real new activity - should reset to fully idle) apart from "a second,
    // separate burst of speech genuinely started during that gap" (should
    // get its own fresh window) - both looked identical as plain elapsed
    // pendingSpeechSamples, so treating any leftover as "preserve it" caused
    // the window to effectively never fully go idle: every cycle's cleanup
    // always has *some* leftover from its own async gap alone, with zero
    // new voice required, which kept re-arming a fresh fire every ~1s
    // forever regardless of whether anyone was actually still talking.
    this.freshOnsetDuringFeed = false;
    this.freshOnsetSamples = 0;

    // Debug-visualization only (see docs/debug.html and debugSnapshot()
    // below) - every memory entry whose audio is still actively draining out
    // of pendingConc right now, as { index, remaining (samples) } - NOT just
    // the single most recently selected one. concealingCountdown (the real
    // gate on when a NEW selection is allowed - see getConcealer/update
    // above) can expire before a clip's own full concealer_duration has
    // finished playing out of pendingConc (it's set to somewhere between
    // concealingMinTimeoutRatio and concealingMaxTimeoutRatio of the clip's
    // length, so it can be as little as 60% of it) - meaning a second clip
    // can genuinely start overlapping the first in the actual output mix.
    // Tracking only "the last selected index" would silently drop the
    // earlier one from the display the moment the second is chosen, even
    // though both are still audibly summed together in pendingConc.
    this.activeSelections = [];
    // Also debug-visualization only, and the pass/fail VAD verdict for each
    // candidate clip _feedMemory's last cycle produced (not just the ones
    // that made it into memory - the rejected ones matter for the
    // visualization too).
    this.lastFeedCandidates = [];
    this.denoiseRunning = false;
    // memVadSeq starts at 0 ("no cycle has run yet") and increments once per
    // completed cycle - lets main.js's display tell "a new cycle just
    // finished" apart from "still the same cycle as last poll" without
    // relying on array-reference equality across the postMessage boundary.
    // Purely a display counter, read nowhere else in this file.
    this.memVadSeq = 0;
    this.lastMemVadDurationMs = 0;
    this.feedCycleSeq = 0; // same idea, but incremented when a cycle STARTS rather than when it finishes - see debugSnapshot()

    // Health-summary stats - ALWAYS tracked (unlike feedCycleSeq/debugSnapshot()
    // above, which are debug.html-visualization-only), consumed by
    // worker-engine.js's periodic always-on [HEALTH] log so a plain
    // index.html session (no debug panel) can still tell whether the memory
    // branch is doing anything at all - this is what backs diagnosing "the
    // concealer memory isn't filling" reports. Read-and-reset via
    // popMemoryHealthStats(); memory.length/memoryMaxlen/minMemoryToConceal
    // themselves are current state, not deltas, so they're read directly
    // rather than accumulated here.
    this._healthFeedCycles = 0;
    this._healthCandidatesTotal = 0;
    this._healthCandidatesPassed = 0;
    this._healthDenoiseCalls = 0;
    this._healthDenoiseMs = 0;
    this._healthDenoiseMaxMs = 0;
    this._healthDenoiseErrors = 0;
    this._healthConcealCount = 0;
  }

  /**
   * Frees this instance's two large allocations - memory (stored clips,
   * up to memoryMaxlen * concealerDuration * sr * 4 bytes, ~5.6MB at this
   * app's defaults once full) and pendingVoice (the rolling live buffer,
   * up to pendingVoiceMaxDuration * sr samples, ~768KB at defaults) -
   * along with every other piece of mutable in-flight state tied to
   * them, resetting it all back to exactly what the constructor set it
   * to. For when the "Concealer" section is toggled off: a REAL
   * disconnect (RAM actually freed, not just a muted output) - see
   * stream.js's ConcealerStream.setConcealerEnabled, the only caller.
   * Re-enabling starts from empty, same as a brand-new instance - memory
   * rebuilds from scratch, gated behind minMemoryToConceal before
   * concealing resumes, same as right after a fresh page load.
   * Deliberately does NOT touch this.vad or this.denoiser - those are
   * shared/loaded-model resources (an ONNX session, a separate Worker
   * running the denoiser) with no cheap, safe way to tear down and
   * reload them on every toggle without adding real re-enable latency;
   * out of scope here.
   */
  releaseMemory() {
    this.memory = [];
    this.pendingVoice = [];
    this.curSizeBeforeUpdateMemory = 0;
    this.stopProcessing = false;
    this.curConcealing = false;
    this.concealingCountdown = 0;
    this.pendingSeriesStart = true;
    this.pendingSpeechActive = false;
    this.pendingSpeechSamples = 0;
    this.freshOnsetDuringFeed = false;
    this.freshOnsetSamples = 0;
    this.activeSelections = [];
    this.lastFeedCandidates = [];
    this.denoiseRunning = false;
    this.memVadSeq = 0;
    this.lastMemVadDurationMs = 0;
    this.feedCycleSeq = 0;
    this._healthFeedCycles = 0;
    this._healthCandidatesTotal = 0;
    this._healthCandidatesPassed = 0;
    this._healthDenoiseCalls = 0;
    this._healthDenoiseMs = 0;
    this._healthDenoiseMaxMs = 0;
    this._healthDenoiseErrors = 0;
    this._healthConcealCount = 0;
  }

  status() {
    return {
      ready: this.memory.length >= this.minMemoryToConceal,
      progress: this.memory.length,
      target: this.memoryMaxlen,
      threshold: this.minMemoryToConceal,
      label: 'Memory',
    };
  }

  /**
   * Debug-visualization only (see docs/debug.html) - a snapshot of internal
   * state that status() deliberately doesn't expose (it's UI-facing, this
   * is purely for the concealer diagram). Not used for anything the
   * concealer itself depends on.
   */
  debugSnapshot() {
    const lengthCondition = Math.max(0, this.memory.length - this.maxConcealerDistanceToBuffer);
    return {
      memory: this.memory.map((entry, i) => ({
        cooldown: entry.cooldown,
        tooCloseToBuffer: i >= lengthCondition,
      })),
      memoryMaxlen: this.memoryMaxlen,
      selectedIndices: this.activeSelections.map((sel) => sel.index),
      lastCandidates: this.lastFeedCandidates,
      denoiseRunning: this.denoiseRunning,
      memVadSeq: this.memVadSeq,
      memVadDurationMs: this.lastMemVadDurationMs,
      feedCycleSeq: this.feedCycleSeq,
      candidateSlots: this.nConcealerBeforeDenoise, // fixed constant, known before any cycle actually runs
    };
  }

  /**
   * Read-and-reset health stats since the last call - see the constructor's
   * note. Consumed by worker-engine.js's periodic always-on [HEALTH] log.
   * memorySize/memoryTarget/minMemoryToConceal/ready are current-state
   * snapshots (not deltas), included here so a single log line has
   * everything needed to tell whether the memory branch is stuck.
   */
  popMemoryHealthStats() {
    const stats = {
      memorySize: this.memory.length,
      memoryTarget: this.memoryMaxlen,
      minMemoryToConceal: this.minMemoryToConceal,
      ready: this.memory.length >= this.minMemoryToConceal,
      feedCycles: this._healthFeedCycles,
      candidatesTotal: this._healthCandidatesTotal,
      candidatesPassed: this._healthCandidatesPassed,
      denoiseCalls: this._healthDenoiseCalls,
      denoiseAvgMs: this._healthDenoiseCalls > 0 ? Math.round(this._healthDenoiseMs / this._healthDenoiseCalls) : null,
      denoiseMaxMs: this._healthDenoiseCalls > 0 ? Math.round(this._healthDenoiseMaxMs) : null,
      denoiseErrors: this._healthDenoiseErrors,
      concealCount: this._healthConcealCount,
    };
    this._healthFeedCycles = 0;
    this._healthCandidatesTotal = 0;
    this._healthCandidatesPassed = 0;
    this._healthDenoiseCalls = 0;
    this._healthDenoiseMs = 0;
    this._healthDenoiseMaxMs = 0;
    this._healthDenoiseErrors = 0;
    this._healthConcealCount = 0;
    return stats;
  }

  /** While speech is active: extend the pending-voice window with x, start (or keep advancing) the pending-speech window, and count down any active concealing cooldown. */
  update(x) {
    for (let i = 0; i < x.length; i++) this.pendingVoice.push(x[i]);
    const maxLen = Math.trunc(this.pendingVoiceMaxDuration * this.sr);
    if (this.pendingVoice.length > maxLen) this.pendingVoice.splice(0, this.pendingVoice.length - maxLen);
    // "Concealer level smoothing" EMA (this.levelSmoothingTimeConstant) -
    // counts every sample since the last actual pick, active or silent
    // alike (see refresh's own copy of this line), so getConcealer's own
    // time-based smoothing stays correct across a real pause, not just
    // between consecutive active chunks.
    this._levelEmaSamplesSinceLastPick += x.length;

    if (!this.pendingSpeechActive) {
      this.pendingSpeechActive = true; // voice just started after being idle - the fixed window begins now
      this.pendingSpeechSamples = 0;
    } else if (this.stopProcessing && !this.freshOnsetDuringFeed) {
      // Real, new voice activity while a previous feed is still in flight -
      // this deserves its own full fresh window once that feed's cleanup
      // hands off to it (see _feedMemory's finally block), not to be
      // silently folded into the window that's already mid-flight and about
      // to be discarded.
      this.freshOnsetDuringFeed = true;
      this.freshOnsetSamples = 0;
    }
    this.pendingSpeechSamples += x.length;
    if (this.freshOnsetDuringFeed) this.freshOnsetSamples += x.length;

    if (this.curConcealing) {
      this.concealingCountdown -= x.length;
      if (this.concealingCountdown <= 0) {
        this.curConcealing = false;
        this.concealingCountdown = 0;
      }
    }
  }

  /** During silence: keep extending the pending-voice window with x, keep advancing an already-started pending-speech window, but drop any in-progress concealing state. */
  refresh(x) {
    for (let i = 0; i < x.length; i++) this.pendingVoice.push(x[i]);
    const maxLen = Math.trunc(this.pendingVoiceMaxDuration * this.sr);
    if (this.pendingVoice.length > maxLen) this.pendingVoice.splice(0, this.pendingVoice.length - maxLen);
    // "Concealer level smoothing" EMA - see update()'s own copy of this
    // line for why this keeps counting through silence too.
    this._levelEmaSamplesSinceLastPick += x.length;
    // Once a pending-speech window has started, silence doesn't pause or
    // cancel it - it keeps counting toward the fixed pendingVoiceMaxDuration
    // deadline exactly like a voice-active chunk would (see updateMemory).
    if (this.pendingSpeechActive) this.pendingSpeechSamples += x.length;
    // A fresh onset (see update()) keeps counting through silence too, same
    // reasoning as pendingSpeechSamples above - once it's started, it's a
    // real window in its own right, not dependent on continuous voice.
    if (this.freshOnsetDuringFeed) this.freshOnsetSamples += x.length;
    this.curConcealing = false;
    this.concealingCountdown = 0;
    // Real silence breaks the series - the next successful pick after this
    // is "first of series" again (see this.pendingSeriesStart's own
    // constructor comment).
    this.pendingSeriesStart = true;
  }

  /**
   * Age existing memory entries' cooldowns every concealer_duration worth
   * of audio, and, once a pending-speech window (started by update(), see
   * its comment) has run for a full pendingVoiceMaxDuration, feed the
   * current pendingVoice snapshot into memory. In streaming mode this is
   * fire-and-forget (like Python's daemon background thread - the caller
   * doesn't wait for it to finish); otherwise it's awaited, matching
   * Python's synchronous (non-streaming) call to _background_task. Must be
   * called every chunk regardless of voice activity (see stream.js) - a
   * window that started on a voice-active chunk still needs to be checked
   * (and can still complete/fire) on the silent chunks that follow it.
   */
  async updateMemory(x) {
    // Debug-visualization only - kept in sync with pendingConc's own
    // unconditional per-chunk drain in stream.js's processChunk (every
    // chunk, regardless of voice activity or freezeLearning below), which is
    // why this sits before that early return rather than after it.
    for (const sel of this.activeSelections) sel.remaining -= x.length;
    this.activeSelections = this.activeSelections.filter((sel) => sel.remaining > 0);

    this.curSizeBeforeUpdateMemory += x.length;
    if (this.curSizeBeforeUpdateMemory >= this.concealerSize) {
      for (const entry of this.memory) entry.cooldown = Math.max(0, entry.cooldown - 1);
      this.curSizeBeforeUpdateMemory = 0;
    }

    if (this.freezeLearning) return;
    const maxLen = Math.trunc(this.pendingVoiceMaxDuration * this.sr);
    const pendingVoiceFull = this.pendingVoice.length >= maxLen;
    const pendingSpeechWindowComplete = this.pendingSpeechActive && this.pendingSpeechSamples >= maxLen;
    if (!this.stopProcessing && pendingVoiceFull && pendingSpeechWindowComplete) {
      this.stopProcessing = true;
      const snapshot = Float32Array.from(this.pendingVoice);
      if (this.isStream) {
        this._feedMemory(snapshot).catch((e) => console.error('[ERROR] GranSpeechMask._feedMemory failed (memory branch will retry on the next completed pending-speech window):', e));
      } else {
        await this._feedMemory(snapshot);
      }
    }
  }

  /**
   * Split y into concealer_duration-sized clips, denoise them (if enabled),
   * fade their edges, extract each clip's features from its non-denoised
   * original, keep only the clips the concealer's own VAD still calls
   * speech, and merge the result into memory (queue strategy: drop oldest
   * past memoryMaxlen).
   */
  async _feedMemory(y, voiceName = '') {
    // newVoiceSinceFeed/stopProcessing must reset even if this throws (e.g.
    // the remote denoiser worker failed to load its model) - otherwise a
    // single failure would permanently wedge memory refresh, since
    // stopProcessing is only ever cleared below. Worth guarding explicitly
    // now that the denoiser call crosses a Worker boundary (see
    // denoiser-proxy.js) and so has real, independent failure modes that
    // didn't exist when it ran in-process.
    this.feedCycleSeq += 1; // debug-visualization only - see debugSnapshot()
    this._healthFeedCycles += 1;
    try {
      const newMemory = [];
      // "FbdeDM" - de-ess BEFORE denoising, not the other way around: the
      // de-esser's own tuning (see deesser.js's header comment) was
      // validated against RAW, undenoised audio, where genuine sibilant
      // energy is still intact in the 6-18kHz range it detects on - FbDM's
      // own denoising was found to destroy almost everything above ~8kHz,
      // which silently defeats a de-esser applied after it. Only affects
      // what gets STORED/played back (`dsp`/`denoised` below) - feature
      // extraction further down still matches against the pristine `y`,
      // same as denoising already did before this was added.
      let dsp = y;
      if (this.deEss) dsp = deEss(y, this.sr);
      let denoised = dsp;
      if (this.denoise && this.denoiser) {
        this.denoiseRunning = true; // debug-visualization only - see debugSnapshot()
        const denoiseStartedAt = performance.now();
        try {
          denoised = await this.denoiser.predict(dsp);
          if (denoised.length > y.length) denoised = denoised.subarray(0, y.length);
          else if (denoised.length < y.length) {
            const padded = new Float32Array(y.length);
            padded.set(denoised);
            denoised = padded;
          }
        } catch (e) {
          this._healthDenoiseErrors += 1;
          throw e;
        } finally {
          this.denoiseRunning = false;
          const denoiseMs = performance.now() - denoiseStartedAt;
          this._healthDenoiseCalls += 1;
          this._healthDenoiseMs += denoiseMs;
          if (denoiseMs > this._healthDenoiseMaxMs) this._healthDenoiseMaxMs = denoiseMs;
        }
      }

      // Matches numpy.array_split(y, n): the first `remainder` chunks get
      // one extra sample, not just the last one.
      const n = this.nConcealerBeforeDenoise;
      const base = Math.floor(y.length / n);
      const remainder = y.length % n;
      const fadeSize = Math.max(Math.trunc(this.sr * this.fadeDuration), Math.trunc(this.sr / 100)); // min 10ms
      // "First concealer of series" clip - computed unconditionally
      // (regardless of seriesStartEnabled) so flipping that checkbox on
      // mid-session takes effect immediately against whatever's already in
      // memory, rather than only against clips fed afterward.
      const seriesStartFadeInSize = Math.max(1, Math.trunc((this.sr * SERIES_START_FADE_IN_MS) / 1000));
      const seriesStartJunctionFadeSize = Math.max(1, Math.trunc((this.sr * SERIES_START_JUNCTION_FADE_MS) / 1000));

      const candidateResults = [];
      const memVadStartedAt = performance.now(); // debug-visualization only - see debugSnapshot()
      let start = 0;
      for (let i = 0; i < n; i++) {
        const size = base + (i < remainder ? 1 : 0);
        const end = start + size;
        if (start >= end) { start = end; continue; }
        let clip = applyFade(denoised.subarray(start, end), fadeSize);
        const clipOriginal = y.subarray(start, end);
        // Features come from the original (non-denoised) segment - the live
        // query side (pendingVoice) is raw mic audio, never denoised, so
        // matching against denoised candidate features would compare across
        // two different audio domains.
        const feat = featureExtractor(clipOriginal, this.sr, { norm: true });
        // eslint-disable-next-line no-await-in-loop
        const passed = await this.vad.predict(clip);
        candidateResults.push(passed);
        this._healthCandidatesTotal += 1;
        if (passed) {
          this._healthCandidatesPassed += 1;
          // "Concealing noise" - only applied to what's actually stored, AFTER
          // the VAD decision above (which still sees the clean, unblurred
          // clip) - see concealer-noise.js.
          const stored = this.concealingNoise > 0 ? applyConcealingNoise(clip, this.sr, this.concealingNoise) : clip;

          // "First concealer of series" alternate representation of this
          // SAME clip (see series-start.js's own header for the full
          // rationale) - found/rotated against the denoised segment (what
          // actually gets played), reusing the exact seam-crossfade logic
          // described there.
          const denoisedSegment = denoised.subarray(start, end);
          const peakIdx = findMaxEnergyIndex(denoisedSegment, this.sr, { fadeSamples: seriesStartJunctionFadeSize });
          const seriesStartRotated = rotateToIndex(denoisedSegment, peakIdx, seriesStartJunctionFadeSize);
          // Dissymmetric on purpose (see this file's own SERIES_START_FADE_IN_MS
          // comment) - a fixed 10ms fade-in regardless of "Concealing
          // smoothness", but the SAME fadeSize fade-out every other clip
          // gets, so only the engineered sharp onset is protected from
          // smoothness, not the clip's natural ending.
          let seriesStartClip = applyFadeIn(seriesStartRotated, seriesStartFadeInSize);
          seriesStartClip = applyFadeOut(seriesStartClip, fadeSize);
          const seriesStartStored =
            this.concealingNoise > 0 ? applyConcealingNoise(seriesStartClip, this.sr, this.concealingNoise) : seriesStartClip;
          // Features recomputed from the SAME rotation applied to the
          // non-denoised clipOriginal (matching how `feat` above is always
          // computed from clipOriginal, not the denoised clip) - no
          // junction crossfade here (fadeSamples=0), since tapering the
          // waveform would only distort the feature vector for no benefit.
          const seriesStartClipOriginal = rotateToIndex(clipOriginal, peakIdx, 0);
          const seriesStartFeat = featureExtractor(seriesStartClipOriginal, this.sr, { norm: true });

          newMemory.push({
            clip: Float32Array.from(stored),
            feat,
            cooldown: 0,
            voiceName,
            seriesStartClip: Float32Array.from(seriesStartStored),
            seriesStartFeat,
          });
        }
        start = end;
      }
      // debug-visualization only, all three - see debugSnapshot()
      this.lastFeedCandidates = candidateResults;
      this.lastMemVadDurationMs = performance.now() - memVadStartedAt;
      this.memVadSeq += 1;

      while (this.memory.length < this.memoryMaxlen && newMemory.length > 0) {
        this.memory.push(newMemory.shift());
      }
      this.memory = this.memory.concat(newMemory);
      while (this.memory.length > this.memoryMaxlen) this.memory.shift();

      if (!this.isStream) this.pendingVoice = [];
    } finally {
      // NOT a blind reset to false/0 - this call is async (the denoiser
      // await above can easily take ~1s), and update()/refresh() keep
      // running on every chunk that whole time regardless of stopProcessing
      // (see updateMemory's own docstring - a window must be checkable even
      // mid-feed). If genuinely NEW voice activity started a fresh window
      // WHILE this feed was in flight (see update()'s freshOnsetDuringFeed
      // tracking), hand off to it with its own honestly-counted sample
      // total, rather than either (a) blindly resetting to idle, which
      // would silently discard that new window's progress entirely - it'd
      // need a brand new voice onset to ever start counting again, which is
      // exactly the "a burst 2s after the first one doesn't get picked up
      // AT ALL" bug - or (b) naively treating "pendingSpeechSamples minus
      // maxLen" as the overflow to carry forward, which double-counts: that
      // difference is just however much time this async gap itself took, a
      // NONZERO amount on every single cycle regardless of whether any new
      // voice ever happened - which re-armed a fresh fire every ~1s forever
      // even in total silence (the "constantly triggered no matter what"
      // bug). Only a real freshOnsetDuringFeed deserves to survive; mere
      // elapsed processing time on its own does not.
      if (this.freshOnsetDuringFeed) {
        this.pendingSpeechActive = true;
        this.pendingSpeechSamples = this.freshOnsetSamples;
      } else {
        this.pendingSpeechActive = false;
        this.pendingSpeechSamples = 0;
      }
      this.freshOnsetDuringFeed = false;
      this.freshOnsetSamples = 0;
      this.stopProcessing = false;
    }
  }

  /**
   * Exponential-decay weights over `count` ranks (rank 0 = closest match to
   * the live buffer, by cosine distance - see getConcealer), always summing
   * to 1 regardless of count - mixing many ranks together at once this way
   * never ends up louder overall than a single full-level clip would (each
   * rank's own clip is independently energy-matched to the live buffer
   * first, in getConcealer, then scaled down by its share here before being
   * summed in). this.rankDecay (0-1, live-tunable) is a "temperature" knob:
   * 0 collapses every bit of weight onto rank 0 alone ([1, 0, 0, ...] -
   * exactly upstream amods' own single-best-match behavior, not a separate
   * mode), 1 flattens every rank to an equal share (every eligible clip
   * plays at once, at an equal share each), values in between interpolate
   * smoothly - exp(-rank / T), renormalized to sum to 1 - between those two
   * extremes. (Reformulated from the fixed-scarcity-tier gate in the
   * SKiMEAR paper's beta_z equation into a single continuous rank-based
   * knob with base e, per the request that introduced this.)
   *
   * T is calibrated per-call (not a fixed rankDecay/(1-rankDecay)) so the
   * this.rankWeightDb-per-step decay rate (config.concealer_rank_weight_db,
   * default 36) lands on a specific rank PERCENTILE of the eligible queue
   * rather than a fixed absolute rank - see the module-level comment above
   * GATE_WINDOW_MS/this constructor's this.rankWeightDb assignment: at
   * rankDecay 0.1 the clip at the 10th-percentile rank is rankWeightDb
   * below rank 0, at rankDecay 0.9 the clip at the 90th-percentile rank is
   * rankWeightDb below rank 0 (and at rankDecay 0.5, the median-rank clip
   * is rankWeightDb down) - this holds for any eligible `count`, not just
   * the ~100-entry queue these numbers were picked against, since the
   * target rank is rankDecay * (count-1), not a hardcoded index.
   */
  _rankWeights(count) {
    const rankDecay = Math.min(Math.max(this.rankDecay, 0), 1);
    const weights = new Float64Array(count);
    if (count <= 1 || rankDecay <= 1e-9) {
      weights[0] = 1;
      return weights;
    }
    if (rankDecay >= 1 - 1e-9) {
      weights.fill(1 / count);
      return weights;
    }
    const targetRank = rankDecay * (count - 1);
    const temperature = (20 / (this.rankWeightDb * Math.LN10)) * targetRank; // dB(r) = -rankWeightDb * r / targetRank
    let sum = 0;
    for (let r = 0; r < count; r++) {
      weights[r] = Math.exp(-r / temperature);
      sum += weights[r];
    }
    for (let r = 0; r < count; r++) weights[r] /= sum;
    return weights;
  }

  /**
   * 'rank' bedStrategy's own picks builder (see getConcealer/bedStrategy) -
   * ranks every eligible entry by cosine distance (closest first) and
   * spreads weight across as many ranks as this.rankDecay calls for, via
   * _rankWeights above.
   */
  _rankWeightedPicks(eligible) {
    eligible.sort((a, b) => a.distance - b.distance); // rank 0 = closest match
    const weights = this._rankWeights(eligible.length);
    // Drop the negligible-weight tail - at spread's default of 0 (and any
    // spread small enough that only rank 0 rounds to a nonzero share),
    // this reduces to exactly one pick, same cost as the plain
    // single-best-match code path this replaced.
    return eligible.map((e, rank) => ({ idx: e.idx, weight: weights[rank] })).filter((p) => p.weight > 1e-6);
  }

  /**
   * 'bed' bedStrategy's own picks builder (see getConcealer/bedStrategy) -
   * a fundamentally different idea from 'rank' above: rather than
   * spreading weight smoothly across every rank, this always plays exactly
   * one on-hold PRIMARY pick (the closest match - same entry 'rank' mode's
   * own spread=0 would pick alone) plus a flat-weighted BED group mixed in
   * underneath it, none of which go on cooldown (see getConcealer's own
   * cooldown comment just below - only the primary ever does, in either
   * bedStrategy).
   *
   * this.bedSpread is a plain COUNT of how many of the remaining eligible
   * clips (after the primary) join the bed - always the ones closest to
   * the live buffer (eligible is already distance-sorted), clamped to
   * however many are actually available (remaining.length) rather than
   * assumed. 0 means no bed at all (collapses to exactly one pick, same
   * as 'rank' mode's own rankDecay=0); unlike the fraction this used to be
   * (removed - see this file's git history), a fixed count no longer
   * scales with the live memory queue's own size, so "15" means the same
   * absolute bed width whether memory has 20 entries or the full
   * memory_maxlen. this.bedRatio (via _primaryBedWeights below) separately
   * controls the primary-vs-bed power BALANCE, independent of how many
   * clips are actually in the bed.
   */
  _primaryBedPicks(eligible) {
    eligible.sort((a, b) => a.distance - b.distance); // rank 0 = closest match
    const primary = eligible[0];
    const remaining = eligible.slice(1);
    const bedCount = Math.min(Math.max(Math.round(this.bedSpread), 0), remaining.length);
    if (bedCount <= 0) return [{ idx: primary.idx, weight: 1 }];

    const [primaryWeight, bedWeight] = this._primaryBedWeights(this.bedRatio);
    // picks[0] is always the primary pick, even at bedRatio=1 (where
    // primaryWeight is exactly 0, see _primaryBedWeights) - it's still the
    // entry getConcealer puts on cooldown/reports as voiceName below;
    // weight 0 just means it contributes no audio to the mix, not that it
    // stops being "the" primary selection.
    const picks = [{ idx: primary.idx, weight: primaryWeight }];
    if (bedWeight > 1e-6) {
      const perClipWeight = bedWeight / bedCount;
      for (let i = 0; i < bedCount; i++) picks.push({ idx: remaining[i].idx, weight: perClipWeight });
    }
    return picks;
  }

  /**
   * 'wiener' bedStrategy's own picks builder (see getConcealer/bedStrategy) -
   * always exactly the single closest-match pick, full weight, no bed group
   * at all (same result as _primaryBedPicks would give at bedSpread=0, but
   * without depending on that field - 'wiener' encapsulates its own
   * parameters, namely blurLevel/blurKernelBins/blurPhaseRandom, applied
   * afterward in getConcealer rather than here).
   */
  _singlePrimaryPick(eligible) {
    eligible.sort((a, b) => a.distance - b.distance); // rank 0 = closest match
    return [{ idx: eligible[0].idx, weight: 1 }];
  }

  /**
   * Primary/bed power-balance crossfade for 'bed' bedStrategy (see
   * _primaryBedPicks above) - ratio 0 is a hard, exact "no bed at all"
   * ([1, 0]) and ratio 1 is the mirror "only bed" ([0, 1]), same hard-
   * endpoint treatment _rankWeights gives this.rankDecay's own 0/1 extremes
   * (see its own docstring). Between them, the balance moves as a plain
   * dB-linear crossfade (this.bedRatioDb total range, split evenly below/
   * above the ratio=0.5 equal-power midpoint) converted to power weights
   * summing to 1 - the same "dB, not a straight 0-1 linear fade" shape
   * _rankWeights/rankWeightDb already uses elsewhere in this file, just
   * applied to a plain two-way split instead of N ranks.
   */
  _primaryBedWeights(ratio) {
    const r = Math.min(Math.max(ratio, 0), 1);
    if (r <= 1e-9) return [1, 0];
    if (r >= 1 - 1e-9) return [0, 1];
    const db = (r - 0.5) * this.bedRatioDb; // bed-vs-primary POWER difference, in dB
    const powerRatio = 10 ** (db / 10); // bedPower / primaryPower
    const primaryWeight = 1 / (1 + powerRatio);
    const bedWeight = powerRatio / (1 + powerRatio);
    return [primaryWeight, bedWeight];
  }

  /**
   * Extend pendingVoice/the pending-speech window with x (updateMemory - the
   * check that can actually trigger a memory feed from that window - is now
   * the caller's job, run unconditionally every chunk; see stream.js), then,
   * if not already mid-concealment and the memory is large enough, rank
   * every eligible clip (cooldown===0 and not too close to the live buffer -
   * same eligibility as upstream) by cosine distance to the recent live
   * buffer, weight each rank via _rankWeights (see its own comment - at
   * rankDecay's 0 extreme only rank 0 gets nonzero weight, exactly upstream
   * amods' own single-best-match behavior), discard the
   * negligible-weight tail, individually energy-match each surviving pick
   * to the live buffer, scale by its own weight, and sum them together.
   * Falls back to a single random eligible-range clip (ignoring cooldown,
   * weight 1) if nothing at all passed the eligibility filter - same
   * fallback upstream had.
   *
   * Only the primary (rank 0) pick goes on cooldown afterward - see the
   * loop below for why putting every mixed-in entry on cooldown would be
   * wrong at spread > 0.
   *
   * Returns the (pre-summed) result energy-normalized to match the live
   * buffer, or null (silence) if nothing to conceal with yet. Returns
   * { audio: Float32Array|null, voiceName: string }.
   */
  async getConcealer(x) {
    this.update(x); // extends pendingVoice with x, so it's included below

    const shouldConceal = !this.curConcealing && this.memory.length >= this.minMemoryToConceal;
    if (!shouldConceal) return { audio: null, voiceName: '', seriesStart: false };

    // "First concealer of series" (see this.pendingSeriesStart's own
    // constructor comment) - true only for THIS pick, consumed right here
    // so later picks chained within the same speech run (curConcealing
    // resetting via countdown while voice stays active, see update()) go
    // back to every entry's normal clip/feat. useSeriesStart is also
    // reported back to the caller (see this function's own return below)
    // for the spectrogram's series-start marker - it's gated on
    // seriesStartEnabled too, since the marker should only call out a pick
    // where the rotation treatment actually applied, not every series
    // boundary regardless of the checkbox.
    const isSeriesStart = this.pendingSeriesStart;
    const useSeriesStart = this.seriesStartEnabled && isSeriesStart;
    this.pendingSeriesStart = false;

    this.curConcealing = true;
    this._healthConcealCount += 1;

    const decisionWinSamples = Math.trunc(this.sr * this.decisionWin);
    const pv = this.pendingVoice;
    const decisionAudio = Float32Array.from(pv.slice(Math.max(0, pv.length - decisionWinSamples)));
    const xFeat = featureExtractor(decisionAudio, this.sr, { norm: true });
    const xFeatNorm = Math.hypot(...xFeat);

    const lengthCondition = Math.max(0, this.memory.length - this.maxConcealerDistanceToBuffer);

    // Every currently-eligible entry's cosine distance (cooldown===0 and
    // not too close to the live buffer) - same eligibility rule upstream
    // used to gate a single pick, now collecting every candidate so they
    // can all be ranked and weighted, not just the closest. useSeriesStart
    // ranks against each entry's seriesStartFeat instead of its normal
    // feat - the "closest match" decision this produces is then about the
    // ROTATED waveform that getConcealer below will actually play for the
    // primary pick, not the original one.
    const eligible = [];
    for (let i = 0; i < this.memory.length; i++) {
      const entry = this.memory[i];
      if (entry.cooldown !== 0 || i >= lengthCondition) continue;
      // Falls back to the entry's normal feat/clip (below) if seriesStartFeat
      // is missing - entries loaded via 'loadMemory' from a memory snapshot
      // serialized before this feature existed (see memory-io.js) never got
      // one computed, and shouldn't crash getConcealer just because
      // seriesStartEnabled happens to be on.
      const entryFeat = useSeriesStart && entry.seriesStartFeat ? entry.seriesStartFeat : entry.feat;
      let dot = 0, clipNorm = 0;
      for (let k = 0; k < xFeat.length; k++) {
        dot += xFeat[k] * entryFeat[k];
        clipNorm += entryFeat[k] * entryFeat[k];
      }
      clipNorm = Math.sqrt(clipNorm);
      const distance = 1 - dot / (xFeatNorm * (clipNorm + 1e-10));
      eligible.push({ idx: i, distance });
    }

    let picks; // [{ idx, weight }], weights summing to 1
    if (eligible.length === 0) {
      // Nothing eligible at all - same fallback as upstream: a random index
      // from the whole lengthCondition range (ignoring cooldown), played
      // alone at full weight.
      const randomIdxRange = lengthCondition > 0 ? lengthCondition : this.memory.length;
      const bestIdx = randomIdxRange > 0 ? Math.floor(Math.random() * randomIdxRange) : 0;
      picks = [{ idx: bestIdx, weight: 1 }];
    } else {
      if (this.bedStrategy === 'bed') picks = this._primaryBedPicks(eligible);
      else if (this.bedStrategy === 'wiener') picks = this._singlePrimaryPick(eligible);
      else picks = this._rankWeightedPicks(eligible);
    }

    // Output buffer is sized to the closest/primary pick's own clip length
    // (clip lengths can differ by at most 1 sample across entries - see
    // _feedMemory's array_split-style splitting - so summing the rest into
    // this size loses at most one trailing sample off a slightly longer
    // clip, same non-issue _rankWeights' single-pick case had implicitly
    // before this was ever a loop).
    const outLen = this.memory[picks[0].idx].clip.length;
    const concealer = new Float32Array(outLen);
    // Hoisted out of the loop below - it doesn't depend on which entry is
    // being mixed in (pv/sr are the same for all of them, and chunking by
    // outLen instead of each individual chosen.clip.length is the same
    // non-issue as outLen's own comment above). Computing this per-pick
    // instead (as this used to) reruns a K-weighting filter pass over the
    // whole ~2s live buffer once per mixed-in entry - at spread near 1,
    // with dozens of eligible entries, that's dozens of redundant passes
    // over the same buffer every single concealing event, which is what
    // caused real audible lag.
    // Always just the most recent outLen (~300ms) of pendingVoice, not the
    // whole ~1800ms buffer (see levelSmoothingTimeConstant just below for
    // why a longer window was dropped entirely) - so a pick's RAW level
    // matches the speech that's actually audible RIGHT NOW rather than
    // being dragged down by quieter/silent audio from before a pause (see
    // the real-pipeline onset figures from the session that added this).
    const recentPv = pv.slice(Math.max(0, pv.length - outLen));
    const rawLiveMeanSq = liveGatedMeanSquare(recentPv, this.sr, outLen);

    // "Concealer level smoothing (s)" slider (debug.html only,
    // this.levelSmoothingTimeConstant) - an EMA of the raw level above, in
    // dB, smoothing out pick-to-pick level variance. 0 (the default) is a
    // true no-op (alpha below is forced to 1, so liveMeanSq is bit-for-bit
    // rawLiveMeanSq). This EMA only ever updates here, inside
    // getConcealer() - which stream.js only calls on voice-active chunks
    // (silence goes through refresh() instead) - so unlike the old
    // (deleted) ~1800ms chunked-average approach, a real pause never drags
    // it down: it just freezes at "the level speech was last at", which is
    // normally already close to accurate once speech resumes. The
    // trade-off: a genuine, deliberate volume change WITHIN one continuous
    // utterance (no pause in between) takes this many seconds to catch up
    // too, same as any leveler/EMA - there's no way to get pick-to-pick
    // stability without some reaction time.
    const targetDb = 10 * Math.log10(Math.max(rawLiveMeanSq, 1e-12));
    const levelEmaDt = Math.max(this._levelEmaSamplesSinceLastPick, 1) / this.sr;
    this._levelEmaSamplesSinceLastPick = 0;
    if (this._levelEmaDb === null) this._levelEmaDb = targetDb; // no reference yet - adopt this pick's own level outright
    const levelEmaAlpha = this.levelSmoothingTimeConstant > 0 ? 1 - Math.exp(-levelEmaDt / this.levelSmoothingTimeConstant) : 1;
    this._levelEmaDb += (targetDb - this._levelEmaDb) * levelEmaAlpha;
    const liveMeanSq = 10 ** (this._levelEmaDb / 10);
    let primaryVoiceName = '';
    for (let p = 0; p < picks.length; p++) {
      const { idx, weight } = picks[p];
      const chosen = this.memory[idx];
      // Only the primary (closest-match, rank 0) pick goes on cooldown -
      // putting every mixed-in entry on cooldown (as this used to) could
      // exhaust the ENTIRE eligible set in one cycle at high spread,
      // forcing the very next call into the "nothing eligible" random-
      // single-clip fallback above - which plays its one random pick at
      // full weight (1), standing out sharply against the properly-ranked,
      // much-smaller per-rank weights a real multi-way mix uses. Leaving
      // the non-primary picks free to recur is deliberate: they're each
      // only a small weighted fraction of the mix, so reuse there is far
      // less perceptible than the rank-0 pick repeating would be.
      if (p === 0) {
        chosen.cooldown = this.maxCountdownReuse;
        primaryVoiceName = chosen.voiceName;
      }
      // Only the primary pick ever gets the rotated "series start" audio
      // (see this function's own useSeriesStart comment above) - bed
      // members/other ranks always play their normal clip, unrotated. Same
      // missing-field fallback as entryFeat above, for entries loaded from
      // a pre-this-feature memory snapshot.
      const sourceClip = p === 0 && useSeriesStart && chosen.seriesStartClip ? chosen.seriesStartClip : chosen.clip;

      // Normalize energy to match the live buffer (liveMeanSq, hoisted
      // above) - K-weighted and gated (see k-weighting.js and
      // gatedMeanSquare's own comments for why), not a flat whole-signal
      // average, on both sides for consistency. Scaling by `sqrt(weight)`
      // (POWER share, not amplitude share) rather than `weight` directly is
      // what gets the summed mix close to matching a single live-level
      // clip's overall level regardless of how many ranks are being summed
      // together: the picks being mixed are distinct, unrelated clips, not
      // copies of one signal, so they add as independent (incoherent)
      // sources - summed POWER is what adds across picks, not summed
      // amplitude - and plain `weight` (no sqrt) only holds the total
      // steady under the (wrong, for real distinct clips) assumption that
      // every pick is perfectly correlated with every other. This is only
      // "close", not exact, since real clips are never perfectly
      // uncorrelated either - see the final masterCorrection pass below,
      // right after this loop, for what actually nails the master
      // concealer's overall level exactly rather than relying on this
      // being a perfect assumption.
      const clipMeanSq = gatedMeanSquare(applyKWeighting(sourceClip, this.sr), this.sr);
      const energyScale = (Math.sqrt(liveMeanSq) / Math.sqrt(clipMeanSq)) * Math.sqrt(weight);
      const n = Math.min(concealer.length, sourceClip.length);
      for (let i = 0; i < n; i++) concealer[i] += sourceClip[i] * energyScale;

      // Debug-visualization only - see activeSelections' own comment above
      // for why this tracks every still-playing selection, not just the
      // primary one. remaining starts at this entry's own clip length (how
      // long its audio will actually take to drain out of pendingConc) -
      // sourceClip.length is always equal to chosen.clip.length regardless
      // of useSeriesStart (rotation never changes a clip's length).
      this.activeSelections.push({ index: idx, remaining: sourceClip.length });
    }

    // 'wiener' bedStrategy only - spectrally blur the single primary pick's
    // summed audio (picks.length is always 1 in this mode, see
    // _singlePrimaryPick, so `concealer` here is just that one clip scaled
    // to the live buffer's level) BEFORE the masterCorrection pass below,
    // so the final returned audio's loudness still matches the live buffer
    // exactly regardless of how the blur redistributes energy.
    const wienerConcealer =
      this.bedStrategy === 'wiener' && this.blurLevel > 0
        ? spectralBlurConcealer(concealer, this.sr, this.blurLevel, this.blurKernelBins, this.blurPhaseRandom)
        : concealer;

    // Final corrective pass: measure the ACTUAL level the summed master
    // concealer came out to (same K-weighted+gated metric as every
    // per-pick match above) and rescale the whole buffer by whatever it
    // takes to put that exactly at the live buffer's own level - rather
    // than trusting the sqrt(weight) per-pick scaling above to already be
    // exactly right. It's only approximately right in practice (real
    // picked clips are never perfectly uncorrelated with each other the
    // way that scaling assumes, and gatedMeanSquare's own windowed-average
    // gating is a nonlinear operation that doesn't commute exactly with
    // summation either), so without this, spread still measurably shifted
    // the master concealer's overall level by a dB or two depending on
    // which clips happened to get picked. This removes that residual by
    // directly measuring and fixing the actual outcome instead of relying
    // on an idealized assumption about it - the master concealer's level
    // now matches the live buffer's by construction, regardless of spread,
    // exactly the same way a single full-weight pick (rank 0 alone, where
    // this correction is always ~1x already) always has.
    const masterMeanSq = gatedMeanSquare(applyKWeighting(wienerConcealer, this.sr), this.sr);
    if (masterMeanSq > 0) {
      const masterCorrection = Math.sqrt(liveMeanSq) / Math.sqrt(masterMeanSq);
      for (let i = 0; i < wienerConcealer.length; i++) wienerConcealer[i] *= masterCorrection;
    }

    const minTimeout = Math.trunc(outLen * this.concealingMinTimeoutRatio);
    const maxTimeout = Math.trunc(outLen * this.concealingMaxTimeoutRatio);
    this.concealingCountdown =
      maxTimeout > minTimeout ? minTimeout + Math.floor(Math.random() * (maxTimeout - minTimeout)) : minTimeout;

    return { audio: wienerConcealer, voiceName: primaryVoiceName, seriesStart: useSeriesStart };
  }
}
