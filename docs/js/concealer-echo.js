// Decaying "echo" repeats of each individual concealer pick, applied ONLY
// to the concealer's own output signal (see stream.js's processChunk) -
// never the noise bed or the original mic signal. Each repeat is the
// PREVIOUS repeat's own gain scaled down by `decay` again (so repeats keep
// decaying geometrically until inaudible, not just a single bounce). Two
// interchangeable mechanisms, switched live via `randomDelay` (the "Random
// delay" checkbox):
//
// - randomDelay === false (default) - process(), a classic single-tap
//   feedback comb filter: one continuously-read delay tap over the whole
//   output stream, O(1) work per output sample regardless of decay or how
//   many concealer picks happen. Every repeat is spaced exactly
//   delaySeconds apart.
// - randomDelay === true - schedule(), which instead writes explicit
//   decaying copies of ONE clip directly into pendingConc at the moment
//   it's picked, each future offset drawn fresh, uniformly between
//   minDelaySeconds and maxDelaySeconds - a different random interval for
//   every repeat of every pick. This is strictly more expensive (see its
//   own comment below for why a comb filter can't do this): O(repeats x
//   clip.length) per PICK rather than O(1) per SAMPLE, and the repeat
//   count itself grows with decay (up to ~134 repeats at MAX_DECAY) - the
//   tradeoff for giving each pick its own independent, irregular echo
//   chain instead of one shared continuous delay line. Worth paying only
//   when delay is actually randomized; process() above stays the default.
//
// Both read decay/their own delay knob(s) fresh on every call - see
// worker-engine.js's 'setConcealerEchoDecay'/'setConcealerEchoRandomDelay'/
// 'setConcealerEchoDelay'/'setConcealerEchoMinDelay'/'setConcealerEchoMaxDelay'.
//
// vadGated (default on - "Only echo while voice detected" checkbox) only
// affects process() (see its own comment) - while on, process()'s echo
// stops being generated the moment the concealing-likelihood VAD stops
// being triggered, fading its existing feedback tail out over
// vadFadeSeconds (the "Echo fade duration (s)" slider, shown only while
// vadGated is on - see worker-engine.js's 'setConcealerEchoVadFadeSeconds')
// instead of leaving it to ring out at whatever (possibly much slower)
// rate `decay` alone would otherwise give it.

// Default for the vadFadeSeconds constructor option above - short enough
// to read as a clean stop rather than the comb filter's own (possibly much
// slower - decay up to MAX_DECAY) natural ring-out, long enough to avoid
// an audible click.
const DEFAULT_ECHO_VAD_FADE_SECONDS = 0.3;
// Upper bound for the "Echo fade duration (s)" slider - purely a UI ceiling
// (unlike MAX_DELAY_SECONDS below, nothing about process()'s own buffer
// sizing depends on this), picked just to keep the slider's range
// sensible since a fade this long would read as barely different from
// letting decay ring out naturally anyway.
const MAX_VAD_FADE_SECONDS = 2;

// Upper bounds for the decay knob and every delay slider (fixed, min, and
// max alike). decay is clamped strictly below 1 so repeats always
// eventually die out (a feedback gain of exactly 1 would never decay - and
// for process()'s buf specifically, could let summed floating-point error
// slowly drift past unity). MAX_DELAY_SECONDS also sizes process()'s own
// ring buffer (below) and bounds how far a single schedule() repeat can
// reach into pendingConc - schedule() also stops outright once it would
// write past pendingConc's own current length (see its own comment), so an
// unusually long chain (very high decay, both grips near
// MAX_DELAY_SECONDS) just gets truncated at that horizon rather than
// growing pendingConc or wrapping around.
const MAX_DECAY = 0.95;
const MAX_DELAY_SECONDS = 2;
// -60dB - once a repeat's own gain would drop below this, it and every
// later repeat in the chain are inaudible, so scheduling stops rather than
// computing an effectively unbounded geometric series. process() doesn't
// need this - its feedback recursion handles arbitrarily long decay tails
// at the same flat O(1)-per-sample cost regardless.
const ECHO_GAIN_FLOOR = 0.001;

export class ConcealerEcho {
  /**
   * @param {number} sr
   * @param {object} [opts] - { decay, randomDelay, delaySeconds,
   *   minDelaySeconds, maxDelaySeconds, vadGated, vadFadeSeconds }. All
   *   plain, live-tunable properties afterward, read fresh on every
   *   process()/schedule() call. randomDelay picks which of the two is
   *   actually used (see this file's own header) - delaySeconds only
   *   matters while it's false, minDelaySeconds/maxDelaySeconds only while
   *   it's true. vadGated/vadFadeSeconds only affect process() (see its
   *   own comment) - schedule() is already naturally gated, since it's
   *   only ever called at pick time, which only happens while the VAD is
   *   triggered in the first place.
   */
  constructor(sr, { decay = 0.3, randomDelay = false, delaySeconds = 0.3, minDelaySeconds = 0.3, maxDelaySeconds = 0.3, vadGated = true, vadFadeSeconds = DEFAULT_ECHO_VAD_FADE_SECONDS } = {}) {
    this.sr = sr;
    this.decay = decay;
    this.randomDelay = randomDelay;
    this.delaySeconds = delaySeconds;
    this.minDelaySeconds = minDelaySeconds;
    this.maxDelaySeconds = maxDelaySeconds;
    this.vadGated = vadGated;
    this.vadFadeSeconds = vadFadeSeconds;
    // process()'s own ring buffer - sized for the worst case
    // (MAX_DELAY_SECONDS) so changing delaySeconds live never needs to
    // resize/reallocate this - it only ever changes WHERE process() reads
    // from within it (see its own readPos below), which can shift the
    // echo pattern abruptly on a change but never touches memory layout or
    // array bounds. Always allocated (even while randomDelay is true)
    // so toggling "Random delay" off mid-session works immediately with no
    // extra setup.
    this.buf = new Float32Array(Math.ceil(sr * MAX_DELAY_SECONDS));
    this.writePos = 0;
    // vadGated's own fade-down counter (process() only) - counts down in
    // samples from a full vadFadeSeconds window to 0 across
    // however many calls it takes once gated, then stays at 0 (process()
    // short-circuits entirely once it hits 0 - see its own comment) until
    // the VAD is triggered again, at which point it's immediately
    // re-armed to the full window, ready for the next time it's needed.
    this._fadeRemaining = 0;
  }

  /**
   * randomDelay===false path. In-place: adds decayed, delaySeconds-spaced
   * repeats of `block` on top of itself, via a classic single-tap
   * feedback comb filter (the OUTPUT is fed back, not just the dry sample -
   * that's what keeps repeats decaying geometrically forever instead of
   * producing only a single bounce). decay<=0 makes this a true
   * passthrough (block left bit-for-bit unchanged) - but the delay line is
   * still fed/advanced with the dry signal underneath regardless, so
   * raising decay back up later immediately starts echoing genuinely-
   * recent audio rather than replaying whatever stale buffer contents were
   * last written while it was off. Called unconditionally every chunk
   * (see stream.js's processChunk) regardless of whether this chunk
   * actually contains a fresh pick - block is already guaranteed all-zero
   * while concealerEnabled is false, so running this on silence is
   * harmless.
   *
   * @param {boolean} active - this chunk's concealing-likelihood VAD state
   *   (stream.js's own voiceActivity/lastVoiceActivity) - only consulted
   *   while this.vadGated is true. While gated-and-inactive, the delay
   *   line's existing feedback tail is faded to silence over
   *   vadFadeSeconds, using the same raised-cosine (half-Hann) shape
   *   as audio-utils.js's applyFadeOut (zero slope at the silent end, unlike
   *   a linear ramp's sharp corner there) rather than either cut instantly
   *   or left to ring out at decay's own, possibly much slower, natural
   *   rate. Only the (already-faded) FEEDBACK keeps circulating back into
   *   the delay line meanwhile - block's own fresh dry content never does
   *   (still added to `out`/`block[i]` untouched either way, so a concealer
   *   pick already draining out of pendingConc when the VAD drops keeps
   *   playing - only ITS echo stops forming) - this is what keeps the fade
   *   actually lasting the full vadFadeSeconds instead of running
   *   dry after one lap: feeding only zeros back (an earlier version of
   *   this method did exactly that) starves the delay line of anything to
   *   read back after just delaySamples (delaySeconds, default 0.3s) of
   *   gating, well short of a long vadFadeSeconds, which read as an
   *   abrupt cut once the real content ran out under a gain curve that
   *   hadn't finished ramping down yet. The instant the fade finishes, the
   *   entire buffer is hard-zeroed in one shot (not just whatever this
   *   call's block happened to touch) so no stale pre-fade echo content is
   *   left sitting in the ring ready to resurface later, however long the
   *   gate stays shut before the VAD retriggers.
   */
  process(block, active = true) {
    const decay = Math.min(Math.max(this.decay, 0), MAX_DECAY);
    const delaySamples = Math.min(Math.max(Math.round(this.delaySeconds * this.sr), 1), this.buf.length);
    const n = this.buf.length;
    const gated = this.vadGated && !active;
    const vadFadeSeconds = Math.min(Math.max(this.vadFadeSeconds, 0.01), MAX_VAD_FADE_SECONDS);
    const fadeTotalSamples = Math.max(1, Math.round(vadFadeSeconds * this.sr));

    if (!gated) {
      this._fadeRemaining = fadeTotalSamples;
    } else if (this._fadeRemaining <= 0) {
      return; // already fully faded out - buf is already all-zero, nothing left to ring out
    }

    for (let i = 0; i < block.length; i++) {
      const readPos = (this.writePos - delaySamples + n) % n;
      let feedback = decay * this.buf[readPos];
      if (gated) {
        // Raised-cosine (half-Hann) fade-out gain, same shape/formula as
        // audio-utils.js's applyFadeOut (see this method's own JSDoc) -
        // fraction runs 1 (just gated) down to 0 (fully faded).
        const fraction = this._fadeRemaining / fadeTotalSamples;
        feedback *= 0.5 * (1 - Math.cos(Math.PI * fraction));
        this._fadeRemaining = Math.max(0, this._fadeRemaining - 1);
      }
      const out = block[i] + feedback;
      // Write only the (already-faded) feedback while gated - never
      // block[i]'s own fresh dry content - see this method's own JSDoc.
      this.buf[this.writePos] = gated ? feedback : out;
      block[i] = out;
      this.writePos = (this.writePos + 1) % n;
      if (gated && this._fadeRemaining === 0) {
        this.buf.fill(0);
      }
    }
  }

  /**
   * randomDelay===true path. Adds decaying echo copies of `clip` into
   * `pendingConc` (added on top of whatever's already there, same
   * convention as the primary dry insertion in processChunk - this is
   * called right alongside it, against the SAME buffer), each
   * `mult * decay^k` down from the dry original, spaced by a fresh
   * Uniform[minDelaySeconds, maxDelaySeconds] draw every repeat. A decay of
   * 0 or below schedules nothing (true passthrough - no echo). Unlike
   * process() above, this needs no state of its own between calls (no
   * ring buffer involved) - ConcealerStream.setConcealerEnabled already
   * zeroes pendingConc itself on disable, silencing any not-yet-played
   * scheduled repeats for free.
   */
  schedule(pendingConc, clip, mult) {
    const decay = Math.min(Math.max(this.decay, 0), MAX_DECAY);
    if (decay <= 0) return;
    const minSeconds = Math.min(Math.max(this.minDelaySeconds, 0), MAX_DELAY_SECONDS);
    const maxSeconds = Math.min(Math.max(this.maxDelaySeconds, minSeconds), MAX_DELAY_SECONDS);
    const minSamples = Math.max(1, Math.round(minSeconds * this.sr));
    const maxSamples = Math.max(minSamples, Math.round(maxSeconds * this.sr));

    let offsetSamples = 0;
    let gain = 1;
    for (;;) {
      offsetSamples += minSamples + Math.random() * (maxSamples - minSamples);
      gain *= decay;
      if (gain < ECHO_GAIN_FLOOR) break;
      const start = Math.round(offsetSamples);
      if (start >= pendingConc.length) break;
      const n = Math.min(clip.length, pendingConc.length - start);
      for (let i = 0; i < n; i++) pendingConc[start + i] += clip[i] * mult * gain;
    }
  }

  /** Silences process()'s in-flight echo tail - see stream.js's setConcealerEnabled. schedule()'s own tail needs no equivalent (see its own comment). */
  reset() {
    this.buf.fill(0);
    this.writePos = 0;
    this._fadeRemaining = 0;
  }
}
