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
   *   minDelaySeconds, maxDelaySeconds }. All plain, live-tunable
   *   properties afterward, read fresh on every process()/schedule() call.
   *   randomDelay picks which of the two is actually used (see this file's
   *   own header) - delaySeconds only matters while it's false,
   *   minDelaySeconds/maxDelaySeconds only while it's true.
   */
  constructor(sr, { decay = 0.3, randomDelay = false, delaySeconds = 0.3, minDelaySeconds = 0.3, maxDelaySeconds = 0.3 } = {}) {
    this.sr = sr;
    this.decay = decay;
    this.randomDelay = randomDelay;
    this.delaySeconds = delaySeconds;
    this.minDelaySeconds = minDelaySeconds;
    this.maxDelaySeconds = maxDelaySeconds;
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
   */
  process(block) {
    const decay = Math.min(Math.max(this.decay, 0), MAX_DECAY);
    const delaySamples = Math.min(Math.max(Math.round(this.delaySeconds * this.sr), 1), this.buf.length);
    const n = this.buf.length;
    for (let i = 0; i < block.length; i++) {
      const readPos = (this.writePos - delaySamples + n) % n;
      const out = block[i] + decay * this.buf[readPos];
      this.buf[this.writePos] = out;
      block[i] = out;
      this.writePos = (this.writePos + 1) % n;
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
  }
}
