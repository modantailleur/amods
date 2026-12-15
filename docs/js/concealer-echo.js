// Decaying "echo" repeats of each individual concealer pick, applied ONLY
// to the concealer's own output signal (see stream.js's processChunk) -
// never the noise bed or the original mic signal. Each repeat is the
// PREVIOUS repeat's own gain scaled down by `decay` again (so repeats keep
// decaying geometrically until inaudible, not just a single bounce), but
// unlike a classic fixed-delay feedback comb filter, the SPACING between
// consecutive repeats is drawn fresh each time, uniformly between
// minDelaySeconds and maxDelaySeconds - a different random interval for
// every repeat of every pick, not one fixed interval shared by the whole
// continuous signal.
//
// This is why schedule() below works directly against pendingConc (adding
// future-offset decaying copies of ONE clip at the moment it's picked)
// rather than the previous design's per-sample feedback delay line over
// the whole continuous output: a feedback comb filter has exactly one
// global delay tap, continuously re-read off one shared buffer - there's
// no way to redraw "the next interval" per individual pick without the
// read position jumping discontinuously into unrelated, already-written
// content every time the delay changes. Scheduling into pendingConc per
// pick instead gives each pick its own independent, irregular echo chain,
// at the one-time cost of this class no longer needing any state of its
// own between calls (no internal buffer, no reset() - see
// ConcealerStream.setConcealerEnabled, which already zeroes pendingConc
// itself on disable, silencing any not-yet-played scheduled repeats for
// free).

// Upper bound for both the decay knob and the min/max delay sliders. decay
// is clamped strictly below 1 so repeats always eventually die out (a
// feedback gain of exactly 1 would never decay). MAX_DELAY_SECONDS bounds
// how far a single repeat can reach into pendingConc - schedule() also
// stops outright once it would write past pendingConc's own current length
// (see its own comment), so an unusually long chain (very high decay, both
// grips near MAX_DELAY_SECONDS) just gets truncated at that horizon rather
// than growing pendingConc or wrapping around.
const MAX_DECAY = 0.95;
const MAX_DELAY_SECONDS = 2;
// -60dB - once a repeat's own gain would drop below this, it and every
// later repeat in the chain are inaudible, so scheduling stops rather than
// computing an effectively unbounded geometric series.
const ECHO_GAIN_FLOOR = 0.001;

export class ConcealerEcho {
  /**
   * @param {number} sr
   * @param {object} [opts] - { decay, minDelaySeconds, maxDelaySeconds }.
   *   All three are plain, live-tunable properties afterward (read fresh on
   *   every schedule() call) - see worker-engine.js's
   *   'setConcealerEchoDecay'/'setConcealerEchoMinDelay'/
   *   'setConcealerEchoMaxDelay'. minDelaySeconds === maxDelaySeconds (the
   *   default) means every repeat is spaced identically - exactly the
   *   previous fixed-interval behavior, just computed by this same code
   *   path instead of a separate one.
   */
  constructor(sr, { decay = 0.3, minDelaySeconds = 0.3, maxDelaySeconds = 0.3 } = {}) {
    this.sr = sr;
    this.decay = decay;
    this.minDelaySeconds = minDelaySeconds;
    this.maxDelaySeconds = maxDelaySeconds;
  }

  /**
   * Adds decaying echo copies of `clip` into `pendingConc` (added on top of
   * whatever's already there, same convention as the primary dry insertion
   * in processChunk - this is called right alongside it, against the SAME
   * buffer), each `mult * decay^k` down from the dry original, spaced by a
   * fresh Uniform[minDelaySeconds, maxDelaySeconds] draw every repeat. A
   * decay of 0 or below schedules nothing (true passthrough - no echo).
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
}
