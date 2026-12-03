// Simple feedback delay line ("echo") applied ONLY to the concealer's own
// output signal (see stream.js's processChunk) - never the noise bed or
// the original mic signal. Classic single-tap delay+feedback: each repeat
// is the PREVIOUS repeat (not just the original dry signal) scaled down by
// `decay` again, spaced `delaySeconds` apart, so repeats keep decaying
// geometrically forever rather than stopping after a single bounce.

// Upper bounds for the two live-tunable knobs below. decay is clamped
// strictly below 1 so repeats always eventually die out (a feedback gain
// of exactly 1 would sustain indefinitely, and anything astronomically
// close to it for long enough risks slowly drifting past unity through
// summed floating-point error). delaySeconds is clamped to the circular
// buffer's own fixed allocation size (see the constructor) - requesting
// more than that silently clamps rather than growing the buffer, which
// would mean reallocating/copying mid-stream.
const MAX_DECAY = 0.95;
const MAX_DELAY_SECONDS = 2;

export class ConcealerEcho {
  /**
   * @param {number} sr
   * @param {object} [opts] - { decay, delaySeconds }. Both are plain,
   *   live-tunable properties afterward (this.decay/this.delaySeconds,
   *   read fresh on every process() call) - see worker-engine.js's
   *   'setConcealerEchoDecay'/'setConcealerEchoDelay'.
   */
  constructor(sr, { decay = 0.3, delaySeconds = 0.3 } = {}) {
    this.sr = sr;
    this.decay = decay;
    this.delaySeconds = delaySeconds;
    // Sized for the worst case (MAX_DELAY_SECONDS) so changing
    // delaySeconds live never needs to resize/reallocate this - it only
    // ever changes WHERE process() reads from within it (see its own
    // readPos below), which can shift the echo pattern abruptly on a
    // change but never touches memory layout or array bounds.
    this.buf = new Float32Array(Math.ceil(sr * MAX_DELAY_SECONDS));
    this.writePos = 0;
  }

  /**
   * In-place: adds decayed, delaySeconds-spaced repeats of `block` on top
   * of itself. decay<=0 makes this a true passthrough (block left bit-
   * for-bit unchanged) - but the delay line is still fed/advanced with the
   * dry signal underneath regardless, so raising decay back up later
   * immediately starts echoing genuinely-recent audio rather than
   * replaying whatever stale buffer contents were last written while it
   * was off.
   */
  process(block) {
    const decay = Math.min(Math.max(this.decay, 0), MAX_DECAY);
    const delaySamples = Math.min(Math.max(Math.round(this.delaySeconds * this.sr), 1), this.buf.length);
    const n = this.buf.length;
    for (let i = 0; i < block.length; i++) {
      const readPos = (this.writePos - delaySamples + n) % n;
      const out = block[i] + decay * this.buf[readPos];
      this.buf[this.writePos] = out; // feed the OUTPUT back, not just the dry sample - that's what keeps repeats decaying geometrically forever instead of producing only a single bounce
      block[i] = out;
      this.writePos = (this.writePos + 1) % n;
    }
  }

  /** Silences any in-flight echo tail - see stream.js's setConcealerEnabled. */
  reset() {
    this.buf.fill(0);
    this.writePos = 0;
  }
}
