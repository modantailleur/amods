// Live scrolling "Voice activity" trace for debug.html's Visualization
// panel - renders the per-chunk VAD boolean (stream.js's lastVoiceActivity,
// relayed via worker-engine.js's 'rtVad' message) as a solid-color strip
// so you can see over time whether triggering reads as continuous (one
// steady block through a whole utterance) or "accidented" (rapid on/off
// flicker within what should be one continuous utterance) - the existing
// viz-rt-vad dot only ever shows the CURRENT instant, not its recent
// history.
//
// Same scrolling technique as spectrogram.js's SpectrogramView (the
// drawImage self-copy shift - already verified working there), reused
// directly here rather than through SpectrogramView itself: a 1-bit
// on/off signal just needs one solid fill per chunk, not a per-row
// colormap column.
//
// ACTIVE_COLOR has gone through two earlier attempts:
// - A flat Tailwind green (#22c55e) - dropped because it's the exact same
//   green the "Source" level meter already uses for something unrelated
//   (see level-tracker.js/main.js's updateLevelMeters), and because plain
//   saturated green never appears anywhere in the magma colormap this
//   trace sits directly under (see spectrogram.js's magmaColorRGB/
//   COLOR_STOPS), so it read as an unrelated flat UI color dropped on top
//   of a warm black/purple/orange/yellow ramp.
// - An amber pulled from that ramp's own warm/bright end - dropped too,
//   since amber/yellow reads as an "on hold" status color in most UI
//   conventions, the wrong association for "voice detected".
// Settled on a light neutral gray instead - no hue at all, so it can't
// collide with anything else's meaning (Source's green, Concealer's blue,
// spectrogram.js's cyan onset marker, or any status-color convention).
// Light enough against INACTIVE_COLOR's own dark gray to read clearly as
// "lit up" vs "dim" at a glance, the same on/off logic a single-hue LED
// VU meter uses.
const ACTIVE_COLOR = '#d1d5db';
const INACTIVE_COLOR = '#1f2937';

export class VadTraceView {
  constructor(canvas, columnWidth = 1) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.width = canvas.width;
    this.height = canvas.height;
    this.columnWidth = columnWidth;
    this._shiftAccumulator = 0;
    this.clear();
  }

  /** Same technique/meaning as SpectrogramView.setTimeScale - keeps this trace's timebase identical to the spectrograms sharing its row group. */
  setTimeScale(columnsPerSecond, targetSeconds) {
    this.columnWidth = this.width / (targetSeconds * columnsPerSecond);
  }

  clear() {
    this.ctx.fillStyle = INACTIVE_COLOR;
    this.ctx.fillRect(0, 0, this.width, this.height);
    this._shiftAccumulator = 0;
  }

  /** Push one chunk's VAD boolean - call once per chunk, same cadence as SpectrogramView.pushColumn. */
  pushValue(active) {
    this._shiftAccumulator += this.columnWidth;
    const shiftPx = Math.min(this.width, Math.max(1, Math.round(this._shiftAccumulator)));
    this._shiftAccumulator -= shiftPx;

    if (shiftPx < this.width) {
      this.ctx.drawImage(this.canvas, shiftPx, 0, this.width - shiftPx, this.height, 0, 0, this.width - shiftPx, this.height);
    } else {
      this.ctx.fillStyle = INACTIVE_COLOR;
      this.ctx.fillRect(0, 0, this.width, this.height);
    }

    this.ctx.fillStyle = active ? ACTIVE_COLOR : INACTIVE_COLOR;
    this.ctx.fillRect(this.width - shiftPx, 0, shiftPx, this.height);
  }
}
