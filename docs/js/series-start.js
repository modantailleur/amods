// "First concealer of a series" support (see granspeechmask.js's
// pendingSeriesStart/seriesStartEnabled) - rotates a clip so its point of
// maximum short-time energy sits at sample 0. The motivation: when
// concealing a fresh burst of real speech, the concealer's own clip
// normally has to ramp up from its natural (quiet) onset, during which a
// few words of the real speech can still be heard poking through before
// the concealer's energy catches up - putting the clip's loudest moment
// at sample 0 instead makes the very first concealed instant already as
// loud as the clip gets, closing that gap.
import { applyFadeIn, applyFadeOut } from './audio-utils.js';

// Short-time energy window used to find the peak - same ballpark as
// GATE_WINDOW_MS elsewhere in this app, so a single noisy sample can't by
// itself look like "the" peak.
const ENERGY_WINDOW_MS = 20;

/**
 * Sample index of x's actual energy peak - found in two steps so a single
 * noisy spike can't by itself dictate the result: first locate the
 * `windowMs`-wide WINDOW with the highest total energy (robust, since that
 * requires sustained energy across the whole window, not just one sample),
 * then return the index of the single loudest sample WITHIN that window
 * (precise - returning the window's own start index instead, as an
 * earlier version of this function did, would put the rotation point up
 * to a whole windowMs early, not at the real peak). Clamped to
 * [fadeSamples, x.length - fadeSamples] throughout so a caller can always
 * fit a fadeSamples-wide crossfade on both sides of the rotation point
 * returned here (see rotateToIndex below) - picking a peak right at
 * either edge would leave no room for it. Falls back to the midpoint if x
 * is too short for a real windowed search at all.
 */
export function findMaxEnergyIndex(x, sr, { windowMs = ENERGY_WINDOW_MS, fadeSamples = 0 } = {}) {
  const n = x.length;
  const windowSamples = Math.max(1, Math.round((windowMs / 1000) * sr));
  const lo = Math.min(fadeSamples, Math.max(0, n - windowSamples));
  const hi = n - windowSamples - fadeSamples;
  if (hi <= lo) return Math.trunc(n / 2);

  const prefix = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) prefix[i + 1] = prefix[i] + x[i] * x[i];

  let bestWindowStart = lo;
  let bestEnergy = -Infinity;
  for (let i = lo; i <= hi; i++) {
    const energy = prefix[i + windowSamples] - prefix[i];
    if (energy > bestEnergy) {
      bestEnergy = energy;
      bestWindowStart = i;
    }
  }

  let peakIdx = bestWindowStart;
  let peakVal = -Infinity;
  for (let i = bestWindowStart; i < bestWindowStart + windowSamples; i++) {
    const val = x[i] * x[i];
    if (val > peakVal) {
      peakVal = val;
      peakIdx = i;
    }
  }
  return Math.min(Math.max(peakIdx, fadeSamples), n - fadeSamples);
}

/**
 * Circularly rotates x left by k samples (x[k] becomes the first sample,
 * x[k-1] becomes the last) - e.g. for a 300ms clip and k=250ms, the result
 * is the last 50ms followed by the original first 250ms. This creates
 * exactly one internal discontinuity, at the seam where the original last
 * sample now sits right before the original first sample (they were never
 * really adjacent) - with fadeSamples > 0, that seam is smoothed by fading
 * the tail piece's end out and the head piece's start in (fadeSamples/2
 * each, the same raised-cosine shape audio-utils.js already uses for every
 * other fade in this app) rather than a true overlap-add crossfade, since
 * there's no second copy of the signal here to actually overlap with.
 * fadeSamples = 0 (e.g. when recomputing features, where tapering the
 * waveform would just distort them for no benefit) skips that and returns
 * a plain rotation.
 */
export function rotateToIndex(x, k, fadeSamples = 0) {
  const n = x.length;
  if (n === 0) return Float32Array.from(x);
  k = ((Math.trunc(k) % n) + n) % n;
  if (k === 0) return Float32Array.from(x);

  let tail = x.subarray(k); // was the end of x, becomes the front
  let head = x.subarray(0, k); // was the start of x, becomes the back
  if (fadeSamples > 0) {
    const half = Math.max(1, Math.trunc(fadeSamples / 2));
    tail = applyFadeOut(tail, half);
    head = applyFadeIn(head, half);
  }

  const rotated = new Float32Array(n);
  rotated.set(tail, 0);
  rotated.set(head, tail.length);
  return rotated;
}
