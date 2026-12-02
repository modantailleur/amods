// Real pitch shift (duration-preserving) for a WAV file - unlike the
// Match-source variable-rate playback used elsewhere in this project
// (stream.js/recorded-noise-generator.js), which couples pitch and speed
// together on purpose for a cheap real-time effect, this is a proper
// offline shift: pitch changes, duration doesn't.
//
// Thin wrapper around ffmpeg's `rubberband` filter (librubberband - the
// same engine Audacity's own pitch-shift uses), run with `pitchq=quality`
// (vs. the filter's own default `speed`) for the best results ffmpeg can
// give here. An earlier version of this file hand-rolled a WSOLA time-
// stretcher instead (resample for pitch, then WSOLA back to the original
// length) - it worked, but produced clearly audible artifacts on
// percussive/transient content (the "Bubbles" source this was built for)
// that RubberBand's own transient detection avoids. No reason to maintain
// worse custom DSP once a proper library is confirmed available
// (`dpkg -l | grep rubberband` / `ffmpeg -filters | grep rubberband`).
//
// Applied directly to the SOURCE's own native format (sample rate, bit
// depth, channel count) - NOT to an already mono/16-bit/48kHz-converted
// file. Converting first would bake that lossy step in before the shift
// runs on top of it, instead of exactly once, at the very end, on the
// final output; see this directory's own README.md for the full writeup
// of why that ordering matters.
//
// Usage: node pitch_shift.mjs <input.wav> <output.wav> <semitones> [--out-rate=48000]
// Example (10 semitones / 5 whole tones up): node pitch_shift.mjs in.wav out.wav 10
import { execFileSync } from 'child_process';

const args = process.argv.slice(2).filter((a) => !a.startsWith('--'));
const outRateArg = process.argv.slice(2).find((a) => a.startsWith('--out-rate='));
const [inputPath, outputPath, semitonesArg] = args;

if (!inputPath || !outputPath || semitonesArg === undefined) {
  console.error('Usage: node pitch_shift.mjs <input.wav> <output.wav> <semitones> [--out-rate=48000]');
  process.exit(1);
}

const semitones = parseFloat(semitonesArg);
const pitchRatio = Math.pow(2, semitones / 12);
const outRate = outRateArg ? outRateArg.split('=')[1] : '48000';

execFileSync('ffmpeg', [
  '-y',
  '-i', inputPath,
  '-af', `rubberband=pitch=${pitchRatio}:pitchq=quality`,
  '-ac', '1',
  '-ar', outRate,
  '-acodec', 'pcm_s16le',
  '-map_metadata', '-1',
  outputPath,
], { stdio: 'inherit' });

console.log(`wrote ${outputPath}: shifted ${semitones} semitones (ratio ${pitchRatio.toFixed(4)}), mono @ ${outRate}Hz`);
