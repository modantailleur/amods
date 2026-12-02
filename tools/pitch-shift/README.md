# pitch-shift

Offline tool that generated `docs/audios/ps_bubbles.wav` (the "PS Bubbles"
noise color). Not part of the browser app - run manually when pitch-
shifting another recorded color's source file.

## What it does

A real pitch shift: duration is preserved, only pitch changes. This is
different from the live "Match source" feature elsewhere in this project
(`stream.js`/`recorded-noise-generator.js`), which uses a cheap variable-
rate playback trick that couples pitch and speed together - fine for a
real-time effect, not what you want for a one-time offline transform.

`pitch_shift.mjs` is a thin wrapper around ffmpeg's `rubberband` filter
(librubberband - the same engine Audacity's own pitch-shift uses), run
with `pitchq=quality` (the filter's higher-cost, higher-quality mode,
rather than its default `speed`). An earlier version hand-rolled a WSOLA
time-stretcher instead (resample for pitch, then WSOLA back to the
original length) - it worked, but produced clearly audible artifacts on
percussive/transient content (exactly what "Bubbles" is). No reason to
maintain worse custom DSP once a proper library is confirmed available:
check with `dpkg -l | grep rubberband` and `ffmpeg -filters | grep
rubberband` before assuming it's there on a new machine.

## Running it

```
node pitch_shift.mjs <input.wav> <output.wav> <semitones> [--out-rate=48000]
```

Run this on the **source's own original file** - whatever sample rate/
bit depth/channel count it actually has (mono or stereo, 16/24/32-bit,
any rate) - not on an already mono/16-bit/48kHz-converted one. Converting
first bakes that lossy step in before the shift runs on top of it,
instead of exactly once, at the very end, on the final output; this
script does that one conversion itself (downmix to mono, resample to
`--out-rate`, 16-bit PCM) right after the shift. `<semitones>` can be
fractional and negative (shift down). Example used for `ps_bubbles.wav`
(10 semitones / 5 whole tones up, from the pristine Freesound download,
not the already-converted `bubbles.wav`):

```
node pitch_shift.mjs "/path/to/672393__greener_sounds__bubbles3_zoom.wav" ../../docs/audios/ps_bubbles.wav 10
```

After running: recompute the output's spectral centroid (see
`docs/js/spectral-centroid.js`'s own header) and use that - not a
theoretical prediction - when adding/updating its `recorded-noise-colors.js`
entry. Even RubberBand's shift doesn't move a transient-heavy source's
measured centroid by exactly the pure-tone-shift ratio; this project
always stores the measured value, not an assumed one.

## Quality notes

`pitchq=quality` costs noticeably more CPU/time than the default `speed`
mode - worth it for a one-time offline render. `transients=crisp` (the
filter's own default) is a good match for percussive material like
bubbles; `transients=smooth` is worth trying if a future source clip is
more tonal/sustained and crisp mode sounds too "stuttery" on it.
