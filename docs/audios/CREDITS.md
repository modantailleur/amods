# Third-party audio credits

## water_flow.wav

- **Source**: [WATRFlow_FlowingaroundRocks_dhi67540_ZH1e](https://freesound.org/people/dhi67540/sounds/826658/) by [dhi67540](https://freesound.org/people/dhi67540/) on Freesound
- **License**: [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/) (CC BY 4.0) - attribution required, modification and commercial use permitted
- **Original description**: "Water flowing around rocks in a fast flowing creek. Recorded inches away from the water's surface." Recorded on a Zoom H1n at 96kHz/32-bit float, normalized in Reaper then rendered to 48kHz/24-bit.
- **Modification made here**: trimmed to the 5s-45s range (40s) of the original ~50.6s recording, downmixed to mono, re-encoded to 16-bit PCM @ 48kHz. No other processing applied.
- **Used by**: the "Water flow" noise color, registered in `docs/js/recorded-noise-colors.js` and played back by the shared `docs/js/recorded-noise-generator.js` (15s equal-power crossfade loop - see that file's own header comment).
- **Spectral centroid**: 3597.9678237838875 Hz (magnitude-weighted, one FFT over the whole 40s clip - see `docs/js/spectral-centroid.js`'s own header for the exact definition), stored as this color's `nativeCentroidHz` in `recorded-noise-colors.js` and used as the reference the "Match source" feature (`stream.js`'s `processChunk`) pitch-shifts away from to track the live source's own centroid. Amplitude calibration doesn't change this value (a pure gain scale preserves every frequency's relative weight), so it was computed on the raw trimmed samples before calibration.

Reproduction: `ffmpeg -i <original file> -ss 5 -to 45 -ac 1 -ar 48000 -acodec pcm_s16le -map_metadata -1 water_flow.wav`, then the centroid itself (Python/numpy, `x`/`sr` from the resulting file):

```python
n2 = 1 << (len(x) - 1).bit_length()
mag = np.abs(np.fft.rfft(x, n=n2))
freqs = np.fft.rfftfreq(n2, d=1 / sr)
centroid = np.sum(freqs * mag) / np.sum(mag)
```

## fx_water.wav

- **Source**: [WATRUndwtr_Underwater Bubble Flow Loop_KOLBYR_FREE SOUNDS](https://freesound.org/people/kolbyrfx/sounds/852478/) by [KolbyRFX](https://freesound.org/people/kolbyrfx/) on Freesound
- **License**: [Creative Commons 0](https://creativecommons.org/publicdomain/zero/1.0/) (CC0) - public domain dedication, no attribution legally required (credited here anyway)
- **Original description**: "UNDERWATER BUBBLE FLOW - Loop - Water Surface, Continuous Bubble Stream, Light Rising Bubbles, Soft Surface Interaction, Loopable." Originally 96kHz/24-bit stereo with an embedded cover-art video stream.
- **Modification made here**: video/art stream and metadata dropped, downmixed to mono, re-encoded to 16-bit PCM @ 48kHz. No trim (full ~98.66s original length kept) and no other processing applied.
- **Used by**: the "FX water" noise color, registered in `docs/js/recorded-noise-colors.js` and played back by the shared `docs/js/recorded-noise-generator.js` (15s equal-power crossfade loop).
- **Spectral centroid**: 857.8702035911797 Hz (same magnitude-weighted whole-clip FFT definition as water_flow.wav above), stored as this color's `nativeCentroidHz` in `recorded-noise-colors.js`, used by "Match source" the same way as water_flow.wav's own centroid.

Reproduction: `ffmpeg -i <original file> -vn -ac 1 -ar 48000 -acodec pcm_s16le -map_metadata -1 fx_water.wav`, then the same centroid snippet as above on the resulting file's samples.

## bubbles_cathedral.wav

- **Source**: synthesized in this project, not a recording - a physical model of bubble acoustics (Minnaert resonance: `f0 = 6520 / diameter_mm`, each bubble a damped sinusoid `A0*sin(2*pi*f(t)*t)*exp(-beta*t)`, per the Sound Design Toolkit's and Cornell's published bubble-synthesis work), scattered in time as clustered "glug" bursts. Generator: `tools/bubble-synth/synth_bubbles.mjs`; reverb convolution: `tools/bubble-synth/add_ir_reverb.mjs` - see that directory's own README.md for how to reproduce or tweak this file.
- **Embedded third-party component**: the reverb baked into this file is a real convolution against **"St Nicolaes Church.wav"**, an impulse response from Aleksey Vaneev's (Voxengo) free impulse-response pack, found locally in `/home/user/Documents/post-doc/Code/lofigen/samples/impulses/` (see that folder's own `license.txt`: "Permission is granted to anyone to use these impulse files royalty-free for any purpose, including commercial usage" - redistribution of the IR file itself is restricted, but using it to process other audio, as done here, is explicitly permitted).
- **Modification made here**: 50s rendered (dry bubbles convolved with the church IR, dry/wet mixed 0.55/0.45), trimmed to the 5s-45s range (40s), mono 16-bit PCM @ 48kHz - same convention as the other two files here.
- **Used by**: the "FX Bubbles" noise color (renamed from "Bubbles" once a real recording took that name - see `bubbles.wav` below), registered in `docs/js/recorded-noise-colors.js`.
- **Spectral centroid**: 1150.185107041403 Hz (same magnitude-weighted whole-clip FFT definition as above), stored as this color's `nativeCentroidHz` in `recorded-noise-colors.js`.

## bubbles.wav

- **Source**: ["Bubbles3_Zoom.wav"](https://freesound.org/people/greener_sounds/sounds/672393/) by [Greener_Sounds](https://freesound.org/people/greener_sounds/) on Freesound
- **License**: [Creative Commons 0](https://creativecommons.org/publicdomain/zero/1.0/) (CC0) - public domain dedication, no attribution legally required (credited here anyway)
- **Modification made here**: downmixed to mono, re-encoded to 16-bit PCM @ 48kHz. No trim (full ~10.89s original length kept, it's already short) and - unlike rain.wav/water_flow.wav - **no highpass filtering**: this clip's own energy is concentrated in the 50-500Hz range (a real low-pitched "glug" character, not unwanted rumble), so cutting the low end here would have gutted the actual sound.
- **Used by**: the "Bubbles" noise color, registered in `docs/js/recorded-noise-colors.js` with a shortened 3s loop crossfade (vs. every other color's 15s) since the source clip itself is only ~11s long.
- **Spectral centroid**: 2440.9631058532837 Hz (same magnitude-weighted whole-clip FFT definition as above), stored as this color's `nativeCentroidHz` in `recorded-noise-colors.js`.

Reproduction: `ffmpeg -i <original file> -ac 1 -ar 48000 -acodec pcm_s16le -map_metadata -1 bubbles.wav`, then the same centroid snippet as above on the resulting file's samples.

## ps_bubbles.wav

- **Source**: the pristine `672393__greener_sounds__bubbles3_zoom.wav` download (see `bubbles.wav` above for its own source/license - same file, NOT the already mono/16-bit/48kHz-converted `bubbles.wav`), pitch-shifted up 10 semitones (5 whole tones) - a REAL pitch shift (duration-preserving), not the playback-rate change "Match source" uses elsewhere, which couples pitch and speed together. Shifting the pristine original rather than the already-converted file means the lossy mono-downmix/resample/bit-depth-reduction only happens once, after the shift, instead of being baked in before it. Tool: `tools/pitch-shift/pitch_shift.mjs`, which wraps ffmpeg's `rubberband` filter at `pitchq=quality` (librubberband, the same engine Audacity uses) - an earlier attempt hand-rolled a WSOLA time-stretcher instead, which produced clearly audible artifacts on this percussive source; see that directory's own README.md.
- **License**: CC0 (same as `bubbles.wav` - a pitch shift doesn't change that).
- **Used by**: the "PS Bubbles" noise color, registered in `docs/js/recorded-noise-colors.js` with the same shortened 3s loop crossfade as "Bubbles" (same source length).
- **Spectral centroid**: 3488.2175353671087 Hz (same magnitude-weighted whole-clip FFT definition as above, measured on the final shifted file - the measured value, not a theoretical pure-tone-shift prediction, is what's stored, same policy as every other file here).

Reproduction: `node tools/pitch-shift/pitch_shift.mjs "<path to 672393__greener_sounds__bubbles3_zoom.wav>" docs/audios/ps_bubbles.wav 10`, then the same centroid snippet as above on the resulting file's samples.

## rain.wav

- **Source**: ["Rain on Plastic Roof.WAV"](https://freesound.org/people/gynation/sounds/82367/) by [gynation](https://freesound.org/people/gynation/) on Freesound
- **License**: [Creative Commons Attribution-NonCommercial 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (CC BY-NC 4.0) - **non-commercial use only**, unlike every other file in this document (all CC BY or CC0, commercial use permitted). If this project is ever used commercially, this file needs replacing or separate clearance first.
- **Modification made here**: trimmed to the 2s-42s range (40s) of the original ~59.7s recording, downmixed to mono, highpass-filtered (`highpass=f=200:poles=2`, removing low-frequency rumble - the raw recording had a broadband low-end hump rather than a narrow hum, but the same "cut the low end" request applied), peak-limited (`alimiter=limit=0.95`, the raw file had inter-sample peaks above 0dBFS), re-encoded to 16-bit PCM @ 48kHz.
- **Used by**: the "Rain" noise color, registered in `docs/js/recorded-noise-colors.js`.
- **Spectral centroid**: 6925.701545305518 Hz (same magnitude-weighted whole-clip FFT definition as above, computed after the highpass filter - the filter itself changes this value, unlike amplitude calibration, so this was measured on the final processed file, not the raw one).

Reproduction: `ffmpeg -i <original file> -ss 2 -to 42 -ac 1 -ar 48000 -af "highpass=f=200:poles=2,alimiter=limit=0.95:level=disabled" -acodec pcm_s16le -map_metadata -1 rain.wav`, then the same centroid snippet as above on the resulting file's samples.

## restaurant.wav

- **Source**: ["Crowded_Restaurant_2.m4a"](https://freesound.org/people/Brentanamo/sounds/677576/) by [Brentanamo](https://freesound.org/people/Brentanamo/) on Freesound, from the pack ["Crowded_Restaurant"](https://freesound.org/people/Brentanamo/packs/37835/)
- **License**: [Creative Commons 0](https://creativecommons.org/publicdomain/zero/1.0/) (CC0) - public domain dedication, no attribution legally required (credited here anyway)
- **Original description**: "Brunch crowd at a New York Restaurant." Originally an iPhone Voice Memos recording (AAC, mono, 48kHz, ~67kbps), 1:25.25 long.
- **Modification made here**: re-encoded from AAC to 16-bit PCM @ 48kHz (already mono at that rate, so no resampling/downmixing needed). No trim, no filtering.
- **Not yet used by any noise color** - this is raw material for the granular-synthesis prototype (see `tools/granular-synth/` once promoted, or the session's own notes) rather than a registered `recorded-noise-colors.js` entry.

Reproduction: `ffmpeg -i <original file> -ac 1 -ar 48000 -acodec pcm_s16le -map_metadata -1 restaurant.wav`

## speech.wav

- **Source**: clip `LJ029-0137` from [The LJ Speech Dataset](https://keithito.com/LJ-Speech-Dataset/) (v1.1) by Keith Ito, 2017 - single-speaker English speech, read by Linda Johnson for LibriVox. The dataset's ID ranges each come from a specific public-domain book; the `LJ028`-`LJ050` range is understood to be the "Report of the President's Commission on the Assassination of President Kennedy" (1964), but the dataset's own page does not publish a per-ID book mapping, so this specific clip's exact source sentence is not independently confirmed.
- **License**: Public domain - per the dataset's own license page, "This dataset is in the public domain in the US (and most likely other countries as well)... There are no restrictions on its use," including no attribution requirement (credited here anyway). Both the underlying text and the LibriVox audio are public domain.
- **Modification made here**: re-encoded from the dataset's native 22050Hz mono 16-bit PCM to 48kHz mono 16-bit PCM (upsampled for consistency with every other file in this document). No trim, no filtering. Original clip is ~7.29s.
- **Not yet used by any noise color** - raw material for the granular-synthesis prototype, same status as `restaurant.wav` above.

Reproduction: `ffmpeg -i LJ029-0137.wav -ac 1 -ar 48000 -acodec pcm_s16le -map_metadata -1 speech.wav`
