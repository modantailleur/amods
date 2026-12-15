# prefill-memory

Offline tool that generated `docs/data/prefilled-memory-queue.bin` - the
asset behind debug.html's "Start from pre-filled queue" checkbox (see
`docs/js/main.js`'s `PREFILLED_MEMORY_PATH`/listener and
`docs/js/worker-engine.js`'s `'loadMemory'`/`'exportMemory'` messages). Not
part of the browser app itself - run manually to regenerate the asset
(e.g. against a different corpus, or after a concealer config change).

`generate_prefill_debug_voice.mjs` (see its own header) is a sibling
script generating `docs/data/prefilled-memory-queue-debug-voice.bin`
instead - the asset behind the other checkbox right below it, "Start from
pre-filled queue (debug voice only)". Same `harness.html`, same real
Worker pipeline, but ALL entries are the one speaker (p225) heard in
`docs/audios/test.wav` itself, rather than one entry per speaker across
many.

## What it does

Runs the REAL concealer - the actual `worker-engine.js` Worker, the actual
`denoiser-worker.js` Worker, the actual VAD - inside a real Chrome tab via
Puppeteer, not a reimplementation of the algorithm. `harness.html` spins up
those two Workers exactly as `main.js` does and exposes a few functions
(`__init`, `__feedUntil`, `__exportMemory`, `__loadMemory`) that
`generate_prefill.mjs` drives from Node.

Against a VCTK-style corpus (`speaker_id/*.flac` subdirectories), it takes
the LAST utterance file per speaker directory (sorted), then feeds audio
in **continuously across speakers, with no per-speaker reset** - exactly
like switching mic input mid-session (see `main.js`'s `connectSource`
comment: the concealer has no idea its audio's origin changed). The
moment the live memory first reaches the next target count (1, then 2,
then 3, ...), it's trimmed down to strictly that many entries - every
already-locked entry kept as-is, plus exactly the newest candidate just
added, labeled with that speaker's id - before moving to the next
speaker's file. If one speaker's file alone doesn't produce a new
candidate, feeding just continues into the next speaker's file without
resetting anything, so a given final slot isn't guaranteed to map 1:1 to
one file. Stops once `MEMORY_MAXLEN` slots are filled (mirrors
`worker-engine.js`'s `concealerConfig.memory_maxlen`, currently 100) or
speakers run out, whichever comes first.

### Why a `setMemoryMaxlen` message exists in worker-engine.js

Near the end of a run, a single feed cycle's new candidates (up to 7 -
see `granspeechmask.js`'s `nConcealerBeforeDenoise`) can transiently push
the live memory count past the concealer's own `memory_maxlen`, which
would otherwise trigger its real (and correct, for the live app) oldest-
first eviction - silently dropping one of this script's own already-
locked entries before it gets a chance to read them back out. The
generator disables that eviction cap entirely for the duration of the run
(`'setMemoryMaxlen'`, value `100000`) since it already enforces the real
target count itself, every step, by exporting + trimming manually.

## Running it

```
node generate_prefill.mjs
```

Needs `puppeteer-core` (`npm install puppeteer-core` next to this script),
a local Chrome/Chromium (`CHROME_PATH` env var, defaults to
`/usr/bin/google-chrome`), `ffmpeg` on `PATH`, and `python3` (serves the
repo locally so the harness page's imports/fetches resolve the same way
debug.html's do). Point it at a different corpus with
`PREFILL_CORPUS_DIR=/path/to/speakers node generate_prefill.mjs` - each
subdirectory of that path is treated as one speaker.

It temporarily copies `harness.html` to `docs/_prefill_harness.html` and
the converted speaker wavs to `docs/_prefill_speakers/`, both removed
again when the run finishes (success or failure, via the `finally` block).

## generate_prefill_debug_voice.mjs

```
node generate_prefill_debug_voice.mjs
```

Same dependencies as above. Feeds ALL of one speaker's corpus files
(`PREFILL_DEBUG_SPEAKER_DIR`, defaults to VCTK speaker p225's directory in
the same corpus `generate_prefill.mjs` uses) continuously, unmodified
`harness.html`, real `memory_maxlen` eviction left ON (not disabled, since
there's only one speaker here - nothing to manually trim between files,
unlike the per-speaker script above). Stops the moment memory first
reaches 100, or once her files run out, whichever comes first; every
final entry gets relabeled with `PREFILL_DEBUG_SPEAKER_ID` (defaults
`p225`) purely for debug.html's memory-queue dot labels.

Identifying p225 as the female voice in `docs/audios/test.wav` was done
by ear - there is no metadata anywhere (in the corpus or in `test.wav`
itself) that derives this automatically.
