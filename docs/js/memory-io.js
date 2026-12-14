// Binary (de)serialization for a GranSpeechMask memory array (see
// granspeechmask.js: memory is [{clip: Float32Array, feat: Float64Array,
// cooldown: number, voiceName: string, seriesStartClip?: Float32Array,
// seriesStartFeat?: Float64Array}]). Used two ways: worker-engine.js's
// 'exportMemory'/'loadMemory' messages round-trip a live memory through
// this format, and that's also exactly the format of the static
// "pre-filled queue" asset debug.html can load (see docs/data/ and
// debug.html's "Start from pre-filled queue" control) - same code either
// way, so there's no separate format to keep in sync.
//
// cooldown is NOT stored - a pre-filled/reloaded entry should always start
// immediately eligible for selection, same as freshly-fed memory starts at
// cooldown 0 in _feedMemory.
//
// FORMAT_MAGIC distinguishes this V2 layout (which also carries each
// entry's seriesStartClip/seriesStartFeat, added once granspeechmask.js
// started computing those in _feedMemory) from the older V1 layout, which
// had no magic number at all - entryCount was always the very first int32.
// FORMAT_MAGIC is chosen far outside any plausible entryCount, so reading
// an old V1 file with this code still works: the first int32 simply isn't
// FORMAT_MAGIC, so it's read as V1's entryCount instead, and every entry
// comes back with seriesStartClip/seriesStartFeat left undefined - exactly
// the shape getConcealer already falls back to normal clip/feat for.
//
// Layout (little-endian throughout):
//   int32 FORMAT_MAGIC
//   int32 entryCount
//   per entry:
//     int32 clipLength, float32[clipLength] clip
//     int32 featLength,  float64[featLength]  feat
//     int32 voiceNameByteLength, utf8 bytes voiceName
//     int32 hasSeriesStart (0 or 1)
//     if hasSeriesStart:
//       int32 seriesStartClipLength, float32[seriesStartClipLength] seriesStartClip
//       int32 seriesStartFeatLength,  float64[seriesStartFeatLength]  seriesStartFeat

const FORMAT_MAGIC = 0x4d454d32; // ascii 'MEM2' - see header comment above

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();

export function serializeMemory(memory) {
  let totalBytes = 8; // FORMAT_MAGIC + entryCount
  const nameBytes = memory.map((e) => textEncoder.encode(e.voiceName || ''));
  memory.forEach((entry, i) => {
    totalBytes += 4 + entry.clip.length * 4; // clip
    totalBytes += 4 + entry.feat.length * 8; // feat
    totalBytes += 4 + nameBytes[i].length; // voiceName
    totalBytes += 4; // hasSeriesStart
    if (entry.seriesStartClip && entry.seriesStartFeat) {
      totalBytes += 4 + entry.seriesStartClip.length * 4;
      totalBytes += 4 + entry.seriesStartFeat.length * 8;
    }
  });

  const buf = new ArrayBuffer(totalBytes);
  const view = new DataView(buf);
  let off = 0;
  view.setInt32(off, FORMAT_MAGIC, true); off += 4;
  view.setInt32(off, memory.length, true); off += 4;
  memory.forEach((entry, i) => {
    view.setInt32(off, entry.clip.length, true); off += 4;
    for (let k = 0; k < entry.clip.length; k++) { view.setFloat32(off, entry.clip[k], true); off += 4; }
    view.setInt32(off, entry.feat.length, true); off += 4;
    for (let k = 0; k < entry.feat.length; k++) { view.setFloat64(off, entry.feat[k], true); off += 8; }
    const nb = nameBytes[i];
    view.setInt32(off, nb.length, true); off += 4;
    new Uint8Array(buf, off, nb.length).set(nb); off += nb.length;
    const hasSeriesStart = Boolean(entry.seriesStartClip && entry.seriesStartFeat);
    view.setInt32(off, hasSeriesStart ? 1 : 0, true); off += 4;
    if (hasSeriesStart) {
      view.setInt32(off, entry.seriesStartClip.length, true); off += 4;
      for (let k = 0; k < entry.seriesStartClip.length; k++) { view.setFloat32(off, entry.seriesStartClip[k], true); off += 4; }
      view.setInt32(off, entry.seriesStartFeat.length, true); off += 4;
      for (let k = 0; k < entry.seriesStartFeat.length; k++) { view.setFloat64(off, entry.seriesStartFeat[k], true); off += 8; }
    }
  });
  return buf;
}

export function deserializeMemory(buf) {
  const view = new DataView(buf);
  let off = 0;
  let first = view.getInt32(off, true); off += 4;
  const isV2 = first === FORMAT_MAGIC;
  const count = isV2 ? (() => { const c = view.getInt32(off, true); off += 4; return c; })() : first;
  const memory = [];
  for (let i = 0; i < count; i++) {
    const clipLen = view.getInt32(off, true); off += 4;
    const clip = new Float32Array(clipLen);
    for (let k = 0; k < clipLen; k++) { clip[k] = view.getFloat32(off, true); off += 4; }
    const featLen = view.getInt32(off, true); off += 4;
    const feat = new Float64Array(featLen);
    for (let k = 0; k < featLen; k++) { feat[k] = view.getFloat64(off, true); off += 8; }
    const nameLen = view.getInt32(off, true); off += 4;
    const voiceName = textDecoder.decode(new Uint8Array(buf, off, nameLen)); off += nameLen;
    const entry = { clip, feat, cooldown: 0, voiceName };
    if (isV2) {
      const hasSeriesStart = view.getInt32(off, true); off += 4;
      if (hasSeriesStart) {
        const ssClipLen = view.getInt32(off, true); off += 4;
        const seriesStartClip = new Float32Array(ssClipLen);
        for (let k = 0; k < ssClipLen; k++) { seriesStartClip[k] = view.getFloat32(off, true); off += 4; }
        const ssFeatLen = view.getInt32(off, true); off += 4;
        const seriesStartFeat = new Float64Array(ssFeatLen);
        for (let k = 0; k < ssFeatLen; k++) { seriesStartFeat[k] = view.getFloat64(off, true); off += 8; }
        entry.seriesStartClip = seriesStartClip;
        entry.seriesStartFeat = seriesStartFeat;
      }
    }
    memory.push(entry);
  }
  return memory;
}
