// Binary (de)serialization for a GranSpeechMask memory array (see
// granspeechmask.js: memory is [{clip: Float32Array, feat: Float64Array,
// cooldown: number, voiceName: string}]). Used two ways: worker-engine.js's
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
// Layout (little-endian throughout):
//   int32 entryCount
//   per entry:
//     int32 clipLength, float32[clipLength] clip
//     int32 featLength,  float64[featLength]  feat
//     int32 voiceNameByteLength, utf8 bytes voiceName

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();

export function serializeMemory(memory) {
  let totalBytes = 4; // entryCount
  const nameBytes = memory.map((e) => textEncoder.encode(e.voiceName || ''));
  memory.forEach((entry, i) => {
    totalBytes += 4 + entry.clip.length * 4; // clip
    totalBytes += 4 + entry.feat.length * 8; // feat
    totalBytes += 4 + nameBytes[i].length; // voiceName
  });

  const buf = new ArrayBuffer(totalBytes);
  const view = new DataView(buf);
  let off = 0;
  view.setInt32(off, memory.length, true); off += 4;
  memory.forEach((entry, i) => {
    view.setInt32(off, entry.clip.length, true); off += 4;
    for (let k = 0; k < entry.clip.length; k++) { view.setFloat32(off, entry.clip[k], true); off += 4; }
    view.setInt32(off, entry.feat.length, true); off += 4;
    for (let k = 0; k < entry.feat.length; k++) { view.setFloat64(off, entry.feat[k], true); off += 8; }
    const nb = nameBytes[i];
    view.setInt32(off, nb.length, true); off += 4;
    new Uint8Array(buf, off, nb.length).set(nb); off += nb.length;
  });
  return buf;
}

export function deserializeMemory(buf) {
  const view = new DataView(buf);
  let off = 0;
  const count = view.getInt32(off, true); off += 4;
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
    memory.push({ clip, feat, cooldown: 0, voiceName });
  }
  return memory;
}
