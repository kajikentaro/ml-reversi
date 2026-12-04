// TFLite モデル (default_model.tslite) と同じ推論を素の JS で行う。
// 構成: [2,8,8] -> flatten(128) -> Dense128 relu x4 -> Dense96 relu -> Dense64 -> reshape[8,8] -> 行ごとの softmax
import model from "./model.json";

type Layer = { out: number; inp: number; w: Float32Array; b: Float32Array };

function decode(b64: string): Float32Array {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

const layers: Layer[] = model.layers.map((l) => ({
  out: l.shape[0],
  inp: l.shape[1],
  w: decode(l.w), // TFLite FULLY_CONNECTED: [out, in]
  b: decode(l.b),
}));

export function infer(input: Float32Array /* 128 = player(64) + audience(64) */): number[][] {
  let x = input;
  layers.forEach((l, idx) => {
    const y = new Float32Array(l.out);
    for (let o = 0; o < l.out; o++) {
      let s = l.b[o];
      const base = o * l.inp;
      for (let i = 0; i < l.inp; i++) s += l.w[base + i] * x[i];
      y[o] = idx < layers.length - 1 ? Math.max(0, s) : s;
    }
    x = y;
  });
  const out: number[][] = [];
  for (let r = 0; r < 8; r++) {
    const row = Array.from(x.slice(r * 8, r * 8 + 8));
    const m = Math.max(...row);
    const e = row.map((v) => Math.exp(v - m));
    const sum = e.reduce((a, b) => a + b, 0);
    out.push(e.map((v) => v / sum));
  }
  return out;
}
