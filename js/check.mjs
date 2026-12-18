// node check.mjs <export dir>: compare with the PyTorch reference and time 128-frame stereo blocks.
import { readFileSync, writeFileSync } from 'node:fs';
import { TapeGRU } from './tape-gru.js';

const dir = process.argv[2];
const w = JSON.parse(readFileSync(`${dir}/lvw-tape.json`, 'utf8'));
const f32 = (p) => { const b = readFileSync(p); return new Float32Array(b.buffer, b.byteOffset, b.length / 4); };
const result = { configs: {} };
w.configs.forEach((name, c) => {
  const x = f32(`${dir}/ref/${name}.in.f32`), ref = f32(`${dir}/ref/${name}.out.f32`);
  const g = new TapeGRU(w.gru, c), y = new Float32Array(x.length);
  for (let s = 0; s < x.length; s += 128) g.process(x.subarray(s, s + 128), y.subarray(s, s + 128));
  let e = 0, p = 0, m = 0;
  for (let i = 0; i < x.length; i++) { const d = y[i] - ref[i]; e += d * d; p += ref[i] * ref[i]; m = Math.max(m, Math.abs(d)); }
  result.configs[name] = { max_abs_diff: m, esr_vs_torch: e / p };
});
// Real time: two channels, 128-frame blocks at 48 kHz (2.667 ms budget each).
const L = new TapeGRU(w.gru, 0), R = new TapeGRU(w.gru, 0);
const inp = new Float32Array(128), out = new Float32Array(128), times = [];
for (let b = 0; b < 48000 * 20 / 128; b++) {
  for (let i = 0; i < 128; i++) inp[i] = 0.3 * Math.sin((b * 128 + i) * 0.05);
  const t0 = performance.now();
  L.process(inp, out); R.process(inp, out);
  times.push(performance.now() - t0);
}
const warm = times.slice(200).sort((a, b) => a - b);
result.realtime = {
  engine: `node ${process.version} (V8), not an AudioWorklet`,
  hidden: w.gru.hidden,
  mean_ms_per_stereo_block: warm.reduce((a, b) => a + b, 0) / warm.length,
  p99_ms: warm[Math.floor(warm.length * 0.99)],
  budget_ms: 128 / 48,
};
console.log(JSON.stringify(result, null, 1));
writeFileSync(`${dir}/js-check.json`, JSON.stringify(result, null, 1));
