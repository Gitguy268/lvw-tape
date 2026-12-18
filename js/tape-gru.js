// LvW-Tape nonlinear part in plain JS, for an AudioWorklet (ONNX Runtime can't run inside one).
// Same maths as torch.nn.GRU (gates r, z, n) plus out = x[t - lookahead] + w·h + b. The tape one-hot is
// constant per instance, so it is folded into the input biases at construction.
export class TapeGRU {
  constructor(weights, configIndex = 0) {
    const H = (this.H = weights.hidden);
    const wih = weights.weight_ih; // (3H, 2 + nCond), row-major
    const inDim = wih.length / (3 * H);
    this.wd = new Float32Array(3 * H); // weights of the delayed sample
    this.wx = new Float32Array(3 * H);
    this.past = new Float32Array(weights.lookahead); // ring buffer of the last samples
    this.pos = 0;
    this.bi = new Float32Array(3 * H);
    for (let g = 0; g < 3 * H; g++) {
      this.wd[g] = wih[g * inDim];
      this.wx[g] = wih[g * inDim + 1];
      this.bi[g] = weights.bias_ih[g] + wih[g * inDim + 2 + configIndex];
    }
    this.whh = Float32Array.from(weights.weight_hh); // (3H, H)
    this.bh = Float32Array.from(weights.bias_hh);
    this.wo = Float32Array.from(weights.out_weight);
    this.bo = weights.out_bias[0];
    this.h = new Float32Array(H);
    this.a = new Float32Array(3 * H); // W_hh h + b_hh
  }

  reset() {
    this.h.fill(0);
    this.past.fill(0);
  }

  process(input, output) {
    const { H, wd, wx, bi, whh, bh, wo, h, a, past } = this;
    for (let t = 0; t < input.length; t++) {
      const x = input[t];
      const d = past[this.pos];
      past[this.pos] = x;
      this.pos = (this.pos + 1) % past.length;
      for (let g = 0; g < 3 * H; g++) {
        let s = bh[g];
        const row = g * H;
        for (let k = 0; k < H; k++) s += whh[row + k] * h[k];
        a[g] = s;
      }
      let y = this.bo;
      for (let k = 0; k < H; k++) {
        const r = 1 / (1 + Math.exp(-(wd[k] * d + wx[k] * x + bi[k] + a[k])));
        const z = 1 / (1 + Math.exp(-(wd[H + k] * d + wx[H + k] * x + bi[H + k] + a[H + k])));
        const n = Math.tanh(wd[2 * H + k] * d + wx[2 * H + k] * x + bi[2 * H + k] + r * a[2 * H + k]);
        h[k] = (1 - z) * n + z * h[k];
        y += wo[k] * h[k];
      }
      output[t] = d + y;
    }
  }
}
