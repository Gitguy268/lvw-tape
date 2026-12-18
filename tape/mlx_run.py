"""Run the LvW-Tape GRU with MLX. python mlx_run.py in.wav out.wav [tape index]  (48 kHz mono)"""
import json, sys
from pathlib import Path

import mlx.core as mx
import numpy as np


def load(d):
    d = Path(d)
    w = mx.load(str(d / "weights.safetensors"))
    return {**w, "_cfg": json.loads((d / "config.json").read_text())}


def run(w, x, c=0):
    H, la = w["_cfg"]["hidden"], w["_cfg"]["lookahead"]  # the output runs la samples behind the input
    wih, whh = w["rnn.weight_ih_l0"], w["rnn.weight_hh_l0"]
    bi, bh = w["rnn.bias_ih_l0"] + wih[:, 2 + c], w["rnn.bias_hh_l0"]
    wd, wx, wo, bo = wih[:, 0], wih[:, 1], w["out.weight"][0], w["out.bias"][0]

    @mx.compile
    def step(h, xd, xt):
        gi, gh = wd * xd + wx * xt + bi, whh @ h + bh
        r = mx.sigmoid(gi[:H] + gh[:H]); z = mx.sigmoid(gi[H:2 * H] + gh[H:2 * H])
        h = (1 - z) * mx.tanh(gi[2 * H:] + r * gh[2 * H:]) + z * h
        return h, xd + mx.sum(wo * h) + bo

    x = np.asarray(x, np.float32)
    xd = np.concatenate([np.zeros(la, np.float32), x])[:len(x)]
    h, ys = mx.zeros((H,)), []
    for d, xt in zip(mx.array(xd), mx.array(x)):
        h, y = step(h, d, xt)
        ys.append(y)
    return np.array(mx.stack(ys))


if __name__ == "__main__":
    import soundfile as sf
    x, sr = sf.read(sys.argv[1], dtype="float32", always_2d=True)
    assert sr == 48000, "resample to 48 kHz first"
    w = load(Path(__file__).parent)
    sf.write(sys.argv[2], run(w, x[:, 0], int(sys.argv[3]) if len(sys.argv) > 3 else 0), sr)
