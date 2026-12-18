<div align="center">

# LvW-Tape

A tiny neural model of a real Akai reel-to-reel tape recorder, small enough for a browser AudioWorklet.

[Model](https://huggingface.co/Lucasgitguy-co/LvW-Tape) · [Results](#results) · [Use it](#use-it) · [Train it](#train-it) · [Limits](#limits)

![licence](https://img.shields.io/badge/code-MIT-blue) ![weights](https://img.shields.io/badge/weights-CC%20BY%204.0-lightgrey) ![params](https://img.shields.io/badge/params-3.7k-purple) ![ci](https://github.com/Gitguy268/lvw-tape/actions/workflows/ci.yml/badge.svg)

</div>

A 3,681-parameter GRU that makes audio sound as if it went through a real Akai reel-to-reel tape recorder: the nonlinear part (saturation, tape EQ, head bump) is the network, and the measured wow, flutter and hiss of the same machine come with it as a delay curve and a noise filter. It runs at 48 kHz in a browser AudioWorklet in plain JavaScript, about a quarter of the real-time budget.

It models one Akai deck with two tapes, MAXELL at 7.5 ips and SCOTCH at 3.75 ips, from the public [Magnetic Tape Recorder Dataset](https://doi.org/10.5281/zenodo.8085482) (Mikkonen, Wright, Moliner and Välimäki, CC BY 4.0). It is not a cassette deck and not a model of any deck of mine.

## Results

It failed its release gate. I set the gate before training: error-to-signal ratio (ESR) at most 0.05 on held-out music at every record level, wow and flutter within 20% of the real machine, a blind ABX test I can't pass better than 7 out of 10, and real time in an AudioWorklet.

Test ESR, 15 minutes of held-out music per tape (lower is better, limit 0.05):

| | Maxell quiet | medium | loud | Scotch quiet | medium | loud |
|---|---|---|---|---|---|---|
| no model (input as output) | 0.585 | 0.760 | 0.926 | 0.659 | 0.791 | 0.925 |
| after 1 hour of training | 0.015 | 0.054 | 0.062 | 0.024 | 0.107 | 0.102 |
| after 2 hours (this model) | 0.017 | 0.045 | 0.042 | 0.022 | 0.077 | 0.069 |

| Check | Result | Limit | |
|---|---|---|---|
| ESR, Maxell | 0.017 / 0.045 / 0.042 | 0.05 | pass |
| ESR, Scotch | 0.022 / 0.077 / 0.069 | 0.05 | fail at medium and loud |
| wow and flutter, model / real | 0.970 Maxell, 0.922 Scotch | 0.8 to 1.2 | pass |
| hiss spectrum, distance from held-out hiss | 0.77 dB, 0.82 dB | | |
| real time, stereo 128-frame block | 0.63 ms mean in a Chromium 160 AudioWorklet | 1.33 ms mean, 2.67 ms p99 | pass |
| blind ABX | not done yet | 7/10 | |

The 2-hour row is the second look at the test set. What changed between the looks (validation clips spread over the whole tape, a cosine learning rate) was chosen on validation data, but the second number is still not a first look. Validation stopped improving about 6 minutes into the second hour, so more training of this size won't fix Scotch. Most of the remaining error is treble: above 5 kHz sits 58% of it on Maxell and 64% on Scotch (measured on the 1-hour model).

## Files

| File | What |
|---|---|
| `lvw-tape.onnx`, `lvw-tape-fp16.onnx`, `lvw-tape-int8.onnx` | the GRU, inputs `feats` (1, T, 4) and `h0` (1, 1, 32), outputs `y` (1, T, 1) and `hn` |
| `lvw-tape.json` + `tape-gru.js` | weights plus wow/flutter and hiss per tape, and the plain-JS GRU for an AudioWorklet |
| `model.safetensors` | PyTorch weights (`tape/model.py`, hidden 32) |
| `openvino/fp32`, `openvino/fp16` | OpenVINO IR |
| `mlx/` | MLX weights and `mlx_run.py` |
| `lvw-tape-f32.gguf`, `lvw-tape-f16.gguf` | GGUF weights container (no llama.cpp runtime for a GRU; read it with the `gguf` package) |
| `ref/` | one second of input and PyTorch output per tape, to check a port |
| `checks.json`, `js-check.json` | every format against PyTorch, and the browser timing |

Largest difference from PyTorch on the reference audio: ONNX 3e-7, fp16 2e-4, int8 2.7e-3, OpenVINO 3e-4, MLX 2e-7, GGUF f32 2e-7 and f16 6e-5, JavaScript 2e-7. `checks.json` also holds a slower timing (2.65 ms) taken while other training kept every core busy; `js-check.json` is the idle run.

## Use it

Input is mono float32 audio at 48 kHz. The model looks 8 samples ahead, so its output lines up with the input delayed by 8 samples.

```python
import numpy as np, onnxruntime as ort

s = ort.InferenceSession("lvw-tape.onnx")
tape = [0, 1]                       # [1, 0] = MAXELL_7.5, [0, 1] = SCOTCH_3.75
xd = np.r_[np.zeros(8, np.float32), x[:-8]]
feats = np.column_stack([xd, x, np.tile(tape, (len(x), 1))]).astype(np.float32)[None]
y, h = s.run(None, {"feats": feats, "h0": np.zeros((1, 1, 32), np.float32)})
```

In a browser, inside an AudioWorklet (ONNX Runtime can't run there):

```js
import { TapeGRU } from "./tape-gru.js";
const g = new TapeGRU(weights.gru, 1);   // weights = lvw-tape.json; 0 = MAXELL_7.5, 1 = SCOTCH_3.75
g.process(inputBlock, outputBlock);      // Float32Array blocks; one instance per channel
```

Wow and flutter: `tapes[name].wow_flutter_delay_s_at_100hz` is a looping delay curve in seconds, one value every 10 ms (16,384 values). Drive a fractional delay line with it, the same curve on both channels. Hiss: filter unit-variance white noise with `tapes[name].hiss_fir` (511 taps) and add it, independent noise per channel. The network output has no hiss or wow of its own.

## Train it

```sh
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
bash run.sh all     # or one stage: data, baseline, train, eval, export
```

`data` downloads the dataset from Zenodo (checksum checked) and aligns every recording to its source sample by sample. `train` runs for `MIN=120` minutes on the CPU and resumes from `runs/gru32/last.pt`; `N=name H=40 bash run.sh train` starts another size. `export` writes every format to `exports/gru32` and checks each against PyTorch. The files are published on [Hugging Face](https://huggingface.co/Lucasgitguy-co/LvW-Tape), not in git.

`kit/` is a recording kit for modelling your own cassette deck: a test signal with a pilot tone and sync chirps, and `RECORD.md` says how to record it. This model does not use it. `input.wav` (151 MB) is not in git, and `make_kit.py` reads its six CC0 music clips from a local folder; their sources are in `kit/ATTRIBUTION.md`.

## Limits

- One machine, two tapes. Other decks, tape types, speeds and record levels are not covered.
- Scotch misses the error limit at medium and loud levels, and the treble is where it misses.
- Nobody has listened to it blind yet. The ABX test is the one that says whether it sounds right.

## Licence

Code: MIT. Weights: CC BY 4.0, because they are trained on the Magnetic Tape Recorder Dataset by Otto Mikkonen, Alec Wright, Eloi Moliner and Vesa Välimäki (Zenodo, 2023, https://doi.org/10.5281/zenodo.8085482, CC BY 4.0). If you use the model, credit them as well. This project is not affiliated with them or with Akai.
