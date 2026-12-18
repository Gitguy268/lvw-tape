# LvW-Tape progress

Goal: a neural model of the user's real cassette deck (nonlinear part per tape type and record
level, measured wow and flutter, measured hiss) as a "my deck" tape option in
~/ultra-realistic-cassette-deck. Real recordings only, no fake training data.

## Gates

- ESR ≤ 0.05 on held-out music for the nonlinear part, at each level
- weighted wow and flutter within 20 % of the real deck
- blind ABX on 10 clips: the user scores no better than 7/10
- runs in an AudioWorklet in real time

## State

| Step | State |
| --- | --- |
| Kit (kit/) | Done 2026-12-16, not needed for this model; still usable for the user's own deck |
| Data | Done 2026-12-17: real Akai reel-to-reel recordings (the user has no recordings and asked for found ones) |
| Training, test, export | Done 2026-12-17: `runs/gru32`, `exports/gru32` |
| Gate | **FAIL**: Maxell passes the error limit at every level, Scotch misses it at medium and loud |
| Blind ABX, deck app PR | Not done (ABX needs the user) |
| Publishing | Published 2026-12-18 on request: HF Lucasgitguy-co/LvW-Tape, GitHub Gitguy268/lvw-tape |

## Result 2026-12-17

Data: Magnetic Tape Recorder Dataset (Zenodo 8085482, CC BY 4.0, must be credited), tapes
MAXELL at 7.5 ips and SCOTCH at 3.75 ips. So this is an Akai reel-to-reel, not the user's deck.
Model: GRU, hidden 32, 48 kHz, 8 samples of look-ahead, one-hot tape type.

Test ESR per level (limit 0.05), 15 minutes held out per tape:

| | Maxell quiet | medium | loud | Scotch quiet | medium | loud |
| --- | --- | --- | --- | --- | --- | --- |
| No model | 0.585 | 0.760 | 0.926 | 0.659 | 0.791 | 0.925 |
| After 1 hour | 0.015 | 0.054 | 0.062 | 0.024 | 0.107 | 0.102 |
| After 2 hours | 0.017 | **0.045** | **0.042** | 0.022 | **0.077** | **0.069** |

- Wow and flutter: model/real 0.970 (Maxell) and 0.922 (Scotch), limit 0.8 to 1.2: pass.
- Hiss spectrum is 0.77 and 0.82 dB from held-out hiss.
- The 2-hour row is the second look at the test set. The change between the looks (validation
  clips spread over the whole tape, cosine learning rate) was chosen on validation data.
- The best checkpoint came about 6 training minutes into the second hour (step 4,600, validation
  0.042 / 0.051); the rest of the hour did not beat it. More minutes will not fix Scotch.
- In the first-hour model 58 % (Maxell) and 64 % (Scotch) of the remaining error was above 5 kHz.
- Exports against PyTorch, largest difference: ONNX 3e-7, fp16 2e-4, int8 2.7e-3, OpenVINO 3e-4,
  MLX 2e-7, GGUF f32 2e-7 / f16 6e-5, browser JS 2e-7.
- Real time, measured with the other jobs paused: 0.63 ms mean per stereo 128-frame block in a
  Chromium 160 AudioWorklet (offline render, at most 1 of 7,500 blocks took 3 ms or more), and
  0.60 ms mean / 0.62 ms p99 in Node: pass (limits 1.33 and 2.67 ms). `checks.json` still holds
  2.65 / 12.6 ms, taken while other training kept every core busy; `js-check.json` is the idle run.

Run again: `bash run.sh all`, or one stage: `data baseline train eval export`. Training resumes
from `runs/gru32/last.pt`; `N=name H=40 MIN=120 bash run.sh train` starts another model.

## Kit design (decided 2026-12-16)

- L = test signal (mono), R = continuous 3150 Hz pilot at −10 dB re 0 VU, from after the hiss
  section through the end sync. Pilot phase → input time for every sample (wow at 0.1 % / 1 Hz is
  about ±8 samples, too much for ESR without it). align.py must notch 3150 Hz crosstalk out of L.
- 0 VU = 1 kHz sine at −20 dBFS peak. Music levels set by the 90th percentile of 300 ms RMS.
- Sync: 3 chirps (20 ms, 300 Hz–6 kHz), gap ratio names the mark (start / level mark / end) and is
  independent of tape speed. check_kit.py finds them per chirp, then by ratio.
- check_kit.py (simulated tape, 0.4 % fast + wow + flutter): pilot map ±0.22 samples, marks ±1.
  Chirp anchor has a ~2.8-sample constant bias; align.py should finish with a fine global
  cross-correlation on music.
- Held-out: last 30 s of each 2-minute music block (two clips never used in training).
- Takes: takes/source.wav (deck on SOURCE, no tape) plus takes/typeI|typeII|typeIV.wav.

## Licences

- NAM trainer (sdatkinson/neural-amp-modeler) and NeuralAmpModelerCore: MIT (checked via GitHub API 2026-12-16).
- Music: CC0 only, see kit/ATTRIBUTION.md.

## Notes

- HOUSE-RULES.md was missing; the user pasted it on 2026-12-16 and it is saved at /Volumes/SDrive/ml-lab/prompts/HOUSE-RULES.md.
- Project venv: `source env.sh` (uv, .venv inside the project). The kit rebuilds byte-identical
  in it (sha256 1e247a9e…). Mac disk is tight: 99 GB free.
- capture.sh was not tested against a real interface (mic permission prompt blocks a background shell).
- Publishing the kit later: input.wav is 151 MB, over GitHub's 100 MB file limit, so it goes in
  an HF dataset or a release asset. make_kit.py reads the local audiocheck raw/ folder; the
  published version should fetch the 6 clips from their archive.org URLs (ATTRIBUTION.md).

## Original plan for the user's own deck (2026-12-16, replaced by the result above)

Data
- The user's takes of kit/input.wav (one per tape type) plus takes/source.wav. Music in it is CC0
  (kit/ATTRIBUTION.md); the rest is generated. The recordings are the user's own; publish them
  as CC0 with the kit (HF dataset Lucasgitguy-co/lvw-tape-kit), unless the user says no.
- Frozen test set: the last 30 s of each music block (2 clips never trained on) at all 3 levels,
  per tape type. Real tape only.
- Baseline: the deck app's current TapeChain (NR off, matching type, hiss and W&F off) run in
  Node on the same input, given one best-fit gain and delay before ESR.
- Scope: the kit records the left track only, so the model is the left track of one deck, run on
  both channels in the app. Same W&F on both channels (one capstan), independent hiss per channel.

Model
- Nonlinear: NAM-style LSTM, hidden 24, conditioned per sample on tape type (one-hot) and record
  level (dB/10), with a learned 64-tap FIR before and after (tape EQ/head bump are mostly linear).
  About 3.1k parameters. Own PyTorch code; NAM (MIT) for the ESR loss and training recipe.
  Fallback if ESR misses: NAM "lite" WaveNet (~6k params) if it still fits the worklet budget.
- Wow and flutter: speed deviation from the pilot during the music sections only (the 60 s tone is
  kept for the gate), spectrum fitted with sinusoids at the measured
  peaks (capstan, roller) plus shaped noise; one fit per tape type.
- Hiss: PSD of the hiss section per tape type minus the source-take floor, fitted to a 12-band
  shaped-noise generator.

Compute: Mac M4 CPU (small LSTM is faster on CPU than MPS). Modal not used, $0.

Gate (all must pass, per tape type)
- ESR = Σ(y−ŷ)²/Σy² ≤ 0.05 on each held-out 30 s block at −10, −3 and +3 dB, against the
  pilot-corrected recording. Loss and ESR apply the same 3150 Hz notch to target and prediction
  (pilot crosstalk R→L).
- Weighted W&F (IEC 60386 weighting, 2-sigma peak) of the model, measured with the same analyser
  on 5 renders of a 60 s 3150 Hz tone (different seeds, mean), within ±20 % of the real take's
  60 s tone.
- Blind ABX, 10 trials, 4–8 s held-out clips: the L channel of the raw (not de-wowed) take vs the
  full model (nonlinear + W&F + hiss), both mono to both ears, same 3150 Hz notch, same fades,
  loudness-matched: the user scores 7/10 or fewer.
- Real time: in Chromium on the M4, the worklet's process() for stereo 48 kHz averages < 1.33 ms
  per 128-frame block (half the 2.67 ms budget), p99 < 2.67 ms.

App: "My deck" scales the app's audio to the kit's meter reference (0 VU = −20 dBFS sine) and
adds a record-level setting from −10 to +3 dB; it drives both the gain into the model and the
level conditioning (continuous, interpolated between the 3 trained levels), with makeup gain after.

align.py requirements: notch 3150 Hz from L; detect pilot dropouts (level drop on R) and mask
them; check each level mark and the end sync against the pilot map to catch phase-unwrap slips
(a slip is ~15 samples); finish with a global sub-sample cross-correlation on music.

Exports: ONNX fp32/fp16/int8 for the model repo (int8 ESR reported), and a JSON weights file
the worklet runs in plain JS (ORT can't run inside an AudioWorklet). Each checked against
PyTorch. GGUF and MLX don't fit (not an LLM, no Mac app).

Deliver: PR on branch feat/my-deck in the cassette deck ("My deck" tape option), HF model
Lucasgitguy-co/LvW-Tape (one deck, stated), HF dataset lvw-tape-kit, GitHub Gitguy268/lvw-tape (MIT).
