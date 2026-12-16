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
| Kit (kit/) | Done 2026-12-16: input.wav 525 s, cal.wav, layout.json, RECORD.md, capture.sh, check_kit.py passes |
| Recording | Waiting on the user (deck, USB interface, tape types) |
| align.py | Not started |
| Models, gates, PR, HF, GitHub | Not started |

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
