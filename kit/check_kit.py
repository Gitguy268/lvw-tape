"""Self-check for the kit, not training data: run input.wav through a crude simulated tape
(speed offset, wow, flutter, HF loss, crosstalk, hiss, latency) and confirm the sync chirps
and the R pilot recover the time map to within a sample over the music.
python check_kit.py
"""
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, find_peaks, hilbert, sosfiltfilt

from make_kit import chirp

HERE = Path(__file__).parent
SR = 48000


def find_syncs(sig, gaps, tol=0.04):
    """Sample positions of every chirp triplet whose gaps match `gaps` (in any tape speed ±10%)."""
    c = np.abs(fftconvolve(sig, chirp()[::-1], mode="valid"))
    pk, _ = find_peaks(c, height=0.3 * c.max(), distance=int(0.1 * SR))
    want = gaps[0] / gaps[1]
    hits = []
    for i, p in enumerate(pk):
        for q in pk[i + 1:]:
            g1 = (q - p) / SR
            if g1 > gaps[0] * 1.1:
                break
            if g1 < gaps[0] * 0.9:
                continue
            r = [r for r in pk if abs((r - q) / SR - gaps[1] * g1 / gaps[0]) < 0.005]
            if r and abs(g1 / ((r[0] - q) / SR) - want) < tol * want:
                hits.append(int(p))
    return hits


def main():
    lay = json.loads((HERE / "layout.json").read_text())
    x = sf.read(HERE / "input.wav")[0]
    n = len(x)
    # Simulated tape: the playback time t maps to input time tau(t).
    t = np.arange(int(n * 1.01)) / SR
    speed = 1.004 + 0.0015 * np.sin(2 * np.pi * 0.6 * t) + 0.0004 * np.sin(2 * np.pi * 9 * t)
    tau = np.cumsum(speed) / SR
    tau = tau[tau < (n - 1) / SR]
    lat = 1.234
    y = np.stack([np.interp(tau * SR, np.arange(n), x[:, c]) for c in (0, 1)], axis=1)
    y = sosfiltfilt(butter(4, 12000, fs=SR, output="sos"), y, axis=0)
    y = y + 0.018 * y[:, ::-1]  # about -35 dB crosstalk
    y = np.concatenate([np.zeros((int(lat * SR), 2)), 0.7 * y])
    y += 10 ** (-60 / 20) * np.random.default_rng(1).standard_normal(y.shape)
    true_tau = np.concatenate([np.full(int(lat * SR), np.nan), tau])  # per output sample

    sec = {s["name"]: s for s in lay["sections"]}
    g = lay["sync_gaps"]
    (a,) = find_syncs(y[:, 0], g["sync_start"])
    (b,) = find_syncs(y[:, 0], g["sync_end"])
    marks = find_syncs(y[:, 0], g["sync_mark"])
    mark_secs = [s for s in lay["sections"] if s["name"] == "sync_mark"]
    assert len(marks) == len(mark_secs), marks

    # Pilot -> input time for every output sample, anchored on the first level mark.
    pl = lay["pilot"]
    r = sosfiltfilt(butter(4, [2900, 3400], btype="band", fs=SR, output="sos"), y[:, 1])
    est = np.unwrap(np.angle(hilbert(r))) / (2 * np.pi * pl["freq"])
    est += mark_secs[0]["start"] / SR - est[marks[0]]
    music = [s for s in lay["sections"] if s["name"] == "music"]
    tt = np.nan_to_num(true_tau, nan=-1)
    lo = np.searchsorted(tt, music[0]["start"] / SR)
    hi = np.searchsorted(tt, (music[-1]["start"] + music[-1]["length"]) / SR)
    err = (est[lo:hi] - true_tau[lo:hi]) * SR
    dev = np.abs(err - err.mean()).max()
    print(f"pilot time map over music: constant offset {err.mean():+.2f}, drift around it ±{dev:.3f} samples")
    for name, found, s in [("mark", m, ms) for m, ms in zip(marks, mark_secs)] + [("end", b, sec["sync_end"])]:
        pred = np.searchsorted(est[marks[0]:], s["start"] / SR) + marks[0]
        print(f"{name} sync at {found}, pilot predicts {pred} ({found - pred:+d})")
        assert abs(found - pred) <= 2, f"{name} sync disagrees with the pilot"
    assert dev < 1.0, "pilot does not hold sample accuracy"
    print("kit OK")


if __name__ == "__main__":
    main()
