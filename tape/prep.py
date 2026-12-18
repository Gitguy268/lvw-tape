"""Align every Akai pair (pulse track) and save 48 kHz float32 arrays for training.

data/prep/<config>/<split>/{x,y,valid,delay}.npy   one long array per split (files joined)
data/prep/<config>/hiss.npy                         the tape's own noise (Silence subset), 48 kHz
python -m tape.prep [--root data/akai]
"""
import argparse, glob, json, os
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .align import OUT_SR, align

CONFIGS = {"MAXELL_7.5": "IPS[7.5]_MAXELL", "SCOTCH_3.75": "IPS[3.75]_SCOTCH"}


def prep_split(files, out):
    xs, ys, vs, ds, stats = [], [], [], [], []
    for fi in files:
        ft = fi.replace("input_", "target_")
        inp, sr = sf.read(fi, dtype="float32")
        tgt, sr2 = sf.read(ft, dtype="float32")
        assert sr == sr2 and inp.shape[1] == 2 and tgt.shape[1] == 2, fi
        x, y, d, v, cnt = align(inp, tgt, sr)
        v[:OUT_SR] = v[-OUT_SR:] = False  # skip the first and last second
        xs += [x]; ys += [y]; vs += [v]; ds += [d]
        stats.append({"file": os.path.basename(fi), "seconds": len(x) / OUT_SR,
                      "pulses_in": cnt[0], "pulses_out": cnt[1], "paired": cnt[2]})
        print(f"  {os.path.basename(fi)}: {len(x) / OUT_SR:.0f} s, pulses {cnt}")
    out.mkdir(parents=True, exist_ok=True)
    for k, a in zip(("x", "y", "valid", "delay"), (xs, ys, vs, ds)):
        np.save(out / f"{k}.npy", np.concatenate(a))
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/akai")
    ap.add_argument("--out", default="data/prep")
    a = ap.parse_args()
    report = {}
    for name, tag in CONFIGS.items():
        for split in ("Train", "Val", "Test"):
            d = glob.escape(f"{a.root}/ReelToReel_Dataset_MiniPulse100_AKAI_{tag}/{split}")
            files = sorted(glob.glob(d + "/input_*.wav"))
            out = Path(a.out) / name / split.lower()
            if not files:
                print(f"{name} {split}: no files, skipped"); continue
            if (out / "x.npy").exists():
                print(f"{name} {split}: done before"); continue
            print(f"{name} {split}: {len(files)} file(s)")
            report[f"{name}/{split}"] = prep_split(files, out)
        sil = sorted(glob.glob(glob.escape(f"{a.root}/Silence_AKAI_{tag}") + "/**/target_*.wav", recursive=True))
        if sil and not (Path(a.out) / name / "hiss.npy").exists():
            parts = []
            for f in sil:
                s, sr = sf.read(f, dtype="float32", always_2d=True)
                g = gcd(OUT_SR, sr)
                parts.append(resample_poly(s[:, 0], OUT_SR // g, sr // g).astype(np.float32))
            np.save(Path(a.out) / name / "hiss.npy", np.concatenate(parts))
            print(f"{name} hiss: {len(sil)} file(s), {sum(map(len, parts)) / OUT_SR:.0f} s")
    if report:
        p = Path(a.out) / "prep_report.json"
        old = json.loads(p.read_text()) if p.exists() else {}
        p.write_text(json.dumps({**old, **report}, indent=1))


if __name__ == "__main__":
    main()
