"""The gate on the frozen real test split (Akai Test files, never trained on).

python -m tape.eval --baseline             identity (input with one best gain) before training
python -m tape.eval --ckpt runs/gru32/best.pt
Writes <out>/eval.json. Wow/flutter and hiss fits are fitted on Train/first half and also written.
"""
import argparse, json
from pathlib import Path

import numpy as np
import torch

from . import wf
from .model import CONFIG_NAMES, TapeGRU, run_long

WIN = 19200  # 400 ms level windows


def level_bins(x, valid):
    """Split the test audio into quiet/medium/loud thirds by 400 ms input RMS."""
    n = len(x) // WIN * WIN
    rms = np.sqrt((np.asarray(x[:n], np.float64).reshape(-1, WIN) ** 2).mean(1)) + 1e-12
    ok = np.asarray(valid[:n]).reshape(-1, WIN).all(1) & (rms > 10 ** (-60 / 20))
    db = 20 * np.log10(rms)
    t1, t2 = np.percentile(db[ok], [100 / 3, 200 / 3])
    return {"quiet": ok & (db < t1), "medium": ok & (db >= t1) & (db < t2), "loud": ok & (db >= t2)}, (t1, t2)


def esr_bins(y, yhat, bins):
    out = {}
    for k, m in bins.items():
        sel = np.repeat(m, WIN)
        n = len(sel)
        e = np.asarray(y[:n], np.float64)[sel] - np.asarray(yhat[:n], np.float64)[sel]
        out[k] = float((e ** 2).sum() / (np.asarray(y[:n], np.float64)[sel] ** 2).sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default="data/prep")
    ap.add_argument("--ckpt")
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out or (Path(a.ckpt).parent if a.ckpt else "runs/baseline"))
    out.mkdir(parents=True, exist_ok=True)
    model = None
    if a.ckpt:
        ck = torch.load(a.ckpt, weights_only=False)
        model = TapeGRU(ck["hidden"]); model.load_state_dict(ck["model"]); model.eval()
        torch.set_num_threads(8)
    res = {"model": a.ckpt or "identity (best single gain)", "configs": {}}
    fits = {}
    for c, name in enumerate(CONFIG_NAMES):
        p = Path(a.prep) / name
        if not (p / "test" / "x.npy").exists():
            continue
        x, y, v = (np.load(p / "test" / f, mmap_mode="r") for f in ("x.npy", "y.npy", "valid.npy"))
        bins, th = level_bins(x, v)
        if model is not None:
            yhat = run_long(model, np.asarray(x), c)
        else:
            m = np.asarray(v)
            xv, yv = np.asarray(x, np.float64)[m], np.asarray(y, np.float64)[m]
            yhat = np.asarray(x) * float(xv @ yv / (xv @ xv))
        r = {"esr": esr_bins(y, yhat, bins), "level_edges_dbfs": [round(t, 1) for t in th],
             "test_seconds": round(len(x) / 48000, 1)}
        # Wow and flutter: fit on Train trajectories, gate on Test.
        tr = p / "train"
        real = wf.weighted_2sigma(wf.deviation(np.load(p / "test" / "delay.npy"), v))
        if (tr / "delay.npy").exists():
            fd = wf.fit(wf.deviation(np.load(tr / "delay.npy"), np.load(tr / "valid.npy")))
            syn = [wf.weighted_2sigma(wf.synth(fd, seed=s)) for s in range(5)]
            r["wow_flutter"] = {"real_test_wtd_2sigma_pct": real, "model_wtd_2sigma_pct": float(np.mean(syn)),
                                "ratio": float(np.mean(syn) / real)}
            fits.setdefault(name, {})["wow_flutter"] = fd
        if (p / "hiss.npy").exists():
            h = np.load(p / "hiss.npy")
            half = len(h) // 2
            hf = wf.hiss_fit(h[:half])
            r["hiss"] = {"rms_dbfs": hf["rms_db"], "lsd_db_vs_held_out": wf.lsd_db(wf.hiss_synth(hf, len(h) - half), h[half:])}
            fits.setdefault(name, {})["hiss"] = hf
        res["configs"][name] = r
        print(name, json.dumps(r))
    passes = []
    for name, r in res["configs"].items():
        passes += [e <= 0.05 for e in r["esr"].values()]
        if "wow_flutter" in r:
            passes.append(abs(r["wow_flutter"]["ratio"] - 1) <= 0.2)
    res["gate_esr_and_wf_pass"] = bool(passes) and all(passes)
    (out / "eval.json").write_text(json.dumps(res, indent=1))
    if fits:
        (out / "fits.json").write_text(json.dumps(fits))
    print("ESR + W&F gate:", "PASS" if res["gate_esr_and_wf_pass"] else "FAIL", "->", out / "eval.json")


if __name__ == "__main__":
    main()
