"""Train the GRU on aligned Akai data (all tape configs in one model).

python -m tape.train --hidden 32 --minutes 60 --out runs/gru32
Saves runs/<name>/{best.pt,last.pt,log.jsonl}. Resumes from last.pt if it exists.
"""
import argparse, json, math, time
from pathlib import Path

import numpy as np
import torch

from .model import CONFIG_NAMES, LA, TapeGRU, esr, features, run_long


def load(prep, split):
    d = {}
    for i, name in enumerate(CONFIG_NAMES):
        p = Path(prep) / name / split
        if (p / "x.npy").exists():
            d[i] = tuple(np.load(p / f, mmap_mode="r") for f in ("x.npy", "y.npy", "valid.npy"))
    assert d, f"no prepared data for {split} in {prep}"
    return d


def batch(data, rng, bs, length):
    xs, ys, cs = [], [], []
    keys = list(data)
    for _ in range(bs):
        c = keys[rng.integers(len(keys))]
        x, y, v = data[c]
        while True:
            # Invalid stretches (2 s at each file edge) are longer than a window, so valid ends = valid window.
            s = int(rng.integers(len(x) - length))
            if v[s] and v[s + length - 1]:
                break
        xs.append(x[s:s + length]); ys.append(y[s:s + length]); cs.append(c)
    return (torch.from_numpy(np.stack(xs).astype(np.float32)), torch.from_numpy(np.stack(ys).astype(np.float32)),
            torch.tensor(cs))


def validate(model, data, clips=12, seconds=5):
    """Pooled ESR of short clips spread over the whole val tape, so quiet and loud music both count."""
    out, sr, warm = {}, 48000, 4800
    for c, (x, y, v) in data.items():
        e = p = 0.0
        for a in np.linspace(2 * sr, len(x) - (seconds + 2) * sr, clips).astype(int):
            if not np.asarray(v[a:a + seconds * sr]).all():
                continue
            yv = np.asarray(y[a:a + seconds * sr])[warm:]
            d = yv - run_long(model, np.asarray(x[a:a + seconds * sr]), c)[warm:]
            e += float((d ** 2).sum()); p += float((yv ** 2).sum())
        out[CONFIG_NAMES[c]] = e / p
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default="data/prep")
    ap.add_argument("--out", default="runs/gru32")
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--minutes", type=float, default=60, help="wall-clock training budget")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--warm", type=int, default=1024)
    ap.add_argument("--seg", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-every", type=int, default=200)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tr, va = load(a.prep, "train"), load(a.prep, "val")
    model = TapeGRU(a.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    step, best, spent = 0, float("inf"), 0.0
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        step, best, spent = ck["step"], ck["best"], ck["spent"]
        print(f"resumed at step {step}, {spent / 60:.1f} min spent, best val ESR {best:.4f}")
    rng = np.random.default_rng(step)
    log = open(out / "log.jsonl", "a")
    t0, run_loss = time.time() - spent, []
    while time.time() - t0 < a.minutes * 60:
        # cosine over the whole time budget, down to 3 %
        lr = a.lr * max(0.03, 0.5 * (1 + math.cos(math.pi * min(1, (time.time() - t0) / (a.minutes * 60)))))
        opt.param_groups[0]["lr"] = lr
        x, y, c = batch(tr, rng, a.bs, a.warm + a.seg)
        yhat, _ = model(features(x, c))
        loss = esr(y[:, a.warm - LA:-LA], yhat[:, a.warm:, 0])
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); step += 1; run_loss.append(loss.item())
        if step % a.val_every == 0:
            v = validate(model, va)
            vm = float(np.mean(list(v.values())))
            rec = {"step": step, "min": (time.time() - t0) / 60, "train_esr": float(np.mean(run_loss)),
                   "val_esr": v, "lr": opt.param_groups[0]["lr"]}
            run_loss = []
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            ck = {"model": model.state_dict(), "hidden": a.hidden, "configs": CONFIG_NAMES, "step": step}
            if vm < best:
                best = vm; torch.save({**ck, "val_esr": v}, out / "best.pt")
            torch.save({**ck, "opt": opt.state_dict(), "best": best,
                        "spent": time.time() - t0}, out / "last.pt")
    print(f"done: {step} steps, best mean val ESR {best:.4f}")


if __name__ == "__main__":
    main()
