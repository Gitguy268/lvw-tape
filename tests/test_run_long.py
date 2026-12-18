"""Chunked run_long equals one continuous run, advanced by LA. python -m tests.test_run_long"""
import numpy as np, torch
from tape.model import LA, TapeGRU, features, run_long

torch.manual_seed(0)
m = TapeGRU(8).eval()
x = np.random.default_rng(0).standard_normal(30000).astype(np.float32) * .1
a = run_long(m, x, 1, seg=7000, warm=4800)
with torch.no_grad():
    b = m(features(torch.from_numpy(np.r_[np.zeros(4800, np.float32), x, np.zeros(LA, np.float32)])[None], torch.tensor([1])))[0][0, 4800 + LA:, 0].numpy()
assert np.abs(a - b).max() < 1e-5, np.abs(a - b).max()
print("ok", np.abs(a - b).max())
