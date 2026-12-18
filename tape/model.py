"""The nonlinear part: a GRU on (delayed sample, sample, tape one-hot), output = delayed sample + linear(hidden).

The output runs LA samples (0.17 ms) behind the input. The deck's phase response is not causal relative to the
pulse track: on the val split a causal linear fit goes from ESR 0.34 to 0.18 (Scotch) with this look-ahead.
"""
import torch
from torch import nn

CONFIG_NAMES = ["MAXELL_7.5", "SCOTCH_3.75"]
LA = 8


class TapeGRU(nn.Module):
    def __init__(self, hidden=32, n_cond=len(CONFIG_NAMES)):
        super().__init__()
        self.hidden, self.n_cond = hidden, n_cond
        self.rnn = nn.GRU(2 + n_cond, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, feats, h0=None):
        """feats: (B, T, 2 + n_cond) = [sample LA ago, sample, one-hot tape]; returns (B, T, 1) and the state."""
        h, hn = self.rnn(feats, h0)
        return feats[..., :1] + self.out(h), hn


def features(x, cond_idx, n_cond=len(CONFIG_NAMES)):
    """x: (B, T) tensor, cond_idx: (B,) long -> (B, T, 2 + n_cond)."""
    oh = torch.nn.functional.one_hot(cond_idx, n_cond).to(x.dtype)
    xd = torch.nn.functional.pad(x, (LA, 0))[:, :x.shape[1]]
    return torch.cat([xd[..., None], x[..., None], oh[:, None, :].expand(-1, x.shape[1], -1)], dim=-1)


def esr(y, yhat):
    return ((y - yhat) ** 2).sum() / ((y ** 2).sum() + 1e-10)


@torch.no_grad()
def run_long(model, x, cond_idx, seg=48000, warm=4800, batch=256):
    """Run a long 1-D numpy signal in parallel chunks, each warmed up on the audio before it.
    The LA delay is taken out, so the result lines up with the aligned recording."""
    import numpy as np
    n = len(x)
    x = np.concatenate([np.asarray(x), np.zeros(LA, np.float32)])
    starts = list(range(0, n, seg))
    out = np.zeros(n, np.float32)
    for b in range(0, len(starts), batch):
        ss = starts[b:b + batch]
        L = seg + warm + LA
        chunk = np.zeros((len(ss), L), np.float32)
        for i, s in enumerate(ss):
            a = max(0, s - warm)
            piece = x[a:min(n, s + seg) + LA]
            chunk[i, warm - (s - a):warm - (s - a) + len(piece)] = piece
        f = features(torch.from_numpy(chunk), torch.full((len(ss),), cond_idx, dtype=torch.long))
        y, _ = model(f)
        y = y[..., 0].numpy()
        for i, s in enumerate(ss):
            m = min(seg, n - s)
            out[s:s + m] = y[i, warm + LA:warm + LA + m]
    return out
