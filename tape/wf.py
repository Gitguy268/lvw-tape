"""Wow and flutter from the measured delay trajectory, and tape hiss from recorded silence.

Wow and flutter: speed deviation = d(delay)/dt at the 100 Hz pulse rate. The fit is its power
spectrum; synthesis shapes random-phase noise with it, which gives a periodic loop for the app.
Hiss: Welch spectrum of the tape's silence, synthesised as white noise through a linear-phase FIR.
"""
import numpy as np
from scipy.signal import firwin2, lfilter, welch

RATE = 100.0  # pulse rate: one delay measurement every 10 ms
SR = 48000


def deviation(delay48, valid=None):
    """Fractional speed deviation at 100 Hz from a per-sample delay (seconds) at 48 kHz.
    Only inside valid stretches, so file joins and edges don't show up as jumps."""
    step = int(SR / RATE)
    d = np.asarray(delay48[::step], np.float64)
    v = np.ones(len(d), bool) if valid is None else np.asarray(valid[::step], bool)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], v.astype(np.int8), [0]])))
    return np.concatenate([np.diff(d[a:b]) * RATE for a, b in zip(edges[::2], edges[1::2]) if b - a > 2])


def weighting(f):
    # shortcut: a 4 Hz-centred bandpass (-6 dB at 1 Hz) standing in for the IEC 60386 curve;
    # model and real tape go through the same analyser, so the gate compares like with like.
    f = np.maximum(np.asarray(f, float), 1e-6)
    q = 0.462
    return 1 / np.sqrt(1 + q ** 2 * (f / 4 - 4 / f) ** 2)


def weighted_2sigma(dev):
    """Weighted wow and flutter, 2-sigma peak, in percent."""
    n = len(dev)
    spec = np.fft.rfft(dev - dev.mean()) * weighting(np.fft.rfftfreq(n, 1 / RATE))
    return float(2 * np.std(np.fft.irfft(spec, n)) * 100)


def fit(dev, nperseg=2048):
    f, p = welch(dev - dev.mean(), fs=RATE, nperseg=nperseg)
    return {"freqs": f.tolist(), "psd": p.tolist(), "std": float(np.std(dev))}


def synth(fitd, n=16384, seed=0):
    """Periodic speed deviation, n samples at 100 Hz, with the fitted spectrum and level."""
    rng = np.random.default_rng(seed)
    fr = np.fft.rfftfreq(n, 1 / RATE)
    mag = np.sqrt(np.interp(fr, fitd["freqs"], fitd["psd"]))
    mag[0] = 0
    x = np.fft.irfft(mag * np.exp(2j * np.pi * rng.random(len(fr))), n)
    return x * fitd["std"] / x.std()


def delay_table(dev):
    """Delay trajectory (s) whose derivative is dev; zero-mean, and periodic because dev sums to 0."""
    d = np.cumsum(dev - dev.mean()) / RATE
    return d - d.mean()


def hiss_fit(noise, nperseg=4096, taps=511):
    f, p = welch(noise, fs=SR, nperseg=nperseg)
    fir = firwin2(taps, f / (SR / 2), np.sqrt(p / p.max()))
    gain = np.std(noise) / np.std(lfilter(fir, 1, np.random.default_rng(0).standard_normal(SR * 10)))
    return {"fir": (fir * gain).astype(np.float32).tolist(), "rms_db": float(20 * np.log10(np.std(noise)))}


def hiss_synth(h, n, seed=0):
    return lfilter(h["fir"], 1, np.random.default_rng(seed).standard_normal(n))


def lsd_db(a, b, nperseg=4096):
    """Log-spectral distance between two noises, dB RMS over 50 Hz-20 kHz."""
    f, pa = welch(a, fs=SR, nperseg=nperseg)
    _, pb = welch(b, fs=SR, nperseg=nperseg)
    m = (f > 50) & (f < 20000)
    return float(np.sqrt(np.mean((10 * np.log10(pa[m] / pb[m])) ** 2)))


if __name__ == "__main__":
    # self-check: a synthesised deviation re-measures to its own level within 10 %
    rng = np.random.default_rng(1)
    dev = np.convolve(rng.standard_normal(60000), np.ones(20) / 20, "same") * 1e-3
    fd = fit(dev)
    w = [weighted_2sigma(synth(fd, seed=s)) for s in range(5)]
    assert abs(np.mean(w) / weighted_2sigma(dev) - 1) < 0.1, (w, weighted_2sigma(dev))
    noise = lfilter([1, 0.5], 1, rng.standard_normal(SR * 20))
    h = hiss_fit(noise[: SR * 10])
    assert lsd_db(hiss_synth(h, SR * 10), noise[SR * 10:]) < 1.0
    print("wf self-check OK", [round(x, 4) for x in w], round(weighted_2sigma(dev), 4))
