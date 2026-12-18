"""Line up a tape recording with its input using the pulse track on channel 1.

Pulse method after Mikkonen et al. 2023 (MIT code) and Kaloinen 2022: pulses are found on the
input and the tape output, paired in order, and the target audio is resampled so each pulse lands
where it was sent. That removes wow, flutter and the fixed delay. Output is at 48 kHz.
"""
from math import gcd

import numpy as np
from scipy.signal import find_peaks, resample_poly

OUT_SR = 48000
UP = 4  # target upsampling before fractional reads (linear interp at 4x is flat to ~0.2 dB at 16 kHz)


def pulses(sig, sr, rate=100.0):
    """Sub-sample pulse positions (parabolic peak fit)."""
    period = sr / rate
    s = np.clip(sig, 0, None)
    pk, _ = find_peaks(s, height=0.2 * np.percentile(s, 99.99), distance=int(0.6 * period))
    pk = pk[(pk > 0) & (pk < len(s) - 1)]
    a, b, c = s[pk - 1], s[pk], s[pk + 1]
    den = a - 2 * b + c
    off = np.where(den != 0, 0.5 * (a - c) / np.where(den != 0, den, 1), 0)
    return pk + off


def pair(xp, yp, sr, rate=100.0):
    """Pair input pulses with output pulses. Drops pulses that went missing on tape."""
    period = sr / rate
    lag = yp[0] - xp[0]
    # Step through input pulses; take the output pulse nearest to the running prediction.
    xi, yi, j = [], [], 0
    for x in xp:
        want = x + lag
        while j + 1 < len(yp) and yp[j + 1] <= want:
            j += 1
        cand = [k for k in (j, j + 1) if k < len(yp)]
        k = min(cand, key=lambda k: abs(yp[k] - want))
        if abs(yp[k] - want) < 0.3 * period:
            xi.append(x)
            yi.append(yp[k])
            lag = yp[k] - x
    xi, yi = np.array(xi), np.array(yi)
    keep = np.concatenate([[True], np.diff(yi) > 0])  # one output pulse per input pulse
    return xi[keep], yi[keep]


def align(inp, tgt, sr, chunk_s=30):
    """inp, tgt: (n, 2) arrays at sr (ch0 audio, ch1 pulses). Returns x48, y48, delay (s, per 48k sample)."""
    xp, yp = pulses(inp[:, 1], sr), pulses(tgt[:, 1], sr)
    xi, yi = pair(xp, yp, sr)
    n48 = int(len(inp) * OUT_SR / sr)
    g = gcd(OUT_SR, sr)
    x48 = resample_poly(inp[:, 0], OUT_SR // g, sr // g)[:n48].astype(np.float32)
    t_in = np.arange(n48) * sr / OUT_SR  # input-sample time of each 48k sample
    valid = (t_in >= xi[0]) & (t_in <= xi[-1])
    t_out = np.interp(t_in, xi, yi)  # where on the recording that moment is
    y48 = np.zeros(n48, np.float32)
    c = int(chunk_s * sr)
    for s in range(0, len(tgt), c):
        a, b = max(0, s - 64), min(len(tgt), s + c + 64)
        up = resample_poly(tgt[a:b, 0], UP, 1)
        m = valid & (t_out >= s) & (t_out < min(len(tgt), s + c))
        y48[m] = np.interp((t_out[m] - a) * UP, np.arange(len(up)), up)
    delay = (t_out - t_in) / sr
    return x48, y48, delay.astype(np.float32), valid, (len(xp), len(yp), len(xi))
