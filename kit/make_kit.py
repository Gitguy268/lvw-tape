"""Build the LvW-Tape recording kit: input.wav, cal.wav and layout.json.
Order: start sync, 20 s silence (hiss), then with the pilot on: 1 kHz cal, 60 s of 3150 Hz,
and per level (-10, -3, +3 dB) a sync mark, sweep, noise bursts and 2 min of music; end sync.

L carries the test signal. R carries a continuous 3150 Hz pilot, which align.py
uses to measure tape speed during the music (both tracks pass the same capstan).
python make_kit.py [--music-root DIR]
"""
import argparse, hashlib, json
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 48000
CAL_DBFS = -20.0  # 1 kHz sine peak at this level = 0 dB on the deck's meter
PILOT_DB = -10.0  # pilot level relative to the 0 dB calibration tone
LEVELS = [-10.0, -3.0, 3.0]
HERE = Path(__file__).parent
CAL_A = 10 ** (CAL_DBFS / 20)

# (file under the music root, start second, length, split). All CC0; see ATTRIBUTION.md.
CLIPS = [
    ("archive/musopen-chopin-complete-works-flac/Polonaise in A flat major 'Heroique', Op. 53.flac", 60, 22.5, "train"),
    ("archive/LoyaltyFreakMusic-INSTRUMENTALRBBEATSTOSINGORRAPON/Loyalty Freak Music - INSTRUMENTAL R&B BEATS TO SING OR RAP ON - 04 Dirty shoes blues.flac", 40, 22.5, "train"),
    ("archive/femaleacapellavocals/The Real Thing -130 BPM.flac", 20, 22.5, "train"),
    ("archive/number-1-by-tyler-havlicek/Midnight Carousel _ Tyler Havlicek.flac", 45, 22.5, "train"),
    ("archive/LoyaltyFreakMusic-INSTRUMENTALRBBEATSTOSINGORRAPON/Loyalty Freak Music - INSTRUMENTAL R&B BEATS TO SING OR RAP ON - 13 Harsh Love.flac", 40, 15.0, "test"),
    ("archive/musopen-chopin-complete-works-flac/Waltz in C sharp minor, Op. 64 no. 2.flac", 10, 15.0, "test"),
]


def secs(s):
    return int(round(s * SR))


def fade(x, ms=20):
    n = min(secs(ms / 1000), len(x) // 2)
    w = np.sin(np.linspace(0, np.pi / 2, n)) ** 2
    x = x.copy()
    x[:n] *= w
    x[-n:] *= w[::-1]
    return x


def tone(f, dur, amp):
    return fade(amp * np.sin(2 * np.pi * f * np.arange(secs(dur)) / SR))


def chirp(dur=0.02, f0=300, f1=6000):
    # A short log chirp: survives the tape's HF loss far better than a 1-sample click.
    t = np.arange(secs(dur)) / SR
    k = np.log(f1 / f0) / dur
    return 0.5 * np.hanning(len(t)) * np.sin(2 * np.pi * f0 * (np.exp(k * t) - 1) / k)


SYNC_GAPS = {"sync_start": (0.25, 0.35), "sync_mark": (0.3, 0.2), "sync_end": (0.4, 0.15)}


def sync(gaps=SYNC_GAPS["sync_start"]):
    # Three chirps; the gap ratio names the mark and does not change with tape speed.
    c, out = chirp(), []
    for g in gaps:
        out += [c, np.zeros(secs(g) - len(c))]
    return np.concatenate(out + [c])


def sweep(dur=10.0, f0=20.0, f1=20000.0, amp=1.0):
    t = np.arange(secs(dur)) / SR
    k = np.log(f1 / f0) / dur
    return fade(amp * np.sin(2 * np.pi * f0 * (np.exp(k * t) - 1) / k))


def bursts(rms, n=8, on=0.5, off=0.5, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        out += [fade(rms * rng.standard_normal(secs(on)), 5), np.zeros(secs(off))]
    return np.concatenate(out)


def vu(x):
    # 90th percentile of 300 ms RMS: roughly where a deck's meter sits on music.
    w = secs(0.3)
    r = np.sqrt(np.mean(x[: len(x) // w * w].reshape(-1, w) ** 2, axis=1))
    return np.percentile(r, 90)


def load_clip(root, rel, start, dur):
    x, sr = sf.read(root / rel, start=int(start * sf.info(root / rel).samplerate),
                    frames=int((dur + 1) * sf.info(root / rel).samplerate), always_2d=True)
    x = x.mean(axis=1)
    g = gcd(SR, sr)
    x = resample_poly(x, SR // g, sr // g)[: secs(dur)]
    assert len(x) == secs(dur), rel
    return fade(x / vu(x))  # unit meter level


def build(root):
    cal_rms = CAL_A / np.sqrt(2)
    sections, L = [], []
    pos = 0

    def add(name, sig, **meta):
        nonlocal pos
        sections.append({"name": name, "start": pos, "length": len(sig), **meta})
        L.append(sig)
        pos += len(sig)

    clips = [(rel, split, load_clip(root, rel, s, d)) for rel, s, d, split in CLIPS]
    add("lead", np.zeros(secs(1.0)))
    add("sync_start", sync())
    add("gap", np.zeros(secs(1.0)))
    add("hiss", np.zeros(secs(20.0)))  # pilot not yet on: the tape's own noise only
    pilot_start = pos
    add("gap", np.zeros(secs(1.0)))
    add("cal_1k", tone(1000, 10, CAL_A), level_db=0.0)
    add("gap", np.zeros(secs(1.0)))
    add("tone_3150", tone(3150, 60, CAL_A), level_db=0.0)
    for lv in LEVELS:
        g = 10 ** (lv / 20)
        add("gap", np.zeros(secs(1.0)))
        add("sync_mark", sync(SYNC_GAPS["sync_mark"]), level_db=lv)
        add("gap", np.zeros(secs(1.0)))
        add("sweep", sweep(amp=CAL_A * g), level_db=lv)
        add("gap", np.zeros(secs(1.0)))
        add("noise", bursts(cal_rms * g, seed=int(lv) + 20), level_db=lv)
        add("gap", np.zeros(secs(1.0)))
        for rel, split, x in clips:
            add("music", x * cal_rms * g, level_db=lv, split=split, source=Path(rel).name)
    add("gap", np.zeros(secs(1.0)))
    add("sync_end", sync(SYNC_GAPS["sync_end"]))
    add("gap", np.zeros(secs(0.5)))
    pilot_end = pos
    add("tail", np.zeros(secs(1.0)))
    left = np.concatenate(L)

    # Pilot: from after the hiss to after the end sync, phase-continuous.
    pilot = np.zeros_like(left)
    a, b = pilot_start, pilot_end
    pilot[a:b] = fade(CAL_A * 10 ** (PILOT_DB / 20) * np.sin(2 * np.pi * 3150 * np.arange(b - a) / SR), 50)
    return np.stack([left, pilot], axis=1), sections, {"start": a, "end": b, "freq": 3150.0, "level_db": PILOT_DB}


def check(x, sections):
    peak = np.abs(x).max()
    assert peak < 10 ** (-1 / 20), f"clips: peak {20 * np.log10(peak):.1f} dBFS"
    for a, b in zip(sections, sections[1:]):
        assert a["start"] + a["length"] == b["start"]
    assert sections[-1]["start"] + sections[-1]["length"] == len(x)
    return 20 * np.log10(peak)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--music-root", type=Path,
                    default=Path("/Volumes/SDrive/ml-lab/audiocheck-transcode/raw"))
    root = ap.parse_args().music_root
    x, sections, pilot = build(root)
    peak = check(x, sections)
    sf.write(HERE / "input.wav", x, SR, subtype="PCM_24")
    sf.write(HERE / "cal.wav", np.tile(tone(1000, 60, CAL_A)[:, None], 2), SR, subtype="PCM_24")
    sha = hashlib.sha256((HERE / "input.wav").read_bytes()).hexdigest()
    layout = {"sample_rate": SR, "channels": {"L": "test signal", "R": "3150 Hz pilot"},
              "cal_dbfs": CAL_DBFS, "levels_db": LEVELS, "pilot": pilot,
              "length": len(x), "seconds": len(x) / SR, "input_sha256": sha,
              "chirp": {"seconds": 0.02, "f0": 300, "f1": 6000}, "sync_gaps": SYNC_GAPS,
              "sections": sections}
    (HERE / "layout.json").write_text(json.dumps(layout, indent=1))
    print(f"input.wav {len(x) / SR:.1f} s, peak {peak:.1f} dBFS, sha256 {sha[:12]}")


if __name__ == "__main__":
    main()
