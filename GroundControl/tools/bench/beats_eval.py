#!/usr/bin/env python3
"""Beat tracker (python/perception/beats.py) on real songs: is the tempo stable across a song,
and does it survive the trip through a room into a webcam mic?

Laptop-only (macOS: songs are decoded with afconvert, one at a time). Song files stay
local; the report only names them by index. Ground truth is given with --labels for the
songs whose tempo is known (a loop named "89 bpm", a drum track from its session), and the
librosa reference is used when librosa is installed.

    venv/bin/python tools/bench/beats_eval.py song1.mp3 song2.wav ... [--labels 0=89] [--out results.json]

For each song: three 12 s windows (at 25/50/75 % of the track), each under two conditions:
  clean  the file itself, resampled to 16 kHz mono
  mic    a stand-in for the webcam across a room: band-limited to 150 Hz-6 kHz, a 0.4 s
         reverb tail, and noise at 10 dB SNR

Scores per window:
  tempo     |ours / ref - 1| < 4 %
  octave    the same, allowing ours at 2x or 0.5x the reference (fold_bpm picks the octave)
  beats     share of the reference's beats in the window within 70 ms of our grid, when the
            octave matches (our grid folded to the reference's octave)   [librosa only]
  agree     mic and clean windows give the same tempo up to an octave (no reference needed)
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from perception.beats import SR, track  # noqa: E402

WIN_S = 12.0
rng = np.random.default_rng(1)


def load(path):
    """-> 16 kHz mono float32. afconvert to a temp wav (deleted straight away)."""
    import subprocess
    import tempfile
    import wave
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "x.wav"
        subprocess.run(["afconvert", "-f", "WAVE", "-d", f"LEI16@{SR}", "-c", "1", str(path), str(out)],
                       check=True, capture_output=True)
        with wave.open(str(out)) as w:
            raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def mic(x):
    """Webcam-across-a-room stand-in."""
    f = np.fft.rfft(x)
    fr = np.fft.rfftfreq(len(x), 1 / SR)
    f[(fr < 150) | (fr > 6000)] *= 0.05
    y = np.fft.irfft(f, len(x)).astype(np.float32)
    n = int(0.4 * SR)
    ir = rng.normal(0, 1, n) * np.exp(-np.arange(n) / (0.4 * SR / 6.9))
    ir[0] = 8.0
    y = np.convolve(y, ir / np.abs(ir).sum() * 4, mode="full")[:len(x)].astype(np.float32)
    p = np.mean(y ** 2)
    noise = rng.normal(0, np.sqrt(p / 10), len(y)).astype(np.float32)
    return y + noise


def reference(y):
    try:
        import librosa
    except ImportError:
        return None, np.zeros(0)
    tempo, beats = librosa.beat.beat_track(y=y, sr=SR, units="time")
    return float(np.atleast_1d(tempo)[0]), np.asarray(beats)


def same_octave(a, b):
    return a and b and any(abs(a / b / f - 1) < 0.04 for f in (1, 2, 0.5))


def score_window(b, ref_bpm, ref_beats, w0):
    if not ref_bpm:
        return None, None, None
    r = b.bpm / ref_bpm
    tempo_ok = abs(r - 1) < 0.04
    oct_f = next((f for f in (1, 2, 0.5) if abs(r / f - 1) < 0.04), None)
    hit = None
    if oct_f is not None:
        per = b.period_s * oct_f               # our grid at the reference's octave
        rb = ref_beats[(ref_beats >= w0 + 1) & (ref_beats <= w0 + WIN_S - 0.2)] - w0
        if len(rb):
            d = (rb - b.t0_s + per / 2) % per - per / 2
            if oct_f == 0.5:                    # half the grid is ours: accept either phase
                d = np.minimum(np.abs(d), np.abs((rb - b.t0_s - per / 2 + per / 2) % per - per / 2))
            hit = float(np.mean(np.abs(d) < 0.07))
    return tempo_ok, oct_f is not None, hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--labels", default="", help="index=bpm,... ground truth that overrides librosa")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    labels = {int(k): float(v) for k, v in (p.split("=") for p in a.labels.split(",") if p)}
    rows = []
    for i, path in enumerate(a.files):
        y = load(path)
        if len(y) < SR * (WIN_S + 2):
            continue
        ref_bpm, ref_beats = reference(y)
        if i in labels:
            ref_bpm = labels[i]
        for frac in (0.25, 0.5, 0.75):
            w0 = max(0.0, frac * len(y) / SR - WIN_S / 2)
            seg = y[int(w0 * SR):int((w0 + WIN_S) * SR)]
            for cond, x in (("clean", seg), ("mic", mic(seg))):
                t = time.perf_counter()
                b = track(x)
                ms = (time.perf_counter() - t) * 1000
                if b is None:
                    rows.append({"song": i, "w": frac, "cond": cond, "ref": ref_bpm, "bpm": None,
                                 "conf": 0, "tempo": False, "octave": False, "beats": None, "ms": ms})
                    continue
                tok, ook, hit = score_window(b, ref_bpm, ref_beats, w0)
                rows.append({"song": i, "w": frac, "cond": cond, "ref": ref_bpm and round(ref_bpm, 1),
                             "bpm": round(b.bpm, 1), "conf": round(b.confidence, 2), "tempo": tok,
                             "octave": ook, "beats": hit, "ms": round(ms, 1)})
        mine = [r for r in rows if r["song"] == i]
        for c, m in zip(mine[0::2], mine[1::2]):
            m["agree"] = c["agree"] = bool(same_octave(c["bpm"], m["bpm"]))
        print(f"song {i:2d}: ref {ref_bpm or 0:6.1f} | " + "  ".join(
            f"{r['cond'][0]}{r['bpm'] or 0:6.1f}/{r['conf']:4.1f}{'*' if r['octave'] else ' '}"
            for r in mine), flush=True)
    for cond in ("clean", "mic"):
        rs = [r for r in rows if r["cond"] == cond]
        ref = [r for r in rs if r["ref"]]
        hits = [r["beats"] for r in rs if r["beats"] is not None]
        print(f"{cond:5s}: {len(rs)} windows | mic/clean agree {np.mean([r['agree'] for r in rs]):.0%}"
              + (f" | vs reference ({len(ref)}): tempo {np.mean([r['tempo'] for r in ref]):.0%}, "
                 f"up to octave {np.mean([r['octave'] for r in ref]):.0%}" if ref else "")
              + (f" | beats within 70 ms {statistics.mean(hits):.0%}" if hits else "")
              + f" | median {statistics.median(r['ms'] for r in rs):.0f} ms per lock")
    # confidence threshold sweep on the mic windows: how many locks are accepted, and how many
    # of those agree with the clean signal (a wrong tempo danced is worse than the style's own)
    print("conf threshold (mic): accepted / of those, agree with clean")
    mics = [r for r in rows if r["cond"] == "mic"]
    for th in (2.5, 3, 4, 5, 6, 8):
        acc = [r for r in mics if r["conf"] >= th]
        print(f"  {th:4}: {len(acc):3d}/{len(mics)}  {np.mean([r['agree'] for r in acc]) if acc else 0:.0%}")
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
