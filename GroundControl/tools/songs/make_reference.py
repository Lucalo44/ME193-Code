#!/usr/bin/env python3
"""Build a song reference for perception/songid.py: onset features, never audio.

    venv/bin/python tools/songs/make_reference.py "Paper Planes.mp3" paper_planes

Writes python/dance/songs/<name>.npz with
  flux        8 band-wise spectral-flux curves at 100 frames/s, quantised to uint8
  scale       multiply flux by this to undo the quantisation
  t0_s        time of beat 0 (the beat tracker on the whole track)
  period_s    seconds per beat, from a line fit through the whole track's beats
  duration_s  length of the track

The curves say when each band gets louder, nothing more: there is no way back to the sound.
The song file itself stays on the laptop (macOS afconvert decodes it).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools" / "bench")]

from beats_eval import load  # noqa: E402
from perception import beats as bt  # noqa: E402
from perception.songid import SONGS, band_flux  # noqa: E402


def main(path, name):
    x = load(path)
    flux = band_flux(x)
    scale = float(flux.max()) / 255.0
    b = bt.track(x, bt.SR)
    # one straight beat grid through the whole track (Paper Planes has no tempo changes)
    k = np.round((np.asarray(b.beats_s) - b.beats_s[0]) / b.period_s)
    A = np.stack([np.ones(len(k)), k], axis=1)
    (t_first, period), *_ = np.linalg.lstsq(A, np.asarray(b.beats_s), rcond=None)
    t0 = t_first - np.floor(t_first / period) * period          # the earliest beat in the track
    out = SONGS / f"{name}.npz"
    np.savez_compressed(out, flux=np.round(flux / scale).astype(np.uint8), scale=scale,
                        t0_s=t0, period_s=period, duration_s=len(x) / bt.SR)
    print(f"{out.name}: {len(x) / bt.SR:.1f} s, {60 / period:.3f} bpm, beat 0 at {t0:.3f} s, "
          f"{len(k)} beats, {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
