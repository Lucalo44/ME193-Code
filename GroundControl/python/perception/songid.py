"""Which song is playing, and where in it are we? (numpy only)

    ref = Reference.load("paper_planes")
    m = locate(samples, sr, ref)      # -> Match(pos_s, score, speed) or None

The robot has one favourite song (dance/favorite.py). Its reference is a set of onset
envelopes, not audio: tools/songs/make_reference.py turns the track into 8 band-wise
spectral-flux curves at 100 frames/s (150 Hz to 6 kHz, the range a phone speaker and the
webcam both keep), quantised to bytes. A few seconds of microphone audio go through the same
front end and are slid along the reference; the normalised cross-correlation, averaged over
the bands, peaks where the clip sits in the song.

Why band-wise: Paper Planes is one loop from start to finish, so the summed onset envelope
of verse 1 looks like verse 2 and the match picked the wrong 4-bar phrase in 9 of 26 tests
(simulated room, 10 s clips). Kept apart, the bands hold the vocal line, and 46 of 51
clips landed on the right bar. Every miss was off by whole phrases (one chorus taken for
another), so the bar grid is right even then; dance_favorite keeps listening while it
dances and jumps if a later match firmly disagrees.

Two traps, measured on the track through the room simulation (tools/bench/beats_eval.py):
  * other songs score at most 0.12 against the reference, this one at least 0.43, so
    MIN_SCORE = 0.25 says "that's not it". A song on the very same grid can still score
    well everywhere (a synthetic one did, 0.54), so the peak must also stand out: at least
    MIN_PROMINENCE times the 99th percentile of all positions (Paper Planes: about 3x);
  * a 0.5 % error in the sample rate halves the score over a 12 s clip (a 1 % error makes
    it useless). The webcam's clock is measured (perception/ears.py), but the search still
    tries playback speeds from -2 % to +2 % and keeps the best.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from perception.beats import HOP, N_FFT, SR

FPS = SR / HOP                     # 100 frames per second, like the beat tracker
N_BANDS = 8
F_LO, F_HI = 150.0, 6000.0
MIN_SCORE = 0.25
MIN_PROMINENCE = 2.0         # the peak over the 99th percentile of all positions' scores
SPEEDS = np.round(np.arange(0.98, 1.02001, 0.005), 4)     # coarse; the best is then refined by 0.25 %
SONGS = Path(__file__).resolve().parent.parent / "dance" / "songs"


def band_flux(x, sr=SR):
    """-> (frames, N_BANDS) spectral flux per band, slow trend removed, at FPS."""
    x = np.asarray(x, dtype=np.float32)
    if sr != SR:
        n = int(len(x) * SR / sr)
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    if len(x) < N_FFT * 2:
        return np.zeros((0, N_BANDS), dtype=np.float32)
    n_frames = 1 + (len(x) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    mag = np.abs(np.fft.rfft(x[idx] * np.hanning(N_FFT).astype(np.float32), axis=1))
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    band = np.searchsorted(np.geomspace(F_LO, F_HI, N_BANDS + 1), freqs) - 1
    B = np.stack([mag[:, band == k].sum(axis=1) for k in range(N_BANDS)], axis=1)
    L = np.log1p(1000.0 * B / (B.max() + 1e-9))
    F = np.vstack([np.zeros((1, N_BANDS), np.float32), np.maximum(np.diff(L, axis=0), 0)])
    k = int(0.5 * FPS) | 1
    trend = np.stack([np.convolve(F[:, j], np.ones(k) / k, mode="same") for j in range(N_BANDS)], axis=1)
    return np.maximum(F - trend, 0).astype(np.float32)


@dataclass
class Reference:
    name: str
    flux: np.ndarray               # (frames, N_BANDS) float32
    t0_s: float                    # time of beat 0 in the track
    period_s: float                # seconds per beat
    duration_s: float

    @classmethod
    def load(cls, name):
        d = np.load(SONGS / f"{name}.npz")
        flux = d["flux"].astype(np.float32) * float(d["scale"])
        return cls(name, flux, float(d["t0_s"]), float(d["period_s"]), float(d["duration_s"]))

    def __post_init__(self):
        # running sums for the normalised correlation, per band
        f = self.flux.astype(np.float64)
        self._cs = np.vstack([np.zeros((1, N_BANDS)), np.cumsum(f, axis=0)])
        self._cs2 = np.vstack([np.zeros((1, N_BANDS)), np.cumsum(f * f, axis=0)])
        self._fft = {}

    def spectrum(self, N):
        """The reference bands' FFTs at length N, computed once."""
        if N not in self._fft:
            self._fft[N] = np.fft.rfft(self.flux, N, axis=0)
        return self._fft[N]


@dataclass
class Match:
    pos_s: float                   # where the clip's first sample sits in the song (s)
    score: float                   # mean normalised correlation over the bands (0..1)
    speed: float                   # playback speed relative to the measured sample rate
    runner_up: float               # best score at least half a second away
    prominence: float = 0.0        # score over the 99th percentile of every position's score
    expected: float = None         # the score at the position the caller expected (locate's expect_s)
    end_s: float = 0.0             # where the clip's last sample sits in the song

    def summary(self):
        return (f"at {self.pos_s:.2f}s score {self.score:.2f} (next {self.runner_up:.2f}, "
                f"x{self.prominence:.1f} the 99th pct) speed {self.speed:.4f}")


def _ncc(ref, live):
    """Normalised cross-correlation of each live band against each reference band, averaged.
    -> scores for every start frame of the live clip in the reference."""
    n, m = len(live), len(ref.flux)
    if n < FPS * 3 or n >= m:
        return None
    N = 1 << int(np.ceil(np.log2(m + int(30 * FPS))))   # one size for every clip up to 30 s
    v = live - live.mean(axis=0)
    nv = np.linalg.norm(v, axis=0)
    ok = nv > 1e-9
    if not ok.any():
        return None
    v = v[:, ok] / nv[ok]
    c = np.fft.irfft(ref.spectrum(N)[:, ok] * np.conj(np.fft.rfft(v, N, axis=0)), N, axis=0)[:m - n + 1]
    s = ref._cs[n:, ok] - ref._cs[:-n, ok]
    s2 = ref._cs2[n:, ok] - ref._cs2[:-n, ok]
    return (c / np.sqrt(np.maximum(s2 - s * s / n, 1e-9))).sum(axis=1) / N_BANDS


def locate(x, sr, ref, speeds=SPEEDS, expect_s=None):
    """Samples at (measured) rate sr -> the best Match, or None if it isn't this song.
    expect_s: where the caller thinks the clip starts; Match.expected is the score there, so
    a caller can tell "a better place" from "an equally good place" (two identical choruses)."""
    best = None

    live0 = band_flux(x, sr)

    def tryit(sp):
        # at a true rate of sr*sp, frame f of the clip is frame f*sp of live0: stretch the
        # curves, not the audio (one spectrogram instead of eleven)
        nonlocal best
        f = np.arange(int(len(live0) / sp)) * sp
        f = f[f <= len(live0) - 1]
        live = np.stack([np.interp(f, np.arange(len(live0)), live0[:, j]) for j in range(N_BANDS)], axis=1)
        r = _ncc(ref, live)
        if r is None:
            return False
        i = int(np.argmax(r))
        if best is None or r[i] > best[0]:
            best = (r[i], i, sp, r)
        return True
    for sp in speeds:
        if not tryit(sp):
            return None
    if len(speeds) > 3:                               # refine between the coarse steps
        b = best[2]
        for sp in (b - 0.0025, b + 0.0025):
            tryit(round(sp, 4))
    score, i, sp, r = best
    # parabolic interpolation: the peak to a fraction of a 10 ms frame
    off = 0.0
    if 0 < i < len(r) - 1:
        a, b, c = r[i - 1], r[i], r[i + 1]
        den = a - 2 * b + c
        off = 0.5 * (a - c) / den if den < 0 else 0.0
    far = np.abs(np.arange(len(r)) - i) > FPS / 2
    runner = float(r[far].max()) if far.any() else 0.0
    expected = None
    if expect_s is not None:
        j = int(round(expect_s * FPS))
        win = r[max(0, j - 2):max(0, j + 3)]
        expected = float(win.max()) if len(win) else 0.0
    m = Match(pos_s=float((i + off) / FPS), score=float(score), speed=float(sp), runner_up=runner,
              prominence=float(score / max(np.percentile(r, 99), 1e-3)), expected=expected,
              end_s=float((i + off) / FPS + len(x) / (sr * sp)))
    return m if m.score >= MIN_SCORE and m.prominence >= MIN_PROMINENCE else None
