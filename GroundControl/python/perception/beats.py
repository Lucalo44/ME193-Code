"""Beat tracking from scratch (numpy only): a few seconds of song -> tempo and beat phase.

    track(samples, sr) -> Beat(bpm, period_s, t0_s, confidence, beats_s, ...)  or None

Three classical steps (after Ellis, "Beat Tracking by Dynamic Programming", 2007):

  1. Onset strength. Short-time spectrum (1024-sample Hann window, 10 ms hop at 16 kHz),
     log-compressed, then spectral flux: the summed rise in energy per band from one frame
     to the next. A kick, a snare or a strum is a spike; a held chord is flat.
  2. Tempo. Autocorrelation of the onset envelope over lags from 40 to 200 bpm. A
     log-normal prior centred on 115 bpm breaks the "is it 60 or 120?" tie, and the second
     harmonic (twice the lag) is added in so a strong half-time pulse backs its tempo.
     Parabolic interpolation around the peak gives the period to a fraction of a frame.
  3. Beat phase. Dynamic programming picks the beat times that sit on strong onsets while
     keeping the spacing close to the period. A least-squares line through those beats
     gives the final period and the time of one beat, which the conductor extends forward.

Two numbers say whether to trust it. `pulse` is the normalised autocorrelation at the beat
period (0..1): how much the onset pattern repeats one beat later. `confidence` is that peak
over the median of the tempo band. On 22 real songs through a simulated webcam-across-a-room
(tools/bench/beats_eval.py), pulse >= 0.10 plus agreement between the first and last 8 s of
the clip (perception/ears.py) accepted 68% of windows at 95% precision; confidence alone
needed a threshold that threw away 57% for the same precision.
"""
from dataclasses import dataclass, field

import numpy as np

SR = 16000
N_FFT = 1024
HOP = 160                  # 10 ms -> a 100 Hz onset envelope
FPS = SR / HOP
BPM_MIN, BPM_MAX = 40.0, 200.0
PRIOR_BPM, PRIOR_OCTAVES = 115.0, 0.9
MIN_RMS = 0.003            # full scale = 1.0; quieter than this is silence


@dataclass
class Beat:
    bpm: float
    period_s: float
    t0_s: float                    # time of one beat, seconds from the start of the clip
    confidence: float
    pulse: float = 0.0             # normalised autocorrelation at the period, 0..1
    beats_s: list = field(default_factory=list)
    rms: float = 0.0
    envelope: object = None        # the onset envelope (for plots / the dashboard)

    def next_beat(self, t, clip_start):
        """First beat at or after wall-clock time t, for a clip that began at clip_start."""
        k = np.ceil((t - clip_start - self.t0_s) / self.period_s)
        return clip_start + self.t0_s + k * self.period_s


def onset_envelope(x, sr=SR):
    """Spectral flux, mean-removed and half-wave rectified, at FPS frames per second."""
    x = np.asarray(x, dtype=np.float32)
    if sr != SR:                                  # crude but fine for onsets: linear resample
        n = int(len(x) * SR / sr)
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    if len(x) < N_FFT * 2:
        return np.zeros(0, dtype=np.float32)
    n_frames = 1 + (len(x) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = x[idx] * np.hanning(N_FFT).astype(np.float32)
    mag = np.abs(np.fft.rfft(frames, axis=1))
    # 40 log-spaced bands from 30 Hz to 8 kHz: the kick and the hi-hat count equally
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    edges = np.geomspace(30, SR / 2, 41)
    band = np.clip(np.searchsorted(edges, freqs) - 1, 0, 39)
    bands = np.zeros((n_frames, 40), dtype=np.float32)
    np.add.at(bands.T, band, mag.T)
    logb = np.log1p(1000.0 * bands / (bands.max() + 1e-9))
    flux = np.maximum(np.diff(logb, axis=0), 0).sum(axis=1)
    flux = np.concatenate([[0.0], flux])
    # remove the slow loudness trend (0.5 s moving average), keep only the rises
    k = int(0.5 * FPS) | 1
    trend = np.convolve(flux, np.ones(k) / k, mode="same")
    env = np.maximum(flux - trend, 0)
    sd = env.std()
    return (env / sd if sd > 0 else env).astype(np.float32)


def tempo(env):
    """-> (period in frames (float), confidence, pulse). Autocorrelation x log-normal prior."""
    n = len(env)
    lo, hi = int(FPS * 60 / BPM_MAX), int(FPS * 60 / BPM_MIN)
    if n < 2 * hi:
        hi = n // 2
    if hi <= lo + 2:
        return None, 0.0, 0.0
    e = env - env.mean()
    f = np.fft.rfft(e, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac = ac / (ac[0] + 1e-9)
    lags = np.arange(n, dtype=np.float64)
    score = np.zeros(n)
    for L in range(lo, hi + 1):
        harm = ac[2 * L] if 2 * L < n else 0.0
        score[L] = ac[L] + 0.5 * harm
    bpm = 60 * FPS / np.maximum(lags, 1)
    prior = np.exp(-0.5 * (np.log2(bpm / PRIOR_BPM) / PRIOR_OCTAVES) ** 2)
    weighted = np.where((lags >= lo) & (lags <= hi), np.maximum(score, 0) * prior, 0)
    L = int(np.argmax(weighted))
    if weighted[L] <= 0:
        return None, 0.0, 0.0
    # parabolic interpolation on the raw autocorrelation for a sub-frame period
    if lo < L < hi:
        a, b, c = ac[L - 1], ac[L], ac[L + 1]
        d = a - 2 * b + c
        Lf = L + (0.5 * (a - c) / d if d < 0 else 0.0)
    else:
        Lf = float(L)
    band = ac[lo:hi + 1]
    conf = float(ac[L] / (np.median(np.abs(band)) + 1e-9))
    return Lf, conf, float(ac[L])


def dp_beats(env, period, tightness=100.0):
    """Ellis's dynamic programme: beats on strong onsets, spaced about one period apart."""
    n = len(env)
    p = period
    # a little smoothing so a beat may land a frame or two either side of the onset peak
    w = np.exp(-0.5 * (np.arange(-int(p / 8), int(p / 8) + 1) / (p / 32 + 1e-9)) ** 2)
    local = np.convolve(env, w, mode="same")
    score = local.copy()
    back = -np.ones(n, dtype=int)
    prev = np.arange(-int(2 * p), -int(p / 2) + 1)          # look back 0.5 to 2 periods
    penalty = -tightness * np.log(-prev / p) ** 2
    for i in range(n):
        j = i + prev
        ok = j >= 0
        if not ok.any():
            continue
        cand = score[j[ok]] + penalty[ok]
        k = int(np.argmax(cand))
        if cand[k] > 0:
            score[i] = local[i] + cand[k]
            back[i] = j[ok][k]
    # end on the best-scoring frame in the last period, then walk back
    tail = max(0, n - int(p))
    i = tail + int(np.argmax(score[tail:]))
    beats = []
    while i >= 0:
        beats.append(i)
        i = back[i]
    return np.array(beats[::-1], dtype=np.float64)


def track(x, sr=SR):
    """Samples (float, -1..1, mono) -> Beat, or None if there's no usable pulse."""
    x = np.asarray(x, dtype=np.float32)
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) if len(x) else 0.0
    env = onset_envelope(x, sr)
    if len(env) < FPS * 3:
        return None
    period, conf, pulse = tempo(env)
    if period is None:
        return None
    beats = dp_beats(env, period)
    if len(beats) >= 4:
        # Least squares t_k = t0 + k*P, robustly: the dynamic programme's first beat is often a
        # stray (it has no predecessor to keep it in step), and one stray once pulled the period
        # 3% slow. Index the beats by their cumulative gaps, drop beats more than a fifth of a
        # period off the line, refit, and never move more than 3% from the autocorrelation.
        k = np.concatenate([[0], np.cumsum(np.maximum(1, np.round(np.diff(beats) / period)))])
        # outliers against the autocorrelation's line first (a least-squares line through a
        # stray already leans toward it), then fit the in-step beats
        res0 = beats - period * k
        keep = np.abs(res0 - np.median(res0)) < 0.2 * period
        if keep.sum() >= 4:
            A = np.stack([np.ones(keep.sum()), k[keep]], axis=1)
            (_, p_fit), *_ = np.linalg.lstsq(A, beats[keep], rcond=None)
            if 0.97 * period < p_fit < 1.03 * period:
                period = p_fit
        # anchor the phase on the recent in-step beats (projected onto the last one): those
        # are what the dance continues from
        good = beats[keep] if keep.sum() >= 2 else beats
        recent = good[-min(8, len(good)):]
        t0_frames = float(np.median([b - round((b - recent[-1]) / period) * period for b in recent]))
        t0_frames = t0_frames % period
    else:
        t0_frames = float(beats[-1] % period) if len(beats) else 0.0
    # frame index -> seconds: frame i covers samples [i*HOP, i*HOP+N_FFT) and its flux is the
    # rise since the previous frame, so an onset shows up about one hop past the window centre
    # (measured: a constant 10 ms on synthetic drum loops, tools/bench/beats_synth.py)
    to_s = lambda f: (f * HOP + N_FFT / 2 + HOP) / SR  # noqa: E731
    period_s = float(period) / FPS                 # plain floats: the score travels as JSON
    return Beat(bpm=60.0 / period_s, period_s=period_s, t0_s=float(to_s(t0_frames) % period_s),
                confidence=float(conf), pulse=float(pulse), beats_s=[round(to_s(b), 3) for b in beats], rms=rms, envelope=env)


def fold_bpm(bpm, target=None, lo=60, hi=160):
    """Pick the octave of the detected pulse that suits the dance: halve or double toward the
    style's own tempo (salsa near 95, disco near 120), and stay inside the robot's range.
    -> (bpm, factor) where factor is how many dance beats per detected beat (0.5, 1, 2)."""
    options = [(bpm * f, f) for f in (0.5, 1.0, 2.0) if lo <= bpm * f <= hi]
    if not options:
        return min(max(bpm, lo), hi), 1.0
    if target:
        return min(options, key=lambda o: abs(np.log2(o[0] / target)))
    return min(options, key=lambda o: abs(np.log2(o[0] / PRIOR_BPM)))
