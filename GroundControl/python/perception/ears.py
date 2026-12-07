"""Ears: the webcam's microphone, a ring buffer, and beat locks on demand.

    ears.start()                 # open the mic, capture in a thread (idempotent)
    lock = ears.lock(wait_s=15)  # -> Lock(bpm, period_s, next_beat(t), confidence, ...) or None
    ears.stop()

Timing is what matters: the conductor extends the beat grid seconds into the future, so
every sample needs a wall-clock time. Each ALSA read returns at some time t after its last
sample was captured; scheduling only ever makes that late, never early. So the earliest
(t - samples_so_far / rate) over all reads is the best estimate of when sample 0 was
captured, minus a fixed USB/ALSA delay (config.MIC_LATENCY_S).

The webcam's clock is slow: asked for 16 kHz it delivers 13.6 kHz (0.85x, at 48 kHz too), which
read every tempo 18% fast ("One More Time" at 145 instead of 123). So the real rate is measured
as the slope of samples captured against wall-clock time, and both the beat analysis and the
timestamps use it.

Devices: "plughw:CARD=camera,DEV=0" (the webcam on the board, via pyalsaaudio), or
"file:song.wav" to replay a recording in real time on the laptop (devserver, tests).
"""
import threading
import time
import wave
from collections import deque
from dataclasses import dataclass

import numpy as np

import config
from perception import beats as bt
from perception.budget import pin_to_perception_cores

PERIOD = 320            # 20 ms reads at 16 kHz


@dataclass
class Lock:
    bpm: float              # detected pulse
    period_s: float
    beat_time: float        # wall-clock time of one beat
    confidence: float
    pulse: float
    heard_s: float          # seconds of audio it used
    rms: float

    def next_beat(self, t):
        k = np.ceil((t - self.beat_time) / self.period_s)
        return self.beat_time + k * self.period_s

    def summary(self):
        return f"{self.bpm:.0f} bpm (pulse {self.pulse:.2f}, {self.heard_s:.0f} s heard)"


def clipped(x):
    """Share of samples pinned at the clip's ceiling. The ceiling isn't always full scale:
    this webcam clips before its digital gain, so loud music flat-tops at 0.125, 0.5, ..."""
    if len(x) == 0:
        return 0.0
    peak = float(np.abs(x).max())
    if peak < 0.05:
        return 0.0
    return float(np.mean(np.abs(x) >= 0.995 * peak))


class Ears:
    def __init__(self, device=None, rate=None, emit=None):
        self.device = device or config.MIC_DEVICE
        self.rate = rate or config.MIC_RATE
        self.emit = emit or (lambda *a, **k: None)
        self._buf = np.zeros(int(self.rate * 30), dtype=np.float32)   # last 30 s
        self._n = 0                      # samples captured since start
        self._t0 = None                  # wall-clock time of sample 0
        self._marks = deque(maxlen=1000)  # (samples so far, wall-clock time of the read)
        self._lock = threading.Lock()
        self._thread = None
        self._stop = threading.Event()
        self.error = None
        self.too_loud = False            # the last lock attempt heard clipping

    # ------------------------------------------------------------------ capture
    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self):
        if self.running:
            return True
        self._stop.clear()
        self._n, self._t0, self.error, self.too_loud = 0, None, None, False
        self._marks.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="ears")
        self._thread.start()
        time.sleep(0.05)
        return self.error is None

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(1.0)
        self._thread = None

    def real_rate(self):
        """Samples per wall-clock second, measured (least squares over the last 20 s of reads);
        the nominal rate until there are 2 s of reads."""
        with self._lock:
            marks = list(self._marks)
        if len(marks) < 20 or marks[-1][1] - marks[0][1] < 2.0:
            return float(self.rate)
        n = np.array([m[0] for m in marks], dtype=np.float64)
        t = np.array([m[1] for m in marks], dtype=np.float64)
        slope = np.polyfit(t - t[0], n - n[0], 1)[0]
        return float(slope) if 0.5 * self.rate < slope < 1.5 * self.rate else float(self.rate)

    def _push(self, chunk, t_read):
        n = len(chunk)
        with self._lock:
            end = self._n + n
            self._marks.append((end, t_read))
            self._t0 = None              # recomputed from the marks with the measured rate
            i = self._n % len(self._buf)
            first = min(n, len(self._buf) - i)
            self._buf[i:i + first] = chunk[:first]
            self._buf[:n - first] = chunk[first:]
            self._n = end

    def _run(self):
        pin_to_perception_cores()
        try:
            if self.device.startswith("file:"):
                self._run_file(self.device[5:])
            else:
                self._run_alsa()
        except Exception as e:  # noqa: BLE001
            self.error = repr(e)
            print(f"[ears] {self.device}: {e!r}", flush=True)

    def _set_gain(self, alsaaudio):
        """Mic gain to config.MIC_GAIN_PCT on the card the device names (best effort)."""
        try:
            card = self.device.split("CARD=")[1].split(",")[0] if "CARD=" in self.device else None
            idx = alsaaudio.cards().index(card) if card else 0
            alsaaudio.Mixer("Mic", cardindex=idx).setvolume(config.MIC_GAIN_PCT, pcmtype=alsaaudio.PCM_CAPTURE)
        except Exception as e:  # noqa: BLE001  a mic without a gain control still works
            print(f"[ears] gain not set: {e!r}", flush=True)

    def _run_alsa(self):
        import alsaaudio
        self._set_gain(alsaaudio)
        pcm = alsaaudio.PCM(alsaaudio.PCM_CAPTURE, alsaaudio.PCM_NORMAL, device=self.device,
                            channels=1, rate=self.rate, format=alsaaudio.PCM_FORMAT_S16_LE,
                            periodsize=PERIOD)
        try:
            while not self._stop.is_set():
                n, data = pcm.read()
                t = time.time()
                if n > 0:
                    self._push(np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0, t)
        finally:
            pcm.close()

    def _run_file(self, path):
        """Replay a wav in real time, looping, as if a mic heard it."""
        with wave.open(path) as w:
            sr, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
            raw = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2" if width == 2 else np.uint8)
        x = raw.astype(np.float32).reshape(-1, ch).mean(axis=1) / (32768.0 if width == 2 else 128.0)
        if sr != self.rate:
            x = np.interp(np.arange(0, len(x), sr / self.rate), np.arange(len(x)), x).astype(np.float32)
        start, i = time.time(), 0
        while not self._stop.is_set():
            j = i + PERIOD
            target = start + j / self.rate
            time.sleep(max(0.0, target - time.time()))
            idx = np.arange(i, j) % len(x)
            self._push(x[idx], time.time())
            i = j

    # ------------------------------------------------------------------ analysis
    def recent(self, seconds):
        """-> (samples, wall-clock time of the first one, real sample rate), the newest
        `seconds` of audio. Each read returns at some time after its last sample was captured,
        never before, so the earliest (t - samples / rate) is the best estimate of sample 0."""
        rate = self.real_rate()
        with self._lock:
            n = min(self._n, len(self._buf), int(seconds * rate))
            end = self._n % len(self._buf)
            idx = (np.arange(end - n, end)) % len(self._buf)
            x = self._buf[idx].copy()
            marks = list(self._marks)
            total = self._n
        if marks:
            t0 = min(t - k / rate for k, t in marks) - config.MIC_LATENCY_S
            t_first = t0 + (total - n) / rate
        else:
            t_first = time.time()
        return x, t_first, rate

    def heard_s(self):
        return self._n / self.real_rate()

    def lock(self, wait_s=None, min_s=None, window_s=None, cancel=None):
        """Wait until enough audio is in, then track the beat. None = no mic, silence, or no
        clear pulse within wait_s (the caller dances at the style's own tempo)."""
        wait_s = config.LISTEN_MAX_WAIT_S if wait_s is None else wait_s
        min_s = config.LISTEN_MIN_S if min_s is None else min_s
        window_s = config.LISTEN_WINDOW_S if window_s is None else window_s
        if not self.running and not self.start():
            return None
        deadline = time.time() + wait_s
        prev = None                    # the last candidate; a lock must be confirmed by the next one
        while time.time() < deadline:
            if cancel is not None and cancel.is_set():
                return None
            if self.error:
                return None
            if self.heard_s() >= min_s:
                x, t_first, rate = self.recent(window_s)
                self.too_loud = clipped(x) > config.MIC_CLIP_FRAC
                b = bt.track(x, rate)
                if b is not None and b.rms >= bt.MIN_RMS:
                    lk = Lock(bpm=b.bpm, period_s=b.period_s, beat_time=t_first + b.t0_s,
                              confidence=b.confidence, pulse=b.pulse, heard_s=len(x) / rate, rms=b.rms)
                    steady = self.consistent(x, b, rate=rate)
                    self.emit("ears.lock", {"bpm": round(b.bpm, 1), "pulse": round(b.pulse, 3),
                                            "confidence": round(b.confidence, 2), "steady": steady,
                                            "rms": round(b.rms, 4), "beats": b.beats_s[-16:],
                                            "heard_s": round(lk.heard_s, 1)})
                    good = b.pulse >= config.BEAT_MIN_PULSE and steady
                    print(f"[ears] {lk.summary()} steady={steady} rms={b.rms:.4f} -> "
                          f"{'candidate' if good else 'no'}", flush=True)
                    if good and prev is not None and self.agree(prev, lk):
                        return lk                  # two locks in a row agree: trust it
                    prev = lk if good else None
                else:
                    prev = None
            time.sleep(0.5)
        return None

    @staticmethod
    def agree(a, b, phase_s=0.06):
        """Same tempo (within BEAT_AGREE) and the same beat grid (within phase_s)?
        Checking 30 overlapping windows in 15 s gives noise 30 chances; one coincidence
        once locked onto a faint 66 bpm in a quiet room. Two in a row didn't happen."""
        if abs(a.period_s / b.period_s - 1) >= config.BEAT_AGREE:
            return False
        d = (b.beat_time - a.beat_time) % b.period_s
        return min(d, b.period_s - d) < phase_s

    def consistent(self, x, b, part_s=8.0, rate=None):
        """Do the first and the last part_s seconds of the clip agree on the tempo?"""
        rate = rate or self.rate
        n = int(part_s * rate)
        if len(x) < n + rate * 2:
            return True                        # too short to split: judge on the pulse alone
        first, last = bt.track(x[:n], rate), bt.track(x[-n:], rate)
        return bool(first and last and abs(first.bpm / last.bpm - 1) < config.BEAT_AGREE
                    and abs(last.bpm / b.bpm - 1) < config.BEAT_AGREE)
