"""Beat tracking (perception/beats.py), the mic's ring buffer (perception/ears.py) and the
song-words hook in the dance skills."""
import time

import numpy as np
import pytest

from perception.beats import SR, fold_bpm, track

rng = np.random.default_rng(0)


def drum_loop(bpm, secs=10, offset=0.0):
    """Kick on 1 and 3, snare on 2 and 4, 8th-note hats, over a held chord."""
    n = int(secs * SR)
    x = rng.normal(0, 0.05, n).astype(np.float32)
    spb = 60 / bpm

    def hit(t0, kind):
        s = int(t0 * SR)
        if s >= n:
            return
        L = min(n - s, int(0.15 * SR))
        tt = np.arange(L) / SR
        if kind == "kick":
            w = np.sin(2 * np.pi * (60 + 80 * np.exp(-tt * 30)) * tt) * np.exp(-tt * 20)
        elif kind == "snare":
            w = rng.normal(0, 1, L) * np.exp(-tt * 25) * 0.7
        else:
            w = rng.normal(0, 1, L) * np.exp(-tt * 80) * 0.25
        x[s:s + L] += w
    t, i = offset, 0
    while t < secs:
        hit(t, "kick" if i % 2 == 0 else "snare")
        hit(t, "hat")
        hit(t + spb / 2, "hat")
        t += spb
        i += 1
    tt = np.arange(n) / SR
    x += 0.2 * (np.sin(2 * np.pi * 220 * tt) + np.sin(2 * np.pi * 277 * tt))
    return x / np.abs(x).max() * 0.5


@pytest.mark.parametrize("bpm,offset", [(84, 0.1), (100, 0.0), (120, 0.31), (140, 0.2)])
def test_tempo_and_phase_on_a_drum_loop(bpm, offset):
    b = track(drum_loop(bpm, offset=offset))
    assert abs(b.bpm - bpm) < 0.5
    spb = 60 / bpm
    err = (b.t0_s - offset + spb / 2) % spb - spb / 2
    assert abs(err) < 0.025                         # 25 ms
    assert b.pulse > 0.2
    import json
    json.dumps({"bpm": b.bpm, "t0": b.t0_s, "pulse": b.pulse, "conf": b.confidence})   # plain floats


def test_noise_is_never_accepted():
    """White noise, fan hum and silence must fall back to the style's tempo."""
    import config
    from perception.ears import Ears
    ears = Ears(device="file:/dev/null")
    for seed in range(6):
        x = np.random.default_rng(seed).normal(0, 0.1, 12 * SR).astype(np.float32)
        b = track(x)
        assert b is None or not (b.pulse >= config.BEAT_MIN_PULSE and ears.consistent(x, b))


def test_fold_toward_the_style():
    assert fold_bpm(144, target=95) == (72, 0.5)      # salsa to a fast track: half time
    assert fold_bpm(62, target=120) == (124, 2.0)     # disco to a slow track: double time
    assert fold_bpm(100, target=95) == (100, 1.0)
    assert fold_bpm(170)[0] == 85                     # out of range: the half-time pulse


def test_ears_lock_from_a_file(tmp_path):
    import wave
    from perception.ears import Ears
    x = drum_loop(110, secs=6)
    p = tmp_path / "song.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    ears = Ears(device=f"file:{p}")
    try:
        t_start = time.time()
        lk = ears.lock(wait_s=8, min_s=4, window_s=6)
    finally:
        ears.stop()
    assert lk is not None and abs(lk.bpm - 110) < 1
    # the file's beats fall on t_start + k*spb; the lock's grid must agree in wall-clock time
    spb = 60 / 110
    err = (lk.next_beat(time.time()) - t_start + spb / 2) % spb - spb / 2
    assert abs(err) < 0.06


def test_song_words():
    from skills.dance_skill import SONG_STYLES, wants_song
    assert wants_song("dance salsa to this song")
    assert wants_song("listen to the music and dance along in a disco style")
    assert wants_song("dance to whatever's playing")
    assert not wants_song("dance salsa for 4 bars")
    assert SONG_STYLES.match("this song") and not SONG_STYLES.match("salsa")


def test_conductor_starts_on_a_song_beat():
    from dance.conductor import Conductor
    seen = {}

    class P:
        name = "legs"

        def play(self, timeline, t_start, cancel, on_kf=None):
            seen["t_start"] = t_start
            return []

        def state(self):
            return {}

        def stop(self):
            pass
    grid0, period = time.time() + 0.123, 0.5
    beat_at = lambda t: grid0 + np.ceil((t - grid0) / period) * period  # noqa: E731
    c = Conductor({"legs": P()})
    c.perform({"bpm": 120, "sections": [{"bars": 1, "mode": "unison", "car": "step", "lego": "wave"}]},
              where="robots", beat_at=beat_at)
    downbeat = seen["t_start"] + 4 * 0.5            # after the 4-beat count-in
    assert abs(((downbeat - grid0) / period) - round((downbeat - grid0) / period)) < 1e-6


def test_dance_style_to_this_song_end_to_end(gc, tmp_path, monkeypatch):
    """"dance salsa to this song": the style comes from the plan, the tempo and the first
    downbeat from the song (a 120 bpm loop replayed as the mic)."""
    import wave
    import config
    from perception.ears import Ears
    monkeypatch.setattr(config, "LISTEN_MIN_S", 5.0)
    monkeypatch.setattr(config, "LISTEN_WINDOW_S", 6.0)
    p = tmp_path / "song.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((drum_loop(120, secs=8) * 32767).astype("<i2").tobytes())
    gc.ears = Ears(device=f"file:{p}")
    t_song = time.time()                                   # the replay starts when the skill opens the mic
    plan = {"steps": [{"skill": "dance_style", "args": {"style": "salsa", "bars": 1, "bpm": 0, "where": "matrix"}}]}
    gc.submit("dance salsa to this song on the matrix", plan=plan)
    from tests_helpers import wait_for
    assert wait_for(lambda: any("heard the song" in m for _, m in gc.sent), timeout=25)
    msg = next(m for _, m in gc.sent if "heard the song" in m)
    assert "120 bpm" in msg                                # salsa (95) prefers 120 over 60
    d = gc.viz.job["dance"]
    assert d["bpm"] == 120
    downbeat = d["t_start"] + d["count_in"] * d["spb"]
    err = (downbeat - t_song + 0.25) % 0.5 - 0.25          # song beats at t_song + k * 0.5 s
    assert abs(err) < 0.08
    assert wait_for(lambda: not gc.ears.running, timeout=3)   # the mic closes after the dance


def test_song_commands_get_a_deterministic_plan():
    from skills.dance_skill import song_plan
    style = lambda t: (song_plan(t) or {"steps": [{"args": {"style": None}}]})["steps"][0]["args"]["style"]  # noqa: E731
    assert style("do a waltz to this song") == "Waltz"          # the fast path read this as stop
    assert style("dance like a ballerina to the music") == "Ballet"
    assert style("dance to this song") == ""                    # the song's tempo picks
    assert style("salsa to the music that's playing, on the led matrix") == "Salsa"
    assert song_plan("dance to this song")["steps"][0]["skill"] == "dance_to_music"
    assert style("dance a polka to this song") == "polka"       # not in the library: Wikipedia
    assert style("listen to the music and do a bollywood dance on the matrix") == "bollywood"   # the LLM did nothing
    assert style("can you dance along to what's playing") == ""
    assert song_plan("dance to this song then tell me on luca how in sync you were") is None
    assert song_plan("dance salsa for 4 bars") is None
    p = song_plan("dance tango to the music for 2 bars with the robots and the matrix")["steps"][0]["args"]
    assert p == {"style": "Tango", "where": "all"}
    from skills.dance_skill import song_bars
    assert song_bars("dance tango to the music for 2 bars") == 2 and song_bars("dance to this") == 8


def test_freestyle_picks_a_style_by_tempo():
    from skills.dance_skill import style_for_tempo
    assert style_for_tempo(124)["key"] == "disco"
    assert style_for_tempo(94)["key"] == "hip hop"
    assert style_for_tempo(110)["key"] == "breakdance"


def test_a_dropped_song_dance_is_added_back():
    from skills.dance_skill import ensure_song_dance
    heart = {"steps": [{"skill": "matrix_icon", "args": {"name": "heart"}}]}
    out = ensure_song_dance(heart, "show a heart and then dance to the music")
    assert [s["skill"] for s in out["steps"]] == ["matrix_icon", "dance_to_music"]
    assert ensure_song_dance(heart, "show a heart") is heart
    has = {"steps": [{"skill": "dance", "args": {}}, {"skill": "mqtt_publish", "args": {}}]}
    assert ensure_song_dance(has, "dance to this song then tell me on luca how in sync you were") is has


def test_clipping_is_detected_at_any_ceiling():
    from perception.ears import clipped
    x = drum_loop(110, secs=4)
    assert clipped(x) < 0.01
    loud = np.clip(x * 8, -0.125, 0.125)              # this webcam flat-tops at 0.125 before its gain
    assert clipped(loud) > 0.05
    assert clipped(np.zeros(16000, np.float32)) == 0.0
