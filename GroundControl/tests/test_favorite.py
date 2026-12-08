"""The favourite song (Paper Planes) and "keep dancing".

No song audio lives in the repo, so song finding is tested on a synthetic track (random hits
in random bands on an 86 bpm grid) built into a reference at test time, exactly as
tools/songs/make_reference.py builds the real one."""
import copy
import time
import wave

import numpy as np
import pytest

from perception.beats import SR

BPM = 86.0
T0 = 0.5


def synth_song(secs=60, seed=3):
    """Hits on a 16th-note grid at 86 bpm, each a short burst of band-limited noise in one of 8
    bands, so every few seconds of it is different from every other."""
    rng = np.random.default_rng(seed)
    x = np.zeros(int(secs * SR), np.float32)
    s16 = 60 / BPM / 4
    n = int((secs - T0) / s16)
    burst = int(0.05 * SR)
    env = np.exp(-np.arange(burst) / (0.012 * SR)).astype(np.float32)
    lo = np.geomspace(150, 6000, 9)
    for k in range(n):
        if rng.random() < 0.45:
            continue
        b = rng.integers(0, 8)
        noise = rng.normal(0, 1, burst).astype(np.float32)
        f = np.fft.rfft(noise)
        fr = np.fft.rfftfreq(burst, 1 / SR)
        f[(fr < lo[b]) | (fr > lo[b + 1])] = 0
        hit = np.fft.irfft(f, burst).astype(np.float32) * env
        i = int((T0 + k * s16) * SR)
        x[i:i + burst] += hit / (np.abs(hit).max() + 1e-9) * (0.3 if k % 4 == 0 else 0.15)
    return x


def write_wav(path, x):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


@pytest.fixture
def song_ref(tmp_path, monkeypatch):
    """A reference for the synthetic song, saved like the real one, standing in for paper_planes."""
    from dance import favorite as fav
    from perception import songid
    x = synth_song()
    flux = songid.band_flux(x)
    scale = float(flux.max()) / 255
    np.savez_compressed(tmp_path / "test_song.npz", flux=np.round(flux / scale).astype(np.uint8), scale=scale,
                        t0_s=T0, period_s=60 / BPM, duration_s=len(x) / SR)
    monkeypatch.setattr(songid, "SONGS", tmp_path)
    monkeypatch.setattr(fav, "REF", "test_song")
    return x, songid.Reference.load("test_song")


def test_locate_finds_the_position_at_a_slightly_wrong_rate(song_ref):
    from perception import songid
    x, ref = song_ref
    rng = np.random.default_rng(0)
    for start, speed in ((5.0, 1.0), (23.3, 1.006), (41.7, 0.993)):
        clip = x[int(start * SR):int((start + 10 * speed) * SR)]
        # the mic's clock is off by `speed`: the clip holds 10*speed s of song in 10 s of samples
        clip = np.interp(np.linspace(0, len(clip) - 1, 10 * SR), np.arange(len(clip)), clip).astype(np.float32)
        clip = clip + rng.normal(0, 0.02, len(clip)).astype(np.float32)
        m = songid.locate(clip, SR, ref)
        assert m is not None and abs(m.pos_s - start) < 0.03, (start, m)


def test_another_song_is_not_the_favourite(song_ref):
    from perception import songid
    _, ref = song_ref
    other = synth_song(secs=12, seed=11)
    assert songid.locate(other, SR, ref) is None
    assert songid.locate(np.random.default_rng(1).normal(0, 0.05, 12 * SR).astype(np.float32), SR, ref) is None


def test_the_routine_covers_the_song_and_hits_the_gunshots():
    from dance import favorite as fav
    from dance.compiler import compile_score
    secs = fav.bar_sections()
    assert secs[0][0] == 0 and secs[-1][0] + secs[-1][3]["bars"] == fav.END_BAR
    for b in range(fav.END_BAR):
        sb = fav.start_bar(b)
        assert sb >= b and (fav.part_at(sb) != "chorus" or (sb - 20) % 2 == 0)
        compile_score(fav.score_from(sb))               # every entry point compiles
    whole = compile_score(fav.score_from(0))
    assert whole["beats"] == 4 * fav.END_BAR and whole["seconds"] < 240
    c = compile_score(fav.score_from(20, 22), count_in=0)
    arms = {k["beat"]: k["params"] for k in c["timelines"]["arms"]}
    assert all(b in arms for b in (1.5, 2.0, 2.5, 3.0))            # bang bang bang bang
    assert arms[4.0]["a"] > 100 and arms[4.0]["b"] > 100            # arms up on the ka-ching
    legs = {k["beat"]: k["params"] for k in c["timelines"]["legs"] if k["action"] == "wheels"}
    assert legs[4.0]["l"] == -legs[4.0]["r"] != 0                   # and a turn


def test_favourite_words():
    from skills.dance_skill import asks_favorite, favorite_plan, wants_favorite
    assert wants_favorite("dance to your favorite song")
    assert wants_favorite("Dance to your favourite song on the matrix")
    assert wants_favorite("dance to paper planes by MIA")
    assert not wants_favorite("what's your favorite song?")
    assert asks_favorite("what's your favorite song?") and asks_favorite("What is your favourite song")
    assert not asks_favorite("dance to your favorite song")
    assert favorite_plan("dance to your favorite song on the matrix")["steps"] == [
        {"skill": "dance_favorite", "args": {"where": "matrix"}}]
    assert favorite_plan("dance to your favorite song then tell me how it went") is None


def test_a_planned_compound_command_gets_the_favourite_dance():
    from skills.dance_skill import ensure_favorite
    plan = {"steps": [{"skill": "dance", "args": {"bpm": 100, "sections": [], "where": "robots"}},
                      {"skill": "mqtt_publish", "args": {"topic": "luca", "message": "done"}}]}
    out = ensure_favorite(plan, "dance to your favorite song then send done on luca")
    assert [s["skill"] for s in out["steps"]] == ["dance_favorite", "mqtt_publish"]
    out = ensure_favorite({"steps": [{"skill": "mqtt_publish", "args": {}}]}, "dance to paper planes then say hi")
    assert out["steps"][0]["skill"] == "dance_favorite"


def test_keep_dancing_words():
    from skills.dance_skill import keeps_going, loop_count
    for t in ("keep dancing", "Keep going!", "continue dancing", "don't stop", "ok keep dancing to this song",
              "carry on"):
        assert keeps_going(t), t
        assert loop_count(t) == 0, t                     # until STOP
    for t in ("keep dancing then tell me the time", "keep the lights on", "stop", "continue the story"):
        assert not keeps_going(t), t


def test_keep_dancing_plan(monkeypatch):
    from skills import dance_skill as ds
    monkeypatch.setattr(ds, "LAST_DANCE", {})
    assert ds.keep_plan("keep dancing")["steps"][0]["skill"] == "dance_to_music"
    ds.LAST_DANCE.update(score={"bpm": 100, "sections": []}, where="robots", label="disco")
    assert ds.keep_plan("keep dancing")["steps"][0]["skill"] == "dance_previous"
    assert ds.keep_plan("dance salsa") is None


class FakeConductor:
    def __init__(self):
        self.calls = []

    def perform(self, score, cancel=None, where="robots", count_in=None, beat_at=None, **_):
        from dance.compiler import compile_score
        comp = compile_score(score, count_in=count_in)
        t_start = time.time() + 0.6
        if beat_at is not None:
            lead = comp["count_in"] * comp["spb"]
            t_start = beat_at(t_start + lead) - lead
        self.calls.append({"score": copy.deepcopy(score), "t_start": t_start, "count_in": comp["count_in"], "spb": comp["spb"]})
        return {"seconds": comp["seconds"], "beats": comp["beats"], "completed": True}


def make_ctx(ears, conductor):
    from skills.context import Ctx
    from status import Status
    sent = []
    ctx = Ctx(hal=None, matrix=None, publish=lambda t, m: sent.append(m), status=Status(), conductor=conductor,
              ears=ears, question="dance to your favorite song", reply_to="luca")
    return ctx, sent


def test_dance_favourite_joins_the_song_on_the_right_bar(song_ref, tmp_path, monkeypatch):
    """The synthetic song replayed from 20 s in, as the mic: the dance must start on a bar of
    the song, with the count-in ending on that bar's downbeat in wall-clock time."""
    from dance import favorite as fav
    from perception.ears import Ears
    from skills import dance_skill as ds
    x, ref = song_ref
    monkeypatch.setattr(ds, "FAV_MIN_S", 6.0)
    monkeypatch.setattr(ds, "FAV_WINDOW_S", 6.0)
    write_wav(tmp_path / "mic.wav", x[int(20 * SR):])
    ears = Ears(device=f"file:{tmp_path / 'mic.wav'}")
    cond = FakeConductor()
    ctx, sent = make_ctx(ears, cond)
    t_play = time.time()                              # the replay starts when the skill opens the mic
    r = ds.dance_favorite(ctx, "robots")
    assert r["in_sync"] and len(cond.calls) == 1
    call = cond.calls[0]
    bar = r["joined_bar"]
    downbeat = call["t_start"] + call["count_in"] * call["spb"]
    song_t = 20 + (downbeat - t_play)                  # where the song is when the dance's bar 1 hits
    assert abs(song_t - fav.bar_time(bar, ref.t0_s, ref.period_s)) < 0.08
    assert call["score"]["sections"] == fav.score_from(bar)["sections"]
    assert "joined at bar" in sent[-1] and "Paper Planes" in sent[-1]
    assert not ears.running


def test_dance_favourite_from_memory_without_a_mic():
    from skills import dance_skill as ds
    cond = FakeConductor()
    ctx, sent = make_ctx(None, cond)
    r = ds.dance_favorite(ctx, "robots")
    assert not r["in_sync"] and r["joined_bar"] == 0 and cond.calls[0]["count_in"] == 4
    assert "from memory at 86 bpm" in sent[-1]


def test_keep_dancing_picks_up_a_song_between_passes(tmp_path, monkeypatch):
    """dance_previous with "keep dancing": the first pass starts at once at the old tempo; a
    120 bpm loop is playing, so the next pass is on its beat."""
    import config
    from perception.ears import Ears
    from skills import dance_skill as ds
    from test_beats import drum_loop
    monkeypatch.setattr(config, "LISTEN_MIN_S", 5.0)
    monkeypatch.setattr(config, "LISTEN_WINDOW_S", 6.0)
    write_wav(tmp_path / "loop.wav", drum_loop(120, secs=20))
    monkeypatch.setattr(ds, "LAST_DANCE", {})
    ds.remember({"bpm": 100, "sections": [{"bars": 1, "mode": "unison", "car": "step", "lego": "wave"}]},
                "robots", "disco")

    class SlowConductor(FakeConductor):
        def perform(self, score, **kw):
            r = super().perform(score, **kw)
            time.sleep(6.5 if len(self.calls) == 1 else 0.2)   # the first pass lets the mic fill
            if len(self.calls) >= 3:
                ctx.cancel.set()                               # "stop"
            return r
    cond = SlowConductor()
    ctx, sent = make_ctx(Ears(device=f"file:{tmp_path / 'loop.wav'}"), cond)
    ctx.question = "keep dancing"
    with pytest.raises(ds.Cancelled):
        ds.dance_previous(ctx)
    assert cond.calls[0]["score"]["bpm"] == 100 and cond.calls[0]["count_in"] == 4
    assert cond.calls[1]["score"]["bpm"] == 120                # the song's tempo (100 folds to 120, not 60)
    assert not ctx.ears.running


def test_core_answers_the_favourite_song_question(gc):
    from tests_helpers import wait_for
    gc.submit("what's your favorite song?")
    assert wait_for(lambda: any("Paper Planes by M.I.A." in m for _, m in gc.sent), timeout=5)


def test_a_correction_needs_a_clearly_better_place(song_ref):
    """While dancing, a match elsewhere moves the dance only if it beats the dance's own place."""
    from perception import songid
    x, ref = song_ref
    clip = x[int(30 * SR):int(40 * SR)]
    right = songid.locate(clip, SR, ref, expect_s=30.0)
    assert right.score - right.expected < 0.01                       # where the dance is: no reason to move
    wrong = songid.locate(clip, SR, ref, expect_s=12.0)
    assert wrong.score - wrong.expected > 0.1                        # the dance is lost: move
