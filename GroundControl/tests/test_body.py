"""The one robot (dance/body.py): style and tempo must change how it moves, within motor limits."""
from dance import styles
from dance.body import ARM_MIN_S, ARM_RANGE, WAIST_RANGE, amplitude
from dance.compiler import compile_score


def style_dance(name, bpm=0, bars=4, **extra):
    return compile_score({**styles.score_for(styles.match(name), bars, bpm), **extra})


def arms(c):
    return [k for k in c["timelines"]["arms"] if k["action"] == "pose"]


def test_slow_music_moves_bigger_than_fast_music():
    assert amplitude(60) > amplitude(120) > amplitude(160)
    slow, fast = style_dance("disco", bpm=70), style_dance("disco", bpm=150)
    peak = lambda c: max(max(k["params"]["a"], k["params"]["b"]) for k in arms(c))  # noqa: E731
    assert peak(slow) > peak(fast)


def test_style_quality_changes_how_moves_travel():
    smooth, sharp = style_dance("ballet"), style_dance("robot")
    assert smooth["quality"] == "smooth" and sharp["quality"] == "sharp"
    mean = lambda c: sum(k["params"]["speed"] for k in arms(c)[:-1]) / max(1, len(arms(c)) - 1)  # noqa: E731
    assert mean(smooth) < 60 < mean(sharp)                  # legato port de bras vs. robot hits


def test_styles_look_different_on_the_motors():
    sigs = {}
    for name in ("waltz", "salsa", "hip hop", "ballet", "breakdance"):
        c = style_dance(name, bars=2)
        sigs[name] = tuple((k["beat"], k["params"]["a"], k["params"]["b"]) for k in arms(c))
    assert len(set(sigs.values())) == len(sigs)


def test_waist_words_add_a_twist():
    plain = compile_score({"bpm": 100, "sections": [{"bars": 2, "mode": "unison", "car": "step", "lego": "pump"}]})
    hips = compile_score({"bpm": 100, "waist_words": True,
                          "sections": [{"bars": 2, "mode": "unison", "car": "step", "lego": "pump"}]})
    moves = lambda c: [k for k in c["timelines"]["waist"] if k["params"]["angle"]]  # noqa: E731
    assert not moves(plain) and len(moves(hips)) >= 4


def test_motor_limits_hold_for_every_style_and_tempo():
    for name in styles.PROFILES:
        for bpm in (60, 110, 160):
            c = style_dance(name, bpm=bpm, bars=8)
            spb = c["spb"]
            poses = arms(c)
            for k in poses:
                assert ARM_RANGE[0] <= k["params"]["a"] <= ARM_RANGE[1] and 1 <= k["params"]["speed"] <= 100
            ts = [k["beat"] * spb for k in poses if k["move"] != "end"]
            hits = [t for i, t in enumerate(ts) if i == 0 or t - ts[i - 1] > 1e-9]
            # rebounds sit halfway between hits; real hits never come faster than the motors allow
            for k in c["timelines"]["waist"]:
                assert WAIST_RANGE[0] <= k["params"]["angle"] <= WAIST_RANGE[1]
            for k in c["timelines"]["legs"]:
                if k["action"] == "wheels":
                    assert abs(k["params"]["l"]) <= 255 and abs(k["params"]["r"]) <= 255
            assert all(b - a >= ARM_MIN_S / 2 - 1e-6 for a, b in zip(hits, hits[1:])), (name, bpm)
