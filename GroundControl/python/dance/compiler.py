"""Dance score (what the LLM writes) -> one timeline per motor group of the one robot.

The robot has wheels for legs, a motor at the waist and two arms (dance/body.py). The score
keeps the planner's field names: "car" is what the legs do, "lego" is what the arms do.

Score:
  {"bpm": 100, "sections": [{"bars": 2, "mode": "mirror", "car": "shimmy", "lego": "wave"}, ...]}
Optional (from the style library or the choreographer, never from the planner):
  score "meter" (3 or 4 beats per bar), "dancers" (1 or 2 stick figures), "style";
  section "rhythm" and "fig" per lane, for the stick figures (dance/figure.py).

Timeline keyframes carry both `beat` (relative to the first downbeat) and `t`
(seconds from the start of the count-in), so the conductor schedules in
seconds and the dashboard draws in beats.
"""
import config
from dance.moves import CAR_MOVES, LEGO_MOVES, MODES, Keyframe
from dance.rhythm import valid as valid_rhythm

BEATS_PER_BAR = 4          # the default meter
LANES = ("car", "lego")


class ScoreError(ValueError):
    pass


def normalize(score):
    """Clamp a score into the legal range (the grammar already enforces enums)."""
    # One decimal: a tempo heard from a song (perception/beats.py) is 124.6, and rounding it
    # to 125 drifts a beat grid by 0.1 s over 30 s. Planner tempos stay whole numbers.
    bpm = max(config.BPM_RANGE[0], min(config.BPM_RANGE[1], round(float(score.get("bpm", 100)), 1)))
    bpm = int(bpm) if bpm == int(bpm) else bpm
    meter = 3 if score.get("meter") == 3 else BEATS_PER_BAR
    # A whole song (dance/favorite.py, never the planner): longer limits than a planned phrase.
    song = bool(score.get("full_song"))
    max_secs, max_bars = (64, 16) if song else (config.MAX_SECTIONS, config.MAX_SECTION_BARS)
    max_s = config.MAX_SONG_S if song else config.MAX_DANCE_S
    secs = []
    for s in (score.get("sections") or [])[:max_secs]:
        if s.get("mode") not in MODES or s.get("car") not in CAR_MOVES or s.get("lego") not in LEGO_MOVES:
            raise ScoreError(f"bad section {s}")
        sec = {"bars": int(max(1, min(max_bars, int(s.get("bars", 1))))),
               "mode": s["mode"], "car": s["car"], "lego": s["lego"]}
        rhythm = {k: v for k, v in (s.get("rhythm") or {}).items() if k in LANES and valid_rhythm(v)}
        fig = {k: list(v)[:8] for k, v in (s.get("fig") or {}).items() if k in LANES and v}
        if rhythm:
            sec["rhythm"] = rhythm
        if fig:
            sec["fig"] = fig
        secs.append(sec)
    if not secs:
        raise ScoreError("no sections")
    # Respect the 60 s cap by dropping bars from the end.
    spb = 60.0 / bpm
    max_beats = int(max_s / spb) - config.COUNT_IN_BEATS - 1
    total = 0
    out = []
    for s in secs:
        b = s["bars"] * meter
        if total + b > max_beats:
            bars = (max_beats - total) // meter
            if bars <= 0:
                break
            s = dict(s, bars=bars)
            b = bars * meter
        out.append(s)
        total += b
    norm = {"bpm": bpm, "sections": out}
    if meter != BEATS_PER_BAR:
        norm["meter"] = meter
    if score.get("dancers") == 2:
        norm["dancers"] = 2
    if score.get("style"):
        norm["style"] = str(score["style"])[:40]
    if score.get("waist_words"):
        norm["waist_words"] = True
    if score.get("quality") in ("smooth", "sharp", "bouncy"):
        norm["quality"] = score["quality"]
    if score.get("feel"):
        norm["feel"] = str(score["feel"])[:20]
    if song:
        norm["full_song"] = True
    return norm


def compile_score(score, build=None, intensity=0.7, count_in=None):
    build = build or config.LEGO_BUILD
    score = normalize(score)
    meter = score.get("meter", BEATS_PER_BAR)
    # A bar of count-in: 4-3-2-1, or 3-2-1 for a waltz. 0 on a loop's later passes.
    ci = (config.COUNT_IN_BEATS if meter == BEATS_PER_BAR else meter) if count_in is None else count_in
    bpm = score["bpm"]
    spb = 60.0 / bpm
    car, lego, blocks = [], [], []
    start = 0
    for si, s in enumerate(score["sections"]):
        n = s["bars"] * meter
        mode, cm, lm = s["mode"], s["car"], s["lego"]

        def block(lane, name, st, beats, active):
            bl = {"lane": lane, "start": st, "beats": beats, "move": name, "mode": mode, "section": si,
                  "sec_start": start}
            if active:                     # the section's own move (not a rest inserted by the mode)
                for key in ("rhythm", "fig"):
                    if lane in s.get(key, {}):
                        bl[key] = s[key][lane]
            blocks.append(bl)

        # Blocks say which move each lane does when; the motor keyframes come from the
        # robot's pose stream below (dance/body.py). Lane "car" = the legs, "lego" = the arms:
        # the names the planner writes.
        def C(name, st, beats, mirror=False):
            block("car", name, st, beats, name == cm)

        def L(name, st, beats, mirror=False):
            block("lego", name, st, beats, name == lm)

        if mode == "unison":
            C(cm, start, n)
            L(lm, start, n)
        elif mode == "mirror":
            C(cm, start, n)
            L(lm, start, n, mirror=True)
        elif mode == "call_response":
            call = (meter + 1) // 2                     # 2 + 2 beats, or 2 + 1 in 3/4
            for bar in range(s["bars"]):
                b0 = start + bar * meter
                C(cm, b0, call)
                C("freeze", b0 + call, meter - call)
                L("freeze", b0, call)
                L(lm, b0 + call, meter - call)
        elif mode == "canon":
            C(cm, start, n)
            L("freeze", start, 1)
            L(lm, start + 1, n - 1)
        elif mode == "solo_car":
            C(cm, start, n)
            L("freeze", start, n)
        elif mode == "solo_lego":
            C("freeze", start, n)
            L(lm, start, n)
        start += n
    total_beats = start

    # The one robot: legs (wheels), waist and arms, all from the same pose stream as the figure.
    from dance.body import quality_for, robot_timelines
    from dance.figure import robot_track
    track = robot_track(blocks, total_beats, meter, waist_words=bool(score.get("waist_words")))
    quality = quality_for(score)
    body = robot_timelines(track, spb, meter, bpm, style=score.get("style"), quality=quality)
    legs = [Keyframe(b, a, p, "legs") for a, b, p in body["legs"]]
    waist = [Keyframe(b, a, p, "waist") for a, b, p in body["waist"]]
    arms = [Keyframe(b, a, p, "arms") for a, b, p in body["arms"]]
    car, lego = legs, arms

    # Matrix: the count-in, a flash on every downbeat, a check at the end.
    mat = []
    for i in range(ci):
        mat.append(Keyframe(-ci + i, "matrix",
                            {"digit": str(ci - i)}, "count-in"))
    for b in range(0, total_beats, meter):
        mat.append(Keyframe(b, "matrix", {"icon": "note"}, "downbeat"))
        mat.append(Keyframe(b + 0.5, "matrix", {"clear": True}, "downbeat"))
    car.extend(mat)

    # Finish: everything home and still.
    car.append(Keyframe(total_beats, "wheels", {"l": 0, "r": 0}, "end"))
    car.append(Keyframe(total_beats, "matrix", {"icon": "check"}, "end"))
    lego.append(Keyframe(total_beats, "pose", {"a": 0, "b": 0, "speed": 50}, "end"))
    waist.append(Keyframe(total_beats, "waist", {"angle": 0, "speed": 50}, "end"))

    def finish(kfs):
        kfs.sort(key=lambda k: (k.t, k.action != "matrix"))
        out = []
        for i, k in enumerate(kfs):
            d = k.as_dict()
            d["i"] = i
            d["beat"] = d.pop("t")
            d["t"] = round((d["beat"] + ci) * spb, 4)
            out.append(d)
        return out

    legs_t, waist_t, arms_t = finish(car), finish(waist), finish(lego)
    seconds = (total_beats + ci) * spb
    if seconds > (config.MAX_SONG_S if score.get("full_song") else config.MAX_DANCE_S) + 1e-6:
        raise ScoreError(f"dance too long: {seconds:.1f}s")
    return {"bpm": bpm, "spb": spb, "beats": total_beats, "count_in": ci, "meter": meter,
            "dancers": score.get("dancers", 1), "style": score.get("style"),
            "seconds": round(seconds, 3), "score": score, "blocks": blocks,
            "quality": quality, "amplitude": body["amplitude"],
            "timelines": {"legs": legs_t, "waist": waist_t, "arms": arms_t}}
