"""The duet as ONE planner skill. The LLM writes a short score; deterministic
code compiles and performs it. Result feeds {dance.*} placeholders."""
import copy
import re
import time

import config
from dance import styles
from dance.moves import CAR_MOVES, LEGO_MOVES, MODES
from skills.context import Cancelled, SkillError
from skills.registry import REGISTRY, Arr, Enum, Int, Obj, Str, skill

SECTION = Obj({"bars": Int(1, config.MAX_SECTION_BARS), "mode": Enum(MODES),
               "car": Enum(CAR_MOVES), "lego": Enum(LEGO_MOVES)})


WHERE = Enum(["robots", "matrix", "all"], default="robots")   # older plans without it still work

# Looping is read from the user's own words, not from a plan argument: the planner
# (and the fine-tuned model) only writes one phrase of 1-8 bars, and "loop it" is
# unambiguous enough that deterministic code shouldn't depend on the model noticing.
_LOOP = re.compile(r"\b(loop\w*|on repeat|repeat\w*|over and over|again and again|forever|non-?stop|"
                   r"continuous\w*|keep (on )?(dancing|going|it going|grooving|moving)|"
                   r"continue (dancing|the dance|grooving)|carry on( dancing)?|don'?t stop|"
                   r"until i (say )?stop|till i (say )?stop)\b", re.I)
_NUMWORD = {"once": 1, "twice": 2, "thrice": 3, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
            "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_COUNT = re.compile(r"\b(\d+|once|twice|thrice|two|three|four|five|six|seven|eight|nine|ten)\s*(times|x|loops|rounds|passes)?\b",
                    re.I)


def loop_count(text):
    """-> passes to play: 1 (no loop word), N ("loop it 3 times", "repeat twice"),
    or 0 = until STOP / MAX_LOOP_S ("loop a dance", "dance until I say stop")."""
    m = _LOOP.search(text or "")
    if not m:
        return 1
    # The count belongs to the loop only within the same clause ("loop the dance on the
    # matrix 2 times"), not to another action ("loop a dance, then spin 3 times").
    bounds = [0] + [x.end() for x in re.finditer(r"[.,;!?]|\bthen\b", text)] + [len(text)]
    lo = max(b for b in bounds if b <= m.start())
    hi = min([b for b in bounds if b > m.end()] or [len(text)])
    c = _COUNT.search(text[lo:hi])
    if c and (c.group(2) or c.group(1).lower() in ("once", "twice", "thrice")):
        n = c.group(1).lower()
        return max(1, min(config.MAX_LOOPS, int(n) if n.isdigit() else _NUMWORD[n]))
    return 0


# The one robot (dance/body.py): words about the waist give every step a hip twist, and
# words about how to move set the quality, over the style's default.
_WAIST = re.compile(r"\b(hips?|waist|twist\w*|sway\w*|shimmy your|wiggle your|shake your|torso|belly)\b", re.I)
_QUALITY = [(re.compile(r"\b(smooth\w*|flowing|gentl\w*|graceful\w*|soft\w*|slow and)\b", re.I), "smooth"),
            (re.compile(r"\b(sharp\w*|robotic\w*|punch\w*|staccato|hard[- ]hitting|crisp\w*|stiff\w*)\b", re.I), "sharp"),
            (re.compile(r"\b(bounc\w*|spring\w*|groov\w*|playful\w*|happy|energetic\w*)\b", re.I), "bouncy")]
ROBOT_WORDS = {"unison": "legs, waist and arms together", "mirror": "arms mirroring the legs",
               "call_response": "legs calling, arms answering", "canon": "arms a beat behind the legs",
               "solo_car": "a legs solo", "solo_lego": "an arms solo"}


def body_words(text, score):
    """Fold the user's body and movement words into the score."""
    if _WAIST.search(text or ""):
        score["waist_words"] = True
    for rx, q in _QUALITY:
        if rx.search(text or ""):
            score["quality"] = q
            break
    return score


def _loop_note(ctx):
    n = loop_count(ctx.question)
    return "" if n == 1 else f", looping {n} times" if n else ", looping until STOP"


# ---- dancing to the song that's playing. Like looping, this is read from the user's words:
# "dance salsa to this song" reaches the planner as a plain dance_style, and the webcam's mic
# (perception/ears.py) supplies the tempo and the beat phase. The style keeps its moves, feel
# and sections; the song sets when they happen.
_SONG = re.compile(r"\b(this|that|the|my|current) (song|music|track|tune|record)\b|\bto (the )?music\b|"
                   r"\blisten\w*\b|\b(what'?s|whatever'?s|what is) playing\b|\bdance along\b|"
                   r"\b(to|on) the beat\b", re.I)
SONG_STYLES = re.compile(r"^\s*(the |this |that |my )?(song|music|track|tune|beat|record|freestyle)s?\s*$", re.I)


def wants_song(text):
    return bool(_SONG.search(text or ""))


_MOVE = re.compile(r"\b(danc\w*|groov\w*|bop\w*|boogie|bust a move|move to|jam\w* (out )?to|do (a|the)\b)", re.I)
_CHAIN = re.compile(r"\b(then|after(wards)?|tell|send|reply|publish|report|say|type|write|show)\b|[;]", re.I)
# A style outside the library, named in the words: "in a bollywood style", "a polka dance",
# "dance a polka to this song", "do the hokey pokey to the music".
_STYLE_NAMED = [
    re.compile(r"\b(?:in an?|like an?|do an?|do the|an?)\s+([a-z-]+(?:\s+[a-z-]+)?)\s+(?:style|dance|dancer)\b", re.I),
    re.compile(r"\b(?:dance|do)\s+(?:a|an|the|some)\s+([a-z-]+(?:\s+[a-z-]+)?)\s+(?:to|on|along)\b", re.I),
]
_NOT_A_STYLE = {"little", "bit", "little bit", "dance", "song", "happy", "fun", "cool", "quick", "short", "long", "new"}


def style_in(text):
    """-> the style the words name: a library name, another style's name, or "" for none."""
    profile = styles.match_text(text)
    if profile:
        return profile["name"]
    for rx in _STYLE_NAMED:
        m = rx.search(text or "")
        if m and m.group(1).lower() not in _NOT_A_STYLE:
            return m.group(1).lower()
    return ""


def song_plan(text):
    """A single-clause "dance to this song" command -> a dance_to_music plan, with no LLM and no
    fast-path classifier (which never saw song words: it read "do a waltz to this song" as
    stop, and the planner returned nothing for "listen to the music and do a bollywood dance").
    Compound commands ("... then tell me how in sync you were") go to the planner; their dance
    still listens, because the song words are still in the question."""
    t = (text or "").strip()
    style = style_in(t)
    if not (wants_song(t) and (_MOVE.search(t) or style)) or _CHAIN.search(t):
        return None
    where = ("all" if re.search(r"\b(robots and (the )?(led )?matrix|everything|everywhere|both)\b", t, re.I) else
             "matrix" if re.search(r"\b(matrix|leds?|stick figure|screen|display)\b", t, re.I) else "robots")
    return {"think": "dance to the song", "steps": [{"skill": "dance_to_music", "args": {
        "style": style, "where": where}}]}


# "keep dancing": the previous dance, looped until STOP, on the song's beat if one is playing
# (dance_previous listens between passes). Only when that's the whole command.
_KEEP = re.compile(r"^\W*((ok(ay)?|now|please|robot|hey|just|and)\W+)*(keep|continue|carry on|go on|don'?t stop|"
                   r"never stop)\b", re.I)
_KEEP_WORDS = set("""keep keeps continue carry go on don't dont stop never dancing dance grooving groove moving going
it up please ok okay now robot hey just and to this that the song music track tune beat along with""".split())


def keeps_going(text):
    """"keep dancing", "continue", "don't stop": nothing else in the words."""
    t = (text or "").strip()
    words = re.findall(r"[a-z']+", t.lower())
    return bool(_KEEP.search(t)) and bool(words) and all(w in _KEEP_WORDS for w in words)


def keep_plan(text):
    """-> the plan for "keep dancing": the previous dance if there is one, else a freestyle to
    whatever is playing (dance_to_music), else None (nothing to keep doing)."""
    if not keeps_going(text):
        return None
    if LAST_DANCE:
        return {"think": "keep dancing", "steps": [{"skill": "dance_previous", "args": {}}]}
    return {"think": "keep dancing", "steps": [{"skill": "dance_to_music", "args": {"style": "", "where": "robots"}}]}


# The robot's favourite song (dance/favorite.py): "dance to your favourite song", "dance to
# paper planes". The planner was never trained on it, so the route is deterministic.
_FAV = re.compile(r"\b(your|ur|the robot'?s|its|robot'?s) (very |all[- ]time )?(fav(ou?rite)?|fave|best[- ]loved) "
                  r"(song|track|tune|music|jam)\b|\bpaper ?planes?\b", re.I)
_ASK_FAV = re.compile(r"\b(what'?s|what is|which is|which|what|tell me|name)\b.{0,30}\b(fav(ou?rite)?|fave) "
                      r"(song|track|tune|music|jam)\b|\bdo you have a (fav(ou?rite)?|fave) (song|track)\b", re.I)


def wants_favorite(text):
    t = text or ""
    return bool(_FAV.search(t)) and bool(_MOVE.search(t) or re.search(r"\b(perform|play|put on)\b", t, re.I))


def asks_favorite(text):
    """"What's your favourite song?" (and no dancing asked for)."""
    return bool(_ASK_FAV.search(text or "")) and not wants_favorite(text)


def favorite_answer():
    from dance import favorite as fav
    return (f"{fav.NAME} by {fav.ARTIST} ({fav.YEAR}). Play it near my webcam and say "
            f"\"dance to your favourite song\": I find where it is in the song and dance my routine for it, "
            f"gunshots and all.")


def _where(t):
    return ("all" if re.search(r"\b(robots and (the )?(led )?matrix|everything|everywhere|both)\b", t, re.I) else
            "matrix" if re.search(r"\b(matrix|leds?|stick figure|screen|display)\b", t, re.I) else "robots")


def favorite_plan(text):
    t = (text or "").strip()
    if not wants_favorite(t) or _CHAIN.search(t):
        return None
    return {"think": "dance to my favourite song", "steps": [{"skill": "dance_favorite", "args": {"where": _where(t)}}]}


def ensure_favorite(plan, text):
    """A compound command about the favourite song, planned by the LLM: its dance steps become
    dance_favorite (the planner doesn't know the skill), or one is added first."""
    if not wants_favorite(text) or not plan:
        return plan
    steps, out, done = list(plan.get("steps") or []), [], False
    for st in steps:
        if st.get("skill") in DANCE_SKILLS:
            if not done:
                out.append({"skill": "dance_favorite", "args": {"where": st.get("args", {}).get("where") or _where(text)}})
                done = True
            continue
        out.append(st)
    if not done:
        out.insert(0, {"skill": "dance_favorite", "args": {"where": _where(text)}})
    return {**plan, "steps": out}


DANCE_SKILLS = {"dance", "dance_style", "dance_to_music", "dance_previous", "dance_favorite"}


def ensure_song_dance(plan, text):
    """The planner sometimes drops the dance from a compound song command ("show a heart and
    then dance to the music" came back as just the heart). If the words ask to dance to the
    music and the plan has no dance step, add one at the end, where "and then" puts it."""
    if not plan or not (wants_song(text) and (_MOVE.search(text or "") or style_in(text))):
        return plan
    steps = plan.get("steps") or []
    if any(st.get("skill") in DANCE_SKILLS for st in steps):
        return plan
    t = text or ""
    where = ("all" if re.search(r"\b(robots and (the )?(led )?matrix|everything|everywhere|both)\b", t, re.I) else
             "matrix" if re.search(r"\b(matrix|leds?|stick figure|screen|display)\b", t, re.I) else "robots")
    return {**plan, "steps": steps + [{"skill": "dance_to_music", "args": {"style": style_in(t), "where": where}}]}


def song_bars(text):
    """Bars for a song dance: from the words ("for 2 bars"), else the longest phrase (8)."""
    m = re.search(r"\b(\d)[ -]?bars?\b", text or "")
    return int(m.group(1)) if m and 1 <= int(m.group(1)) <= 8 else 8


def start_listening(ctx, force=False):
    """Open the mic as early as possible, so the ears fill while the LLM choreographs."""
    if ctx.ears is None or not (force or wants_song(ctx.question)):
        return False
    return ctx.ears.start()


def listen(ctx):
    """-> a beat Lock from the webcam mic, or None."""
    prev_doing = ctx.status.get("doing")
    ctx.status.set_state("DANCING", "Listening to the song for its beat")
    try:
        return ctx.ears.lock(cancel=ctx.cancel)
    finally:
        ctx.status.update(doing=prev_doing)


def style_for_tempo(bpm):
    """"Dance to this song" with no style: the solo dance-floor style whose own tempo is nearest
    the song's (up to an octave), so a 124 bpm track gets disco and a 95 bpm one hip hop.
    Ties go to the earlier style in the list."""
    import math
    best = None
    for key in FREESTYLE:
        p = styles.PROFILES[key]
        d = min(abs(math.log2(bpm * f / p["bpm"])) for f in (0.5, 1, 2))
        if best is None or d < best[0] - 1e-9:
            best = (d, key)
    return {"key": best[1], **styles.PROFILES[best[1]]}


FREESTYLE = ["disco", "hip hop", "samba", "breakdance", "robot"]     # 120, 95, 100, 110, 100 bpm


def song_lock(ctx, score, lk=None):
    """Lock onto the song's beat and set the score's tempo from it.
    -> (beat_at, note): beat_at(t) for the conductor (None = no lock), note for the reply."""
    from perception.beats import fold_bpm
    if lk is None:
        lk = listen(ctx)
    if lk is None:
        why = (ctx.ears.error and "the microphone didn't open"
               or ctx.ears.too_loud and "the music was too loud for my microphone (it clipped; turn it down "
                                        "or move it back from the camera)"
               or "I couldn't hear a clear beat")
        return None, f"{why}, so I danced at the style's own tempo"
    bpm, factor = fold_bpm(lk.bpm, target=score.get("bpm"), lo=config.BPM_RANGE[0], hi=config.BPM_RANGE[1])
    b1 = round(bpm, 1)
    score["bpm"] = int(b1) if b1 == int(b1) else b1          # "121 bpm", not "121.0"
    ratio = {0.5: ", one step every two beats", 2.0: ", two steps per beat"}.get(factor, "")
    note = f"I heard the song at {lk.bpm:.0f} bpm and danced on its beat{ratio}"
    ctx.status.update(ears={"bpm": round(lk.bpm, 1), "pulse": round(lk.pulse, 3)})
    state = {"lock": lk}

    def beat_at(t):
        return state["lock"].next_beat(t)

    def relock():
        """Between loop passes: refresh the phase from the newest audio, if it agrees on the tempo."""
        new = ctx.ears.lock(wait_s=1.0, min_s=4.0, cancel=ctx.cancel)
        if new is not None and abs(new.period_s - lk.period_s) / lk.period_s < 0.02:
            state["lock"] = new
    beat_at.relock = relock
    return beat_at, note


def perform_looped(ctx, score, where, beat_at=None, listen=False):
    """Play the score once, or loop it (no count-in after the first pass) until the
    requested passes, STOP, or MAX_LOOP_S. Returns the last pass's report + loop info.
    beat_at: the song's beat grid (song_lock), refreshed before every pass after the first.
    listen: no beat yet, but the mic is open ("keep dancing"): between passes, if a song's
    beat has appeared, the next passes take its tempo (folded) and its downbeat."""
    passes = loop_count(ctx.question)
    t0, done, r, heard = time.time(), 0, None, ""
    while True:
        if beat_at is not None and done:
            beat_at.relock()
        elif listen and done and ctx.ears is not None:
            lk = ctx.ears.lock(wait_s=1.0, cancel=ctx.cancel)       # the audio heard during the last pass
            if lk is not None:
                beat_at, heard = song_lock(ctx, score, lk)
                ctx.status.set_state("DANCING", f"Dancing on the song's beat at {score['bpm']} bpm" + _loop_note(ctx))
        r = ctx.conductor.perform(score, cancel=ctx.cancel, where=where, count_in=None if done == 0 else 0,
                                  beat_at=beat_at)
        done += 1
        if ctx.cancel.is_set() or (passes and done >= passes):
            break
        if time.time() - t0 + r.get("seconds", 0) > config.MAX_LOOP_S:
            break
    out = {**r, "loops": done, "looped": passes != 1}
    if heard:
        out["heard"] = heard
    return out


@skill("dance",
       "dance; where: robots, matrix (a stick figure on the LED matrix) or all; sets {dance.max_sync_error_ms}",
       args={"bpm": Int(*config.BPM_RANGE), "sections": Arr(SECTION, 1, config.MAX_SECTIONS), "where": WHERE},
       sig=f"bpm {config.BPM_RANGE[0]}..{config.BPM_RANGE[1]}, sections: [{{bars 1..{config.MAX_SECTION_BARS}, "
           f"mode, car, lego}}], where: robots|matrix|all",
       ns="dance", motor=True, timeout_s=config.MAX_LOOP_S + 10,
       returns=["max_sync_error_ms", "mean_sync_error_ms", "completed"])
def dance(ctx, bpm, sections, where):
    if ctx.conductor is None:
        raise SkillError("no conductor")
    prev = ctx.status.get("state")
    ctx.status.set_state("DANCING", f"Dancing {sum(s['bars'] for s in sections)} bars at {bpm} bpm"
                                    + (" on the LED matrix" if where == "matrix" else "") + _loop_note(ctx))
    try:
        # A style named in the user's words wins over a generic plan: "two breakdancers" can
        # reach the planner as "break" + "d" + "ancers" and come back as a plain dance.
        profile = styles.match_text(ctx.question)
        if profile:
            asked_bpm = re.search(r"\d+\s*(bpm|beats)", ctx.question or "", re.I)
            score = styles.score_for(profile, sum(sec["bars"] for sec in sections), bpm if asked_bpm else 0)
        else:
            score = {"bpm": bpm, "sections": sections}
        score["dancers"] = styles.dancers_for(ctx.question, where, profile["dancers"] if profile else 1)
        body_words(ctx.question, score)
        beat_at, note = song_lock(ctx, score) if start_listening(ctx) else (None, "")
        remember(score, where, profile["name"] if profile else "dance")
        r = perform_looped(ctx, score, where, beat_at)
    finally:
        ctx.status.update(state=prev if prev != "DANCING" else "EXECUTING")
        if ctx.ears is not None:
            ctx.ears.stop()
    if ctx.cancel.is_set():
        raise Cancelled("dance stopped")
    if note:
        r = {**r, "heard": note}
    ctx.status.update(dance=r)
    return r


DANCE_CATALOG_EXTRA = (f" mode: {'|'.join(MODES)}\n"
                       f" car: {'|'.join(CAR_MOVES)}\n"
                       f" lego: {'|'.join(LEGO_MOVES)}")
# The same lists, named by body part, for the one robot (config.BODY_PROMPT).
DANCE_CATALOG_BODY = (f" mode: {'|'.join(MODES)} (solo_car = legs only, solo_lego = arms only)\n"
                      f" car (legs, on wheels): {'|'.join(CAR_MOVES)}\n"
                      f" lego (arms): {'|'.join(LEGO_MOVES)}")


@skill("dance_style", "dance in a named style (waltz, salsa, ballet, west african...), choreographed from Wikipedia; "
       "bpm 0 = the style's own tempo; where: robots|matrix|all",
       args={"style": Str(40), "bars": Int(1, 8), "bpm": Int(0, config.BPM_RANGE[1], default=0), "where": WHERE},
       sig="style, bars 1..8, bpm 0..160, where: robots|matrix|all",
       ns="dance", motor=True, timeout_s=config.MAX_LOOP_S + 120,
       returns=["max_sync_error_ms", "mean_sync_error_ms", "completed"])
def dance_style(ctx, style, bars, bpm, where):
    try:
        return _dance_style(ctx, style, bars, bpm, where)
    finally:
        if ctx.ears is not None:
            ctx.ears.stop()                                 # the mic is only open while a dance listens


def dance_to_music(ctx, style, where):
    """The dance_to_music skill (registered in skills/future.py, where the v3 fine-tune's
    catalog order expects it). The webcam mic (perception/ears.py) sets the tempo and the first downbeat; the style
    (from the library, or choreographed from Wikipedia) sets the moves. An empty style lets
    the song's tempo pick one (style_for_tempo). No mic: the style's own tempo."""
    if ctx.ears is None:
        raise SkillError("I have no microphone to hear the music with")
    try:
        return _dance_style(ctx, style or "song", song_bars(ctx.question), 0, where, force_listen=True)
    finally:
        ctx.ears.stop()


def _dance_style(ctx, style, bars, bpm, where, force_listen=False):
    """A style from the library (dance/styles.py) is danced from its profile: its meter,
    tempo, rhythms and signature poses. Any other style is grounded: read what Wikipedia
    says about it, let the LLM turn that into a score with a feel (grammar-constrained),
    then perform it."""
    if ctx.conductor is None:
        raise SkillError("no conductor")
    bpm = bpm if bpm >= config.BPM_RANGE[0] else 0          # 0 (or nonsense) = let the style decide
    listening = start_listening(ctx, force_listen)          # the mic fills while we choreograph
    early_lock = None
    if listening:
        bpm = 0                                             # the song sets the tempo, not the plan
        if SONG_STYLES.match(style or ""):                  # "dance to this song": no style named
            named = styles.match_text(ctx.question)
            if named:
                style = named["name"]
            else:                                           # listen first; the tempo picks the style
                early_lock = listen(ctx)
                style = style_for_tempo(early_lock.bpm)["name"] if early_lock else "Disco"
    profile = styles.match(style)
    res, unreachable = None, False
    if profile:
        score = styles.score_for(profile, bars, bpm)
        style = profile["name"]
        why = profile["why"]
    else:
        if ctx.choreograph is None:
            raise SkillError("no choreographer")
        q = style if "dance" in style.lower() else f"{style} dance"
        if ctx.wiki is not None:
            try:
                res = ctx.wiki.lookup(q)
            except Exception:  # noqa: BLE001  dance anyway, from the style name alone
                res, unreachable = None, True
        extract = res["extract"] if res else ""
        score = ctx.choreograph(style, extract, bars, bpm)
        if not score:
            raise SkillError("I couldn't choreograph that style")
        styles.apply_feel(score, score.pop("feel", None), score.get("meter", 4))
        why = (score.pop("why", "") or "").strip()
    meter = 3 if score.get("meter") == 3 else 4
    score["dancers"] = styles.dancers_for(ctx.question, where, profile["dancers"] if profile else 1)
    body_words(ctx.question, score)
    beat_at, heard = song_lock(ctx, score, early_lock) if listening else (None, "")
    remember(score, where, style)
    if why and not why.endswith((".", "!", "?")):          # cut at a sentence or clause, never mid-word
        cut = max(why.rfind(". "), why.rfind(", "), why.rfind("; "))
        why = why[:cut] if cut > 20 else why.rsplit(" ", 1)[0]
        if len(why.split()) < 6:                           # "a simple, abstract" says nothing: drop it
            why = ""
    prev = ctx.status.get("state")
    ctx.status.set_state("DANCING", f"Dancing {style}: {sum(s['bars'] for s in score['sections'])} bars "
                                    f"at {score['bpm']} bpm" + (" on the LED matrix" if where == "matrix" else "")
                                    + _loop_note(ctx))
    try:
        r = perform_looped(ctx, score, where, beat_at)
    finally:
        ctx.status.update(state=prev if prev != "DANCING" else "EXECUTING")
    if ctx.cancel.is_set():
        raise Cancelled("dance stopped")
    ctx.status.update(dance=r)
    # On the matrix there is no car or LEGO bot. One figure's legs follow the car lane
    # and its arms the LEGO lane; two figures are partners. Describe the sections that way.
    FIGURE_WORDS = {"unison": "arms and legs together", "mirror": "mirrored arms",
                    "call_response": "legs calling, arms answering", "canon": "arms a beat behind the legs",
                    "solo_car": "footwork", "solo_lego": "arm work"}
    DUO_WORDS = {"unison": "dancing side by side", "mirror": "mirroring each other", "call_response": "taking turns",
                 "canon": "one a beat behind the other", "solo_car": "a solo for the left dancer",
                 "solo_lego": "a solo for the right dancer"}
    duo = where == "matrix" and score["dancers"] == 2
    words = ((lambda m: DUO_WORDS[m]) if duo else (lambda m: FIGURE_WORDS[m]) if where == "matrix"
             else (lambda m: ROBOT_WORDS[m]))
    modes = ", ".join(dict.fromkeys(words(s["mode"]) for s in score["sections"]))
    source = (" (from the style library)" if profile else
              f" (from Wikipedia: {res['title']})" if res else
              " (Wikipedia was unreachable, so from the name alone)" if unreachable else
              " (no Wikipedia article found, so from the name alone)")
    on = {"matrix": " on the LED matrix", "all": " with the robots and the LED matrix"}.get(where, "")
    loops = (f", looped {r['loops']} times" if r.get("looped") and r["loops"] > 1 else "")
    two = "two dancers " if duo else ""
    of = " of 3/4" if meter == 3 else ""
    from dance.body import amplitude, quality_for
    size = amplitude(score["bpm"], score.get("style"))
    feel = f"{quality_for(score)} and {'big' if size >= 1.0 else 'medium' if size >= 0.8 else 'tight'}"
    text = (f"{style[:1].upper() + style[1:]}{on}: {r['beats'] // meter} bars{of} at {score['bpm']} bpm{loops}, "
            f"{feel}, {two}{modes}. "
            + (why.rstrip(".") + ". " if why else "") + source.strip()
            + (f" {heard[:1].upper() + heard[1:]}." if heard else ""))
    topic = ctx.reply_to or config.TOPIC_REPLY
    ctx.publish(topic, text)
    ctx.published.append(topic)
    ctx.answers.append(text)
    return {**r, "style": style, "why": why, "heard": heard,
            "source": "style library" if profile else res["title"] if res else None,
            "dancers": score["dancers"], "meter": meter}


# ---- "loop the previous dance": the last dance, replayed with changes from the user's words.
# The fine-tuned planner only knows the skills it was trained on, so (like "do it again")
# deterministic code spots the reference and calls dance_previous, a skill the planner never
# sees. Every dance remembers its final score: style, tempo, meter, where, how many figures.
LAST_DANCE = {}


def remember(score, where, label):
    LAST_DANCE.clear()
    LAST_DANCE.update(score=copy.deepcopy(score), where=where, label=label)


PREVIOUS = re.compile(r"\b(previous|last|prior|earlier|same|that|old|the\s+other)\s+(dance|routine|choreography|"
                      r"choreo|performance)s?\b|\bdance\s+(from\s+)?(before|earlier)\b", re.I)
_BPM = re.compile(r"\b(\d{2,3})\s*(bpm|beats)", re.I)
_SPEED = [(re.compile(r"\b(double[- ]time|twice as fast|double (the )?speed)\b", re.I), 2.0),
          (re.compile(r"\b(half[- ]time|half[- ]speed|twice as slow)\b", re.I), 0.5),
          (re.compile(r"\bmuch (faster|quicker)\b", re.I), 1.5),
          (re.compile(r"\bmuch slower\b", re.I), 0.67),
          (re.compile(r"\b(faster|quicker|speed (it )?up)\b", re.I), 1.25),
          (re.compile(r"\b(slower|slow (it )?down)\b", re.I), 0.8)]
_WHERE = [(re.compile(r"\b(both|everywhere|all of (it|them)|robots? and (the )?(led )?matrix|matrix and (the )?robots?)\b",
                      re.I), "all"),
          (re.compile(r"\b(on|with) the (led )?(matrix|screen|display)\b|\bon the leds?\b", re.I), "matrix"),
          (re.compile(r"\b(on|with) the (robots?|car|lego)\b", re.I), "robots")]
_FILLER = set("""please can could would you the a an it again now do play perform dance replay repeat redo run that
this once more but and with on at for me just ok okay hey robot robots lets let's us show one time times make have
figures figure dancers dancer stick both two led matrix screen display everywhere all of them x bpm beats speed
faster slower quicker much up down double half twice as same previous last prior earlier old other routine
choreography performance from before loop loops looped looping repeat repeated on repeat over keep going forever
nonstop non-stop until i say stop till""".split())


def refers_to_previous(text):
    return bool(PREVIOUS.search(text or ""))


def only_previous(text):
    """True when the command is just the reference plus changes ("loop the previous dance
    twice, faster, on the matrix"): then no LLM call is needed at all."""
    words = re.findall(r"[a-z'-]+|\d+", (text or "").lower())
    return all(w in _FILLER or w.isdigit() or w in _NUMWORD for w in words)


def previous_with_changes(text):
    """-> (score, where) for the last dance, changed by the user's words."""
    score, where = copy.deepcopy(LAST_DANCE["score"]), LAST_DANCE["where"]
    m = _BPM.search(text or "")
    if m:
        score["bpm"] = int(m.group(1))
    else:
        for rx, k in _SPEED:
            if rx.search(text or ""):
                score["bpm"] = round(score["bpm"] * k)
                break
    score["bpm"] = max(config.BPM_RANGE[0], min(config.BPM_RANGE[1], score["bpm"]))
    for rx, w in _WHERE:
        if rx.search(text or ""):
            where = w
            break
    score["dancers"] = styles.dancers_for(text, where, score.get("dancers", 1))
    return score, where


@skill("dance_previous", "replay the previous dance, with changes from the user's words (loop, tempo, where)",
       args={}, ns="dance", motor=True, timeout_s=config.MAX_LOOP_S + 10,
       returns=["max_sync_error_ms", "mean_sync_error_ms", "completed"])
def dance_previous(ctx):
    if ctx.conductor is None:
        raise SkillError("no conductor")
    if not LAST_DANCE:
        raise SkillError("there's no previous dance yet")
    score, where = previous_with_changes(ctx.question)
    label = LAST_DANCE["label"]
    remember(score, where, label)                          # "faster" again builds on this one
    meter = 3 if score.get("meter") == 3 else 4
    prev = ctx.status.get("state")
    ctx.status.set_state("DANCING", f"Dancing the previous dance ({label}) at {score['bpm']} bpm"
                                    + (" on the LED matrix" if where == "matrix" else "") + _loop_note(ctx))
    # "keep dancing" (or song words): start straight away at the dance's own tempo, and listen
    # while dancing; once a song's beat is heard, the next pass dances on it.
    listen = ctx.ears is not None and (keeps_going(ctx.question) or wants_song(ctx.question)) and ctx.ears.start()
    try:
        r = perform_looped(ctx, score, where, listen=listen)
    finally:
        ctx.status.update(state=prev if prev != "DANCING" else "EXECUTING")
        if listen:
            ctx.ears.stop()
    if ctx.cancel.is_set():
        raise Cancelled("dance stopped")
    ctx.status.update(dance=r)
    on = {"matrix": " on the LED matrix", "all": " with the robots and the LED matrix"}.get(where, "")
    loops = f", looped {r['loops']} times" if r.get("looped") and r["loops"] > 1 else ""
    two = ", two dancers" if where != "robots" and score.get("dancers") == 2 else ""
    heard = r.get("heard", "")
    if listen and not heard:
        heard = "I listened for a song but didn't hear a clear beat, so I kept the dance's own tempo"
    text = (f"The previous dance ({label}){on}: {r['beats'] // meter} bars at {score['bpm']} bpm{loops}{two}."
            + (f" {heard[:1].upper() + heard[1:]}." if heard else ""))
    topic = ctx.reply_to or config.TOPIC_REPLY
    ctx.publish(topic, text)
    ctx.published.append(topic)
    ctx.answers.append(text)
    return r


REGISTRY["dance_previous"].enabled = False      # never in the planner's catalog or grammar


# ---- the favourite song: Paper Planes (dance/favorite.py), danced from wherever it is.
# Listen; find the song and the position in it (perception/songid.py); join at the next
# phrase with a count-in that ends on that bar's downbeat; dance the routine to the end of the
# song in one performance (the beat grid is the track's own, so nothing drifts). While it
# dances it keeps listening: a match one chorus off (songid's only kind of miss) or a song
# that started late moves the dance to the right bar. No song heard: from memory, at 86 bpm.
FAV_MIN_S = 8.0          # audio before the first search
FAV_WINDOW_S = 12.0      # the newest audio each search uses
FAV_AGREE_S = 0.06       # two searches in a row must put the song's start within this
FAV_JUMP_S = 0.3         # a later match this far from the dance's grid moves the dance...
FAV_JUMP_MARGIN = 0.1    # ...if it also beats the dance's own position by this much (the three
                         # choruses are near-identical: 0.51 vs 0.50 on the board, which must not
                         # move the dance; the section after a wrong chorus scores ~0.1-0.2)
FAV_MAX_JUMPS = 3


def find_song(ctx, ref, wait_s, speeds=None, near=None, pause_s=0.25, stop=None):
    """-> (zero, Match): zero = the wall-clock time the track's 0:00 played, once two searches
    in a row agree on it; (None, None) when the song isn't heard within wait_s.
    near: only accept a zero at least FAV_JUMP_S away from this one that also scores
    FAV_JUMP_MARGIN better than the position `near` implies (a correction).
    pause_s: between searches (one search is 1.6 s of CPU on the board, 0.3-0.8 s once the
    speed is known; while dancing, the motors' schedulers come first)."""
    from perception import songid
    ears, deadline, prev = ctx.ears, time.time() + wait_s, None
    while time.time() < deadline and not ctx.cancel.is_set() and not ears.error and not (stop and stop.is_set()):
        if ears.heard_s() >= FAV_MIN_S:
            x, t_first, rate = ears.recent(FAV_WINDOW_S)
            m = songid.locate(x, rate, ref, expect_s=None if near is None else t_first - near,
                              **({"speeds": speeds} if speeds is not None else {}))
            zero = None if m is None else t_first - m.pos_s
            if m is not None:
                print(f"[song] {ref.name} {m.summary()} zero={zero:.3f}"
                      + (f" (the dance's place scores {m.expected:.2f})" if m.expected is not None else ""), flush=True)
                ctx.status.update(ears={"song": ref.name, "at_s": round(m.end_s, 1),
                                        "score": round(m.score, 2)})
            if zero is not None and near is not None and (abs(zero - near) < FAV_JUMP_S
                                                          or m.score - (m.expected or 0) < FAV_JUMP_MARGIN):
                zero = None                                   # the dance's own place is as good: keep it
            if zero is not None and prev is not None and abs(zero - prev[0]) < FAV_AGREE_S:
                return zero, m
            prev = (zero, m) if zero is not None else None
        time.sleep(pause_s)
    return None, None


@skill("dance_favorite", "dance to the robot's favourite song (Paper Planes by M.I.A.), in sync if it's playing",
       args={"where": WHERE}, ns="dance", motor=True,
       timeout_s=config.MAX_SONG_S + config.LISTEN_MAX_WAIT_S + 60,
       returns=["max_sync_error_ms", "mean_sync_error_ms", "completed"])
def dance_favorite(ctx, where):
    import math
    import threading

    from dance import favorite as fav
    from dance.conductor import PREP_S
    from perception import songid
    if ctx.conductor is None:
        raise SkillError("no conductor")
    ref = songid.Reference.load(fav.REF)
    bar_s = 4 * ref.period_s
    listening = ctx.ears is not None and ctx.ears.start()
    prev_state = ctx.status.get("state")
    ctx.status.set_state("DANCING", f"Listening for {fav.NAME}")
    zero, match, why_not = None, None, ""
    try:
        if listening:
            zero, match = find_song(ctx, ref, config.LISTEN_MAX_WAIT_S)
        if zero is None:
            why_not = ("I have no microphone" if ctx.ears is None
                       else "the microphone didn't open" if ctx.ears.error
                       else "I couldn't hear it")
        heard_at = None if match is None else match.end_s
        first, jumps, joined, r, late = True, 0, None, None, False
        while not ctx.cancel.is_set():
            if zero is not None:
                lead = (config.COUNT_IN_BEATS if first else 0) * ref.period_s
                ready = time.time() + PREP_S + lead + 1.2        # compile (0.7 s on the board with the matrix
                #                                                 figure) + arm, with room to spare
                bar = fav.start_bar(max(0, math.ceil((ready - zero - ref.t0_s) / bar_s)))
                if bar >= fav.END_BAR:
                    break                                        # the song is (nearly) over
                downbeat = zero + fav.bar_time(bar, ref.t0_s, ref.period_s)
                beat_at = (lambda d: (lambda t: d))(downbeat)
            else:
                bar, beat_at = 0, None                           # from memory, from the top
            joined = bar if joined is None else joined
            score = fav.score_from(bar)
            ctx.status.set_state("DANCING", f"Dancing to {fav.NAME}: {fav.part_at(bar)}, bar {bar + 1}"
                                            + ("" if zero is not None else " (from memory)")
                                            + (" on the LED matrix" if where == "matrix" else ""))
            local, done, jump = threading.Event(), threading.Event(), {}

            def watch(cur=zero):
                """Keep listening; a firm disagreement with the dance's grid stops this pass."""
                sp = None if match is None else [round(match.speed + d, 4) for d in (-0.0025, 0, 0.0025)]
                while not done.is_set():
                    if ctx.cancel.is_set():
                        local.set()
                        return
                    if listening and jumps < FAV_MAX_JUMPS:
                        z, m = find_song(ctx, ref, 6.0, speeds=sp if cur is not None else None, near=cur,
                                         pause_s=1.5, stop=done)
                        if z is not None:
                            jump.update(zero=z, match=m)
                            local.set()
                            return
                    else:
                        time.sleep(0.25)
            w = threading.Thread(target=watch, daemon=True)
            w.start()
            try:
                r = ctx.conductor.perform(score, cancel=local, where=where, count_in=None if first else 0,
                                          beat_at=beat_at)
            finally:
                done.set()
                w.join(timeout=5)
            first = False
            if jump and not ctx.cancel.is_set():
                if zero is None:                                 # dancing from memory, then the song came on
                    late, joined = True, None
                zero, match, jumps = jump["zero"], jump["match"], jumps + 1
                heard_at = heard_at if heard_at is not None else match.end_s
                print(f"[song] jump {jumps}: the song started at {zero:.3f}", flush=True)
                continue
            break
    finally:
        ctx.status.update(state=prev_state if prev_state != "DANCING" else "EXECUTING")
        if listening:
            ctx.ears.stop()
    if ctx.cancel.is_set():
        raise Cancelled("dance stopped")
    if r is None:
        raise SkillError(f"{fav.NAME} is nearly over: start it again and ask me once more")
    remember(fav.score_from(12, 28), where, fav.NAME)        # "do it again" = a verse, the break, a chorus
    ctx.status.update(dance=r)
    on = {"matrix": " on the LED matrix", "all": " with the robots and the LED matrix"}.get(where, "")
    title = f"{fav.NAME} by {fav.ARTIST}, my favourite song{on}"
    if zero is not None and joined is not None and heard_at is not None:
        m, sec = divmod(int(heard_at), 60)
        fixes = jumps - late
        text = ((f"{title}: I didn't hear it at first, so I started from memory; then I heard it {m}:{sec:02d} in "
                 f"and moved onto its beat at bar {joined + 1} ({fav.part_at(joined)})") if late else
                (f"{title}: I heard it {m}:{sec:02d} in and joined at bar {joined + 1} ({fav.part_at(joined)}), "
                 f"on its beat at {fav.BPM:g} bpm")) + ", to the end of the song" \
            + (f"; I moved to the right bar {fixes} time{'s' if fixes > 1 else ''} while dancing" if fixes else "") + "."
    else:
        text = f"{title}: {why_not}, so I danced it from memory at {fav.BPM:g} bpm, start to finish."
    topic = ctx.reply_to or config.TOPIC_REPLY
    ctx.publish(topic, text)
    ctx.published.append(topic)
    ctx.answers.append(text)
    return {**r, "song": fav.NAME, "joined_bar": joined, "jumps": jumps, "in_sync": zero is not None}


REGISTRY["dance_favorite"].enabled = False      # never in the planner's catalog or grammar
