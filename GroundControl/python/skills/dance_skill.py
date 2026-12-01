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
                   r"continuous\w*|keep (dancing|going|it going)|until i (say )?stop|till i (say )?stop)\b", re.I)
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


def perform_looped(ctx, score, where):
    """Play the score once, or loop it (no count-in after the first pass) until the
    requested passes, STOP, or MAX_LOOP_S. Returns the last pass's report + loop info."""
    passes = loop_count(ctx.question)
    t0, done, r = time.time(), 0, None
    while True:
        r = ctx.conductor.perform(score, cancel=ctx.cancel, where=where, count_in=None if done == 0 else 0)
        done += 1
        if ctx.cancel.is_set() or (passes and done >= passes):
            break
        if time.time() - t0 + r.get("seconds", 0) > config.MAX_LOOP_S:
            break
    return {**r, "loops": done, "looped": passes != 1}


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
        remember(score, where, profile["name"] if profile else "dance")
        r = perform_looped(ctx, score, where)
    finally:
        ctx.status.update(state=prev if prev != "DANCING" else "EXECUTING")
    if ctx.cancel.is_set():
        raise Cancelled("dance stopped")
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
    """A style from the library (dance/styles.py) is danced from its profile: its meter,
    tempo, rhythms and signature poses. Any other style is grounded: read what Wikipedia
    says about it, let the LLM turn that into a score with a feel (grammar-constrained),
    then perform it."""
    if ctx.conductor is None:
        raise SkillError("no conductor")
    bpm = bpm if bpm >= config.BPM_RANGE[0] else 0          # 0 (or nonsense) = let the style decide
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
        r = perform_looped(ctx, score, where)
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
            + (why.rstrip(".") + ". " if why else "") + source.strip())
    topic = ctx.reply_to or config.TOPIC_REPLY
    ctx.publish(topic, text)
    ctx.published.append(topic)
    ctx.answers.append(text)
    return {**r, "style": style, "why": why, "source": "style library" if profile else res["title"] if res else None,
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
    try:
        r = perform_looped(ctx, score, where)
    finally:
        ctx.status.update(state=prev if prev != "DANCING" else "EXECUTING")
    if ctx.cancel.is_set():
        raise Cancelled("dance stopped")
    ctx.status.update(dance=r)
    on = {"matrix": " on the LED matrix", "all": " with the robots and the LED matrix"}.get(where, "")
    loops = f", looped {r['loops']} times" if r.get("looped") and r["loops"] > 1 else ""
    two = ", two dancers" if where != "robots" and score.get("dancers") == 2 else ""
    text = f"The previous dance ({label}){on}: {r['beats'] // meter} bars at {score['bpm']} bpm{loops}{two}."
    topic = ctx.reply_to or config.TOPIC_REPLY
    ctx.publish(topic, text)
    ctx.published.append(topic)
    ctx.answers.append(text)
    return r


REGISTRY["dance_previous"].enabled = False      # never in the planner's catalog or grammar
