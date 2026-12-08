"""The robot's favourite song: "Paper Planes" by M.I.A. (2007), choreographed bar by bar.

The map below was measured from the track on the laptop (tools/songs/make_reference.py for
the beat grid; the section boundaries and hits from per-bar band energy and onsets):

  * 86.0 bpm, straight 4/4 for the whole 204 s, beat 0 at 0.68 s; 72 bars of music.
  * bars 0-1 a quiet intro, 2-3 the bass enters, 4-18 verse 1, 19 a break (the bass
    drops out), 20-27 chorus, 28-42 verse 2, 43 break, 44-51 chorus, 52-59 bridge,
    60-67 chorus, 68-71 outro (vocals only), silence from bar 72.
  * Chorus: "all I wanna do is BANG BANG BANG BANG, and KA-CHING". Averaged over all 12
    chorus cycles, the four gunshots are eighth notes on beats 1.5, 2, 2.5 and 3 of every
    other bar (each with an echo 0.2 beats later), and the cash register lands just after
    the next downbeat (+0.07 to +0.15 beats). Those onsets are missing from the verses.

The choreography follows that map: plane-wing arms for the intro and outro, a hip hop groove
for the verses, a freeze with the arms up on each break, and in the chorus the arms fire
on the four gunshots (alternating arms up, a 16th-note grid can hold eighth notes exactly)
and the robot spins on the ka-ching. A score starting at any bar is cut from the same map,
so the robot can join the song wherever it is when it hears it.
"""
import copy

NAME, ARTIST, YEAR = "Paper Planes", "M.I.A.", 2007
REF = "paper_planes"            # python/dance/songs/paper_planes.npz (perception/songid.py)
BPM = 86.0
END_BAR = 72
STYLE = "hip hop"               # sharp: hits and stops (dance/body.py)

# chorus: a 2-bar phrase (32 sixteenths). Arms on the downbeat, the four gunshots (steps 6,
# 8, 10, 12), arms up for the ka-ching (16) and down again (24). Legs bounce on every beat and
# turn from the ka-ching to the next beat.
_CHORUS = {
    "rhythm": {"lego": "x.....x.x.x.x...x.......x.......",
               "car": "x...x...x...x...x...x...x...x..."},
    "fig": {"lego": ["hips/stand", "right_up/stand", "left_up/stand", "right_up/stand", "left_up/stand",
                     "up/apart", "down/stand"],
            "car": ["down/plie", "down/stand", "down/plie", "down/stand", "up/side", "down/stand",
                    "down/plie", "down/stand"]},
}
# plane wings: arms out, banking left and right on the half notes
_WINGS = {"rhythm": {"lego": "x......."},
          "fig": {"lego": ["out/stand", "left_up/stand", "out/stand", "right_up/stand"]}}
# a break: arms up on the downbeat and hold
_BREAK = {"rhythm": {"lego": "x", "car": ""}, "fig": {"lego": ["up/stand"]}}


def _sec(bars, mode, car, lego, extra=None):
    s = {"bars": bars, "mode": mode, "car": car, "lego": lego}
    if extra:
        s.update(copy.deepcopy(extra))
    return s


def _verse(first):
    """15 bars of groove; the second verse swaps the first two grooves."""
    a = _sec(4, "unison", "step", "pump", {"rhythm": {"car": "x...", "lego": "x.x."}})
    b = _sec(4, "mirror", "shimmy", "wave")
    c = _sec(4, "canon", "step", "clap", {"rhythm": {"car": "x...", "lego": "..x."}})
    d = _sec(3, "call_response", "wiggle", "point")
    return [a, b, c, d] if first else [b, a, c, d]


# (name, first bar, phrase bars, sections): a score may only start on a phrase boundary
PARTS = [
    ("intro", 0, 1, [_sec(2, "solo_lego", "freeze", "wave", _WINGS)]),
    ("intro", 2, 1, [_sec(2, "unison", "step", "wave", {**_WINGS, "rhythm": {"lego": "x.......", "car": "x..."}})]),
    ("verse 1", 4, 1, _verse(True)),
    ("break", 19, 1, [_sec(1, "solo_lego", "freeze", "point", _BREAK)]),
    ("chorus", 20, 2, [_sec(8, "unison", "step", "point", _CHORUS)]),
    ("verse 2", 28, 1, _verse(False)),
    ("break", 43, 1, [_sec(1, "solo_lego", "freeze", "point", _BREAK)]),
    ("chorus", 44, 2, [_sec(8, "unison", "step", "point", _CHORUS)]),
    ("bridge", 52, 1, [_sec(4, "unison", "spin", "windmill", {"rhythm": {"car": "x.......", "lego": "x..."}}),
                       _sec(4, "call_response", "shimmy", "clap")]),
    ("chorus", 60, 2, [_sec(8, "unison", "step", "point", _CHORUS)]),
    ("outro", 68, 1, [_sec(3, "solo_lego", "freeze", "wave", _WINGS), _sec(1, "unison", "bow", "bow")]),
]


def bar_sections():
    """-> [(first bar, phrase bars, part name, section)] for every section in the song."""
    out = []
    for name, b0, phrase, secs in PARTS:
        b = b0
        for s in secs:
            out.append((b, phrase, name, s))
            b += s["bars"]
    assert b == END_BAR
    return out


def part_at(bar):
    name = "intro"
    for n, b0, _, _ in PARTS:
        if bar >= b0:
            name = n
    return name


def start_bar(bar):
    """The first bar at or after `bar` that a score can start on (a phrase boundary)."""
    for b0, phrase, _, s in bar_sections():
        if b0 <= bar < b0 + s["bars"] or bar < b0:
            k = max(0, -(-(bar - b0) // phrase))
            b = b0 + k * phrase
            if b < b0 + s["bars"]:
                return b
    return END_BAR


def score_from(bar, to_bar=END_BAR):
    """The choreography from `bar` (a phrase boundary) to `to_bar`, as one score."""
    secs = []
    for b0, _, _, s in bar_sections():
        b1 = b0 + s["bars"]
        lo, hi = max(b0, bar), min(b1, to_bar)
        if hi <= lo:
            continue
        s = copy.deepcopy(s)
        s["bars"] = hi - lo
        secs.append(s)
    return {"bpm": BPM, "sections": secs, "style": STYLE, "full_song": True, "song": NAME}


def bar_time(bar, t0_s, period_s):
    """Seconds into the track of bar `bar`'s downbeat."""
    return t0_s + 4 * bar * period_s
