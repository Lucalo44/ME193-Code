"""One robot, three motor groups: how a dance pose becomes motor commands.

    legs   two wheel motors on the UNO Q (the car's PWM)       action "wheels" {l, r}
    waist  one motor at the waist (twist left/right)           action "waist"  {angle, speed}
    arms   the LEGO Double Motor: A = left arm, B = right arm  action "pose"   {a, b, speed}

The robot and the stick figure on the LED matrix dance the SAME pose stream (dance/figure.py
builds it on a 16th-note grid from each lane's rhythm and pose cycle), so the matrix shows
what the robot does. Each pose maps to motors here:

  * legs: step_l / step_r = a forward / back pulse, apart = a rock in place (shimmy),
    plie = a bounce (forward-back), kick_r / kick_l = a quick pivot, side = turning,
    rise / stand = still, bow = a lean back.
  * waist: the figure's hip sway (dx -1 / 0 / +1) = a twist right / centre / left.
  * arms: each figure arm shape = two arm angles (0 = down, 90 = out, 125 = up).

What makes it expressive is HOW each move travels, not only which move:

  * quality (from the style): "smooth" moves take the whole time until the next hit
    (legato: slow motor speeds, wheels glide); "sharp" moves get there at full speed and
    hold (staccato: hits and stops); "bouncy" moves go and come half back (rebound).
  * tempo sets the size: slow music gets big, sustained movement; fast music gets tighter
    movement so the motors can keep up (amplitude ~1.15 at 60 bpm down to ~0.6 at 160).
  * motor limits: arm hits closer than ARM_MIN_S are merged (the LEGO motors can't do more),
    wheel pulses are at least LEG_MIN_S long, and every value is clamped to the hardware.
"""
WHEEL_MAX = 255
ARM_RANGE = (-30, 130)
WAIST_RANGE = (-45, 45)
ARM_MIN_S = 0.12          # LEGO arm motors: at most ~8 position changes per second
LEG_MIN_S = 0.08

ARM_ANGLES = {             # figure arm shape -> (A = left arm, B = right arm), degrees
    "down": (0, 0), "up": (125, 125), "out": (90, 90), "left_up": (125, 15), "right_up": (15, 125),
    "clap": (60, 60), "point": (0, 100), "side": (40, 40), "hips": (30, 30), "frame": (90, 90),
    "robot_dn": (90, 90), "fifth": (115, 115),
}
WAIST_DEG = 25             # hip sway dx = +-1 -> +-25 deg (scaled by amplitude)

QUALITIES = ("smooth", "sharp", "bouncy")
STYLE_QUALITY = {"waltz": "smooth", "ballet": "smooth", "tango": "sharp", "salsa": "bouncy", "cha-cha": "bouncy",
                 "samba": "bouncy", "swing": "bouncy", "hip hop": "sharp", "breakdance": "sharp", "disco": "bouncy",
                 "west african": "bouncy", "robot": "sharp"}
STYLE_SIZE = {"ballet": 1.1, "waltz": 1.05, "robot": 0.9, "tango": 1.0}
FEEL_QUALITY = {"smooth": "smooth", "sharp": "sharp", "syncopated": "sharp", "bouncy": "bouncy", "driving": "bouncy"}


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def amplitude(bpm, style=None):
    """Slow music, big movement; fast music, tighter movement."""
    a = clamp(1.15 - (bpm - 60) * 0.0055, 0.6, 1.15)
    return a * STYLE_SIZE.get(style, 1.0)


def quality_for(score):
    if score.get("quality") in QUALITIES:
        return score["quality"]
    return STYLE_QUALITY.get(score.get("style"), FEEL_QUALITY.get(score.get("feel"), "bouncy"))


def _wheels(pose, amp, sign_mirror=1):
    """Leg pose -> (l, r, kind): kind 'pulse' (go then stop), 'rock' (there and back),
    'turn' (keep turning until the next hit), 'still'."""
    s = 150 + 100 * min(1.0, amp)
    legs = pose["legs"]
    if pose.get("bow"):
        return -0.6 * s, -0.6 * s, "pulse"
    if legs == "step_l":
        return s, s, "pulse"
    if legs == "step_r":
        return -s, -s, "pulse"
    if legs == "apart":
        return sign_mirror * 0.8 * s, -sign_mirror * 0.8 * s, "rock"
    if legs == "plie":
        return 0.6 * s, 0.6 * s, "rock"
    if legs == "kick_r":
        return s, -s, "pulse"
    if legs == "kick_l":
        return -s, s, "pulse"
    if legs == "side":
        return 0.9 * s, -0.9 * s, "turn"
    return 0, 0, "still"


def robot_timelines(track, spb, meter, bpm, style=None, quality="bouncy", count_in=0, beats=0):
    """track: per 16th, (pose, hit_legs, hit_arms, mirror) for the whole dance (from figure.py).
    -> {"legs": [...], "waist": [...], "arms": [...]} keyframes in beats (the compiler adds t)."""
    amp = amplitude(bpm, style)
    s16 = spb / 4                                          # seconds per 16th
    legs, waist, arms = [], [], []
    n = len(track)
    hits_l = [g for g in range(n) if track[g][1]]
    hits_a = [g for g in range(n) if track[g][2]]

    def nxt(hits, g):
        later = [h for h in hits if h > g]
        return later[0] if later else n

    # legs: wheel commands on leg hits, shaped by quality
    for g in hits_l:
        pose = track[g][0]
        l, r, kind = _wheels(pose, amp)
        gap = (nxt(hits_l, g) - g) * s16                   # seconds until the next leg hit
        b = g / 4
        if kind == "still":
            legs.append(("wheels", b, {"l": 0, "r": 0}))
            continue
        if kind == "turn":
            k = 0.7 if quality == "smooth" else 1.0
            legs.append(("wheels", b, {"l": int(l * k), "r": int(r * k)}))
            continue
        if quality == "smooth":
            dur, k = max(LEG_MIN_S, 0.85 * gap), 0.7            # glide through the whole interval, gently
        elif quality == "sharp":
            dur, k = max(LEG_MIN_S, min(0.25 * gap, s16)), 1.0  # a hit, then hold still
        else:
            dur, k = max(LEG_MIN_S, 0.5 * gap), 0.9             # go for half the interval
        if kind == "rock":
            half = max(LEG_MIN_S, dur / 2)
            legs.append(("wheels", b, {"l": int(l * k), "r": int(r * k)}))
            legs.append(("wheels", b + half / spb, {"l": int(-l * k), "r": int(-r * k)}))
            legs.append(("wheels", b + 2 * half / spb, {"l": 0, "r": 0}))
        else:
            legs.append(("wheels", b, {"l": int(l * k), "r": int(r * k)}))
            legs.append(("wheels", b + dur / spb, {"l": 0, "r": 0}))

    # waist: twist with the hip sway, travelling like the style moves
    last = None
    for g in range(n):
        pose = track[g][0]
        dx = -pose["dx"] if track[g][3] else pose["dx"]
        angle = int(clamp(dx * WAIST_DEG * amp, *WAIST_RANGE))
        if angle == last:
            continue
        gap = (nxt(hits_l + hits_a, g) - g) * s16 or s16
        span = abs(angle - (last or 0)) or 1
        speed = 100 if quality == "sharp" else int(clamp(span / max(0.1, gap) / 1.8, 25, 100))
        waist.append(("waist", g / 4, {"angle": angle, "speed": speed}))
        last = angle

    # arms: angles on arm hits; merge hits the motors can't keep up with
    last_t, last_ab = -1e9, None
    for g in hits_a:
        pose = track[g][0]
        a, b = ARM_ANGLES.get("down" if pose.get("bow") else pose["arms"], (0, 0))
        if track[g][3]:
            a, b = b, a                                    # mirror sections swap the arms
        a, b = (int(clamp(x * (0.75 + 0.25 * min(1.0, amp)), *ARM_RANGE)) for x in (a, b))
        t = g * s16
        if t - last_t < ARM_MIN_S or (a, b) == last_ab:
            continue
        gap = (nxt(hits_a, g) - g) * s16
        travel = max(abs(a - (last_ab or (0, 0))[0]), abs(b - (last_ab or (0, 0))[1]), 1)
        if quality == "sharp":
            speed = 100
        elif quality == "smooth":
            speed = int(clamp(travel / max(0.15, 0.9 * gap) / 2.4, 20, 85))   # arrive just as the next hit comes
        else:
            speed = int(clamp(travel / max(0.1, 0.5 * gap) / 2.4, 40, 100))
        arms.append(("pose", g / 4, {"a": a, "b": b, "speed": speed}))
        if quality == "bouncy" and gap > 2 * ARM_MIN_S and (a, b) != (0, 0):
            back = (int(a * 0.6), int(b * 0.6))            # rebound halfway before the next hit
            arms.append(("pose", (g + (nxt(hits_a, g) - g) / 2) / 4, {"a": back[0], "b": back[1], "speed": speed}))
        last_t, last_ab = t, (a, b)
    return {"legs": legs, "waist": waist, "arms": arms, "amplitude": round(amp, 2), "quality": quality}
