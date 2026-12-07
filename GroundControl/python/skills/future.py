"""Skills for features that come later (Part 2, A5.0), frozen now with their final names and
arguments so the v3 fine-tune learns them once and Part B needs no v4 retrain. Until a
feature is built, its skill answers "not available yet" through the normal executor.
Only the v3 prompt style ("ft3") shows them to the planner (skills/registry.py V3_ONLY).
"""
import config
from skills.dance_skill import WHERE
from skills.registry import Enum, Int, Str, skill


def _not_yet(ctx, what):
    from skills.tools import _reply
    text = f"{what} isn't available yet."
    _reply(ctx, text)
    return {"available": False, "text": text}


@skill("copy_me", "copy my moves live with the robot's arms (start or stop)", args={"on": Enum(["start", "stop"])})
def copy_me(ctx, on):
    return _not_yet(ctx, "Copying your moves with the camera")


@skill("learn_move", "watch me and learn a move of so many beats", args={"beats": Int(1, 8, default=4)})
def learn_move(ctx, beats):
    return _not_yet(ctx, "Learning a move from the camera")


@skill("name_move", "save the move just learned under a name", args={"name": Str(20)})
def name_move(ctx, name):
    return _not_yet(ctx, "Naming learned moves")


# Built (the webcam mic, perception/ears.py). Registered here, unchanged, so the v3 prompt keeps
# its catalog order byte for byte; the implementation is in skills/dance_skill.py.
@skill("dance_to_music", "dance to the music that's playing now, following its beat (style can be empty)",
       args={"style": Str(40), "where": WHERE},
       ns="dance", motor=True, timeout_s=config.MAX_LOOP_S + 120,
       returns=["max_sync_error_ms", "mean_sync_error_ms", "completed"])
def dance_to_music(ctx, style, where):
    from skills.dance_skill import dance_to_music as run
    return run(ctx, style, where)


@skill("invite_duet", "dance together with another person's robot", args={"partner": Str(20), "style": Str(40)})
def invite_duet(ctx, partner, style):
    return _not_yet(ctx, "Duets with other robots")
