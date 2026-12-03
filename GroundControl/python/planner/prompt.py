"""Cache-friendly prompt.

FIXED PREFIX (system message): byte-identical on every call, warmed at boot,
so llama.cpp reuses its KV cache and only the user's command is prefilled.
DYNAMIC SUFFIX (user message): just the command. No live sensor state goes in
the prompt; plans read sensors through skills.
"""
import json

import config
import skills
from skills.dance_skill import DANCE_CATALOG_BODY, DANCE_CATALOG_EXTRA

HEAD = ("You plan actions for a dancing robot car and its LEGO partner robot.\n"
        "Reply with ONE JSON plan. Skills:")

RULES_PARTS = [
    "First copy the command's actions into parts, in the user's words, one action per part. Skip actions the user says not to do.",
    "Then write exactly one step per part, in order. Nothing extra.",
    "mqtt_publish only when the user asks to tell, send, reply or report. A \"done\" reply is sent automatically.",
    "Publish to the topic the user names, else topic \"reply\". {imu.yaw} {imu.pitch} {imu.roll} in a message are filled in.",
    "Time, date, weather, forecast, or your apps and what they do: lookup. Math, or letters in a word: compute. Anything the user asks you to remember, or asks about themselves (my ...): memory.",
    "Facts about the world (people, places, history, science, products): wikipedia. Dancing in a named style (waltz, salsa, west african...): dance_style. Dances on the LED matrix (a stick figure): where matrix; robots and matrix together: where all; otherwise where robots.",
    "Questions about yourself (your board, pins, devices, software, health, network): self_report. Other questions or chat: answer in words. Impossible or unsafe requests: no parts, no steps. Never publish to a topic ending in /cmd.",
]

EXAMPLES_PARTS = [
    ("show a heart",
     {"parts": ["show a heart"],
      "steps": [{"skill": "matrix_icon", "args": {"name": "heart"}}]}),
    ("write GO, then drive forward for 2 seconds",
     {"parts": ["write GO", "drive forward for 2 seconds"],
      "steps": [{"skill": "matrix_text", "args": {"text": "GO"}},
                {"skill": "drive", "args": {"speed": 60, "seconds": 2}}]}),
    ("what are your yaw and roll? answer on ME193/q/luca/info",
     {"parts": ["what are your yaw and roll? answer on ME193/q/luca/info"],
      "steps": [{"skill": "mqtt_publish", "args": {"topic": "ME193/q/luca/info",
                                                   "message": "yaw {imu.yaw} roll {imu.roll}"}}]}),
    ("dance 2 bars at 120 bpm with the lego bot mirroring you, then tell luca finished",
     {"parts": ["dance 2 bars at 120 bpm with the lego bot mirroring you", "tell luca finished"],
      "steps": [{"skill": "dance", "args": {"bpm": 120, "sections": [
          {"bars": 2, "mode": "mirror", "car": "wiggle", "lego": "pump"}], "where": "robots"}},
                {"skill": "mqtt_publish", "args": {"topic": "luca", "message": "finished"}}]}),
    ("what board are you running on, and is anything plugged into your pins?",
     {"parts": ["what board are you running on", "is anything plugged into your pins"],
      "steps": [{"skill": "self_report", "args": {"topic": "board"}},
                {"skill": "self_report", "args": {"topic": "pins"}}]}),
    ("what's the weather outside, and what is 12 times 7?",
     {"parts": ["what's the weather outside", "what is 12 times 7?"],
      "steps": [{"skill": "lookup", "args": {"what": "weather", "about": ""}},
                {"skill": "compute", "args": {"op": "math", "text": "12 * 7", "of": ""}}]}),
    ("remember that my favorite color is green",
     {"parts": ["remember that my favorite color is green"],
      "steps": [{"skill": "memory", "args": {"op": "save", "key": "favorite color", "value": "green"}}]}),
    ("how heavy is a blue whale?",
     {"parts": ["how heavy is a blue whale?"],
      "steps": [{"skill": "wikipedia", "args": {"query": "blue whale"}}]}),
    ("dance like a tango for 4 bars",
     {"parts": ["dance like a tango for 4 bars"],
      "steps": [{"skill": "dance_style", "args": {"style": "tango", "bars": 4, "bpm": 0, "where": "robots"}}]}),
    ("make a stick figure on the LED matrix dance a waltz at 90 bpm",
     {"parts": ["make a stick figure on the LED matrix dance a waltz at 90 bpm"],
      "steps": [{"skill": "dance_style", "args": {"style": "waltz", "bars": 2, "bpm": 90, "where": "matrix"}}]}),
    ("hi, how's it going?",
     {"parts": ["hi, how's it going?"],
      "steps": [{"skill": "answer", "args": {"text": "Going great, my motors are warm and ready to dance!"}}]}),
    ("make me a sandwich",
     {"parts": [], "steps": []}),
]


# ---- "think" style (the first version, plus the verb catalog) ----
HEAD_THINK = ("You plan actions for a dancing robot car and its LEGO partner robot.\n"
              "Reply with ONE JSON plan. In think, name the skills you will use, in order. Skills:")
# The one robot (wheels for legs, a waist motor, two arms). The fine-tuned v2 was trained on the
# line above, so this one is used only when config.BODY_PROMPT is on: after an eval shows v2 keeps
# its accuracy with it, or with a model trained on it (v3, tools/finetune/gen_data.py --body).
HEAD_BODY = ("You plan actions for one dancing robot: wheels for legs, a motor at the waist, and two arms. "
             "In a dance, car is what the legs do and lego is what the arms do.\n"
             "Reply with ONE JSON plan. In think, name the skills you will use, in order. Skills:")

RULES_THINK = [
    "Do only what is asked, in order.",
    "Reply with mqtt_publish to the topic the user names, else topic \"reply\".",
    "To report a value, read it first, then use its {placeholder} in the message.",
    "Time, date, weather, forecast, or your apps and what they do: lookup. Math, or letters in a word: compute. Anything the user asks you to remember, or asks about themselves (my ...): memory.",
    "Facts about the world (people, places, history, science, products): wikipedia. Dancing in a named style (waltz, salsa, west african...): dance_style. Dances on the LED matrix (a stick figure): where matrix; robots and matrix together: where all; otherwise where robots.",
    "Questions about yourself (your board, pins, devices, software, health, network): self_report. Other questions or chat: answer. Impossible or unsafe requests: no steps. Never publish to a topic ending in /cmd.",
]

EXAMPLES_THINK = [
    ("show a heart and then tell me done on topic luca",
     {"think": "matrix_icon, then mqtt_publish to luca",
      "steps": [{"skill": "matrix_icon", "args": {"name": "heart"}},
                {"skill": "mqtt_publish", "args": {"topic": "luca", "message": "done"}}]}),
    ("what are your yaw and roll? answer on ME193/q/luca/info",
     {"think": "read_imu, then mqtt_publish the values",
      "steps": [{"skill": "read_imu", "args": {}},
                {"skill": "mqtt_publish", "args": {"topic": "ME193/q/luca/info",
                                                   "message": "yaw {imu.yaw} roll {imu.roll}"}}]}),
    ("write GO, drive forward for 2 seconds, then say arrived",
     {"think": "matrix_text, drive, then mqtt_publish to reply",
      "steps": [{"skill": "matrix_text", "args": {"text": "GO"}},
                {"skill": "drive", "args": {"speed": 60, "seconds": 2}},
                {"skill": "mqtt_publish", "args": {"topic": "reply", "message": "arrived"}}]}),
    ("dance 2 bars at 120 bpm with the lego bot mirroring you",
     {"think": "dance, one mirror section",
      "steps": [{"skill": "dance", "args": {"bpm": 120, "sections": [
          {"bars": 2, "mode": "mirror", "car": "shimmy", "lego": "wave"}], "where": "robots"}}]}),
    ("what board are you running on, and is anything plugged into your pins?",
     {"think": "self_report board, then self_report pins",
      "steps": [{"skill": "self_report", "args": {"topic": "board"}},
                {"skill": "self_report", "args": {"topic": "pins"}}]}),
    ("what's the weather outside, and what is 12 times 7?",
     {"think": "lookup weather, then compute math",
      "steps": [{"skill": "lookup", "args": {"what": "weather", "about": ""}},
                {"skill": "compute", "args": {"op": "math", "text": "12 * 7", "of": ""}}]}),
    ("remember that my favorite color is green",
     {"think": "memory save",
      "steps": [{"skill": "memory", "args": {"op": "save", "key": "favorite color", "value": "green"}}]}),
    ("how heavy is a blue whale?",
     {"think": "wikipedia", "steps": [{"skill": "wikipedia", "args": {"query": "blue whale"}}]}),
    ("dance like a tango for 4 bars",
     {"think": "dance_style", "steps": [{"skill": "dance_style", "args": {"style": "tango", "bars": 4, "bpm": 0, "where": "robots"}}]}),
    ("make a stick figure on the LED matrix dance a waltz at 90 bpm",
     {"think": "dance_style on the matrix", "steps": [{"skill": "dance_style", "args": {"style": "waltz", "bars": 2, "bpm": 90, "where": "matrix"}}]}),
    ("hi, how's it going?",
     {"think": "answer", "steps": [{"skill": "answer", "args": {"text": "Going great, my motors are warm and ready to dance!"}}]}),
    ("make me a sandwich",
     {"think": "no skill for that", "steps": []}),
]

# "ft3": the v3 fine-tune. The one robot (HEAD_BODY), web search, and the skills for features
# that come later (skills/future.py), each with a rule line.
RULES_V3 = [
    "Do only what is asked, in order.",
    "Reply with mqtt_publish to the topic the user names, else topic \"reply\".",
    "To report a value, read it first, then use its {placeholder} in the message.",
    "Time, date, weather, your apps: lookup. Math, letters in a word: compute. Facts about the user (my ...): memory.",
    "Facts with a Wikipedia article (people, places, products, devices): wikipedia. Only news, scores, prices or recent "
    "events: web_search.",
    "A named dance style (waltz, salsa...): dance_style. Unison, mirror, canon, call and response are modes of dance. "
    "To the music playing: dance_to_music. On the LED matrix: where matrix; robot and matrix: all; else robots.",
    "Copy my moves: copy_me. Learn a move: learn_move. Name it: name_move. Dance with someone's robot: invite_duet.",
    "About yourself: self_report. Other questions or chat: answer. Impossible or unsafe: no steps. Never publish to a "
    "topic ending in /cmd.",
]

# "ft": the fine-tuned planner. Same rules and skill list as "think" but no few-shot
# examples: the model learned them in training (tools/finetune/gen_data.py uses
# exactly system_prompt(60, "think") as its system message).
STYLES = {"parts": (HEAD, RULES_PARTS, EXAMPLES_PARTS, "parts"),
          "think": (HEAD_THINK, RULES_THINK, EXAMPLES_THINK, "think"),
          "ft": (HEAD_THINK, RULES_THINK, [], "think"),
          "ft3": (HEAD_BODY, RULES_V3, [], "think")}


def _example_json(plan, think_chars, key="parts"):
    p = dict(plan)
    if think_chars <= 0:
        p.pop(key, None)
    return json.dumps(p, separators=(",", ":"))


def segments(think_chars=60, style=None):
    """Ordered (kind, text) pieces of the fixed prefix, for the token-chip view."""
    head, rules_l, examples, key = STYLES[style or config.PLAN_STYLE]
    if config.BODY_PROMPT and head is HEAD_THINK:
        head = HEAD_BODY
    body = config.BODY_PROMPT or style == "ft3"
    catalog = skills.catalog_text(style or config.PLAN_STYLE) + "\n" + (DANCE_CATALOG_BODY if body
                                                                        else DANCE_CATALOG_EXTRA)
    rules = "Rules:\n" + "\n".join(f"{i + 1}. {r}" for i, r in enumerate(rules_l))
    segs = [("system", head + "\n"), ("catalog", catalog + "\n"), ("rules", rules)]
    for c, p in examples:
        segs.append(("examples", c))
        segs.append(("examples", _example_json(p, think_chars, key)))
    return segs


def system_prompt(think_chars=60, style=None):
    return "".join(t for k, t in segments(think_chars, style) if k != "examples")


def messages(command, think_chars=60, style=None):
    """System prompt, then the few-shot examples as real chat turns (small models
    copy demonstrated turns far better than examples pasted into the system
    text), then the command. Everything before the last message is fixed."""
    style = style or config.PLAN_STYLE
    _, _, examples, key = STYLES[style]
    msgs = [{"role": "system", "content": system_prompt(think_chars, style)}]
    for c, p in examples:
        msgs.append({"role": "user", "content": c})
        msgs.append({"role": "assistant", "content": _example_json(p, think_chars, key)})
    msgs.append({"role": "user", "content": command})
    return msgs
