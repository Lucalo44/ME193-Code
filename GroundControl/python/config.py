"""All knobs in one place. Environment variables override for laptop/sim runs."""
import os

NAME = "luca"

# --- MQTT (assignment: MQTT over WebSockets) ---------------------------------
BROKER_HOST = os.environ.get("GC_BROKER", "test.mosquitto.org")
BROKER_PORT = int(os.environ.get("GC_BROKER_PORT", "8080"))
BROKER_WS_PATH = "/mqtt"                       # spike: "/" and "/mqtt" both work
TOPIC_BASE = f"ME193/q/{NAME}"
TOPIC_CMD = f"{TOPIC_BASE}/cmd"
TOPIC_STATUS = f"{TOPIC_BASE}/status"          # retained
TOPIC_REPLY = f"{TOPIC_BASE}/reply"            # default reply topic
TOPIC_EVENTS = f"{TOPIC_BASE}/events"
STATUS_PERIOD_S = 5.0

# Topics a plan may publish to. "reply" in a plan is an alias for the job's
# reply topic. Anything ending in /cmd is always refused (no command loops,
# no injecting commands into classmates' robots).
PUBLISH_ALLOW_EXACT = {NAME, TOPIC_REPLY, TOPIC_EVENTS}
PUBLISH_ALLOW_PREFIX = (f"{TOPIC_BASE}/",)
PUBLISH_DENY_SUFFIX = ("/cmd",)

# --- untrusted-input limits ---------------------------------------------------
MAX_CMD_CHARS = 300
MIN_JOB_INTERVAL_S = 2.0
QUEUE_CAP = 5

# --- LLM ------------------------------------------------------------------------
LLM_URL = os.environ.get("GC_LLM_URL", "http://llamacpp-models-runner:9999")
LLM_MODEL = os.environ.get("GC_LLM_MODEL", "custom/gc-planner-v3b-Q4_0")   # fine-tuned v3b: 83/84 + 10/11 v3 commands (docs/EVAL.md)
LLM_MODELS = ["custom/gc-planner-v3b-Q4_0", "custom/gc-planner-v2-Q4_0"]   # dashboard picker: v3b (default), v2 (fallback)
THINK_MAX_CHARS = int(os.environ.get("GC_THINK_CHARS", "60"))   # 0 = no think field
MAX_STEPS = 8
# "think": the model names the skills it will use in a short think, then writes steps
#          (repair if the steps don't match the names). Best held-out score.
# "parts": the model copies the command's clauses into parts, one step per part.
PLAN_STYLE = os.environ.get("GC_PLAN_STYLE", "think")
# The fine-tuned planner (tools/finetune/). Selecting it switches the planner to the "ft"
# prompt style (no few-shot examples); install with `tools/deploy.py --model <file.gguf>`.
FT_MODEL = "custom/gc-planner-v2-Q4_0"     # App Lab names it after its folder: models/llamacpp/custom/


def style_for(model):
    # Every fine-tuned planner (v1, v2, ...) was trained on the "ft" prompt; matching v1's
    # exact name alone sent v2 the few-shot prompt in its first eval.
    name = str(model).split("/")[-1]
    if name.startswith("gc-planner-v3"):
        return "ft3"                       # the one robot, web search, Part B skills
    if model == FT_MODEL or name.startswith("gc-planner"):
        return "ft"
    return "think" if PLAN_STYLE == "ft" else PLAN_STYLE
LLM_MAX_TOKENS = 220
LLM_TIMEOUT_S = 180
LLM_TOP_K = 5

# --- hardware -------------------------------------------------------------------
SIM = os.environ.get("GC_SIM", "0") == "1"
HEARTBEAT_S = 0.2
WHEEL_MAX = 255                 # sketch's MAX_SPEED
# Wheel direction as wired: -1 flips that wheel. Bench test 2026-12-06: both wheels ran
# backwards on "forward" (left/right order correct), so both are flipped.
WHEEL_SIGN_L = int(os.environ.get("GC_WHEEL_SIGN_L", "-1"))
WHEEL_SIGN_R = int(os.environ.get("GC_WHEEL_SIGN_R", "-1"))
CAR_DEADMAN_S = 0.6             # drive() refresh needed or the wheels stop
# Every wheel command is scaled by this on the way to the motors (dances, drive, turns, spins).
# Filming 2026-12-08: at full PWM the wheels spun far too fast, so 0.5 by default. Tune with
# GC_WHEEL_SCALE (0.1-1.0) and restart the app; open-loop turns stretch their time to match.
WHEEL_SCALE = min(1.0, max(0.1, float(os.environ.get("GC_WHEEL_SCALE", "0.5"))))

# LEGO Double Motor: reached through lego_service/lego_server.py on the board HOST
# (the app container has no D-Bus/BlueZ access). In the container the host is the
# Docker bridge gateway; on the laptop it's localhost (relay mode).
LEGO_ENABLED = os.environ.get("GC_LEGO", "1") == "1"
LEGO_HOST = os.environ.get("GC_LEGO_HOST", "")      # "" = auto (bridge gateway)
LEGO_PORT = int(os.environ.get("GC_LEGO_PORT", "8770"))
LEGO_CARD = os.environ.get("GC_LEGO_CARD", "0998")
LEGO_CARD_COLOR = os.environ.get("GC_LEGO_CARD_COLOR", "purple")
# The waist: a LEGO Single Motor. Same card as the arms' Double Motor (purple 0998): the library
# matches the device type too, so the card finds the Single Motor for the waist. "" = no waist motor.
# Off for now (2026-12-06): the waist motor isn't on the robot, and scanning for it every 15 s
# shares the Bluetooth radio with the arms. The waist lane still runs on the simulated waist
# (dashboard, labelled "sim"). Set GC_LEGO_WAIST_CARD=0998 when it's mounted.
LEGO_WAIST_CARD = os.environ.get("GC_LEGO_WAIST_CARD", "")
LEGO_WAIST_COLOR = os.environ.get("GC_LEGO_WAIST_COLOR", "purple")
LEGO_BUILD = os.environ.get("GC_LEGO_BUILD", "arms")   # "arms" (A/B = two arms) or "wheels"

# Yaw from the LEGO Double Motor's built-in IMU (no Modulino on this robot). The motor rides the
# torso, above the waist, so it reads the torso's heading; outside a dance the waist is centred
# and that is the robot's heading. Sign/scale map its yaw onto ours (+ = counter-clockwise, deg).
# Checked by hand on 2026-12-06 (top face up): a ~90 deg left turn read +911, so the motor reports
# tenths of a degree (scale 0.1) and left is already positive (sign +1).
# Closed-loop turns stay off until they're tried on the wheels.
LEGO_IMU = os.environ.get("GC_LEGO_IMU", "1") == "1"
LEGO_IMU_YAW_SIGN = int(os.environ.get("GC_LEGO_IMU_YAW_SIGN", "1"))
LEGO_IMU_SCALE = float(os.environ.get("GC_LEGO_IMU_SCALE", "0.1"))
LEGO_IMU_CLOSED_LOOP = os.environ.get("GC_LEGO_IMU_CLOSED_LOOP", "0") == "1"

# --- dance ----------------------------------------------------------------------
BPM_RANGE = (60, 160)
MAX_SECTIONS = 4
MAX_SECTION_BARS = 4
MAX_DANCE_S = 60
MAX_SONG_S = 240               # the favourite song, danced whole (dance/favorite.py): 204 s
MAX_LOOP_S = 300               # a looped dance ("loop it", "until I say stop") ends after 5 min or on STOP
MAX_LOOPS = 20
# One robot (legs/waist/arms) in the planner's prompt. On: v2 scored 83/84 with it (docs/EVAL.md),
# within the regression gate, and 7/8 on body-phrased commands (6/8 without).
BODY_PROMPT = os.environ.get("GC_BODY_PROMPT", "1") == "1"
FASTPATH = os.environ.get("GC_FASTPATH", "1") == "1"   # common one-step commands skip the LLM (Part 2, A3)
SUPERVISE_S = 10                # how often the supervisor checks the model runner answers (Part 2, A0)
COUNT_IN_BEATS = 4              # matrix counts 4-3-2-1 before the first beat (one bar, like a band)
LOOKAHEAD_S = 0.15

# --- ears: dance to the song that's playing (perception/ears.py, perception/beats.py) ---
EARS = os.environ.get("GC_EARS", "1") == "1"
MIC_DEVICE = os.environ.get("GC_MIC", "plughw:CARD=camera,DEV=0")   # the webcam's mic
MIC_RATE = 16000
MIC_LATENCY_S = float(os.environ.get("GC_MIC_LATENCY_S", "0.03"))   # USB + ALSA capture delay
# The webcam's "Mic Capture Volume" is digital, after the capsule: a phone playing loud next to
# the camera already flat-tops the input (peaks pinned at 0.125 at 0 dB), and at the default
# +24 dB 31% of samples clipped. 50% (+12 dB) leaves headroom; a laptop across the room was
# inaudible even at +24 dB, so the music has to be near the camera at a moderate volume.
MIC_GAIN_PCT = int(os.environ.get("GC_MIC_GAIN_PCT", "50"))
MIC_CLIP_FRAC = 0.01            # more than 1% of samples pinned at the peak = clipping
LISTEN_MIN_S = 8.0              # audio needed before the first lock
LISTEN_WINDOW_S = 12.0          # the newest seconds used for each lock
LISTEN_MAX_WAIT_S = 15.0        # give up and dance at the style's tempo after this
# A lock is trusted when the pulse is clear and the first and last 8 s of the clip agree on the
# tempo (68% of windows accepted at 95% precision on 22 songs, tools/bench/beats_eval.py)
BEAT_MIN_PULSE = float(os.environ.get("GC_BEAT_MIN_PULSE", "0.10"))
BEAT_AGREE = 0.03

# --- dashboard ---
WEB_TLS = os.environ.get("GC_WEB_TLS", "1") == "1"   # https on :7000 (needed for the mic)

# --- viz ------------------------------------------------------------------------
VIZ_QUEUE = 500
