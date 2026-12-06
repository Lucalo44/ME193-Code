#!/usr/bin/env python3
"""Hand calibration for the LEGO arms: no motor power, the arms are positioned by hand.

Runs on the board host next to lego_server.py and talks to it on port 8770.

    python lego_calibrate.py read            # absolute positions of A (left arm) and B (right arm)
    python lego_calibrate.py down            # arms hanging straight down -> zero_a, zero_b
    python lego_calibrate.py up              # both arms lifted straight OUT to the side -> a_sign, b_sign
    python lego_calibrate.py show            # what calibration.json holds

`down` and `up` merge their values into calibration.json; restart lego_server.py to load it.
"""
import json
import os
import socket
import sys

PORT = 8770
CAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json")


def positions():
    s = socket.create_connection(("127.0.0.1", PORT), timeout=3)
    f = s.makefile()
    s.sendall((json.dumps({"op": "state", "rid": 1, "device": "arms"}) + "\n").encode())
    while True:
        m = json.loads(f.readline())
        if m.get("rid") == 1:
            break
    s.close()
    if not m.get("ble"):
        sys.exit(f"Double Motor not connected: {m.get('error')}")
    return [x["abs"] for x in m["motors"]]


def load():
    try:
        with open(CAL_FILE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save(cal):
    with open(CAL_FILE, "w") as f:
        json.dump(cal, f, indent=2)
    print("saved", CAL_FILE, cal)


def delta(a, b):
    """Signed shortest difference b - a, in degrees."""
    return (b - a + 180) % 360 - 180


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "read"
    cal = load()
    if cmd == "read":
        a, b = positions()
        print(f"A (left arm) {a}   B (right arm) {b}")
    elif cmd == "show":
        print(json.dumps(cal, indent=2))
    elif cmd == "down":
        a, b = positions()
        cal.update(zero_a=a, zero_b=b)
        save(cal)
    elif cmd == "up":
        if "zero_a" not in cal:
            sys.exit("run `down` first")
        a, b = positions()
        da, db = delta(cal["zero_a"], a), delta(cal["zero_b"], b)
        print(f"lifting moved A by {da} deg, B by {db} deg (expected about +-90 each)")
        if min(abs(da), abs(db)) < 45:
            sys.exit("an arm moved less than 45 deg: lift both arms straight out to the side and retry")
        cal.update(a_sign=1 if da > 0 else -1, b_sign=1 if db > 0 else -1)
        save(cal)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
