"""The host service routes each request to its LEGO device: the arms' Double Motor or the
waist's Single Motor (lego_service/lego_server.py), tested with fake devices over a real socket."""
import json
import socket
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lego_service"))
import lego_server as ls  # noqa: E402


class FakeDev:
    def __init__(self, kind):
        self.kind, self.ble, self.rtt_ms, self.offset_ms, self.error = kind, True, 10.0, 0.0, None
        self.executed, self.stopped = [], 0

    def positions(self):
        return [0]

    def execute(self, kf):
        self.executed.append(kf["action"])

    def stop(self):
        self.stopped += 1

    def state(self):
        return {"ble": True, "kind": self.kind}


def test_requests_reach_the_right_device(monkeypatch):
    arms, waist = FakeDev("double"), FakeDev("single")
    monkeypatch.setattr(ls, "DEVICES", {"arms": arms, "waist": waist})
    monkeypatch.setattr(ls, "MOTION_WAIT_S", 0.01, raising=False)
    srv = ls.Server(("127.0.0.1", 0), ls.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    s = socket.create_connection(srv.server_address)
    f = s.makefile("rw")

    def ask(**req):
        f.write(json.dumps(req) + "\n")
        f.flush()
        while True:
            msg = json.loads(f.readline())
            if msg.get("rid") == req.get("rid"):
                return msg

    assert ask(op="hello", rid=1, device="waist")["device"] == "SingleMotor"
    assert ask(op="state", rid=2, device="waist")["kind"] == "single"
    t0 = time.time() + 0.05
    kfs = [{"i": 0, "beat": 0, "t": 0.0, "action": "waist", "params": {"angle": 20, "speed": 50}}]
    assert ask(op="timeline", rid=3, device="waist", dance_id="d1", t_start=t0, keyframes=kfs)["ok"]
    for _ in range(100):
        f.write(json.dumps({"op": "keepalive", "device": "waist"}) + "\n")
        f.flush()
        if waist.executed:
            break
        time.sleep(0.01)
    assert waist.executed == ["waist"] and arms.executed == []
    assert ask(op="stop", rid=4)["ok"] and arms.stopped >= 1 and waist.stopped >= 1   # stop means everything
    s.close()
    srv.shutdown()


def test_lego_imu_conversion():
    from hal.performers import lego_imu
    assert lego_imu({"imu": None}) is None
    assert lego_imu({"ble": False, "error": "x"}) is None
    r = lego_imu({"imu": {"yaw": -30, "pitch": 2, "roll": -1}})
    assert r == {"yaw": 330.0, "pitch": 2.0, "roll": -1.0, "source": "lego-imu"}
    assert lego_imu({"imu": {"yaw": 30, "pitch": 0, "roll": 0}}, sign=-1)["yaw"] == 330.0
    assert lego_imu({"imu": {"yaw": 450, "pitch": 0, "roll": 0}}, scale=0.1)["yaw"] == 45.0


def test_lego_imu_nan_before_first_notification():
    from hal.performers import lego_imu
    assert lego_imu({"imu": {"yaw": float("nan"), "pitch": float("nan"), "roll": float("nan")}}) is None
