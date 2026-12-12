"""agent_interface chat: the arm commands. Parsing, and the dispatch: each chat line makes the same node call as its
endpoint (as the human), so the transcript and the safety checks are the same."""
import inspect
import math

import pytest
from fastapi.testclient import TestClient

from robot_utils.nodes.agent_interface import chat
from robot_utils.nodes.agent_interface.node import AgentNav

ARMS = ["arm_left", "arm_right"]


# -- parsing ------------------------------------------------------------------------------------------------

def test_arm_selection():
    assert chat.parse("arm enable", ARMS) == ("arm_enable", {"arm": None})
    assert chat.parse("arm left enable", ARMS) == ("arm_enable", {"arm": "arm_left"})
    assert chat.parse("arm arm_right disable", ARMS) == ("arm_disable", {"arm": "arm_right"})
    assert chat.parse("arm right disable")[1]["arm"] == "right"          # no arm list: as typed (the node checks)
    with pytest.raises(ValueError, match="no arm 'up'"):
        chat.parse("arm up enable", ARMS)
    with pytest.raises(ValueError, match="matches"):
        chat.parse("arm arm enable", ARMS)
    with pytest.raises(ValueError):
        chat.parse("arm left", ARMS)
    with pytest.raises(ValueError):
        chat.parse("arm left enable now", ARMS)
    assert chat.parse("arms") == ("arms", {})


def test_arm_forwards():
    m, kw = chat.parse("arm right home", ARMS)
    assert m == "arm_forward" and kw == {"kind": "arm_home", "method": "POST", "path": "/home", "body": None,
                                         "lease": True, "arm": "arm_right"}
    assert chat.parse("arm cancel")[1]["path"] == "/cancel"
    m, kw = chat.parse("arm state")
    assert (kw["kind"], kw["method"], kw["lease"]) == ("arm_state", "GET", False)
    assert chat.parse("arm grip 30 15")[1]["body"] == {"gap_mm": 30.0, "max_force_n": 15.0}
    assert chat.parse("arm grip 0")[1]["body"] == {"gap_mm": 0.0}
    with pytest.raises(ValueError):
        chat.parse("arm grip")
    assert chat.parse("arm geometry")[1]["method"] == "GET"
    m, kw = chat.parse("arm geometry 0.3,0,0.2,0,90d,0 gap=40")
    assert kw["method"] == "POST" and kw["body"]["gap_mm"] == 40
    assert kw["body"]["pose"]["rpy"][1] == pytest.approx(math.pi / 2)
    assert chat.parse("arm geometry q 0,0,0,0,0,0,0")[1]["body"] == {"q": [0.0] * 7}
    m, kw = chat.parse("arm ik 0.3,0,0.2,0,0,0")
    assert kw["body"] == {"pose": {"pos": [0.3, 0, 0.2], "rpy": [0, 0, 0]}} and kw["lease"] is False
    with pytest.raises(ValueError):
        chat.parse("arm ik 0.3,0,0.2")                                    # the arm node needs an orientation


def test_arm_servo_move():
    assert chat.parse("arm servo ready") == ("arm_servo", {"arm": None, "body": {"name": "ready"}})
    m, kw = chat.parse("arm left servo 0.3,0.1,-0.2,0,90d,0 lin_vel=0.05", ARMS)
    assert kw["arm"] == "arm_left" and kw["body"]["pose"]["pos"] == [0.3, 0.1, -0.2]
    assert kw["body"]["pose"]["rpy"][1] == pytest.approx(math.pi / 2) and kw["body"]["lin_vel"] == 0.05
    assert chat.parse("arm servo 0.4,0,0 tips")[1]["body"] == {"pose": {"pos": [0.4, 0, 0]}, "point": "fingertips"}
    with pytest.raises(ValueError, match="tips"):
        chat.parse("arm servo 0.4,0,0")                                   # a TCP pose needs its orientation
    with pytest.raises(ValueError):
        chat.parse("arm servo ready tips")
    with pytest.raises(ValueError):
        chat.parse("arm servo 0.4,0,0,0,0,0 speed=1")
    assert chat.parse("arm move 0,0,0.05")[1]["body"] == {"delta": {"pos": [0, 0, 0.05], "frame": "arm"}}
    b = chat.parse("arm move 0.02,0,0,0,0,10d tool tips duration=2")[1]["body"]
    assert b["delta"]["frame"] == "tool" and b["point"] == "fingertips" and b["duration"] == 2
    assert b["delta"]["rpy"][2] == pytest.approx(math.radians(10))
    with pytest.raises(ValueError):
        chat.parse("arm move up")


def test_arm_wait_traj():
    assert chat.parse("arm wait") == ("arm_wait", {"arm": None, "timeout": 30.0})
    assert chat.parse("arm right wait 5", ARMS) == ("arm_wait", {"arm": "arm_right", "timeout": 5.0})
    with pytest.raises(ValueError):
        chat.parse("arm wait 90")
    m, kw = chat.parse("arm traj 1.5:0.05,0,0 3:0.05,0,-0.04,0,0,5d tool tips preview on s3")
    assert m == "arm_trajectory" and kw["frame"] == "tool" and kw["point"] == "fingertips"
    assert kw["preview"] and kw["snapshot"] == "s3"
    assert kw["waypoints"][0] == {"t": 1.5, "pos": [0.05, 0, 0]} and len(kw["waypoints"][1]["rpy"]) == 3
    assert chat.parse("arm traj 2:0,0,0.03")[1]["frame"] == "world"
    with pytest.raises(ValueError):
        chat.parse("arm traj preview")


def test_check_imagines_named_arms():
    m, kw = chat.parse("check 0.3 0 arm 0.3,0,0.5 gap=40")              # unchanged: the first arm
    assert kw["arm"] == {"pose": {"pos": [0.3, 0, 0.5], "rpy": [0, 0, 0]}, "gap_mm": 40} and "arms" not in kw
    m, kw = chat.parse("check 0.3 0 arm right 0.3,0,0.5 arm left 0.3,0.1,0.4,0,0,0 gap=30", ARMS)
    assert kw["arm"] is None and set(kw["arms"]) == set(ARMS)
    assert kw["arms"]["arm_right"] == {"pose": {"pos": [0.3, 0, 0.5], "rpy": [0, 0, 0]}, "gap_mm": 30}
    assert (kw["x"], kw["y"]) == (0.3, 0.0)
    with pytest.raises(ValueError):
        chat.parse("check 0 0 arm right", ARMS)


def test_help_lists_the_arm_commands():
    for word in ("arms", "servo", "move", "grip", "wait", "traj", "tips", "tool", "preview"):
        assert word in chat.HELP


# -- dispatch: the same node call as the endpoint -------------------------------------------------------------

class StubNode:
    """Records the arm calls the server makes (arguments bound to AgentNav's signatures)."""
    arm_names = ARMS
    session = None
    on_change = None

    def __init__(self):
        self.calls, self.turns = [], []

    def start(self):
        pass

    def close(self):
        pass

    def turn(self, *a, **k):
        self.turns.append((a, k))

    def _rec(self, name, *a, **k):
        args = inspect.signature(getattr(AgentNav, name)).bind(None, *a, **k)
        args.apply_defaults()
        d = dict(args.arguments)
        d.pop("self")
        d.pop("comment", None)
        self.calls.append((name, d))
        return {"arm_wait": {"done": True, "waited_s": 0.0},
                "arm_trajectory": {"trajectory": {"duration_s": 1.0}}}.get(name, {"ok": True})

    def __getattr__(self, name):
        if name.startswith("arm_"):
            return lambda *a, **k: self._rec(name, *a, **k)
        raise AttributeError(name)


@pytest.fixture
def client():
    from robot_utils.nodes.agent_interface.server import create_app
    node = StubNode()
    with TestClient(create_app(node, start=False)) as c:
        yield c, node


H = {"X-Operator": "human"}
SAME = [  # (chat line, endpoint method, path, json body or query params)
    ("arm enable", "POST", "/arm/enable", {}),
    ("arm right enable", "POST", "/arms/arm_right/enable", {}),
    ("arm left disable", "POST", "/arms/arm_left/disable", {}),
    ("arm right home", "POST", "/arms/arm_right/home", {}),
    ("arm cancel", "POST", "/arm/cancel", {}),
    ("arm right state", "GET", "/arms/arm_right/state", None),
    ("arm geometry", "GET", "/arm/geometry", None),
    ("arm right geometry 0.3,0,0.2,0,0,0 gap=40", "POST", "/arms/arm_right/geometry",
     {"pose": {"pos": [0.3, 0, 0.2], "rpy": [0, 0, 0]}, "gap_mm": 40}),
    ("arm ik 0.3,0,0.2,0,1.5,0", "POST", "/arm/ik", {"pose": {"pos": [0.3, 0, 0.2], "rpy": [0, 1.5, 0]}}),
    ("arm right grip 30 12", "POST", "/arms/arm_right/gripper", {"gap_mm": 30, "max_force_n": 12}),
    ("arm servo ready", "POST", "/arm/servo", {"name": "ready"}),
    ("arm right servo 0.3,0.1,-0.2,0,1.5,0 lin_vel=0.05", "POST", "/arms/arm_right/servo",
     {"pose": {"pos": [0.3, 0.1, -0.2], "rpy": [0, 1.5, 0]}, "lin_vel": 0.05}),
    ("arm servo 0.4,0,0 tips", "POST", "/arm/servo", {"pose": {"pos": [0.4, 0, 0]}, "point": "fingertips"}),
    ("arm left move 0,0,0.05,0,0,0.1 tool tips", "POST", "/arms/arm_left/servo",
     {"delta": {"pos": [0, 0, 0.05], "rpy": [0, 0, 0.1], "frame": "tool"}, "point": "fingertips"}),
    ("arm right wait 5", "GET", "/arms/arm_right/wait", {"timeout": 5}),
    ("arm wait", "GET", "/arm/wait", None),
    ("arm right traj 1.5:0.05,0,0 3:0.05,0,-0.04 tool preview on s2", "POST", "/arms/arm_right/trajectory",
     {"waypoints": [{"t": 1.5, "pos": [0.05, 0, 0]}, {"t": 3, "pos": [0.05, 0, -0.04]}], "frame": "tool",
      "preview": True, "snapshot": "s2"}),
    ("arm traj 2:0,0,0.03", "POST", "/arm/trajectory", {"waypoints": [{"t": 2, "pos": [0, 0, 0.03]}]}),
]


@pytest.mark.parametrize("line,method,path,body", SAME, ids=[s[0] for s in SAME])
def test_chat_makes_the_endpoints_call(client, line, method, path, body):
    c, node = client
    kw = {"params": body} if method == "GET" else {"json": body}
    r = c.request(method, path, headers=H, **kw)
    assert r.status_code == 200, r.text
    r2 = c.post("/chat", json={"text": line})
    assert r2.status_code == 200, r2.text
    assert r2.json() == r.json()
    assert len(node.calls) == 2 and node.calls[1] == node.calls[0], node.calls
    assert node.calls[1][1]["actor"] == "human"


def test_chat_arms_and_refusals(client):
    c, node = client
    assert c.post("/chat", json={"text": "arms"}).json() == {"arms": ARMS, "primary": "arm_left"}
    r = c.post("/chat", json={"text": "arm middle enable"})
    assert r.status_code == 422 and "no arm 'middle'" in r.json()["detail"]
    r = c.post("/chat", json={"text": "arm grip -3"})                   # the endpoint's own bounds
    assert r.status_code == 422 and "gap_mm" in r.json()["detail"]
    r = c.post("/chat", json={"text": "arm traj 20:0,0,0.01"})          # t <= 10 s
    assert r.status_code == 422 and "waypoints.0.t" in r.json()["detail"]
    r = c.post("/chat", json={"text": "arm servo 0.3,0,0,0,0,0 lin_vel=-1"})
    assert r.status_code == 422 and "lin_vel" in r.json()["detail"]
    assert not node.calls                                               # nothing reached the node
