"""Typed responses of agent: every JSON endpoint declares a response model, and that model passes
the handler's dict through unchanged (response_model silently drops undeclared keys and turns ints
into floats, so this compares the raw handler output with what the client gets: same keys, same
order, same JSON types). Runs on the simulated stack of test_agent (swerve sim, estimator,
pose_servo, fake 3d_perception), with agent itself behind a TestClient."""
import json
import time
from importlib import resources

import fastapi.routing
import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from pydantic import TypeAdapter

import helpers
from helpers import same, waiter
from robot_utils.nodes.agent_interface.sim import demo_scene, fake_arm_app, fake_perception_app

NON_JSON = {"/guide.md", "/memory/persona.md", "/events", "/sessions/{sid}/export.zip", "/sessions/{sid}/log.jsonl",
            "/sessions/{sid}/thumbs/{fn}", "/images/{name}", "/images/{sid}/grid.jpg"}
HUMAN = {"X-Operator": "human"}
BOARD = [380, 30, 660, 110]   # colour pixels inside the demo scene's whiteboard, seen from the start pose


wait_for = waiter(10.0, 0.05)


def serve(app):
    url, srv, t = helpers.serve(app)
    return url, (srv, t)


def bare(d):
    """A reply without the agent's `since_last_call`."""
    return {k: v for k, v in d.items() if k != "since_last_call"}


def settle(nav):
    """After a quick disable / enable: let agent's pose_servo watcher see it enabled again, so a
    late 'disabled' poll does not abort the next goal."""
    wait_for(lambda: (nav._ps_status or {}).get("status") == "idle")
    time.sleep(0.3)


@pytest.fixture
def api(monkeypatch, tmp_path):
    """(call, nav, routes): ``call(method, path, ...)`` returns the response JSON after checking it."""
    from robot_utils.nodes.agent_interface.node import AgentNav
    from robot_utils.nodes.agent_interface.server import create_app
    from robot_utils.nodes.estimator.node import EstimatorNode
    from robot_utils.nodes.estimator.server import create_app as est_app
    from robot_utils.nodes.pose_servo.node import PoseServoNode
    from robot_utils.nodes.pose_servo.server import create_app as ps_app
    from robot_utils.nodes.swerve.node import SwerveNode
    from robot_utils.nodes.swerve.server import create_app as sw_app
    from robot_utils.nodes.swerve.sim import start_sim, stop_sim

    raw = []      # (response field, handler output as plain JSON); the peer servers record here too
    orig = fastapi.routing.serialize_response

    async def recording(**kw):
        raw.append((kw.get("field"), json.loads(json.dumps(kw["response_content"]))))
        return await orig(**kw)
    monkeypatch.setattr(fastapi.routing, "serialize_response", recording)

    sims, iface = start_sim()
    sw = SwerveNode(iface)
    servers = []
    sw_url, s = serve(sw_app(sw)); servers.append(s)
    wait_for(lambda: sw.status == "running")
    est = EstimatorNode(sw_url, None)
    est_url, s = serve(est_app(est)); servers.append(s)

    def pose():
        p = est.state().get("pose")
        return (p["x"], p["y"], p["theta"]) if p else (0.0, 0.0, 0.0)

    per_url, s = serve(fake_perception_app(demo_scene(), pose)); servers.append(s)
    ps_url, s = serve(ps_app(PoseServoNode(sw_url, est_url))); servers.append(s)
    arm_url, s = serve(fake_arm_app()); servers.append(s)
    nav = AgentNav(ps_url, per_url, est_url, str(tmp_path / "nav"), "cautious", require_imu=False, description=None,
                   arm=arm_url, swerve=sw_url)
    app = create_app(nav)
    routes = {(m, r.path): r for r in app.routes if isinstance(r, APIRoute) for m in r.methods}

    def call(method, path, route=None, status=200, **kw):
        raw.clear()
        r = client.request(method, path, **kw)
        assert r.status_code == status, (path, r.text)
        if status != 200:
            return r.json()
        rt = routes[(method, route or path)]
        assert rt.response_model is not None, f"{method} {path} has no response model"
        TypeAdapter(rt.response_model).validate_python(r.json())
        mine = [c for f, c in raw if f is rt.response_field]
        assert len(mine) == 1, f"{method} {path}: handler output not captured"
        same(r.json(), mine[0], f"{method} {path}")
        return r.json()

    with TestClient(app) as client:
        wait_for(lambda: nav.pose_now() is not None, 15)
        yield call, nav, routes
    for srv, t in reversed(servers):
        srv.should_exit = True
        t.join(10)
    stop_sim(sims, iface)


def test_every_json_endpoint_is_typed_and_lossless(api):
    call, nav, routes = api
    untyped = {f"{m} {p}" for (m, p), r in routes.items()
               if r.include_in_schema and p not in NON_JSON and r.response_model is None}
    assert not untyped
    call("GET", "/time")
    assert call("GET", "/health")["session"] is None                      # an extra key survives
    assert call("GET", "/meta")["guide"] == "guide.md"
    st = call("GET", "/state")                                            # no session, nothing enabled
    assert st["session"] is None and st["caps"] is None and st["latch"] is None
    assert call("DELETE", "/session") == {"since_last_call": [], "closed": False}
    assert call("GET", "/sessions") == []
    assert call("GET", "/persona") == st["persona"]
    assert call("POST", "/persona/fresh", route="/persona/{name}", headers=HUMAN)["active"] == "fresh"

    out = call("POST", "/session", json={"agent": "Typed", "avatar": "🦉"})
    assert nav.session["persona"] == "fresh"
    assert "camera_summary" in out
    call("GET", "/robot", params={"comment": "describe"})
    out = call("POST", "/enable", json={"caps": {"max_speed": 0.12}})
    assert out["base"] and out["arm"]["enabled"] and out["since_last_call"] == []
    look = call("POST", "/look", json={"grid": True})
    sid = look["snapshot"]
    call("POST", "/look", json={"grid": {"step": 100, "values": "z"}})
    call("POST", "/zoom", json={"snapshot": sid, "box": BOARD, "values": "xyz"})
    call("POST", "/zoom", json={"snapshot": sid, "box": BOARD, "values": "xz"})
    call("POST", "/zoom", json={"snapshot": sid})
    call("GET", "/session/geometry")
    call("POST", "/session/geometry", json={"camera": {"xyz": [0.01, 0, 0]}})
    call("POST", "/plan/check", json={"frame": "local", "x": 0.3})
    call("POST", "/session/geometry", json={"camera": {}})
    call("POST", "/query/region", json={"select": {"box": [400, 20, 700, 160]}, "exclude": [{"disk": [520, 60, 25]}]})
    call("POST", "/query/region", json={"select": {"box": [0, 0, 4, 4]}})        # (almost) no depth: few keys
    plane = call("POST", "/query/plane", json={"select": {"box": BOARD}})     # the board, 3 m ahead
    assert plane["kind"] == "plane" and "world" in plane
    call("POST", "/query/line", json={"points": [[400, 120], [500, 125], [600, 130]], "snapshot": sid})
    call("POST", "/plan/check", json={"frame": "local", "x": 1.4, "y": -0.75})
    call("POST", "/plan/check", json={"frame": "local", "theta": 0.5})          # turn in place: note
    ap = call("POST", "/plan/approach", json={"query": plane["query"], "standoff": 2.4})

    # chat: each command replies as its endpoint
    box = " ".join(str(v) for v in BOARD)
    for text in ("help", "robot", "look grid", "region box 400 20 700 160", f"plane box {box}",
                 "line 400,120 500,125 600,130", "check 0.2 0 10d", f"approach {plane['query']} 2.4",
                 "note chat note", "place spot", "place turned 0 0 20d", "disable", "release", "enable"):
        call("POST", "/chat", json={"text": text})
    settle(nav)

    g = call("POST", "/goal", json={**ap["proposal"], "speed": 0.1, "comment": "approach"})
    gid = g["goal_id"]
    st = call("GET", f"/goals/{gid}", route="/goals/{gid}")
    assert st["done"] or "progress" in st
    res = call("GET", f"/goals/{gid}/wait", route="/goals/{gid}/wait", params={"timeout": 40})
    assert res["done"] and res["result"]["result"], res                  # reached (or aborted by a race)

    assert bare(call("POST", "/memory/note", json={"text": "board ahead"})) == {"notes": 2}
    call("POST", "/memory/place", json={"name": "here"})
    call("POST", "/memory/place", json={"name": "facing", "theta": 0.3})
    mem = call("GET", "/memory")
    assert mem["places"]["here"]["theta"] is None
    g2 = call("POST", "/goal", json={"frame": "place:facing"})
    call("POST", "/stop")
    wait_for(lambda: nav.goals[g2["goal_id"]].done.is_set(), 20)
    call("GET", f"/goals/{g2['goal_id']}", route="/goals/{gid}")

    assert call("POST", "/reflex", params={"force": True}, headers=HUMAN) == {"force": True}
    assert call("POST", "/alignment", params={"force": False}, headers=HUMAN) == {"force": False}

    # the arm, through this node
    call("POST", "/enable", json={"base": False})                         # the arm alone (already held: re-enable)
    settle(nav)                                                           # the base idle again after the stop
    sv = call("POST", "/arm/servo", json={"pose": {"pos": [0.35, 0.1, 0.2], "rpy": [0, 1.57, 0]}, "comment": "reach"})
    assert sv["align"]["done"] and sv["align"]["axis_deg"] == 45.0 and sv["id"] == 1, sv["align"]
    sv = call("POST", "/arm/servo", json={"name": "home", "align_wheels": False})
    assert sv["align"]["done"] is False
    call("POST", "/arm/servo", status=422, json={"pose": {"pos": [3, 0, 0], "rpy": [0, 0, 0]}})
    call("POST", "/arm/home")
    call("POST", "/arm/gripper", json={"gap_mm": 30})
    call("POST", "/arm/cancel")
    call("POST", "/arm/ik", json={"pose": {"pos": [0.3, 0, 0.2], "rpy": [0, 0, 0]}})
    call("GET", "/arm/geometry")
    call("POST", "/arm/geometry", json={"q": [0.0] * 6})
    call("GET", "/arm/state")
    call("POST", "/arm/disable")
    call("POST", "/arm/enable")
    call("POST", "/profile/normal", route="/profile/{name}", headers=HUMAN)
    assert call("POST", "/disable", json={}, headers=HUMAN) == {"enabled": False, "latched": True}
    assert nav.arm["token"] is None                                       # the arm released too
    st = call("GET", "/state")                                            # held, goals, memory, reflex
    assert st["latch"] and st["goals"] and st["memory"]["notes"]
    assert call("POST", "/release", json={}, headers=HUMAN) == {"released": True}
    call("POST", "/chat", json={"text": "enable"})
    settle(nav)
    cg = call("POST", "/chat", json={"text": "goal 0.1 0 5d"})
    call("GET", f"/goals/{cg['goal_id']}/wait", route="/goals/{gid}/wait", params={"timeout": 30})
    call("POST", "/chat", json={"text": "stop"})

    log = call("GET", "/log", params={"since": 0})
    assert {"session", "look", "query_plane", "goal", "event"} <= {t["kind"] for t in log["turns"]}
    assert all("thumbs" in t for t in log["turns"] if t["session"])
    call("POST", "/estop", json={"reason": "typed test"})                  # last: it latches the swerve
    call("POST", "/chat", json={"text": "estop chat"})
    call("GET", "/state")

    live = log["session"]["id"]
    rows = call("GET", "/sessions")                                       # live: no `ended`
    assert rows[0]["live"] and "ended" not in rows[0]
    closed = call("DELETE", "/session")
    assert bare(closed) == {"closed": live}
    rows = call("GET", "/sessions")                                       # ended: `ended`, `turns`
    assert rows[0]["ended"] and rows[0]["turns"] > 10 and not rows[0]["live"]
    stored = call("GET", f"/sessions/{live}", route="/sessions/{sid}")
    assert stored["turns"] and stored["session"]["id"] == live
    assert call("DELETE", f"/sessions/{live}", route="/sessions/{sid}", headers=HUMAN) == {"deleted": live}

    memory = nav.memory                                                   # the check catches a dropped key
    nav.memory = {**memory, "undeclared": 1}
    with pytest.raises(AssertionError, match="keys"):
        call("GET", "/memory")
    nav.memory = memory


def test_codex_field_memory_is_read_only_and_independent_of_session(tmp_path):
    from robot_utils.nodes.agent_interface.node import AgentNav
    from robot_utils.nodes.agent_interface.server import create_app

    nav = AgentNav(None, None, None, str(tmp_path), description=None)
    path = "/memory/persona.md"
    expected = resources.files("robot_utils.nodes.agent_interface").joinpath("personas", "Codex_Ink.md").read_bytes()
    with TestClient(create_app(nav, start=False)) as client:
        assert path in client.get("/guide.md").text
        r = client.get(path)
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/markdown")
        assert r.content == expected and r.content.strip()
        assert nav.session is None and nav.n_turn == 0
        nav.memory["notes"].append({"text": "session-only observation"})
        assert client.post(path, content="overwrite").status_code == 405
        assert client.get(path).content == expected
        assert client.get("/memory/journal.md").status_code == 404
        assert nav.memory["notes"] == [{"text": "session-only observation"}]


def test_persona_selection_controls_all_field_memory_access(tmp_path):
    from robot_utils.nodes.agent_interface.node import AgentNav
    from robot_utils.nodes.agent_interface.server import create_app

    def new_node():
        return AgentNav(None, None, None, str(tmp_path), description=None)

    nav = new_node()
    with TestClient(create_app(nav, start=False)) as client:
        path = "/memory/persona.md"
        initial = client.get("/persona").json()
        assert initial["active"] == "Codex_Ink" and initial["memory"] == path[1:]
        assert initial["avatar"].startswith("data:image/svg+xml;base64,")
        original = client.get(path)
        assert original.headers["cache-control"] == "no-store"
        nav.memory["notes"].append({"text": "test"})
        assert client.post("/persona/fresh").status_code == 403
        assert client.post("/persona/unknown", headers=HUMAN).status_code == 422
        assert client.get("/persona").json() == initial
        fresh = client.post("/persona/fresh", headers=HUMAN).json()
        assert fresh == {"active": "fresh", "choices": initial["choices"], "memory": None, "avatar": "🤖"}
        assert new_node().persona_info() == fresh
        blank = client.get(path)
        assert blank.status_code == 204 and blank.content == b""
        assert blank.headers["cache-control"] == "no-store"
        for url in ("/memory/codex.md", "/memory/Codex_Ink.md", "/personas/Codex_Ink.md"):
            assert client.get(url).status_code == 404
        assert client.post("/persona/Codex_Ink", headers=HUMAN).json() == initial
        assert client.get(path).content == original.content
        assert nav.memory["notes"] == [{"text": "test"}]
    (tmp_path / "persona.txt").write_text("../guide.md")
    assert new_node().persona_info() == fresh


def test_session_avatars_follow_opening_persona_and_accept_custom_images(tmp_path):
    from robot_utils.nodes.agent_interface.node import AgentNav
    from robot_utils.nodes.agent_interface.server import create_app

    nav = AgentNav(None, None, None, str(tmp_path), description=None)
    with TestClient(create_app(nav, start=False)) as client:
        session = client.post("/session", json={"agent": "Ink"}).json()["session"]
        assert session["avatar"] == nav.persona_info()["avatar"]
        assert client.post("/persona/fresh", headers=HUMAN).status_code == 200
        assert client.get("/log").json()["session"] == session
        assert client.get("/sessions").json()[0]["persona"] == "Codex_Ink"
        for bad in ("data:text/html,wrong", "data:image/png;base64," + "x" * 65536):
            assert client.post("/session", json={"agent": "Test", "avatar": bad}).status_code == 422
            assert nav.session == session
        blank = client.post("/session", json={"agent": "Test"}).json()["session"]
        assert blank["avatar"] == "🤖" and blank["persona"] == "fresh"
        image = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw=="
        custom = client.post("/session", json={"agent": "Test", "avatar": image}).json()["session"]
        assert len({session["id"], blank["id"], custom["id"]}) == 3
        assert client.get("/sessions/" + session["id"]).json()["session"]["persona"] == "Codex_Ink"
        assert custom["avatar"] == image
        assert client.get("/sessions").json()[0]["avatar"] == image


def test_openapi_documents_shapes_and_media_types(tmp_path):
    from robot_utils.nodes.agent_interface.node import AgentNav
    from robot_utils.nodes.agent_interface.server import create_app
    spec = create_app(AgentNav(None, None, None, str(tmp_path), description=None), start=False).openapi()
    ok = {(m.upper(), p): op["responses"]["200"] for p, ops in spec["paths"].items() for m, op in ops.items()}
    media = {p: set(r["content"]) for (m, p), r in ok.items() if p in NON_JSON}
    assert media == {"/guide.md": {"text/markdown"}, "/memory/persona.md": {"text/markdown"}, "/events": {"text/event-stream"},
                     "/sessions/{sid}/export.zip": {"application/zip"},
                     "/sessions/{sid}/log.jsonl": {"application/x-ndjson"},
                     "/sessions/{sid}/thumbs/{fn}": {"image/jpeg"}, "/images/{name}": {"image/jpeg", "image/png"},
                     "/images/{sid}/grid.jpg": {"image/jpeg"}}
    assert "pose_world" in ok[("GET", "/events")]["description"]
    for (m, p), resp in ok.items():
        if p not in NON_JSON:
            assert "$ref" in json.dumps(resp["content"]["application/json"]["schema"]), (m, p)
    schemas = spec["components"]["schemas"]
    assert "m/s" in schemas["Caps"]["properties"]["max_speed"]["description"]
    assert "snapshot:<id>" in schemas["Frames"]["properties"]
