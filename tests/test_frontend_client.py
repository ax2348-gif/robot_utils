"""Composite frontend. No hardware, service manager, or network."""
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from robot_utils.frontend.__main__ import main
from robot_utils.frontend.client import Registry, create_client, load_registry
from robot_utils.frontend.config import ConfigError, parse_config
from robot_utils.nodes.common.protocol import pack_record

LOCAL = "http://127.0.0.1:8188"
UPSTREAM = "http://robot.invalid"
OVERLAY = {"name": "hand_view", "kind": "marker_overlay"}
SERVICE = {"name": "scene", "kind": "loopback", "port": 8190}


def client(handler, **config):
    app = create_client(UPSTREAM, Registry.model_validate(config), transport=httpx.MockTransport(handler))
    return TestClient(app, base_url=LOCAL, follow_redirects=False)


def inventory(*names):
    return httpx.Response(200, json={"revision": 2, "nodes": [
        {"name": name, "enabled": True, "start": {"module": "upstream_only"}} for name in names
    ]})


def test_extension_and_page_do_not_take_over_node_api():
    calls = []

    def upstream(req):
        calls.append(req)
        assert req.url.host == "robot.invalid"
        if req.url.path == "/api/nodes":
            return inventory("3d_perception", "arm_left")
        if req.url.path == "/nodes/3d_perception/openapi.json":
            return httpx.Response(200, json={"paths": {"/frame": {"get": {}}}})
        if req.url.path == "/nodes/3d_perception/frame":
            assert req.url.params["marker_input"] == "true"
            assert req.url.params["depth"] == "false"
            assert "observe" not in req.url.params
            return httpx.Response(200, content=pack_record(dict(type="fused", seq=3, t_color=100,
                color={"offset": 0, "len": 4}, marker_input=dict(version=1, config={}, samples={},
                    base_color=None, intrinsics=dict(width=10, height=10, cx=5, cy=5, fx=10, fy=10))), b"test"))
        return httpx.Response(200, json={"path": req.url.path, "method": req.method})

    with client(upstream, client_nodes=[OVERLAY], pages={"3d_perception": "hand_view"}) as c:
        assert c.get("/").status_code == 200
        body = c.get("/api/nodes").json()
        assert body["revision"] == 2
        assert [n["placement"] for n in body["nodes"]] == ["robot", "robot", "client"]
        assert body["nodes"][-1]["start"] is None
        assert body["client"]["upstream"] == UPSTREAM
        path = "/nodes/3d_perception/"
        html = {"accept": "text/html,application/xhtml+xml"}
        r = c.get(path+"?grid=1", headers=html)
        assert r.status_code == 200 and "Local markers" in r.text
        assert '<script src="../../themes/theme.js"></script>' in r.text
        assert '<base href="/nodes/hand_view/">' in r.text
        assert 'RU.stream("../3d_perception/overlays/hand_view/stream?' in r.text
        assert c.get(path+"?view=robot", headers=html).json()["path"] == path
        assert body["client"]["overlays"][0]["target"] == "3d_perception"
        assert "hand_view" not in body["nodes"][0].get("needs", [])
        assert c.get(path+"overlays/hand_view/fiducials").json()["seq"] == 3
        assert "/overlays/hand_view/frame" in c.get(path+"openapi.json").json()["paths"]
        assert c.get(path).json()["path"] == path
        assert c.get(path+"state", headers=html).json()["path"] == path+"state"
        assert c.post(path, headers=html).json()["method"] == "POST"
        assert c.get(path+"fiducials").json()["path"] == path+"fiducials"
        assert c.get("/nodes/hand_view").headers["location"] == "/nodes/hand_view/"
        assert c.get("/nodes/hand_view/").headers["location"] == path
        meta = c.get("/nodes/hand_view/meta").json()
        assert meta["name"] == "hand_view" and meta["kind"] == "marker_overlay" and not meta["actuated"]
        assert "/stream" in c.get("/nodes/hand_view/openapi.json").json()["paths"]
        assert "/nodes/hand_view/openapi.json" in c.get("/nodes/hand_view/docs").text
        assert c.get("/nodes/hand_view/fiducials").json()["seq"] == 3
        n = len(calls)
        assert c.post("/nodes/hand_view/settings").status_code in (404, 405)
        assert len(calls) == n


def test_robot_owns_management_and_control_even_without_discovery():
    calls = []

    def upstream(req):
        calls.append(req)
        return httpx.Response(409, content=b'{"detail":"lease conflict"}',
                              headers={"x-example": "untouched", "content-type": "application/json"})

    with client(upstream, client_nodes=[OVERLAY]) as c:
        for path in ["/api/estop", "/api/locks", "/api/frontend/restart", "/api/nodes/arm_left/boot",
                     "/api/nodes/sw/stop", "/api/nodes/arm_left/start", "/nodes/arm_left/goal"]:
            r = c.post(path+"?a=1&a=2&z=a%2Fb", content=b"\x00\x10\xff", headers={
                "x-lease-token": "test-lease", "x-operator": "tester", "authorization": "Bearer test",
                "connection": "x-private", "x-private": "strip", "x-forwarded-for": "untrusted"})
            assert r.status_code == 409 and r.json()["detail"] == "lease conflict"
            assert r.headers["x-example"] == "untouched"
            sent = calls[-1]
            assert sent.url.raw_path == (path+"?a=1&a=2&z=a%2Fb").encode()
            assert sent.headers["host"] == "robot.invalid"
            assert sent.headers["x-lease-token"] == "test-lease" and sent.headers["x-operator"] == "tester"
            assert sent.headers["authorization"] == "Bearer test"
            assert "x-private" not in sent.headers and "x-forwarded-for" not in sent.headers
            assert sent.content == b"\x00\x10\xff"
        assert len(calls) == 7


def test_loopback_node_and_upstream_conflicts():
    names = ["arm_right"]
    def upstream(req):
        if req.url.path == "/api/nodes":
            return inventory(*names)
        if req.url.port == 8190:
            assert req.url.host == "127.0.0.1"
            assert req.headers["x-forwarded-prefix"] == "/nodes/scene"
            assert "authorization" not in req.headers and "cookie" not in req.headers
            return httpx.Response(200, json={"path": req.url.path}, headers={"set-cookie": "test=1"})
        return httpx.Response(200, json={"robot": True})

    with client(upstream, client_nodes=[SERVICE]) as c:
        # A direct deep link before loading the landing page also checks for conflicts.
        r = c.post("/nodes/scene/search", headers={"authorization": "Bearer secret", "cookie": "session=secret"})
        assert r.json() == {"path": "/search"} and "set-cookie" not in r.headers
        names.append("scene")
        d = c.get("/api/nodes").json()
        assert d["client"]["conflicts"] == ["scene"]
        assert len(d["nodes"]) == 2
        assert c.get("/nodes/scene/state").json() == {"robot": True}


def test_stream_passthrough_and_redirects():
    closed = []
    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"data: a\n\n"
            yield b"data: b\n\n"

        async def aclose(self):
            closed.append(True)

    def upstream(req):
        assert req.url.host == "robot.invalid"
        if req.url.path.endswith("events"):
            assert req.headers["last-event-id"] == "42"
            return httpx.Response(200, stream=Stream(), headers={"content-type": "text/event-stream"})
        if req.url.path.endswith("file"):
            assert req.headers["range"] == "bytes=2-4"
            return httpx.Response(206, content=b"abc", headers={"content-range": "bytes 2-4/8"})
        return httpx.Response(307, headers={"location": UPSTREAM+"/nodes/camera/"})

    with client(upstream) as c:
        assert c.get("/nodes/camera").headers["location"] == "/nodes/camera/"
        r = c.get("/nodes/camera/events", headers={"last-event-id": "42"})
        assert r.content == b"data: a\n\ndata: b\n\n" and closed
        r = c.get("/file", headers={"range": "bytes=2-4"})
        assert r.status_code == 206 and r.headers["content-range"] == "bytes 2-4/8"


def test_local_boundary_and_no_replay():
    calls = []
    def offline(req):
        calls.append(req)
        raise httpx.ConnectError("offline")

    with client(offline, client_nodes=[SERVICE]) as c:
        assert c.get("/", headers={"host":"outside.invalid"}).status_code == 400
        assert c.post("/api/locks", headers={"origin": "http://elsewhere.invalid"}).status_code == 403
        assert not calls
        assert c.post("/nodes/arm/goal", json={"request": 2}).status_code == 502
        assert len(calls) == 1
        assert c.get("/nodes/scene/state").status_code == 502
        assert calls[-1].url.path == "/api/nodes"


@pytest.mark.parametrize("spec", [
    {"nodes": [{"name": "arm"}]}, {"client_nodes": [dict(OVERLAY, name="arm_left")]},
    {"client_nodes": [dict(SERVICE, name="swerve")]}, {"client_nodes": [dict(SERVICE, kind="arm")]},
    {"client_nodes": [dict(SERVICE, host="robot.invalid")]}, {"client_nodes": [dict(SERVICE, boot=True)]},
    {"client_nodes": [dict(OVERLAY, start={"module": "arbitrary"})]}, {"client_nodes": [OVERLAY, OVERLAY]},
    {"pages": {"arm": "missing"}}, {"pages": {"../state": "scene"}, "client_nodes": [SERVICE]},
])
def test_reject_invalid_or_robot_registries(spec):
    with pytest.raises(ValueError):
        Registry.model_validate(spec)


def test_client_cli_only_launches_loopback(monkeypatch, tmp_path):
    runs = []
    monkeypatch.setattr("uvicorn.run", lambda app, **kw: runs.append(kw))
    cfg = tmp_path / "example.yaml"
    cfg.write_text(json.dumps({"client_nodes": [OVERLAY]}))
    assert main(["--upstream", UPSTREAM, "--client-config", str(cfg)]) == 0
    assert runs == [dict(host="127.0.0.1", port=8188, proxy_headers=False)]
    assert main(["--upstream", "http://127.0.0.1:8188"]) == 2
    assert main(["--upstream", "http://user@robot.invalid"]) == 2
    assert main(["--upstream", "http://robot.invalid/path"]) == 2
    with pytest.raises(SystemExit):
        main(["--upstream", UPSTREAM, "--config", "nodes.yaml"])
    with pytest.raises(SystemExit):
        main(["--upstream", UPSTREAM, "--host", "0.0.0.0"])
    assert len(runs) == 1


def test_validate_nodes_and_hosts_independently():
    with pytest.raises(ConfigError, match="node dependency cycle"):
        parse_config({"nodes": [{"name": "a", "needs": ["b"]}, {"name": "b", "needs": ["a"]}]})
    # The nodes form a chain, but grouping by machine introduces a return edge.
    spec = {"nodes": [{"name": "a", "needs": ["b"]},
                      {"name": "b", "host": "worker", "port": 9000, "needs": ["c"]},
                      {"name": "c"}]}
    with pytest.raises(ConfigError, match="host dependency cycle"):
        parse_config(spec)
    spec["nodes"][2].update(host="worker", port=9001)
    assert len(parse_config(spec)) == 3
    with pytest.raises(ValueError, match="node dependency cycle"):
        Registry(client_nodes=[dict(SERVICE, needs=["other"]),
                               dict(SERVICE, name="other", port=8191, needs=["scene"])])
    with pytest.raises(ValueError, match="source on the upstream"):
        Registry(client_nodes=[SERVICE, dict(OVERLAY, source="scene")])


def test_chain_preserves_ownership_and_rejects_return_to_host():
    def robot(req):
        if req.url.path == "/api/nodes":
            return inventory("3d_perception")
        return httpx.Response(200, json={"paths": {}})

    with client(robot, host_id="laptop",
                label="vision", client_nodes=[OVERLAY], pages={"3d_perception": "hand_view"}) as first:
        parent = first.get("/api/nodes").json()
    assert parent["nodes"][-1]["needs"] == ["3d_perception"]
    with client(lambda req: httpx.Response(200, json=parent), host_id="laptop", label="viewer") as second:
        same = second.get("/api/nodes").json()
    assert same["nodes"] == parent["nodes"]
    assert parent["client"]["overlays"][0]["target"] == "3d_perception"
    assert same["client"]["lineage"][1]["overlays"] == parent["client"]["overlays"]
    assert "needs" not in parent["nodes"][0]
    assert same["nodes"][-1]["owner"] == parent["client"]["id"]
    assert [h["label"] for h in same["client"]["lineage"]] == ["viewer", "vision"]
    with client(lambda req: httpx.Response(200, json=same), host_id="desk",
                client_nodes=[dict(SERVICE, needs=["hand_view"])]) as third:
        outer = third.get("/api/nodes").json()
    assert outer["nodes"][-1]["needs"] == ["hand_view"]
    with client(lambda req: httpx.Response(200, json=outer), host_id="laptop") as fourth:
        r = fourth.get("/api/nodes")
        assert r.status_code == 409 and "host dependency cycle" in r.json()["detail"]


def test_no_back_reference_or_missing_provider_and_control_is_independent():
    def upstream(req):
        if req.url.path == "/api/nodes":
            return httpx.Response(200, json={"nodes": [{"name": "arm", "needs": ["scene"]}]})
        return httpx.Response(200, json={"upstream": True})

    with client(upstream, client_nodes=[SERVICE]) as c:
        assert c.get("/api/nodes").status_code == 409
        assert c.get("/nodes/scene/").status_code == 409
        assert c.post("/api/estop").json() == {"upstream": True}
    with client(lambda req: inventory("arm"), client_nodes=[OVERLAY]) as c:
        assert "3d_perception" in c.get("/api/nodes").json()["detail"]


def test_http_loop_stops_without_discovery():
    calls = []

    async def forward(req):
        calls.append(req)
        assert len(calls) <= 2
        return await httpx.ASGITransport(app=app).handle_async_request(req)

    app = create_client(LOCAL, Registry(), transport=httpx.MockTransport(forward))
    with TestClient(app, base_url=LOCAL) as c:
        assert c.get("/api/nodes").status_code == 508
        assert c.post("/nodes/arm/goal", json={"seq": 1}).status_code == 508
        assert c.get("/time", headers={"via": ", ".join(["1.1 upstream"] * 16)}).status_code == 508
    assert len(calls) == 2


def test_marker_namespace_is_additive_and_failed_discovery_disables_it():
    schema = {"paths": {}}
    path = "/nodes/3d_perception/overlays/hand_view/"

    def upstream(req):
        if req.url.path == "/api/nodes":
            return inventory("3d_perception")
        if req.url.path.endswith("openapi.json"):
            return httpx.Response(200, json=schema)
        return httpx.Response(200, json={"original": True})

    with client(upstream, client_nodes=[OVERLAY], pages={"3d_perception": "hand_view"}) as c:
        assert c.get(path+"shared").json()["streams"] == []
        assert c.get(path+"other").json()["original"]
        assert c.post(path+"shared").json()["original"]
        schema["paths"]["/overlays/{provider}/shared"] = {"get": {}}
        result = c.get("/api/nodes").json()["client"]
        assert result["overlays"] == []
        assert "upstream owns" in result["overlay_errors"]["3d_perception"]
        assert c.get(path+"shared").json()["original"]
        schema.clear()
        assert c.get("/api/nodes").json()["client"]["overlays"] == []
        assert c.get(path+"shared").json()["original"]
