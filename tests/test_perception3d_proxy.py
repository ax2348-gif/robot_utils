"""Read-only local overlay proxy, exercised with a synthetic HTTP transport."""
import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

from robot_utils.nodes.common.protocol import RecordReader, pack_record
from robot_utils.nodes.perception3d.proxy import Feed, create_app

UPSTREAM = "http://upstream.invalid/nodes/3d_perception"
LOCAL = "http://127.0.0.1"


def fused(seq, observe=True):
    h = dict(type="fused", t_color=12.5, seq=seq, color={"offset": 0, "len": 4})
    if observe:
        h["marker_input"] = dict(version=1, intrinsics=dict(fx=1, fy=1, cx=1, cy=1, width=2, height=2),
                                 base_color=None, config={}, samples={})
    return pack_record(h, b"test")


def test_overlay_metadata_and_get_allowlist():
    calls = []

    def upstream(req):
        calls.append(req)
        assert req.method == "GET"
        assert req.url.path.startswith("/nodes/3d_perception/")
        assert "authorization" not in req.headers
        if req.url.path.endswith(("/frame", "/stream")):
            assert "observe" not in req.url.params
            assert req.url.params["depth"] == "false"
            return httpx.Response(200, content=fused(9, req.url.params["marker_input"] == "true"))
        if req.url.path.endswith("/events"):
            return httpx.Response(200, content=b"data: {}\n\n")
        return httpx.Response(200, json={"served": req.url.path})

    app = create_app(UPSTREAM, color_only=True, transport=httpx.MockTransport(upstream),
                     overlays={"first": lambda h, p: {"seq": h["observations"]["seq"]},
                               "second": lambda h, p: {"prev": h["overlays"]["first"]["seq"]}})
    with TestClient(app, base_url=LOCAL) as client:
        assert "read only" in client.get("/").text
        assert "RU.stream" in client.get("/common/ui.js").text
        assert client.post("/settings").status_code in (404, 405)
        assert client.get("/other").status_code == 404
        assert client.get("/state", headers={"Host": "remote.invalid"}).status_code == 400
        assert not calls
        for path in ("time", "health", "state", "calibration", "point"):
            assert client.get("/"+path, headers={"Authorization": "local"}).json()["served"].endswith("/"+path)
        assert client.get("/events").text == "data: {}\n\n"
        for path in ("frame", "stream"):
            r = client.get(f"/{path}?observe=true")
            assert r.status_code == 200
            (h, payload), = RecordReader().feed(r.content)
            assert payload == b"test" and "marker_input" not in h
            assert h["overlays"]["second"]["prev"] == 9
            assert h["observations"]["t_color"] == h["t_color"]
            assert calls[-1].url.params["color"] == "true"
            assert calls[-1].url.params["marker_input"] == "true"
            if path == "stream":
                assert float(calls[-1].url.params["max_hz"]) == 8
        assert client.get("/fiducials").json()["seq"] == 9
        assert client.get("/frame").content == fused(9, False)
        assert client.get("/frame?observe=true&color=false").status_code == 422


def test_axis_layer_uses_full_resolution_pixels():
    from robot_utils.nodes.perception3d.proxy import tag_axes
    report = {"intrinsics": dict(fx=100, fy=100, cx=50, cy=30, width=100, height=60),
              "markers": {"tag": {"size_m": .1, "pose": {"camera": [
                  [1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 1], [0, 0, 0, 1]]}}}}
    x, y, z = tag_axes({"observations": report}, b"")["paths"]
    assert [x["label"], y["label"], z["label"]] == ["x", "y", "z"]
    assert x["points"] == [[50., 30.], [58., 30.]]
    assert y["points"] == [[50., 30.], [50., 22.]]


def test_unavailable_inputs():
    for url in ("invalid", "file:///a", "http://bad@host", UPSTREAM+"?observe=true"):
        with pytest.raises(ValueError):
            create_app(url)
    for body in (b"bad", fused(1, False)):
        app = create_app(UPSTREAM, transport=httpx.MockTransport(lambda req: httpx.Response(200, content=body)))
        with TestClient(app, base_url=LOCAL) as c:
            assert c.get("/frame?observe=true").status_code == 502


def test_shared_feed_skips_backlog_and_stops():
    async def check():
        calls, processed = [], []
        ready = asyncio.Event()

        class Burst(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield fused(1)
                await ready.wait()
                chunk = b"".join(fused(seq) for seq in range(2, 51))
                yield chunk[:6]
                yield chunk[6:]
                await asyncio.Event().wait()

        def upstream(req):
            calls.append(req)
            return httpx.Response(200, stream=Burst())

        def process(h, p):
            processed.append(h["seq"])
            return h

        async with httpx.AsyncClient(base_url=UPSTREAM, transport=httpx.MockTransport(upstream)) as client:
            feed = Feed(client, {}, process, .01)
            a, b = feed.subscribe(), feed.subscribe()
            first = await asyncio.wait_for(asyncio.gather(anext(a), anext(b)), 2)
            assert first[0] == first[1]
            ready.set()
            packet = await asyncio.wait_for(anext(a), 2)
            assert RecordReader().feed(packet)[0][0]["dropped"] == 48
            assert packet == await asyncio.wait_for(anext(b), 2)
            assert len(calls) == 1 and processed == [1, 50]
            await a.aclose()
            assert not feed.task.cancelling()
            await b.aclose()
            await asyncio.gather(feed.task, return_exceptions=True)
            assert feed.task.cancelled()

    asyncio.run(check())
