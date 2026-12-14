from io import BytesIO
import asyncio
import json

import httpx
import numpy as np
from PIL import Image
import pytest
from robot_utils.nodes.common.protocol import pack_record, iter_records
from tools.agent_mm import map_capture as mc


def frame(t, rgb=True):
    buf = BytesIO()
    if rgb:
        Image.new('RGB', (4, 4), 'blue').save(buf, 'JPEG')
    c = buf.getvalue()
    d = np.ones(4, '<u2').tobytes()
    return dict(type='fused', t_color=t, t_depth=t,
                color=dict(offset=0 if rgb else None, len=len(c), width=4, height=4),
                depth=dict(offset=len(c), len=len(d), dtype='<u2', units='mm', width=2, height=2)), c+d


def test_color_timestamp_does_not_count():
    with pytest.raises(ValueError, match='color'):
        mc.verify_frame(*frame(1, False))
    assert mc.verify_frame(*frame(1, False), True) == 1
    with pytest.raises(ValueError, match='unexpected'):
        mc.verify_frame(*frame(1), True)
    h, data = frame(1)
    for bad in (data[:-1], data[:-8]+bytes(8), bytes(len(data))):
        with pytest.raises((ValueError, OSError)):
            mc.verify_frame(h, bad)


def test_health(monkeypatch):
    h = mc.Health(4)
    for t in range(3):
        h.add('pose', t)
        h.add('depth', t)
        assert h.ready() == (t == 2)
    with pytest.raises(ValueError):
        h.add('depth', 2)
    monkeypatch.setattr(mc.time, 'monotonic', lambda: h.last['pose']+2)
    with pytest.raises(TimeoutError):
        h.ready()


@pytest.mark.parametrize('missing', [True, False])
def test_proxy_capture(tmp_path, monkeypatch, missing):
    out = tmp_path/'session'
    class Stream(httpx.AsyncByteStream):
        def __init__(self, cam):
            self.cam = cam
        async def __aiter__(self):
            if not self.cam:
                yield pack_record(dict(type='schema', fields=['t','x','y','theta']))
            for i in range(4):
                if self.cam:
                    yield pack_record(*frame(i, not (i == 3 and missing)))
                else:
                    yield pack_record(dict(type='rows', n=1), np.array([i,0,0,0],'<f8').tobytes())
            await asyncio.sleep(.35)
            if not missing:
                assert json.loads((out/'status.json').read_text())['state'] == 'ready'
                (out/'STOP').touch()
            await asyncio.sleep(2)

    def respond(req):
        if req.url.path == '/nodes/3d_perception/calibration':
            return httpx.Response(200,json={'ready':True,'base_to_color':np.eye(4).tolist()})
        cam = '3d_perception' in req.url.path
        if cam:
            assert req.url.params['color'] == req.url.params['depth'] == 'true'
        return httpx.Response(200,stream=Stream(cam))

    cls = httpx.AsyncClient
    monkeypatch.setattr(mc.httpx, 'AsyncClient', lambda **kw: cls(transport=httpx.MockTransport(respond), **kw))
    with pytest.raises(ExceptionGroup if missing else asyncio.CancelledError):
        asyncio.run(mc.capture(out,4,None))
    status = json.loads((out/'status.json').read_text())
    assert status['state'] == ('failed' if missing else 'stopped')
    if missing:
        assert 'missing or truncated color' in status['error']
    with (out/'depth.bin').open('rb') as f:
        assert len(list(iter_records(f))) == (3 if missing else 4)
