"""Record synchronized RGB-D and odometry through the local proxy, with payload checks."""
import argparse
import asyncio
import json
import math
import shutil
import time
from pathlib import Path

import httpx
import numpy as np
from PIL import Image
from io import BytesIO

from robot_utils.nodes.common.protocol import RecordReader, pack_record


def verify_frame(h, data, depth_only=False):
    """Validate the bytes before writing. A color timestamp alone proves nothing."""
    def payload(name):
        it = h[name]
        start, size = it['offset'], it['len']
        if not size or start is None or start < 0 or start + size > len(data):
            raise ValueError(f'missing or truncated {name}')
        return data[start:start + size]

    c, d = h['color'], h['depth']
    if depth_only:
        if c['len'] or d['offset'] != 0 or len(data) != d['len']:
            raise ValueError('unexpected payload in depth-only mode')
    else:
        with Image.open(BytesIO(payload('color')), formats=['JPEG']) as im:
            if im.size != (c['width'], c['height']):
                raise ValueError('color shape mismatch')
            im.load()
        if d['offset'] != c['offset'] + c['len']:
            raise ValueError('bad depth offset')
    depth = payload('depth')
    if (d['dtype'] != '<u2' or d['units'] != 'mm' or len(depth) != 2*d['width']*d['height']
            or not np.frombuffer(depth, '<u2').any()):
        raise ValueError('invalid or empty depth')
    if not math.isfinite(h['t_color']) or not math.isfinite(h['t_depth']):
        raise ValueError('bad timestamp')
    return h['t_color']


class Health:
    def __init__(self, hz):
        self.limit = max(1.5, 3/hz)
        self.times = {'depth': [], 'pose': []}
        self.last = dict.fromkeys(self.times, time.monotonic())
        self.count = dict.fromkeys(self.times, 0)

    def add(self, name, t):
        prev = self.times[name]
        if not math.isfinite(t) or (prev and not 0 < t - prev[-1] <= self.limit):
            raise ValueError(f'{name} timestamp stalled, reversed or skipped')
        self.times[name] = (prev + [float(t)])[-3:]
        self.last[name] = time.monotonic()
        self.count[name] += 1

    def ready(self):
        for name, last in self.last.items():
            if time.monotonic() - last > self.limit:
                raise TimeoutError(f'{name} stopped arriving')
        depth, pose = self.times['depth'], self.times['pose']
        return len(depth) >= 3 and len(pose) >= 3 and abs(depth[-1]-pose[-1]) < self.limit


async def capture(out, hz, reason):
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    paths = {'depth': f'3d_perception/stream?color={"false" if reason else "true"}&depth=true&max_hz={hz}',
             'pose': 'estimator/stream?batch_ms=50'}
    meta = {'paths': paths, 'depth_only_reason': reason}

    def status(state, error=None):
        tmp = out/'status.tmp'
        tmp.write_text(json.dumps(dict(meta, state=state, error=error, updated=time.time())))
        tmp.replace(out/'status.json')

    async def consume(client, name):
        reader = RecordReader()
        fields = None
        async with client.stream('GET', paths[name]) as resp:
            resp.raise_for_status()
            with (out/f'{name}.bin').open('xb') as dest:
                async for chunk in resp.aiter_bytes():
                    for h, data in reader.feed(chunk):
                        if h['type'] == 'ping':
                            continue
                        if name == 'depth':
                            stamp = verify_frame(h, data, bool(reason))
                        elif h['type'] == 'schema':
                            fields = h['fields']
                            if fields[:4] != ['t', 'x', 'y', 'theta']:
                                raise ValueError('unknown pose schema')
                            dest.write(pack_record(h, data))
                            continue
                        else:
                            if not fields or h['type'] != 'rows' or not h['n']:
                                raise ValueError('bad pose record')
                            rows = np.frombuffer(data, '<f8').reshape(h['n'], len(fields))
                            if not np.isfinite(rows[:, :4]).all():
                                raise ValueError('invalid pose')
                            stamp = rows[-1, 0]
                        dest.write(pack_record(h, data))
                        dest.flush()
                        health.add(name, stamp)
        raise EOFError(f'{name} disconnected')

    status('starting')
    try:
        async with httpx.AsyncClient(base_url='http://127.0.0.1:8189/nodes/', trust_env=False, timeout=6) as client:
            cal = (await client.get('3d_perception/calibration')).raise_for_status().json()
            if not cal.get('ready') or cal.get('base_to_color') is None:
                raise ValueError('no calibrated camera')
            (out/'calibration.json').write_text(json.dumps(cal))
            health = Health(hz)
            meta["counts"] = health.count
            async with asyncio.TaskGroup() as group:
                for name in paths:
                    group.create_task(consume(client, name))
                ready = False
                while not (out/'STOP').exists():
                    await asyncio.sleep(.25)
                    if shutil.disk_usage(out).free < 2*1024**3:
                        raise OSError('low disk space')
                    fresh = health.ready()
                    if ready and not fresh:
                        raise RuntimeError('pose and camera clocks diverged')
                    if fresh and not ready:
                        print('READY', 'DEPTH ONLY' if reason else 'RGB-D', 'and pose', flush=True)
                        ready = True
                    status('ready' if ready else 'starting')
                raise asyncio.CancelledError
    except asyncio.CancelledError:
        status('stopped')
        raise
    except Exception as exc:
        status('failed', repr(exc))
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--hz', type=float, default=4)
    p.add_argument('--depth-only-reason', help='explicit exception, e.g. people in view')
    a = p.parse_args()
    if not 1 <= a.hz <= 10 or (a.depth_only_reason is not None and not a.depth_only_reason.strip()):
        p.error('use 1–10 Hz and give a reason for any RGB exception')
    try:
        asyncio.run(capture(a.folder, a.hz, a.depth_only_reason))
    except (asyncio.CancelledError, KeyboardInterrupt):
        pass


if __name__ == '__main__':
    main()
