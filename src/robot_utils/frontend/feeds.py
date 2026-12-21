"""Share configured, anonymous binary GETs within one loopback frontend."""
from __future__ import annotations

import asyncio
import time
from collections import deque

import httpx

from ..collect.records import RawSplitter
from .lidar_description import with_lidar


class Subscription(httpx.AsyncByteStream):
    """Bound both memory and latency. A lagging reader gets a disconnect, never a partial record."""

    def __init__(self, source):
        self.source = source
        self.queue = asyncio.Queue(maxsize=128)
        self.size = 0
        self.error = None
        source.readers.add(self)
        for raw in source.schemas.values():
            self.offer(raw)

    def offer(self, raw):
        if self.queue.full() or self.size + len(raw) > 16 << 20:
            self.error = "slow proxy reader"
            self.source.remove(self)
        else:
            self.size += len(raw)
            self.queue.put_nowait(raw)

    async def __aiter__(self):
        try:
            while True:
                if self.error:
                    raise httpx.ReadError(self.error)
                if self.source.done and self.queue.empty():
                    break
                raw = await self.queue.get()
                if raw is None:
                    break
                self.size -= len(raw)
                yield raw
            if self.source.error:
                raise httpx.ReadError(self.source.error)
        finally:
            await self.aclose()

    async def aclose(self):
        self.source.remove(self)


class Source:
    def __init__(self, pool, key, url, via, client):
        self.pool, self.key, self.client = pool, key, client
        self.readers = set()
        self.schemas = {}
        self.history = deque()
        self.buffered = 0
        self.ready = asyncio.Event()
        self.done = False
        self.error = None
        self.count = self.total = 0
        self.started = time.monotonic()
        self.status = 502
        self.content_type = "application/octet-stream"
        self.task = asyncio.create_task(self.pump(url, via))

    def remove(self, sub):
        self.readers.discard(sub)
        if not self.readers and not self.done and self.pool.get(self.key) is self:
            self.pool.pop(self.key, None)
            self.task.cancel()

    def remember(self, raw, header):
        # Only live inputs. Cut history on cover transitions or schema replacement.
        now = time.monotonic()
        kind = header["type"]
        if kind == "schema" or header.get("covered"):
            self.history.clear()
            self.buffered = 0
        if kind in ("rows", "imu", "frame") and not header.get("covered"):
            self.history.append((now, raw, header))
            self.buffered += len(raw)
        while self.history and (self.buffered > 16 << 20 or self.history[0][0] < now - 5):
            self.buffered -= len(self.history.popleft()[1])

    async def pump(self, url, via):
        try:
            # Construct without any cookies accumulated on a previous response.
            req = httpx.Request("GET", url, headers={"accept-encoding": "identity", "via": via})
            response = await self.client.send(req, stream=True)
            try:
                self.status = response.status_code
                if self.status != 200:
                    return
                self.content_type = response.headers.get("content-type", self.content_type)
                self.ready.set()
                splitter = RawSplitter()
                async for chunk in response.aiter_bytes():
                    for raw, header in splitter.feed(chunk):
                        if header["type"] == "schema":
                            self.schemas[header["schema"]] = raw
                        self.remember(raw, header)
                        self.count += 1
                        self.total += len(raw)
                        for sub in tuple(self.readers):
                            sub.offer(raw)
                        if not self.readers:
                            return
                    if splitter.pending > 16 << 20:
                        raise ValueError("oversized upstream record")
                if splitter.pending:
                    raise ValueError("partial upstream record")
            finally:
                await response.aclose()
        except Exception as exc:
            self.error = f"upstream stream failed ({type(exc).__name__})"
        finally:
            self.done = True
            self.ready.set()
            if self.pool.get(self.key) is self:
                del self.pool[self.key]
            for sub in self.readers:
                if sub.queue.empty():
                    sub.queue.put_nowait(None)


class Streams(httpx.AsyncBaseTransport):
    """One owner per exact allowlisted stream. All other HTTP follows its ordinary route."""

    def __init__(self, client, specs, via):
        self.client, self.via = client, via
        self.sources = {}
        self.description_port = None
        self.allowed = {self.key(httpx.URL(s.url(str(client.base_url)), params=s.params)): s.name for s in specs}

    @staticmethod
    def key(url):
        return url.copy_with(query=None), tuple(sorted(url.params.multi_items()))

    def stats(self):
        return {self.allowed[k]: dict(subscribers=len(s.readers), records=s.count, bytes=s.total,
                                      uptime_s=round(time.monotonic()-s.started, 1)) for k, s in self.sources.items()}

    def get(self, name):
        return next((s for k, s in self.sources.items() if self.allowed[k] == name), None)

    async def close(self):
        tasks = [s.task for s in self.sources.values()]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def open(self, url):
        key = self.key(url)
        source = self.sources.get(key)
        if source is None:
            source = self.sources[key] = Source(self.sources, key, url, self.via, self.client)
        sub = Subscription(source)
        try:
            await source.ready.wait()
            if source.status != 200:
                await sub.aclose()
                return httpx.Response(source.status, content=b"upstream stream unavailable")
            return httpx.Response(200, headers={"content-type": source.content_type, "cache-control": "no-store",
                                                "x-accel-buffering": "no"}, stream=sub)
        except BaseException:
            await sub.aclose()
            raise

    async def handle_async_request(self, request):
        # Internal recorder transport. No caller-supplied URLs, headers or commands.
        if request.method != "GET":
            raise httpx.UnsupportedProtocol("recorder is read-only")
        if self.key(request.url) in self.allowed:
            return await self.open(request.url)
        r = await self.client.get(request.url, headers={"via": self.via}, timeout=10.)
        if self.description_port and request.url.path == "/nodes/description/description" and r.status_code == 200:
            return httpx.Response(200, json=await with_lidar(self.client, self.description_port, r.json()))
        return httpx.Response(r.status_code, content=r.content)
