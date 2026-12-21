"""Use LidarClient.for_instance("lidar") or pass a proxied URL to the constructor."""

import numpy as np

from ..common.client import NodeClient
from ..orbbec.protocol import decode_payload


class LidarClient(NodeClient):
    def clouds(self, *, every=False):
        """Yield header, base-frame XYZI array and local receipt time."""
        for h, payload, received in self.records("/stream", streams="cloud", every=every):
            if h["type"] == "frame":
                yield h, np.frombuffer(payload, "<f4").reshape(h["n"], 4), received

    def record_packets(self, filename, seconds):
        """Server ends the stream between records so the final packet group stays intact."""
        params = dict(streams="packets", every=True, duration_s=seconds)
        with self.http.stream("GET", "/stream", params=params, headers=self.headers, timeout=10) as r:
            r.raise_for_status()
            with open(filename, "wb") as out:
                for chunk in r.iter_bytes():
                    out.write(chunk)
                return out.tell()

    def configure(self, **patch):
        return self.post("/settings", json=patch)

    def properties(self):
        return self.get("/properties", request_timeout=30)

    def set_property(self, name, value):
        return self.post("/properties", json=dict(id=name, value=value), request_timeout=15)

    def imu(self, raw=True, batch_ms=0.0, max_backlog=20000, *, duration_s=None):
        """Yield header, named raw IMU samples and local receipt time. No attitude filter."""
        params = dict(raw=raw, batch_ms=batch_ms, max_backlog=max_backlog)
        if duration_s is not None:
            params["duration_s"] = duration_s
        for h, payload, received in self.records("/imu/stream", **params):
            if h["type"] == "imu":
                yield h, decode_payload(h, payload), received

    def imu_fields(self):
        return self.get("/imu/fields", raw=True)

    def imu_latest(self, n=100):
        return self.get("/imu/latest", raw=True, n=n)

    def imu_state(self):
        return self.get("/imu/state")
