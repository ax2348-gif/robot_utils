"""One fixed upstream. No lease acquisition, base enabling, or arm commands."""

import asyncio
import itertools
import math
import time
from io import BytesIO

import cv2
import numpy as np

from ...nodes.common.protocol import iter_records
from .mapping import Camera, Frame, Refused, require

AGENT = "agent_interface/"
CORNERS = np.array(list(itertools.product((-0.5, 0.5), repeat=3)))


class Robot:
    def __init__(self, client):
        self.client = client
        self.camera = None

    async def get(self, route):
        return (await self.client.get(route)).raise_for_status().json()

    async def post(self, route, **body):
        response = await self.client.post(AGENT + route, json={"comment": "Laptop SLAM · checked route", **body})
        return response.raise_for_status().json()

    async def observe(self, survey=False):
        start = time.monotonic()
        raw = (
            await self.client.get("3d_perception/frame?color=true&depth=true&max_age=0.25&timeout=2")
        ).raise_for_status()
        ((h, data),) = iter_records(BytesIO(raw.content))
        require(h["type"] == "fused" and h["mode"] != "no_depth", "No fused frame")
        stamp = float(h["t_color"])
        cal, history = await asyncio.gather(
            self.get("3d_perception/calibration"), self.get(f"estimator/pose_at?t={stamp}&t=now")
        )
        capture, now = history["poses"]
        require(
            0 <= now["t_query"] - stamp <= 0.7
            and 0 <= now["t_query"] - now["t"] < 0.15
            and abs(capture["t"] - stamp) < 0.05
            and time.monotonic() - start < 3,
            "Old camera or estimator sample",
        )
        for p in (capture, now):
            require(p["imu_ok"] and p["odom_ok"], "Invalid IMU or wheel odometry")
            if not survey:
                require(
                    math.hypot(p["vx"], p["vy"]) < 0.025 and abs(p["omega"]) < 0.05, "Wait for a stationary pose"
                )
        if self.camera is None or self.camera.cal != cal:
            self.camera = await asyncio.to_thread(Camera, cal)
        c, d = h["color"], h["depth"]
        require(
            c["len"] > 0
            and c["offset"] == 0
            and d["offset"] == c["len"]
            and d["len"] == 460800
            and (d["width"], d["height"]) == (640, 360)
            and d["dtype"] == "<u2"
            and d["units"] == "mm"
            and len(data) == c["len"] + d["len"],
            "Need complete registered colour and depth",
        )
        rgb = cv2.imdecode(np.frombuffer(data, np.uint8, c["len"]), cv2.IMREAD_COLOR)
        require(rgb is not None and rgb.shape[1::-1] == self.camera.size, "Bad colour image")
        z = np.frombuffer(data, "<u2", 640 * 360, d["offset"]).reshape(360, 640) * 0.001
        require(np.count_nonzero(z) > z.size * 0.08, "Insufficient depth")
        odom = np.array([capture[k] for k in ("x", "y", "theta")], float)
        require(np.isfinite(odom).all(), "Invalid estimator pose")
        return Frame(stamp, odom, history["reset_id"], rgb, z, self.camera, time.monotonic())

    async def radius(self):
        names = (await self.get(AGENT + "arms"))["arms"]
        result = 0.31
        for arm in names:
            geometry = await self.get(AGENT + f"arms/{arm}/geometry")
            require(geometry["boxes"] and geometry["which"] == "measured", "No measured arm geometry")
            for box in geometry["boxes"]:
                corners = box["center"]["base"] + (CORNERS * box["size_m"]) @ np.asarray(box["axes_base"])
                require(np.isfinite(corners).all(), "Invalid arm geometry")
                result = max(result, float(np.linalg.norm(corners[:, :2], axis=1).max()))
        return math.ceil(result * 100) / 100 + 0.06

    async def state(self):
        return await self.get(AGENT + "state")

    async def check(self, goal):
        snap = await self.post("look")
        require(snap.get("pose_world") and not snap["moving"], "Unstable robot snapshot")
        info = await self.post("plan/check", **goal, snapshot=snap["snapshot"], view=False)
        check = info["check"]
        require(
            check["checked"]
            and check["obstacle_points_in_path"] == 0
            and check["snapshot_age_s"] < 2
            and not any("STALE" in s for s in check["warnings"]),
            "Robot check failed or obstacle in swept path",
        )
        return snap["snapshot"]

    async def drive(self, goal, snapshot, speed, mode):
        reply = await self.post(
            "goal",
            **goal,
            snapshot=snapshot,
            speed=speed,
            mode=mode,
            reflex=True,
            on_reach="terminate",
            pos_tol=0.015,
        )
        require(
            reply["reflex"]["on"] and reply["check"]["checked"] and reply["check"]["obstacle_points_in_path"] == 0,
            "Goal acknowledgement failed safety check",
        )
        return reply["goal_id"]

    async def wait(self, gid, check_motion):
        next_check = time.monotonic() + 0.8
        while True:
            r = await self.get(AGENT + f"goals/{gid}/wait?timeout=0.5")
            require(r["goal_id"] == gid, "Unexpected goal")
            if r["done"]:
                result = r.get("result") or {}
                if result.get("result") != "reached":
                    raise Refused(result.get("reason") or result.get("result") or f"Interrupted goal {gid}")
                return result
            if time.monotonic() >= next_check:
                await check_motion()
                next_check = time.monotonic() + 0.8

    async def stop(self):
        reply = await self.post("stop")
        require(reply.get("status") in {"braking", "idle", "disabled"}, "Unexpected brake response")
        return reply
