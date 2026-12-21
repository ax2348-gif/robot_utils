"""ME450 spherical packets and nominal fixed-mast R9 alignment.
Lookup tables and reflectivity logic adapted from OrbbecSDK_v2 LiDARStreamer.cpp,
Copyright (c) 2024-2026 Orbbec Inc. See ORBBEC-LICENSE.txt.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _power_table():
    tables = json.loads(Path(__file__).with_name("orbbec-tables.json").read_text())
    lut = np.empty((4, 16384), np.float32)
    # Follow first qualifying threshold in SDK order, even for nonmonotone rows.
    for i, rows in enumerate(tables):
        x = np.arange(16384, dtype=np.float32)
        lut[i] = rows[-1][1]
        for (a, b), (c, d) in reversed(list(zip(rows, rows[1:]))):
            m = (x > a) & (x <= c)
            lut[i, m] = b + (x[m] - a) * (d - b) / (c - a)
        lut[i, x <= rows[0][0]] = rows[0][1]
    return lut


def reflectivity(r, raw):
    lut = _power_table()
    pw, tag = raw & 16383, raw >> 14
    cm = r.astype(np.float32) * 2 * np.float32(0.01)
    v = lut[tag, pw] * cm * cm * np.float32(0.00020218)
    before_clip = v.copy()
    mask = (v > 10) & (v < 100)
    v[mask] = np.sqrt(v[mask]) * 10
    v[v >= 120] *= 0.7
    return np.where(r > 0, np.clip(v, 5, 255), 0).astype("u1"), before_clip


MAGIC = bytes.fromhex("4d5302f4eb9004140104")
SIZE = 1044
BLOCKS = 60
# Fixed column and R9 seat, with estimated 52 mm to the optical centre along the drum.
TILT = np.deg2rad(28)
X = (47.625 + 96 - 52 * np.sin(TILT)) / 1000
# First-light floor fit supplies pitch, roll and floor height. Yaw nominal.
R = np.array(
    [[-0.87821283, 0.00304843, -0.47826032], [0.0, 0.99997969, 0.00637386], [0.47827004, 0.00559761, -0.87819499]]
)
ORIGIN = np.array([X, 0.0, 1.2904682])
POSE = dict(
    frame="base",
    axes="x forward, y left, z up from floor",
    nominal=True,
    translation_m=ORIGIN.tolist(),
    rotation=R.tolist(),
    revision="mast-r9-floor-1",
)


def valid(data):
    return (
        len(data) == SIZE
        and data.startswith(MAGIC)
        and data[14] == 2
        and data[-4:] == b"\xfe" * 4
        and 1 <= int.from_bytes(data[10:12], "big") <= BLOCKS
    )


def cloud(raw, *, min_range_m=0, max_range_m=None, min_strength=0):
    """Compact little-endian x,y,z,return strength float32 rows in base coordinates."""
    data = np.frombuffer(raw, "u1").reshape(-1, SIZE)
    pts = data[:, 40:-4].copy().view(">u2").reshape(-1, 4)
    r, az, el, echo = pts.T
    el = el.view(">i2")
    keep = (r > 0) & (az >= 4500) & (az <= 31500) & (el >= -700) & (el <= 5300)
    if min_range_m:
        keep &= r >= min_range_m * 500
    if max_range_m is not None:
        keep &= r <= max_range_m * 500
    a, b = np.deg2rad(az[keep] * 0.01), np.deg2rad(el[keep] * 0.01)
    d = r[keep] * 0.002
    xyz = np.column_stack((np.cos(a) * np.cos(b) * d, np.sin(a) * np.cos(b) * d, np.sin(b) * d))
    out = np.empty((len(d), 4), "<f4")
    out[:, :3] = np.einsum("ij,kj->ki", R, xyz) + ORIGIN
    out[:, 3] = reflectivity(r[keep], echo[keep])[0]
    return out[out[:, 3] >= min_strength] if min_strength else out
