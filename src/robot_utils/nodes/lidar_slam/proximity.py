"""Reversible masks indexed by original sequence, block and return slot."""

import argparse
from pathlib import Path

import numpy as np

from ..lidar import codec
from .inputs import records


def classify(h, raw):
    pts = np.frombuffer(raw, "u1").reshape(60, codec.SIZE)[:, 40:-4].copy().view(">u2").reshape(-1, 4)
    r, az, el, _ = pts.T
    el = el.view(">i2")
    valid = (r > 0) & (az >= 4500) & (az <= 31500) & (el >= -700) & (el <= 5300)
    tags = np.zeros(len(r), dtype="u1")
    tags[valid] = 1 + (r[valid] >= 500).astype("u1") + (r[valid] >= 750).astype("u1") + (r[valid] >= 1000).astype("u1")
    a, b = np.deg2rad(az * 0.01), np.deg2rad(el * 0.01)
    ray = np.column_stack([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)])
    v = np.einsum("ij,kj->ki", np.asarray(h["pose"]["rotation"]), ray)
    tags[valid & (abs(v[:, 1]) > abs(v[:, 0]))] |= 8
    return tags.reshape(60, 125)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    seq = []
    masks = []
    for h, b in records(args.session, "lidar.packets"):
        if h.get("complete"):
            masks.append(classify(h, b))
            seq.append(h["seq"])
    if not seq:
        raise ValueError("No complete sweeps")
    with args.out.open("xb") as f:
        np.savez_compressed(f, seq=seq, flags=np.stack(masks))
    print(len(seq), np.bincount(np.ravel(masks)))


if __name__ == "__main__":
    main()
