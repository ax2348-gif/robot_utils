"""RVL depth codec (nodes/orbbec/rvl.py) and compress=rvl on the camera stream.

    PYTHONPATH=src python -m pytest tests/test_orbbec_rvl.py -q
    ROBOT_UTILS_RVL_NUMBA=0 PYTHONPATH=src python -m pytest tests/test_orbbec_rvl.py -q   # the fallback as default

Both backends are tested in one run when numba is installed (the numba one is skipped without it).
"""
import zlib

import numpy as np
import pytest

from robot_utils.nodes.orbbec import rvl
from robot_utils.nodes.orbbec.encode import compression, encode_frame
from robot_utils.nodes.orbbec.hub import Frame
from robot_utils.nodes.orbbec.protocol import decode_payload


def reference_encode(px) -> bytes:
    """Wilson's CompressRVL, transcribed literally (Python ints; 32-bit words, little-endian)."""
    words, st = [], {"word": 0, "nib": 0}

    def vle(value):
        while True:
            nibble = value & 7
            value >>= 3
            if value:
                nibble |= 8
            st["word"] = ((st["word"] << 4) | nibble) & 0xFFFFFFFF
            st["nib"] += 1
            if st["nib"] == 8:
                words.append(st["word"]); st["word"] = st["nib"] = 0
            if not value:
                break

    px, i, n, prev = [int(v) for v in px], 0, len(px), 0
    while i != n:
        zeros = 0
        while i != n and not px[i]:
            i += 1; zeros += 1
        vle(zeros)
        nonzeros, p = 0, i
        while p != n and px[p]:
            p += 1; nonzeros += 1
        vle(nonzeros)
        for _ in range(nonzeros):
            cur = px[i]; i += 1
            d = cur - prev
            vle((d << 1) ^ (d >> 31))
            prev = cur
    if st["nib"]:
        words.append((st["word"] << 4 * (8 - st["nib"])) & 0xFFFFFFFF)
    return np.array(words, "<u4").tobytes()


def _backends():
    out = [pytest.param("numpy", id="numpy")]
    try:
        import numba  # noqa: F401
        out.insert(0, pytest.param("numba", id="numba"))
    except ImportError:
        out.insert(0, pytest.param("numba", id="numba", marks=pytest.mark.skip("no numba")))
    return out


@pytest.fixture(params=_backends())
def backend(request, monkeypatch):
    monkeypatch.setattr(rvl, "_impl", None)
    monkeypatch.setenv("ROBOT_UTILS_RVL_NUMBA", "1" if request.param == "numba" else "0")
    assert rvl.backend() == request.param
    yield request.param
    rvl._impl = None


def depth_like(h=480, w=848, seed=0, noise=2.0, holes=0.08):
    """A tilted plane plus a box, mm, with noise, dropouts and an invalid band (what the camera sends)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    z = 800 + 3.0 * y + 0.5 * x
    z[h // 3:h // 2, w // 4:w // 2] = 600
    z = z + rng.normal(0, noise, z.shape)
    z[rng.random(z.shape) < holes] = 0
    z[:, :min(12, w)] = 0
    return np.clip(np.round(z), 0, 65535).astype(np.uint16)


CASES = {
    "empty": np.zeros(0, np.uint16),
    "one zero": np.zeros(1, np.uint16),
    "one max": np.full(1, 65535, np.uint16),
    "all zero": np.zeros((480, 848), np.uint16),
    "all max": np.full((480, 848), 65535, np.uint16),
    "odd size": depth_like(7, 13, seed=3),
    "alternating 0/max": np.tile(np.array([0, 65535], np.uint16), 501),
    "max/1 swings": np.tile(np.array([65535, 1, 0, 1, 65535], np.uint16), 99),
    "starts nonzero, ends zero": np.array([5, 6, 7, 0, 0], np.uint16),
    "starts zero, ends nonzero": np.array([0, 0, 1, 2, 3], np.uint16),
    "random full range": np.random.default_rng(1).integers(0, 65536, (61, 67)).astype(np.uint16),
    "long zero run": np.concatenate([np.zeros(300_000, np.uint16), np.arange(1, 1000, dtype=np.uint16)]),
    "depth-like": depth_like(),
    "noisy, many holes": depth_like(seed=2, noise=20, holes=0.4),
}


@pytest.mark.parametrize("name", list(CASES))
def test_round_trip_is_exact(backend, name):
    a = CASES[name]
    data = rvl.encode(a)
    assert len(data) % 4 == 0
    back = rvl.decode(data, a.size)
    assert back.dtype == np.uint16 and np.array_equal(back.reshape(a.shape), a)


@pytest.mark.parametrize("name", [k for k, v in CASES.items() if v.size <= 20_000])
def test_bytes_match_the_reference(backend, name):
    assert rvl.encode(CASES[name]) == reference_encode(CASES[name].ravel())


def test_backends_agree_on_depth_and_bytes_like_input(monkeypatch):
    a = depth_like(seed=5)
    monkeypatch.setenv("ROBOT_UTILS_RVL_NUMBA", "0")
    monkeypatch.setattr(rvl, "_impl", None)
    fallback = rvl.encode(a)
    monkeypatch.delenv("ROBOT_UTILS_RVL_NUMBA")
    monkeypatch.setattr(rvl, "_impl", None)
    assert rvl.encode(a) == fallback == rvl.encode(a.tobytes()) == rvl.encode(memoryview(a).cast("B"))


def test_depth_compresses_better_than_zlib_1(backend):
    a = depth_like(seed=4)
    assert len(rvl.encode(a)) < len(zlib.compress(a.tobytes(), 1)) < a.nbytes


def test_damaged_streams_raise(backend):
    a = depth_like(40, 50, seed=6)
    data = rvl.encode(a)
    with pytest.raises(ValueError, match="early"):
        rvl.decode(data[:len(data) // 8 * 4], a.size)        # truncated
    with pytest.raises(ValueError, match="overflow"):
        rvl.decode(data, a.size // 2)                       # more runs than the image holds
    with pytest.raises(ValueError, match="words"):
        rvl.decode(data[:-1], a.size)
    with pytest.raises(ValueError):
        rvl.decode(b"\xff" * 64, a.size)                    # all continuation nibbles
    assert rvl.decode(b"", 0).size == 0


def test_warm_up_reports_the_backend(backend):
    kind, dt = rvl.warm_up()
    assert kind == backend and dt >= 0


# -- the camera node's compress=rvl ------------------------------------------------------------

def _frame(stream, fmt, data, w, h):
    return Frame(stream, fmt, w, h, data, 0.0, None, 0, 0, depth_scale=1.0)


def test_compression_choice():
    assert compression(False, "Y16") == compression(None, "Y16") == compression("none", "Y16") == "none"
    assert compression(True, "Y8") == compression("zlib", "Y8") == "zlib"
    assert compression("rvl", "Y16") == "rvl" and compression("rvl", "Y8") == "none"
    with pytest.raises(ValueError):
        compression("lz4", "Y16")


def test_encode_frame_rvl_depth_decodes_exactly(backend):
    d = depth_like(seed=7)
    f = _frame("depth", "Y16", d, 848, 480)
    payload, extra = encode_frame(f, "raw", None, "rvl")
    assert extra == {"encoding": "raw", "format": "Y16", "dtype": "<u2", "compression": "rvl"}
    h = {**f.header(), **extra}
    out = decode_payload(h, payload)
    assert out.dtype == np.uint16 and np.array_equal(out, d)
    # zlib and none are as they were
    payload, extra = encode_frame(f, "raw", None, "zlib")
    assert extra["compression"] == "zlib" and np.array_equal(decode_payload({**h, **extra}, payload), d)
    payload, extra = encode_frame(f, "raw", None, True)
    assert extra["compression"] == "zlib"
    payload, extra = encode_frame(f, "raw", None, "none")
    assert "compression" not in extra and bytes(payload) == d.tobytes()


def test_rvl_leaves_other_formats_alone():
    ir = np.arange(64 * 48, dtype=np.uint8) % 251
    payload, extra = encode_frame(_frame("ir_left", "Y8", ir, 64, 48), "raw", None, "rvl")
    assert "compression" not in extra and bytes(payload) == ir.tobytes()
    mj = b"\xff\xd8jpeg\xff\xd9"
    assert encode_frame(_frame("color", "MJPG", mj, 2, 2), "raw", None, "rvl") == (mj, {"encoding": "jpeg",
                                                                                         "format": "MJPG"})
    ir16 = (np.arange(64 * 48, dtype=np.uint16) * 7).reshape(48, 64)      # Y16 IR is coded too
    payload, extra = encode_frame(_frame("ir_left", "Y16", ir16, 64, 48), "raw", None, "rvl")
    assert extra["compression"] == "rvl"
    assert np.array_equal(decode_payload({"type": "frame", "width": 64, "height": 48, **extra}, payload), ir16)


def test_decode_payload_rejects_rvl_on_8_bit_and_unknown_compressions():
    h = {"type": "frame", "encoding": "raw", "format": "Y8", "width": 2, "height": 1, "compression": "rvl"}
    with pytest.raises(ValueError, match="16-bit"):
        decode_payload(h, rvl.encode(np.array([1, 2], np.uint16)))
    with pytest.raises(ValueError, match="unknown compression"):
        decode_payload({**h, "compression": "lz4"}, b"\x00\x00")
