"""RVL: lossless depth (uint16) compression (A. D. Wilson, "Fast Lossless Depth Image Compression", ISS 2017).

The image, row major, as alternating runs: VLE(zeros), VLE(nonzeros), then per nonzero pixel VLE(zigzag(value -
previous nonzero value)), ``previous`` starting at 0 and carried across runs; the stream ends after the last nonzero
run, or with a trailing VLE(zeros) VLE(0). VLE: 3 value bits per nibble, least significant first, bit 3 set when
more follow. Nibbles fill 32-bit words from the most significant end; the last word is zero-padded; words are
little-endian (the reference's ``int*`` on a little-endian host). The pixel count is not in the stream: it is the
record header's width x height.

On synthetic camera-like depth (tools/profiling/rvl_bench.py) 2.3-2.6x smaller than raw where zlib level 1 gets
1.8-2.0x, at about a quarter of zlib-1's encode CPU (1.3-1.7 ms vs 5.4-5.9 ms per 848x480 frame on an M5 Mac;
decode ~1 ms); on noise-free sim depth 3.8x, where zlib gets far more (25x). Compiled with numba (``cache=True``:
the machine code is kept next to this file in ``__pycache__``, or in numba's user-wide cache (``~/.cache/numba``)
when that is read-only, or ``NUMBA_CACHE_DIR``; rebuilt once when this file changes; ``warm_up`` at node start
loads or builds it, so no frame waits on the JIT). The kernels release the GIL (the encode pool runs them in
parallel). Without numba, a numpy fallback gives the same bytes, ~10x slower (10-30 ms a frame on the Mac).
``force_backend`` (tests, benchmarks) picks one.
"""
from __future__ import annotations

import threading
from typing import Optional
import time

import numpy as np

_lock = threading.Lock()
_impl = None          # (encode, decode, backend name), set by _load


# -- numba kernels (also valid Python: the definitions the JIT compiles) ---------------------------------------------

def _encode_kernel(src, out):
    """src uint16[n] -> out uint32[>= n + 2] words (the bound: at most 8 nibbles per pixel); returns words written."""
    n = src.shape[0]
    w = 0                   # words written
    word = np.int64(0)      # the word being filled (< 2**32)
    nib = 0                 # nibbles in it
    prev = np.int64(0)
    i = 0
    while i < n:
        j = i
        while j < n and src[j] == 0:
            j += 1
        zeros = j - i
        i = j
        while j < n and src[j] != 0:
            j += 1
        nonzeros = j - i
        for k in range(2 + nonzeros):       # tokens: zeros, nonzeros, the run's deltas
            if k == 0:
                v = np.int64(zeros)
            elif k == 1:
                v = np.int64(nonzeros)
            else:
                cur = np.int64(src[i])
                d = cur - prev
                v = (d << 1) ^ (d >> 63)    # zigzag: 0, -1, 1, -2, ... -> 0, 1, 2, 3, ...
                prev = cur
                i += 1
            while True:                     # VLE
                nb = v & 7
                v >>= 3
                if v:
                    nb |= 8
                word = (word << 4) | nb
                nib += 1
                if nib == 8:
                    out[w] = word
                    w += 1
                    nib = 0
                    word = np.int64(0)
                if not v:
                    break
    if nib:
        out[w] = word << (4 * (8 - nib))
        w += 1
    return w


def _decode_kernel(words, out):
    """words uint32[m] -> out uint16[n]; returns 0, or -1 (the stream ends early), -2 (runs overflow the image or
    a value is too long)."""
    n = out.shape[0]
    m = words.shape[0]
    wi = 0
    word = np.int64(0)
    left = 0                # nibbles left in ``word``
    prev = np.int64(0)
    o = 0
    phase = 0               # 0: a zero run's length next, 1: a nonzero run's length, 2: deltas (``r`` left)
    r = np.int64(0)
    while o < n:
        v = np.int64(0)
        shift = 0
        while True:                         # VLE
            if left == 0:
                if wi >= m:
                    return -1
                word = np.int64(words[wi])
                wi += 1
                left = 8
            nb = (word >> 28) & 15
            word = (word << 4) & 0xFFFFFFFF
            left -= 1
            v |= (nb & 7) << shift
            shift += 3
            if not (nb & 8):
                break
            if shift > 30:
                return -2
        if phase == 2:
            prev += (v >> 1) ^ -(v & 1)
            out[o] = prev & 0xFFFF
            o += 1
            r -= 1
            if r == 0:
                phase = 0
        elif v > n - o:
            return -2
        elif phase == 0:
            for t in range(v):
                out[o + t] = 0
            o += v
            phase = 1
        else:
            r = v
            phase = 2 if v else 0
    return 0


# -- numpy fallback (same bytes; vectorised except one Python step per run pair) -----------------------------------

def _encode_numpy(src: np.ndarray) -> np.ndarray:
    n = src.size
    if n == 0:
        return np.zeros(0, np.uint32)
    nz = src != 0
    edges = np.flatnonzero(np.diff(nz.view(np.int8))) + 1          # where a run starts
    lens = np.diff(np.concatenate(([0], edges, [n])))
    if nz[0]:                                                       # the stream starts with a zero run
        lens = np.concatenate(([0], lens))
    if len(lens) % 2:                                               # it ends with a (zero, 0) pair
        lens = np.concatenate((lens, [0]))
    zeros, nonzeros = lens[0::2], lens[1::2]
    vals = src[nz].astype(np.int64)
    d = np.diff(vals, prepend=0)
    deltas = (d << 1) ^ (d >> 63)
    # tokens: per pair zeros, nonzeros, then that run's deltas
    npairs = len(zeros)
    pos = 2 * np.arange(npairs) + np.concatenate(([0], np.cumsum(nonzeros)[:-1]))
    tok = np.empty(2 * npairs + len(deltas), np.int64)
    tok[pos], tok[pos + 1] = zeros, nonzeros
    is_delta = np.ones(len(tok), bool)
    is_delta[pos] = is_delta[pos + 1] = False
    tok[is_delta] = deltas
    # VLE: max(1, ceil(bits / 3)) nibbles each, least significant first
    k = np.ones(len(tok), np.int64)
    t = tok >> 3
    while t.any():
        k += t != 0
        t >>= 3
    first = np.concatenate(([0], np.cumsum(k)[:-1]))
    rep = np.repeat(np.arange(len(tok)), k)
    j = np.arange(rep.size) - first[rep]
    nibs = ((tok[rep] >> (3 * j)) & 7) | np.where(j < k[rep] - 1, 8, 0)
    nibs = np.concatenate((nibs, np.zeros(-len(nibs) % 8, np.int64))).reshape(-1, 8).astype(np.uint32)
    return (nibs << np.arange(28, -1, -4, dtype=np.uint32)).sum(axis=1, dtype=np.uint32)


def _decode_numpy(words: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros(n, np.uint16)
    if n == 0:
        return out
    nibs = ((words[:, None] >> np.arange(28, -1, -4, dtype=np.uint32)) & 15).ravel().astype(np.int64)
    last = (nibs & 8) == 0
    if not last.any():
        raise ValueError("rvl: stream ends inside a value")
    ends = np.flatnonzero(last)
    nibs = nibs[:ends[-1] + 1]
    tid = np.concatenate(([0], np.cumsum(last[:len(nibs) - 1])))
    first = np.concatenate(([0], ends[:-1] + 1))
    j = np.arange(len(nibs)) - first[tid]
    if (j > 10).any():
        raise ValueError("rvl: value too long")
    tok = np.bincount(tid, ((nibs & 7) << (3 * j)).astype(np.float64)).astype(np.int64)   # exact below 2**53
    ntok = len(tok)
    is_delta = np.zeros(ntok, bool)
    delta_runs = []                     # (pixel offset, length) of the nonzero runs
    ti = o = 0
    while o < n:
        if ti + 2 > ntok:
            raise ValueError("rvl: stream ends early")
        z, nzr = int(tok[ti]), int(tok[ti + 1])
        if z + nzr > n - o:
            raise ValueError("rvl: runs overflow the image")
        if ti + 2 + nzr > ntok:
            raise ValueError("rvl: stream ends early")
        o += z
        if nzr:
            delta_runs.append((o, nzr))
            is_delta[ti + 2:ti + 2 + nzr] = True
        o += nzr
        ti += 2 + nzr
    if delta_runs:
        zz = tok[is_delta]
        vals = np.cumsum((zz >> 1) ^ -(zz & 1)) & 0xFFFF
        mask = np.zeros(n, bool)
        for o, ln in delta_runs:
            mask[o:o + ln] = True
        out[mask] = vals
    return out


# -- API ---------------------------------------------------------------------------------------------------------------

_force: Optional[str] = None    # force_backend: "numpy" skips numba (tests, benchmarks); None: numba when importable


def force_backend(name: Optional[str]) -> None:
    """Tests and benchmarks: "numpy" (the fallback), "numba", or None (numba when importable); the next call loads it."""
    global _impl, _force
    with _lock:
        _force, _impl = name, None


def _load():
    global _impl
    with _lock:
        if _impl is not None:
            return _impl
        if _force != "numpy":
            try:
                import numba
            except ImportError:
                numba = None
            if numba is not None:
                try:
                    enc = numba.njit(cache=True, nogil=True)(_encode_kernel)
                    dec = numba.njit(cache=True, nogil=True)(_decode_kernel)
                except RuntimeError:    # no writable cache location at all: compile per process (warm_up)
                    enc = numba.njit(nogil=True)(_encode_kernel)
                    dec = numba.njit(nogil=True)(_decode_kernel)

                def encode(src):
                    out = np.empty(src.size + 2, np.uint32)
                    return out[:enc(src, out)]

                def decode(words, n):
                    out = np.empty(n, np.uint16)
                    rc = dec(words, out)
                    if rc:
                        raise ValueError("rvl: stream ends early" if rc == -1 else "rvl: runs overflow the image")
                    return out

                _impl = (encode, decode, "numba")
                return _impl
        _impl = (_encode_numpy, _decode_numpy, "numpy")
        return _impl


def backend() -> str:
    """``numba`` or ``numpy`` (the fallback)."""
    return _load()[2]


def encode(depth) -> bytes:
    """uint16 pixels (any shape, row major; bytes-like is read as little-endian uint16) -> RVL bytes."""
    a = np.asarray(depth) if isinstance(depth, np.ndarray) else np.frombuffer(depth, "<u2")
    a = np.ascontiguousarray(a.reshape(-1), np.uint16)
    return _load()[0](a).astype("<u4", copy=False).tobytes()


def decode(data, n: int) -> np.ndarray:
    """RVL bytes -> uint16[n] (reshape to the frame's height x width). ValueError on a damaged stream."""
    if len(data) % 4:
        raise ValueError(f"rvl: {len(data)} bytes is not whole 32-bit words")
    words = np.frombuffer(data, "<u4").astype(np.uint32, copy=False)
    return _load()[1](words, int(n))


def warm_up() -> tuple[str, float]:
    """Load (or compile once and cache) the kernels, so the first frame does not; returns (backend, seconds)."""
    t = time.monotonic()
    a = np.array([[0, 0, 500, 501, 0], [499, 65535, 1, 0, 0]], np.uint16)
    if not np.array_equal(decode(encode(a), a.size).reshape(a.shape), a):
        raise RuntimeError("rvl: round trip failed")
    return backend(), time.monotonic() - t
