"""Offline tests of main.py's Display (CPython): the link states drawn locally, the host's status and pixel writes
(latest wins), the press acknowledgement timeout, the release clearing the interior. The hardware modules are stubs
and main.py's last line (main()) is not run."""
import os
import struct
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


class FakeTime:
    def __init__(self):
        self.ms = 0

    def ticks_ms(self):
        return self.ms

    def ticks_add(self, a, b):
        return a + b

    def ticks_diff(self, a, b):
        return a - b


@pytest.fixture
def fw():
    for name in ("bluetooth", "machine", "neopixel", "micropython", "bmi270", "mahony"):
        m = types.ModuleType(name)
        sys.modules.setdefault(name, m)
    sys.modules["machine"].Pin = lambda *a, **k: types.SimpleNamespace(value=lambda: 1, IN=0)
    sys.modules["machine"].Pin.IN = 0
    sys.modules["machine"].WDT = object
    sys.modules["neopixel"].NeoPixel = lambda pin, n: [(0, 0, 0)] * n
    sys.modules["micropython"].const = lambda x: x
    sys.modules["bluetooth"].UUID = lambda x: x
    sys.modules["bmi270"].BMI270 = object
    sys.modules["mahony"].Mahony = object
    src = open(os.path.join(HERE, "main.py")).read()
    assert src.rstrip().endswith("main()")
    ns = {"__name__": "fw"}
    exec(compile(src.rstrip()[:-len("main()")], "main.py", "exec"), ns)
    ns["time"] = FakeTime()
    return ns


class R:
    """The Remote's state the Display reads."""

    def __init__(self):
        self.conn, self.secure, self.word, self.new, self.seq = None, False, 0, False, 0

    def write(self, word):
        self.word, self.new = word, True


def status(border, inner, seq):
    return (seq << 26) | (1 << 25) | border | (inner << 4)


def show(fw, d, r):
    ms = fw["time"].ms
    d.apply(r, ms)
    return d.frame(r, ms)


def test_link_down_chases_yellow_then_blue_border_when_linked(fw):
    d, r = fw["Display"](), R()
    a = show(fw, d, r)
    assert sum(p == fw["YELLOW"] for p in a) == 3 and all(a[i] == fw["OFF"] for i in fw["INNER"])
    fw["time"].ms += fw["CHASE_MS"]
    assert show(fw, d, r) != a                                     # it moves
    r.conn, r.secure = 1, True
    px = show(fw, d, r)
    assert all(px[i] == fw["BLUE"] for i in fw["BORDER"]) and all(px[i] == fw["OFF"] for i in fw["INNER"])


def test_node_status_border_and_interior_states(fw):
    d, r = fw["Display"](), R()
    r.conn, r.secure = 1, True
    r.write(status(1, 0, 5))
    px = show(fw, d, r)
    assert r.seq == 5 and all(px[i] == fw["GREEN"] for i in fw["BORDER"])
    for inner, colour, pat in ((1, "WHITE", "INNER"), (2, "GREEN", "INNER"), (3, "RED", "X_PAT")):
        r.write(status(1, inner, 6))
        px = show(fw, d, r)
        lit = [i for i in fw["INNER"] if px[i] != fw["OFF"]]
        assert lit == list(fw[pat]) and all(px[i] == fw[colour] for i in lit)


def test_latest_write_wins(fw):
    d, r = fw["Display"](), R()
    r.conn, r.secure = 1, True
    r.write(status(1, 1, 7))
    r.write(status(1, 2, 8))                                       # two writes before the loop runs: the last
    px = show(fw, d, r)
    assert r.seq == 8 and px[12] == fw["GREEN"]


def test_a_press_without_an_answer_means_no_node(fw):
    d, r = fw["Display"](), R()
    r.conn, r.secure = 1, True
    r.write(status(1, 0, 9))
    show(fw, d, r)
    d.press(fw["time"].ms, r.seq)
    fw["time"].ms += fw["ACK_MS"] - 50
    assert show(fw, d, r)[0] == fw["GREEN"]                        # still waiting
    fw["time"].ms += 100
    px = show(fw, d, r)
    assert px[0] == fw["BLUE"] and [i for i in fw["INNER"] if px[i] == fw["RED"]] == list(fw["X_PAT"])
    fw["time"].ms += fw["FLASH_MS"]
    px = show(fw, d, r)
    assert px[0] == fw["BLUE"] and all(px[i] == fw["OFF"] for i in fw["INNER"])


def test_an_answered_press_and_the_release(fw):
    d, r = fw["Display"](), R()
    r.conn, r.secure = 1, True
    r.write(status(1, 0, 10))
    show(fw, d, r)
    d.press(fw["time"].ms, r.seq)
    fw["time"].ms += 30
    r.write(status(1, 2, 11))                                      # the node: driving
    show(fw, d, r)
    fw["time"].ms += fw["ACK_MS"] * 2
    px = show(fw, d, r)
    assert px[0] == fw["GREEN"] and px[12] == fw["GREEN"]           # answered: no timeout
    d.release()
    px = show(fw, d, r)
    assert px[0] == fw["GREEN"] and all(px[i] == fw["OFF"] for i in fw["INNER"])   # cleared at once


def test_pixels_mode_and_link_loss_forgets_the_host(fw):
    d, r = fw["Display"](), R()
    r.conn, r.secure = 1, True
    r.write((12 << 26) | (1 << 0) | (1 << 24))
    px = show(fw, d, r)
    assert px[0] == fw["PIXEL"] and px[24] == fw["PIXEL"] and px[12] == fw["OFF"]
    r.conn = None
    show(fw, d, r)
    r.conn, r.secure = 2, True
    assert show(fw, d, r)[0] == fw["BLUE"]                        # back: blue until the node writes again


def test_the_report_word_layout():
    w = status(1, 3, 63)
    assert struct.pack("<I", w)[3] >> 2 == 63 and (w >> 25) & 1 and w & 3 == 1 and (w >> 4) & 7 == 3
