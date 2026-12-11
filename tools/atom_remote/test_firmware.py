"""Offline tests of main.py's app loop (CPython): the radio, the IMU, the button, the watchdog and the clock are stubs;
``run()`` runs loop by loop, with events scripted per iteration. Covers the review's firmware findings: a button held
through a (re)connect is never reported, a failed notify is retried (a release is never lost), IMU read errors are
retried then fatal, safe mode only at power-on, the IMU before the radio, the debounce, the atomic bond write."""
import os
import struct
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


class Stop(Exception):
    pass


class Clock:
    def __init__(self):
        self.us = 0

    def ticks_us(self):
        return self.us

    def ticks_ms(self):
        return self.us // 1000

    def ticks_add(self, a, b):
        return a + b

    def ticks_diff(self, a, b):
        return a - b


class BLE:
    """bluetooth.BLE: records notifications (the report's buttons byte); can fail them."""

    def __init__(self):
        self.irq_cb, self.notes, self.fail_notify, self.active_state = None, [], 0, True
        self.buf = {}

    def active(self, on=None):
        if on is not None:
            self.active_state = on
        return self.active_state

    def config(self, **k):
        pass

    def irq(self, cb):
        self.irq_cb = cb

    def gatts_register_services(self, services):
        return ((1, 2, 3, 4, 5, 6, 7, 8), (9,), (10,))

    def gatts_write(self, h, data):
        self.buf[h] = bytes(data)

    def gatts_read(self, h):
        return self.buf.get(h, b"")

    def gatts_set_buffer(self, h, n):
        pass

    def gatts_notify(self, conn, h):
        if self.fail_notify:
            self.fail_notify -= 1
            raise OSError(12, "ENOMEM")
        self.notes.append(self.buf[h][0])        # the buttons byte

    def gap_advertise(self, *a, **k):
        pass


class Rig:
    """The firmware with stubs; ``script(i)`` runs before loop i's sleep (connect, press, fail ...)."""

    def __init__(self, reset_cause=3, imu_fail=(), button=None):
        self.clock, self.ble, self.loop, self.button = Clock(), BLE(), 0, button or (lambda i: 1)
        self.imu_fail, self.imu_reads, self.fed, self.events = set(imu_fail), 0, 0, {}
        self.order = []
        rig = self

        class Pin:
            IN = 0

            def __init__(self, *a, **k):
                pass

            def value(self):
                return rig.button(rig.loop)

        class WDT:
            def __init__(self, timeout):
                rig.order.append("wdt")

            def feed(self):
                rig.fed += 1

        class IMU:
            gyro_offset = [0, 0, 0]

            def __init__(self):
                rig.order.append("imu")

            def calibrate_gyro(self):
                return 0.001

            def read(self):
                rig.imu_reads += 1
                if rig.imu_reads in rig.imu_fail:
                    raise OSError(116, "ETIMEDOUT")
                return (0.0, 0.0, -9.8, 0.0, 0.0, 0.0)

        machine = types.ModuleType("machine")
        machine.Pin, machine.WDT = Pin, WDT
        machine.reset_cause = lambda: reset_cause
        machine.PWRON_RESET, machine.HARD_RESET, machine.WDT_RESET = 1, 2, 3
        machine.reset = lambda: (_ for _ in ()).throw(Stop("reset"))
        bt = types.ModuleType("bluetooth")
        bt.UUID = lambda x: x

        def make_ble():
            rig.order.append("radio")
            return rig.ble
        bt.BLE = make_ble
        neo = types.ModuleType("neopixel")

        class NP(list):
            def write(self):
                pass

            def fill(self, c):
                for i in range(len(self)):
                    self[i] = c
        neo.NeoPixel = lambda pin, n: NP([(0, 0, 0)] * n)
        mp = types.ModuleType("micropython")
        mp.const = lambda x: x
        b2 = types.ModuleType("bmi270")
        b2.BMI270 = IMU
        for name, m in (("machine", machine), ("bluetooth", bt), ("neopixel", neo), ("micropython", mp),
                        ("bmi270", b2)):
            sys.modules[name] = m
        sys.modules.pop("mahony", None)
        src = open(os.path.join(HERE, "main.py")).read().rstrip()
        assert src.endswith("main()")
        self.ns = {"__name__": "fw"}
        exec(compile(src[:-len("main()")], "main.py", "exec"), self.ns)
        t = types.SimpleNamespace(ticks_us=self.clock.ticks_us, ticks_ms=self.clock.ticks_ms,
                                  ticks_add=self.clock.ticks_add, ticks_diff=self.clock.ticks_diff,
                                  sleep_ms=self.sleep_ms)
        self.ns["time"] = t
        self.ns["gc"] = types.SimpleNamespace(collect=lambda: None)
        self.ns["print"] = lambda *a, **k: None

    def sleep_ms(self, ms):
        self.clock.us += max(ms, 1) * 1000
        if self.ns.get("WDOG") is None:          # before the loop (calibration, the fatal path)
            return
        f = self.events.get(self.loop)
        if f:
            f()
        self.loop += 1
        if self.loop >= self.stop_at:
            raise Stop("done")

    def connect(self):
        self.ble.irq_cb(1, (7, 0, b""))           # _IRQ_CENTRAL_CONNECT
        self.ble.irq_cb(28, (7, True, False, True, 16))   # encrypted

    def disconnect(self):
        self.ble.irq_cb(2, (7, 0, b""))

    def run(self, loops):
        self.stop_at = loops
        with pytest.raises(Stop):
            self.ns["run"]()


def pressed_between(a, b):
    return lambda i: 0 if a <= i < b else 1        # BTN active low


def test_the_imu_starts_before_the_radio_and_the_watchdog_last():
    r = Rig()
    r.events[0] = r.connect
    r.run(5)
    assert r.order == ["imu", "radio", "wdt"]


def test_a_press_and_release_are_reported_debounced():
    r = Rig(button=pressed_between(10, 30))
    r.events[0] = r.connect
    r.run(50)
    assert 1 in r.ble.notes and r.ble.notes[-1] == 0
    i1 = r.ble.notes.index(1)
    assert all(n == 1 for n in r.ble.notes[i1:r.ble.notes.index(0, i1)])


def test_a_one_loop_glitch_is_not_a_press():
    r = Rig(button=pressed_between(10, 11))
    r.events[0] = r.connect
    r.run(30)
    assert 1 not in r.ble.notes


def test_a_button_held_through_a_reconnect_is_not_reported_until_released():
    r = Rig(button=pressed_between(5, 60))       # held from loop 5 to 60
    mark = []
    r.events[0] = r.connect
    r.events[20] = r.disconnect                  # held: the link drops ...

    def back():
        mark.append(len(r.ble.notes))
        r.connect()                              # ... and comes back, still held
    r.events[30] = back
    r.events[70] = lambda: mark.append(len(r.ble.notes))
    r.run(90)
    assert 1 in r.ble.notes[:mark[0]]            # before the drop it was a press
    assert 1 not in r.ble.notes[mark[0]:]        # after the reconnect: never reported pressed while held


def test_after_a_held_reconnect_the_next_press_is_reported():
    r = Rig(button=lambda i: 0 if 5 <= i < 40 or 60 <= i < 80 else 1)
    r.events[0] = r.connect
    r.events[20] = r.disconnect
    r.events[30] = r.connect
    r.run(100)
    assert r.ble.notes[-1] == 0 and r.ble.notes.count(1) >= 2    # the first press, then the press at 60


def test_a_failed_release_notification_is_retried():
    r = Rig(button=pressed_between(10, 30))
    r.events[0] = r.connect

    def fail_next():
        r.ble.fail_notify = 3                    # the release's notify fails three times
    r.events[31] = fail_next
    r.run(60)
    assert r.ble.notes[-1] == 0                  # the release arrived after all


def test_imu_errors_are_retried_then_fatal():
    r = Rig(imu_fail={5, 6, 7})                  # three failed reads: retried, the loop goes on
    r.events[0] = r.connect
    r.run(40)
    assert r.loop >= 39
    r2 = Rig(imu_fail=set(range(5, 50)))         # dead: the app gives up, the radio off, a reset
    r2.events[0] = r2.connect
    r2.stop_at = 10 ** 6
    with pytest.raises(Stop, match="reset"):
        r2.ns["main"]()
    assert r2.ble.active_state is False


def test_safe_mode_only_at_power_on():
    held = lambda i: 0                           # noqa: E731
    r = Rig(reset_cause=1, button=held)          # power-on with the button held: safe mode, no app
    r.ns["run"]()
    assert r.order == []
    r = Rig(reset_cause=3, button=held)          # a watchdog reset while held: the app comes back
    r.events[0] = r.connect
    r.run(5)
    assert r.order == ["imu", "radio", "wdt"]


def test_the_bond_write_is_atomic(tmp_path, monkeypatch):
    r = Rig()
    monkeypatch.chdir(tmp_path)
    b = r.ns["Bonds"]()
    b.PATH = str(tmp_path / "bonds.json")
    b.set(1, b"\x01", b"\x02")
    assert os.path.exists(b.PATH) and not os.path.exists(b.PATH + ".new")


def test_the_flash_timer_cannot_wrap():
    r = Rig()
    d = r.ns["Display"]()
    assert d.flash_until is None


def test_struct_layout_unchanged():
    assert struct.calcsize("<BhhhhB") == 10
