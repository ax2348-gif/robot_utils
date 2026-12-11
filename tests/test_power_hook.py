"""deploy/power/robot-ups-poweroff, the systemd-shutdown hook: only a power-off arms the UPS (0x01 <- 0x55); a
reboot, halt or kexec never touches it, nor a bus without the HAT. Runs the real script with /bin/sh against fake
i2cget / i2cset (ROBOT_UPS_I2C_DIR) that log their calls; nothing touches I2C."""
import os
import subprocess
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[1] / "deploy" / "power" / "robot-ups-poweroff"


def run(tmp_path, arg, hat_id="0x0a", set_ok=True):
    calls = tmp_path / "calls"
    calls.write_text("")
    for name, body in (("i2cget", f'echo "i2cget $*" >> {calls}\necho {hat_id}'),
                       ("i2cset", f'echo "i2cset $*" >> {calls}\nexit {0 if set_ok else 1}')):
        f = tmp_path / name
        f.write_text(f"#!/bin/sh\n{body}\n")
        f.chmod(0o755)
    r = subprocess.run(["/bin/sh", str(HOOK), arg], env={**os.environ, "ROBOT_UPS_I2C_DIR": str(tmp_path)},
                       capture_output=True, text=True, timeout=10)
    return r.returncode, calls.read_text().splitlines()


def test_hook_is_executable():
    assert os.access(HOOK, os.X_OK)


def test_poweroff_arms_the_ups(tmp_path):
    code, calls = run(tmp_path, "poweroff")
    assert code == 0 and calls == ["i2cget -y 1 0x2d 0x00", "i2cset -y 1 0x2d 0x01 0x55"]


@pytest.mark.parametrize("arg", ["reboot", "halt", "kexec", ""])
def test_reboot_halt_kexec_never_touch_the_ups(tmp_path, arg):
    code, calls = run(tmp_path, arg)
    assert code == 0 and calls == []


def test_no_hat_no_write(tmp_path):
    code, calls = run(tmp_path, "poweroff", hat_id="0x00")
    assert code == 0 and calls == ["i2cget -y 1 0x2d 0x00"]


def test_a_failed_write_never_fails_the_shutdown(tmp_path):
    code, calls = run(tmp_path, "poweroff", set_ok=False)
    assert code == 0 and calls[-1] == "i2cset -y 1 0x2d 0x01 0x55"


def flaky(tmp_path, name, fails, out=""):
    """A fake tool failing its first ``fails`` calls (a busy bus), then answering ``out``."""
    calls, n = tmp_path / "calls", tmp_path / f"{name}.n"
    n.write_text("0")
    f = tmp_path / name
    f.write_text(f"#!/bin/sh\necho \"{name} $*\" >> {calls}\nk=$(cat {n}); echo $((k + 1)) > {n}\n"
                 f"[ $k -lt {fails} ] && exit 1\necho {out}\n")
    f.chmod(0o755)


def test_a_busy_bus_is_retried(tmp_path):
    (tmp_path / "calls").write_text("")
    flaky(tmp_path, "i2cget", 2, "0x0a")
    flaky(tmp_path, "i2cset", 1)
    r = subprocess.run(["/bin/sh", str(HOOK), "poweroff"], env={**os.environ, "ROBOT_UPS_I2C_DIR": str(tmp_path)},
                       capture_output=True, text=True, timeout=10)
    calls = (tmp_path / "calls").read_text().splitlines()
    assert r.returncode == 0 and calls.count("i2cget -y 1 0x2d 0x00") == 3 and calls.count("i2cset -y 1 0x2d 0x01 0x55") == 2


def test_missing_i2c_tools_never_fail_the_shutdown(tmp_path):
    r = subprocess.run(["/bin/sh", str(HOOK), "poweroff"], env={**os.environ, "ROBOT_UPS_I2C_DIR": str(tmp_path)},
                       capture_output=True, text=True, timeout=10)
    assert r.returncode == 0


BUTTON = HOOK.parent / "robot-power-button"


def press(f, t0, held, code=116):
    """One key press as struct input_event records: down at t0, up at t0 + held (EV_KEY)."""
    import struct
    ev = struct.Struct("llHHi")
    for t, value in ((t0, 1), (t0 + held, 0)):
        f.write(ev.pack(int(t), int(round((t - int(t)) * 1e6)), 1, code, value))
        f.write(ev.pack(int(t), int(round((t - int(t)) * 1e6)), 0, 0, 0))      # EV_SYN between, ignored


def run_button(tmp_path, presses):
    import sys
    dev, ran = tmp_path / "events", tmp_path / "ran"
    with open(dev, "wb") as f:
        for args in presses:
            press(f, *args)
    r = subprocess.run([sys.executable, str(BUTTON), str(dev), sys.executable, "-c",
                        f"open({str(ran)!r}, 'a').write('poweroff\\n')"], capture_output=True, text=True, timeout=20)
    assert r.returncode == 0, r.stderr
    return (ran.read_text().split() if ran.exists() else []), r.stdout


def test_power_button_short_press_powers_off(tmp_path):
    ran, out = run_button(tmp_path, [(100.0, 0.3)])
    assert ran == ["poweroff"] and "pressed short" in out


def test_power_button_long_press_and_other_keys_do_nothing(tmp_path):
    ran, out = run_button(tmp_path, [(100.0, 3.0), (200.0, 0.2, 115)])          # held 3 s; KEY_VOLUMEUP
    assert ran == [] and "held 3.00 s" in out


def test_power_button_service_and_install():
    d = HOOK.parent
    assert os.access(BUTTON, os.X_OK) and BUTTON.read_text().startswith("#!/usr/bin/python3")
    unit = (d / "robot-power-button.service").read_text()
    assert "ExecStart=/usr/local/sbin/robot-power-button" in unit and "WantedBy=multi-user.target" in unit
    inst = (d / "install.sh").read_text()
    assert '"$D/robot-power-button" /usr/local/sbin/robot-power-button' in inst
    assert "systemctl enable --now robot-power-button.service" in inst
    assert "rm -f /etc/systemd/logind.conf.d/60-robot-power-key.conf" in inst      # 13b2d00's drop-in is removed
    assert not (d / "60-robot-power-key.conf").exists()
