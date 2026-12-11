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


def test_power_key_config_and_its_install():
    """The Pi 5's power button: a short press powers off through logind even while GNOME holds the power key; the
    installer puts the drop-in in place and reloads logind (no reboot), and --remove takes it out again."""
    import configparser
    d = HOOK.parent
    cfg = configparser.ConfigParser()
    cfg.optionxform = str
    cfg.read(d / "60-robot-power-key.conf")
    assert dict(cfg["Login"]) == {"HandlePowerKey": "poweroff", "PowerKeyIgnoreInhibited": "yes"}
    inst = (d / "install.sh").read_text()
    target = "/etc/systemd/logind.conf.d/60-robot-power-key.conf"
    assert f'"$D/60-robot-power-key.conf" {target}' in inst
    code = [ln.strip() for ln in inst.splitlines() if not ln.lstrip().startswith("#")]
    assert code.count("systemctl reload systemd-logind") == 2          # install and --remove
    assert target in inst.split('if [ "${1:-}" = "--remove" ]')[1].split("fi\n")[0]
