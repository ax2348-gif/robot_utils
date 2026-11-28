"""tools/can_setup/can_setup.py against a temporary root and sysfs, udevadm / ip faked."""
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "can_setup"))
import can_setup as cs  # noqa: E402

SERIAL_L, SERIAL_R = "004300164845501820303750", "0011223344556677"


def fake(props):
    """run(): udevadm info per interface from ``props``; ip link show says UP at 1 Mbit/s."""
    def run(cmd, capture_output=True, text=True, check=False):
        if cmd[0] == "udevadm" and cmd[1] == "info":
            iface = cmd[-1].rsplit("/", 1)[-1]
            if iface not in props:
                raise subprocess.CalledProcessError(1, cmd)
            out = "".join(f"{k}={v}\n" for k, v in props[iface].items())
        elif cmd[:2] == ["systemctl", "is-active"]:
            out = "active\n"
        elif cmd[0] == "ip":
            out = f"3: {cmd[-1]}: <NOARP,UP,LOWER_UP,ECHO> mtu 16\n    can state ERROR-ACTIVE restart-ms 100\n    bitrate 1000000 sample-point 0.875\n"
        else:
            out = ""
        return subprocess.CompletedProcess(cmd, 0, out, "")
    return run


def gs(serial):
    return {"ID_VENDOR_ID": "1d50", "ID_MODEL_ID": "606f", "ID_SERIAL_SHORT": serial}


def mk(tmp_path, ifaces, nm=True):
    root, sysfs = tmp_path / "root", tmp_path / "sys"
    for i in ifaces:
        (sysfs / "class/net" / i).mkdir(parents=True)
    (sysfs / "class/net/eth0").mkdir(parents=True, exist_ok=True)
    if nm:
        (root / cs.NM_DIR).mkdir(parents=True)
    lines = []
    return root, sysfs, lines


def test_assign_the_only_adapter_writes_rule_unit_nm_and_is_idempotent(tmp_path):
    root, sysfs, lines = mk(tmp_path, ["can0"])
    s = cs.Setup(root, sysfs, fake({"can0": gs(SERIAL_L), "eth0": {"ID_VENDOR_ID": "8086"}}), lines.append)
    assert s.assign("arm_l", None) == "can_arm_l"
    rules = (root / cs.RULES).read_text()
    assert f'ENV{{ID_SERIAL_SHORT}}=="{SERIAL_L}", NAME="can_arm_l"' in rules and "can-up@can_arm_l.service" in rules
    assert 'ACTION!="remove"' in rules and 'ACTION=="add"' not in rules    # the rename's "move" uevent must match too
    unit = (root / cs.UNIT).read_text()
    assert "type can bitrate 1000000\n" in unit and "ExecStart=-/usr/sbin/ip link set %i type can restart-ms 100" in unit and "BindsTo=sys-subsystem-net-devices-%i.device" in unit
    assert "interface-name:can_*" in (root / cs.NM_CONF).read_text()
    assert s.assignments() == {"can_arm_l": SERIAL_L}
    assert not s.apply(s.assignments())                     # nothing differs: nothing written
    assert any("replug" in m for m in lines)


def test_second_adapter_by_iface_and_reassigning_a_serial_moves_it(tmp_path):
    root, sysfs, lines = mk(tmp_path, ["can_arm_l", "can0"])
    run = fake({"can_arm_l": gs(SERIAL_L), "can0": gs(SERIAL_R)})
    s = cs.Setup(root, sysfs, run, lines.append)
    s.assign("arm_l", "can_arm_l")
    with pytest.raises(SystemExit, match="2 gs_usb adapters"):
        s.assign("arm_r", None)
    s.assign("arm_r", "can0")
    assert s.assignments() == {"can_arm_l": SERIAL_L, "can_arm_r": SERIAL_R}
    s.assign("arm_x", "can0")                                # one role per adapter
    assert s.assignments() == {"can_arm_l": SERIAL_L, "can_arm_x": SERIAL_R}


def test_refuses_non_gs_usb_bad_roles_and_check_reports(tmp_path):
    root, sysfs, lines = mk(tmp_path, ["can0"], nm=False)
    s = cs.Setup(root, sysfs, fake({"can0": {"ID_VENDOR_ID": "0483", "ID_MODEL_ID": "5740"}}), lines.append)
    with pytest.raises(SystemExit, match="not a gs_usb"):
        s.assign("arm_l", "can0")
    with pytest.raises(SystemExit, match="role"):
        s.assign("Arm-L", "can0")
    assert not s.check()                                     # nothing assigned
    s2 = cs.Setup(root, sysfs, fake({"can0": gs(SERIAL_L)}), lines.append)
    s2.assign("arm_l", "can0")
    assert not (root / cs.NM_CONF).exists()                  # no NetworkManager: no drop-in
    (sysfs / "class/net/can0").rename(sysfs / "class/net/can_arm_l")
    lines.clear()
    assert s2.check() and any("can_arm_l: UP, bitrate 1000000, can-up@can_arm_l: active" in m for m in lines)
