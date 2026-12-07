"""The arm's angle-locked ripple compensation (nodes/arm/ripple.py): the law, its hard caps (no configuration can make
it large), the OpenArm files' fits, and that the node sends and logs it."""
import math

import numpy as np
import pytest

from robot_utils.nodes.arm.ripple import AMP_MAX, Ripple

P = 2 * math.pi / 378


def law(**kw):
    a = dict(period=np.array([P, P]), amp=np.array([0.2, 0.1]), phase=np.array([0.0, math.pi / 2]),
             scale=1.0, v_still=0.15, v_off=0.4, v_tau=0.0)
    a.update(kw)
    return Ripple(**a)


def test_the_law_at_the_motor_angle_and_its_speed_fade():
    r, z = law(), np.zeros(2)
    q = np.array([P / 4, 0.0])                                   # joint 1 at sin = 1; joint 2 at phase pi/2: sin = 1
    assert np.allclose(r(q, z), [0.2, 0.1])
    assert np.allclose(law(scale=0.7)(q, z), [0.14, 0.07])
    assert np.allclose(r(q, np.array([0.5, 0.5])), 0)           # above v_off: none
    assert np.allclose(law()(np.array([np.nan, 0.0]), z), [0, 0.1])   # never a NaN torque
    assert np.allclose(law(enabled=False)(q, z), 0) and np.allclose(law(scale=0.0)(q, z), 0)


def test_hard_cap_cannot_be_configured_away():
    """AMP_MAX is a constant: an amp above it is refused at load, scale is 0..1, and the output is clipped to +-AMP_MAX
    even if the object is built by hand with a huge amplitude."""
    assert AMP_MAX == 0.5
    ok = {"joints": {"joint1": {"period": P, "amp": 0.25, "phase": 0.3}}, "scale": 0.7}
    assert Ripple.from_config(ok, 7).amp[0] == 0.25
    for bad in ({"joints": {"joint1": {"period": P, "amp": AMP_MAX + 0.01}}},
                {"joints": {"joint1": {"period": P, "amp": 50.0}}},
                {"joints": {"joint1": {"period": P, "amp": -0.1}}},
                {"joints": {"joint1": {"period": P, "amp": float("inf")}}},
                {"joints": {"joint1": {"period": 0.0, "amp": 0.1}}},
                {"joints": {"joint1": {"period": 5.0, "amp": 0.1}}},
                {"joints": {"joint9": {"period": P, "amp": 0.1}}},
                {"joints": {"joint1": {"amp": 0.1}}},
                {**ok, "scale": 1.5}, {**ok, "scale": -0.1}, {**ok, "v_still": 0.5, "v_off": 0.4}):
        with pytest.raises(ValueError):
            Ripple.from_config(bad, 7)
    huge = law(amp=np.array([100.0, 100.0]))                     # bypassing the loader: still clipped
    out = huge(np.array([P / 4, P / 4 + 0.001]), np.zeros(2))
    assert np.all(np.abs(out) <= AMP_MAX + 1e-12)


@pytest.mark.parametrize("side", ["left", "right"])
def test_openarm_files_carry_no_ripple_compensation(side):
    """Reverted 2026-12-07 to the validated 12-05 tuning (teleop jitter with it on): no profile has a ripple block (the
    calibrated J1/J2 fit is kept in the files as comments)."""
    import yaml

    from robot_utils import robots
    from robot_utils.robots.arm_types import hw_config, hw_profile_names
    arm = robots.load("openarm_bimanual").arm(f"arm_{side}")
    for prof in hw_profile_names(arm.hw):
        raw = yaml.safe_load(open(hw_config(arm.hw, prof)).read())
        assert Ripple.from_config(raw.get("ripple"), 7) is None, prof


