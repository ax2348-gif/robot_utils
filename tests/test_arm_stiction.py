"""The arm node's stiction boost (nodes/arm/stiction.py): joint space only; its config in the OpenArm hardware files;
and in the dynamic sim with Anvil's identified friction and the soft gains, slow commands that stalled at friction / kp
now track (2026-12-02: the hand stalled ~6 mm short of fine moves on the robot)."""
import numpy as np
import pytest

from robot_utils.nodes.arm.stiction import Stiction

def law(**kw):
    a = dict(torque=np.array([0.8, 0.4]), e_on=np.array([0.0004, 0.0004]), e_full=np.array([0.003, 0.003]),
             v_still=0.15, v_off=0.4, v_tau=0.0)
    a.update(kw)
    return Stiction(**a)


def test_linear_in_the_error_capped_toward_the_command():
    s, z = law(), np.zeros(2)
    assert np.allclose(s(np.array([0.0003, -0.0003]), z, z), 0)            # within one count: nothing
    half = s(np.array([0.0017, -0.0017]), z, z)
    assert np.allclose(half, [0.4, -0.2])                                   # linear: half way, half the torque
    assert np.allclose(s(np.array([0.003, -0.05]), z, z), [0.8, -0.4])     # full at e_full, capped beyond
    assert np.allclose(s(np.array([np.nan, 0.01]), z, z), [0, 0.4])        # never a NaN torque


def test_velocity_cut_is_generous_and_low_passed():
    s, e, z = law(), np.array([0.01, 0.01]), np.zeros(2)
    assert np.allclose(s(e, z, np.array([0.1, -0.1])), [0.8, 0.4])         # below v_still: full
    assert np.allclose(s(e, z, np.array([0.5, 0.5])), 0)                    # above v_off: none
    f = law(v_tau=0.05)                                                     # low-passed: one noisy reading barely moves it
    for _ in range(20):
        f(e, z, np.array([0.03, 0.03]))
    spike = f(e, z, np.array([0.6, 0.6]))
    assert spike[0] > 0.6                                                   # one 0.6 rad/s reading: still mostly on
    f.reset()
    assert np.allclose(f(e, z, np.array([0.6, 0.6])), 0)                    # after a reset the first reading counts


def test_disabled_and_config_checks():
    s = Stiction.from_config({"torque": [0.5, 0.5], "enabled": False}, 2)
    assert np.allclose(s(np.array([0.1, 0.1]), np.zeros(2), np.zeros(2)), 0)
    assert Stiction.from_config(None, 2) is None
    d = Stiction.from_config({"torque": [1, 2]}, 2)
    assert np.allclose(d.e_on, 0.0004) and np.allclose(d.e_full, 0.003) and (d.v_still, d.v_off) == (0.15, 0.4)
    for bad in ({"torque": [1]}, {"torque": [1, -1]}, {"torque": [1, 1], "e_on": 0.003, "e_full": 0.001},
                {"torque": [1, 1], "v_still": 0.5, "v_off": 0.4}, {"torque": [1, 1], "v_tau": -1}):
        with pytest.raises(ValueError):
            Stiction.from_config(bad, 2)


# measured breakaway (static) friction, step scans 1 / 2 on 2026-12-05 (Nm; the hw files' comments)
STATIC = {"right": np.array([[0.763, 0.674, 0.66, 1.449, 0.18, 0.181, 0.168], [0.864, 0.606, 0.774, 1.493, 0.231, 0.185, 0.194]]),
          "left": np.array([[0.948, 0.765, 0.77, 1.457, 0.164, 0.165, 0.156], [1.042, 0.822, 0.812, 1.496, 0.204, 0.187, 0.151]])}


@pytest.mark.parametrize("side", ["left", "right"])
def test_openarm_hw_files_carry_the_tuned_boost_and_integral(side):
    """Every profile of the hardware file gets the block (hw_config keeps it). EXPERIMENTAL tuning (2026-12-05): the
    boost about 0.95 x the measured static friction (J2 1.0 x), never above the larger of the two scans; the integral
    bound about 0.3 x it; above Anvil's identified friction (the earlier basis), so it may drive a joint alone if the
    friction drops (the files flag it)."""
    import yaml

    from robot_utils import robots
    from robot_utils.robots.arm_types import hw_config, hw_profile_names
    arm = robots.load("openarm_bimanual").arm(f"arm_{side}")
    static = STATIC[side]
    for prof in hw_profile_names(arm.hw):
        raw = yaml.safe_load(open(hw_config(arm.hw, prof)).read())
        s = Stiction.from_config(raw["stiction"], 7)
        assert s.enabled and s.i_max is not None and s.i_shrink
        assert np.all(s.torque <= static.max(0) + 1e-9), (prof, s.torque)
        assert np.all(s.torque >= 0.8 * static.min(0)), (prof, s.torque)
        assert np.all(s.i_max <= s.torque + 1e-12) and np.all(s.i_max >= 0.25 * static.min(0)), (prof, s.i_max)
        # the validated 12-05 tuning (tag openarm-tuning-2026-12-05-experimental; the floor, e_tau and the raised i_max
        # of 2026-12-07 reverted: teleop jitter, left J1 hunting at a still command)
        assert s.i_floor is None and s.e_tau == 0.0, (prof, s.i_floor, s.e_tau)
        assert np.all(s.i_max[:2] <= 0.35 * static.max(0)[:2]), (prof, s.i_max)
        assert (s.v_still, s.v_off, s.v_tau, s.i_time) == (0.03, 0.1, 0.02, 0.1)


# -- the dynamic sim -----------------------------------------------------------------------------------------------

ANVIL_LEFT = np.array([0.541, 0.541, 0.411, 1.09, 0.125, 0.126, 0.0968])
KP = np.array([40.0] * 4 + [18.0] * 3)                                      # the soft hardware profile
KD = np.array([3.0] * 4 + [0.7, 0.6, 0.5])
# the robot's sensing (2026-12-02 recordings): q_mot in 0.00038 rad counts; qd quantized with a half-step offset (never 0)
# and its noise when still; the arm node acts on the reading of the previous tick
Q_STEP = 0.000381
QD_STEP = np.array([0.022, 0.022, 0.0049, 0.0049, 0.0147, 0.0147, 0.0147])
QD_NOISE = np.array([0.012, 0.012, 0.006, 0.006, 0.025, 0.025, 0.025])


@pytest.fixture(scope="module")
def world():
    pytest.importorskip("mujoco")
    from robot_utils import robots
    from robot_utils.nodes.sim.node import fetch_bundle
    from robot_utils.nodes.sim.world import World, load_config, unzip_bundle
    urdf, assets, info = unzip_bundle(fetch_bundle("local", "full", "openarm_bimanual")[0])
    dyn = {a: {"dynamic": {"coulomb": ANVIL_LEFT.tolist()}} for a in ("arm_left", "arm_right")}
    w = World(urdf, assets, load_config(overrides={"time": {"run": False}, "scene": {"tabletop": False},
                                                   "components": {"arm": {"fidelity": "dynamic"}, "arms": dyn}},
                                        robot=robots.load("openarm_bimanual").sim),
              {"source": "test", "arms": info["arms"]})
    yield w
    w.close()


def slow_ramp(w, boost, seed=0):
    """The node's frames at 100 Hz (exact gravity: the sim's physics is the model's), a slow steady joint ramp
    (0.01 rad/s on the fastest joint, every joint) for 3 s, then 2 s still; the boost on the robot's sensing. Returns
    per joint: (error p90 in the ramp, final error, boost torque jumps per second (> 25 % of full in a tick))."""
    rng = np.random.default_rng(seed)
    w.load_scene([])
    w.reset()
    for a in ("arm_left", "arm_right"):
        w.arm_op("enable", {}, a)
    ix, ixo = w.arm_ix["arm_left"], w.arm_ix["arm_right"]
    qo = w.d.qpos[ixo.q].copy()
    dirn = np.array([0.6, -0.5, 0.4, -0.8, 0.5, -0.4, 0.6]) / 0.8
    q0, log, prev = w.d.qpos[ix.q].copy(), [], None
    for k in range(600):
        t = k * 0.01 - 1.0
        q, qd = w.d.qpos[ix.q].copy(), w.d.qvel[ix.v].copy()
        reading = (np.round(q / Q_STEP) * Q_STEP,
                   (np.floor((qd + rng.normal(0, 1, 7) * QD_NOISE) / QD_STEP) + 0.5) * QD_STEP)
        qr, vr = prev if prev is not None else reading
        prev = reading
        qc = q0 + dirn * 0.01 * min(max(t, 0.0), 3.0)
        tb = boost(qc, qr, vr) if boost else np.zeros(7)
        w.arm_op("send", {"q": qc.tolist(), "qd": (dirn * 0.01 if 0 < t < 3 else np.zeros(7)).tolist(),
                          "kp": KP.tolist(), "kd": KD.tolist(), "tau": (w.d.qfrc_bias[ix.v] + tb).tolist()}, "arm_left")
        w.arm_op("send", {"q": qo.tolist(), "qd": [0.0] * 7, "kp": KP.tolist(), "kd": KD.tolist(),
                          "tau": w.d.qfrc_bias[ixo.v].tolist()}, "arm_right")
        w.step(10)
        log.append((t, np.abs(qc - w.d.qpos[ix.q]), tb))
    t = np.array([r[0] for r in log])
    e = np.array([r[1] for r in log])
    tb = np.array([r[2] for r in log])
    full = boost.torque if boost else np.ones(7)
    jumps = (np.abs(np.diff(tb, axis=0)) > 0.25 * full).sum(axis=0) / (len(t) / 100)
    return np.percentile(e[(t > 0.5) & (t < 3)], 90, axis=0), e[-1], jumps


def test_slow_commands_track_with_the_boost_without_trembling(world):
    import yaml

    from robot_utils import robots
    from robot_utils.nodes.description.model import resolve_file
    raw = yaml.safe_load(resolve_file(robots.load("openarm_bimanual").arm("arm_left").hw).read_text())["stiction"]
    ramp0, end0, _ = slow_ramp(world, None)
    # the file's torques are the robot's: tuned against its measured friction (static 1.3-2 x Anvil's figure, which the
    # sim uses). Applied as they are, they would overdrive the sim's joints; the law is tested at the same proportions
    # to friction: torque, i_max and i_floor scaled per joint by sim friction / the robot's measured static friction
    k = ANVIL_LEFT / STATIC["left"].mean(0)
    raw = {**raw, **{key: (np.asarray(raw[key], float) * k).tolist() for key in ("torque", "i_max", "i_floor") if key in raw}}
    ramp1, end1, jumps = slow_ramp(world, Stiction.from_config(raw, 7))
    print(f"\nslow ramp p90 without {np.round(ramp0, 4)}, with {np.round(ramp1, 4)}; final without {np.round(end0, 4)}, "
          f"with {np.round(end1, 4)}; boost jumps per s {np.round(jumps, 1)}")
    assert ramp0[:4].max() > 0.009                         # without: the joints stall at friction / kp
    assert ramp1[:4].max() < 0.5 * ramp0[:4].max()         # with: well under half
    assert np.all(ramp1 < 0.0065) and np.all(end1 < 0.005)
    assert jumps.max() < 3.0                               # no tremble: the old gate on the raw |qd| flipped 22-29 / s;
                                                           # the fast fade (v_tau 20 ms) cuts the boost as a joint starts to move


# -- the integral term (2026-12-05 prototype) --------------------------------------------------------------------------

def test_integral_rate_bound_deadband_and_velocity_gate():
    """Toward the command at i_max / i_time beyond 2 e_on (none inside one count), bounded both ways, only while still."""
    s, z = law(i_max=np.array([0.2, 0.1]), i_time=0.2, i_shrink=False), np.zeros(2)
    e = np.array([0.002, -0.002])                                            # beyond 2 e_on: full rate
    boost = law()(e, z, z)
    out = [s(e, z, z) - boost for _ in range(10)]                            # 0.1 s: half of i_max
    assert np.allclose(out[-1], [0.1, -0.05], atol=1e-9)
    for _ in range(30):
        last = s(e, z, z) - boost
    assert np.allclose(last, [0.2, -0.1])                                    # bounded at i_max
    s2 = law(i_max=np.array([0.2, 0.1]), i_shrink=False)
    assert np.allclose(s2(np.array([0.0003, 0.0003]), z, z), 0)              # inside one count: never integrates
    s3 = law(i_max=np.array([0.2, 0.1]), i_shrink=False)
    for _ in range(10):
        moving = s3(e, z, np.array([0.5, 0.5]))                              # above v_off: no boost, no integration
    assert np.allclose(moving, 0)


def test_integral_shrinks_with_the_error_and_resets():
    """I *= min(1, |e_t| / |e_t-1|): half the error, half the integral; zero error, zero integral; never grows by it."""
    s, z = law(i_max=np.array([0.2, 0.2]), i_time=0.2), np.zeros(2)
    e = np.array([0.002, 0.002])
    for _ in range(40):
        s(e, z, z)
    i_full = s._i.copy()
    assert np.allclose(i_full, 0.2)
    s(np.array([0.001, 0.002]), z, z)                                        # joint 1's error halves
    assert abs(s._i[0] - 0.1 - 0.2 / 0.2 * 0.01 * 1.0) < 1e-9                # halved, then this tick's integration
    s(np.array([0.0, 0.003]), z, z)                                          # zero error: no windup left
    assert s._i[0] == 0 and s._i[1] == pytest.approx(0.2)                    # a growing error never scales it up
    s.reset()
    assert s._i is None and np.allclose(s(np.zeros(2), z, z), 0)


def test_integral_ignores_one_count_flicker_and_drops_on_motion():
    """A still joint's error flickering by one count does not shrink it (two counts or zero counts do); it drops by the
    velocity fade as soon as the joint moves (the slip after breakaway)."""
    s, z = law(i_max=np.array([0.2, 0.2]), i_time=0.1), np.zeros(2)
    for _ in range(20):
        s(np.array([0.0012, 0.0012]), z, z)                                  # 3 counts, still: winds to the bound
    assert np.allclose(s._i, 0.2)
    s(np.array([0.0008, 0.0012]), z, z)                                      # one count down: no shrink
    assert np.allclose(s._i, 0.2)
    s(np.array([0.0004, 0.0012]), z, z)                                      # two below the reference: 1/3 left
    assert s._i[0] == pytest.approx(0.2 * 0.4 / 1.2, abs=1e-9)
    s(np.array([0.0, 0.0012]), z, z)                                         # zero counts: cleared
    assert s._i[0] == 0
    m = law(i_max=np.array([0.2, 0.2]), i_time=0.1)
    for _ in range(20):
        m(np.array([0.0012, 0.0012]), z, z)
    m(np.array([0.0012, 0.0012]), z, np.array([0.5, 0.0]))                   # joint 1 slips (v_tau 0: instant)
    assert m._i[0] == pytest.approx(0.0) and m._i[1] == pytest.approx(0.2)


def test_integral_config():
    raw = {"torque": [0.5, 0.5], "i_max": [0.15, 0.15], "i_time": 0.2}
    s = Stiction.from_config(raw, 2)
    assert np.allclose(s.i_max, 0.15) and s.i_shrink and s.public()["i_max"] == [0.15, 0.15]
    assert Stiction.from_config({"torque": [0.5, 0.5]}, 2).i_max is None     # off unless configured
    with pytest.raises(ValueError):
        Stiction.from_config({**raw, "i_time": 0}, 2)
    with pytest.raises(ValueError):
        Stiction.from_config({**raw, "i_max": [-1, 0.1]}, 2)


def step_holds(w, law_, n_steps=24, step=0.0025, hold=0.3, seed=0):
    """The step scan in the dynamic sim (Anvil's friction, the robot's sensing): every joint stepped by ``step`` rad,
    held ``hold`` s, n_steps out then back. Returns per joint: (error at each hold's end, p50; sign reversals of the
    error per second during holds, beyond 2 counts: hunting)."""
    rng = np.random.default_rng(seed)
    w.load_scene([])
    w.reset()
    for a in ("arm_left", "arm_right"):
        w.arm_op("enable", {}, a)
    ix, ixo = w.arm_ix["arm_left"], w.arm_ix["arm_right"]
    qo = w.d.qpos[ixo.q].copy()
    dirn = np.array([0.6, -0.5, 0.4, -0.8, 0.5, -0.4, 0.6]) / 0.8
    q0, prev = w.d.qpos[ix.q].copy(), None
    seqk = list(range(1, n_steps + 1)) + list(range(n_steps - 1, -1, -1))
    ticks = int(round(hold / 0.01))
    ends, errs = [], []
    for k in seqk:
        qc = q0 + dirn * step * k
        for t in range(ticks):
            q, qd = w.d.qpos[ix.q].copy(), w.d.qvel[ix.v].copy()
            reading = (np.round(q / Q_STEP) * Q_STEP,
                       (np.floor((qd + rng.normal(0, 1, 7) * QD_NOISE) / QD_STEP) + 0.5) * QD_STEP)
            qr, vr = prev if prev is not None else reading
            prev = reading
            tb = law_(qc, qr, vr) if law_ else np.zeros(7)
            w.arm_op("send", {"q": qc.tolist(), "qd": [0.0] * 7, "kp": KP.tolist(), "kd": KD.tolist(),
                              "tau": (w.d.qfrc_bias[ix.v] + tb).tolist()}, "arm_left")
            w.arm_op("send", {"q": qo.tolist(), "qd": [0.0] * 7, "kp": KP.tolist(), "kd": KD.tolist(),
                              "tau": w.d.qfrc_bias[ixo.v].tolist()}, "arm_right")
            w.step(10)
            if t >= 10:
                errs.append(qc - w.d.qpos[ix.q])
        ends.append(np.abs(qc - w.d.qpos[ix.q]))
    E = np.array(errs)
    big = np.abs(E) > 2 * Q_STEP
    flips = ((np.sign(E[1:]) != np.sign(E[:-1])) & big[1:] & big[:-1]).sum(0) / (len(E) / 100)
    return np.median(np.array(ends), 0), flips


def test_integral_term_settles_holds_without_hunting(world):
    """In the dynamic sim: the boost alone leaves the holds short of the command (friction above it); with the
    integral term (0.3 x friction, 0.1 s, shrinking with the error, dropping on motion) the hold-end error drops and the error does not
    hunt (no sign reversals beyond 2 counts)."""
    import yaml

    from robot_utils import robots
    from robot_utils.nodes.description.model import resolve_file
    raw = yaml.safe_load(resolve_file(robots.load("openarm_bimanual").arm("arm_left").hw).read_text())["stiction"]
    friction = ANVIL_LEFT                                                     # the sim's joint friction (Anvil's identified)
    raw = {**{k: v for k, v in raw.items() if not k.startswith("i_")}, "torque": (0.8 * friction).tolist()}
    # the boost pinned below the sim's friction (the robot's files sit above Anvil's figure, at its measured static
    # friction, which the sim lacks): the integral's own effect, where the boost alone falls short
    end0, flips0 = step_holds(world, Stiction.from_config(raw, 7))
    end1, flips1 = step_holds(world, Stiction.from_config({**raw, "i_max": (0.3 * friction).tolist(), "i_time": 0.1,
                                                            "v_tau": 0.02}, 7))
    print(f"\nhold-end error p50 mrad: boost {np.round(end0 * 1e3, 2)}, + integral {np.round(end1 * 1e3, 2)}; "
          f"error reversals /s: {np.round(flips0, 1)} -> {np.round(flips1, 1)}")
    assert np.median(end1[:4]) < np.median(end0[:4])                         # J1-J4 settle closer
    assert flips1.max() <= flips0.max() + 0.5                                # no hunting added


def test_filtered_error_turns_count_flicker_into_a_steady_boost():
    """A still joint whose error flickers between 2 and 3 encoder counts every tick: the raw boost steps by a count's
    worth of its ramp each tick; with e_tau 30 ms the boost (and the integral's input) barely moves."""
    z = np.zeros(2)
    seq = [np.array([0.0008, 0.0008]) if k % 2 else np.array([0.0012, 0.0012]) for k in range(200)]
    def ripple(**kw):
        s = law(e_full=np.array([0.002, 0.002]), **kw)
        out = np.array([s(e, z, z) for e in seq])[100:]
        return np.abs(np.diff(out, axis=0)).mean(0)
    raw, filt = ripple(), ripple(e_tau=0.03)
    assert raw[0] > 0.1 and filt[0] < 0.2 * raw[0], (raw, filt)               # J1 (0.8 Nm): 0.2 Nm steps -> ~14 % (a / (2 - a), a = dt / (e_tau + dt))
    with pytest.raises(ValueError):
        Stiction.from_config({"torque": [0.5, 0.5], "e_tau": -1}, 2)
    assert Stiction.from_config({"torque": [0.5, 0.5], "e_tau": 0.03}, 2).public()["e_tau"] == 0.03


# -- the integral's floor (2026-12-07): it rests at the moving friction, in its own direction ---------------------------

def _floor_law(**kw):
    a = dict(torque=np.array([0.8, 0.8]), e_on=np.array([0.0004, 0.0004]), e_full=np.array([0.003, 0.003]),
             v_still=0.03, v_off=0.1, v_tau=0.0, i_max=np.array([0.5, 0.5]), i_time=0.1, i_floor=np.array([0.3, 0.0]))
    a.update(kw)
    return Stiction(**a)


def test_floor_holds_the_integral_at_zero_error_in_its_direction():
    s, z = _floor_law(), np.zeros(2)
    for _ in range(30):
        s(np.array([0.002, 0.002]), z, z)                                   # stuck: winds to the bound
    assert np.allclose(s._i, 0.5)
    for _ in range(5):
        s(np.zeros(2), z, z)                                                # the joint arrives: zero error
    assert s._i[0] == pytest.approx(0.3) and s._i[1] == pytest.approx(0.0)  # rests at +floor (floor 0: drained)
    for k in range(40):                                                     # one-count flicker either side at rest
        s(np.array([0.0004 if k % 2 else -0.0004, 0.0]), z, z)
    assert s._i[0] == pytest.approx(0.3)                                    # never flipped, never drained


def test_motion_fades_only_the_part_above_the_floor():
    s, z = _floor_law(), np.zeros(2)
    for _ in range(30):
        s(np.array([0.002, 0.002]), z, z)
    s(np.array([0.002, 0.002]), z, np.array([0.5, 0.5]))                    # slipping fast: the fade cuts above the floor
    assert s._i[0] == pytest.approx(0.3) and s._i[1] == pytest.approx(0.0)


def test_reversal_is_integration_through_zero_never_a_jump():
    s, z = _floor_law(), np.zeros(2)
    for _ in range(30):
        s(np.array([0.002, 0.0]), z, z)
    s(np.zeros(2), z, z)
    hist = []
    for _ in range(60):                                                     # the error stays beyond the deadband the other way
        s(np.array([-0.002, 0.0]), z, z); hist.append(s._i[0])
    hist = np.array(hist)
    step = 0.5 / 0.1 * 0.01                                                 # i_max / i_time x dt: the integration rate per tick
    assert np.all(np.abs(np.diff(np.r_[0.3, hist])) <= step + 1e-9)         # continuous: no jump
    assert hist[-1] == pytest.approx(-0.5)                                  # through zero to the other bound
    s(np.zeros(2), z, z)
    assert s._i[0] == pytest.approx(-0.3)                                   # and rests at -floor


def test_shrink_and_fade_never_change_the_sign():
    """Random errors and speeds, but no integration (|e| within one count): whatever the shrink and the fade do, the
    integral's sign never changes and its magnitude never drops below the floor once above it."""
    rng = np.random.default_rng(0)
    s, z = _floor_law(), np.zeros(2)
    for _ in range(30):
        s(np.array([0.002, -0.002]), z, z)
    sign0 = np.sign(s._i)
    for _ in range(500):
        e = rng.uniform(-0.0004, 0.0004, 2)                                 # inside one count: no integration
        s(e, z, rng.uniform(0, 0.5, 2))
        assert np.all(np.sign(s._i[0]) == sign0[0]) and abs(s._i[0]) >= 0.3 - 1e-12


def test_integral_caps():
    base = {"torque": [0.6, 0.6], "i_max": [0.4, 0.4], "i_floor": [0.3, 0.3]}
    assert Stiction.from_config(base, 2).public()["i_floor"] == [0.3, 0.3]
    for bad in ({**base, "i_max": [0.7, 0.4]},                              # above the boost's cap (below static friction)
                {**base, "torque": [3.0, 3.0], "i_max": [2.0, 2.0]},          # above I_HARD_MAX
                {**base, "i_floor": [0.5, 0.3]},                            # floor above the bound
                {"torque": [0.6, 0.6], "i_floor": [0.3, 0.3]}):             # floor without an integral
        with pytest.raises(ValueError):
            Stiction.from_config(bad, 2)
