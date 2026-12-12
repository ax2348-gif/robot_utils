"""Rest postures of redundant arms: what the elbow is pulled toward in the arm's null space, by the IK teleop
(ik_wbc, ``elbow_mode`` anvil) and by the arm node's Cartesian planner alike (the agents' moves), so both bend the
elbow the same way."""
import numpy as np

# Anvil's OpenArm v2 rest posture (their shipped OpenArm v2 bimanual workcell, ik rest_pose_deg; read 2026-12-03)
ANVIL_REST = {"left": np.radians([0, -10, 0, 90, 0, 0, 0]), "right": np.radians([0, 10, 0, 90, 0, 0, 0])}
REST_GAIN = 0.02            # Anvil: share of the way to rest per 2 ms step (their 500 Hz loop)
REST_LOOP_HZ = 500.0
POSTURE_DEADBAND = 1e-6     # rad per 2 ms step: no posture step below this (Anvil, measured)
FLOOR_MPS = 0.09            # m/s: every joint origin moves at most this fast from the posture step (Anvil)


def rest_for(side, dof: int):
    """The rest posture of an arm (None: no null space to pull in, or no rest known for it)."""
    r = ANVIL_REST.get(side or "")
    return None if dof <= 6 or r is None or len(r) != dof else r.copy()


def matched_gain(dt: float) -> float:
    """REST_GAIN at another step period, keeping Anvil's time constant."""
    return 1.0 - (1.0 - REST_GAIN) ** (REST_LOOP_HZ * dt)
