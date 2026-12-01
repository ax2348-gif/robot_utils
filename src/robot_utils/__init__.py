"""robot_utils: shared code for the robot. Currently empty; it exists so that installing it
pulls in the whole robot environment (see the dependencies in pyproject.toml)."""

import os as _os

# Single-threaded BLAS in every robot_utils process (set before numpy loads; an explicit setting wins). numpy's
# OpenBLAS otherwise runs even tiny matrix operations on a pool of worker threads that busy-wait: with the arms' and the
# WBC's real-time control loops holding cores, those normal-priority workers get preempted and the caller waits on
# them (quest_teleop stalled 250-380 ms every few seconds on the two-arm OpenArm robot, 2026-12-01). Our matrices are
# small: one thread is faster anyway.
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_k, "1")

__version__ = "0.1.0"
