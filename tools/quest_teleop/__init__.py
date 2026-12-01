"""The Quest teleop client (README.md)."""
import os as _os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # single-threaded BLAS: robot_utils/__init__.py
    _os.environ.setdefault(_k, "1")
