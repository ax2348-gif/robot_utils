"""Eye-to-hand fitting and single-frame fusion. T_a_b maps b into a.

The likelihood integrates out independent small FK errors at the tag centre.
Its 8x8 covariance retains correlations between corners caused by rigid motion.
Nothing here writes to the description, arm or controller.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field, FiniteFloat, model_validator

from .register import Intrinsics, inv, rigid


def transform(x):
    T = np.array(x, float)
    if (T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1])
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-6)
            or np.linalg.det(T[:3, :3]) < .99999):
        raise ValueError("expected a rigid transform")
    return T


class Fit(BaseModel):
    serial: str = Field(min_length=1)
    intrinsics: dict
    marker: str
    parent: str
    family: str
    id: int
    size_m: FiniteFloat = Field(gt=0)
    camera_arm: list[list[float]]
    nominal_end_tag: list[list[float]]
    end_tag: list[list[float]]
    pixel_sd: FiniteFloat = Field(gt=0)
    translation_sd_m: FiniteFloat = Field(gt=0)
    rotation_sd_rad: FiniteFloat = Field(gt=0)
    validation: dict

    @model_validator(mode="after")
    def check(self):
        transform(self.nominal_end_tag)
        transform(self.camera_arm)
        transform(self.end_tag)
        return self


def square(size):
    return np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], float) * (size/2)


def project(k, T, xyz):
    p = xyz @ T[..., :3, :3].swapaxes(-1, -2) + T[..., None, :3, 3]
    return np.stack(k.project(p), axis=-1).reshape(*T.shape[:-2], 8)


def jacobian(k, T, xyz):
    """Pixel derivatives at the tag centre. Columns are camera-axis translation then rotation."""
    import cv2
    K = np.array([[k.fx, 0., k.cx], [0., k.fy, k.cy], [0., 0., 1.]])
    D = np.asarray(k.dist, float)[[0, 1, 6, 7, 2, 3, 4, 5]]
    _, J = cv2.projectPoints(xyz @ T[:3, :3].T, np.zeros(3), T[:3, 3].copy(), K, D)
    return J[:, [3, 4, 5, 0, 1, 2]]


def covariance(J, sd):
    A, B = J[..., :3], J[..., 3:]
    return (sd[0]**2 * np.eye(8) + sd[1]**2 * (A @ A.swapaxes(-1, -2))
            + sd[2]**2 * (B @ B.swapaxes(-1, -2)))


def update(fit, k, arm_end, corners):
    """Gaussian MAP update in pixels. Re-linearisation always uses the original prior."""
    import cv2
    X, Y = np.array(fit.camera_arm), np.array(fit.end_tag)
    prior = X @ arm_end @ Y
    obj = square(fit.size_m)
    if prior[2, 3] <= fit.size_m or prior[:3, 2] @ prior[:3, 3] >= 0:
        raise ValueError("tag prediction behind camera or facing away")
    J = jacobian(k, prior, obj)
    sd = fit.pixel_sd, fit.translation_sd_m, fit.rotation_sd_rad
    residual = np.asarray(corners).ravel() - project(k, prior, obj)
    nis = float(residual @ np.linalg.solve(covariance(J, sd), residual))
    if not np.isfinite(nis) or nis > 26.125:  # chi-square(8), 99.9%
        raise ValueError(f"inconsistent corners and FK (NIS {nis:.2f})")
    precision = np.diag([sd[1]**-2]*3 + [sd[2]**-2]*3)
    T, x = prior, np.zeros(6)
    for _ in range(5):
        # Small-angle local coordinates about the predicted tag, in camera axes.
        J = jacobian(k, T, obj)
        e = np.asarray(corners).ravel() - project(k, T, obj)
        delta = np.linalg.solve(J.T @ J + sd[0]**2 * precision, J.T @ e - sd[0]**2 * precision @ x)
        x += delta
        T = rigid(cv2.Rodrigues(x[3:])[0] @ prior[:3, :3], prior[:3, 3] + x[:3])
        if np.linalg.norm(delta) < 1e-7:
            break
    return T @ inv(Y), nis


def fit_reports(reports, name, mount_sd=None):
    """One stationary capture per distinct pose. Reserve every fifth capture for validation."""
    import cv2
    from scipy.optimize import least_squares, minimize
    from scipy.spatial.transform import Rotation
    observations = []
    key = None
    for r in reports:
        m = r["markers"].get(name)
        if not m or m["ambiguous"]:
            continue
        arm = m["parent"].removesuffix("/end_link")
        g = r["grippers"].get(arm)
        if not g or g["arm_end"] is None or abs(g["sample_dt_s"]) > .015:
            continue
        info = dict(serial=r["camera_serial"], intrinsics=r["intrinsics"], marker=name,
                    **{n: m[n] for n in ("parent", "family", "id", "size_m")})
        if not info["serial"] or (key is not None and key != info):
            raise ValueError("missing camera serial or mixed cameras, intrinsics or markers")
        key = info
        observations.append((transform(g["arm_end"]), m["corners"], transform(m["pose"]["camera"]),
                             transform(m["end_tag"])))
    if len(observations) < 20:
        raise ValueError("need 20 or more unambiguous, synchronised stationary views")
    A, uv, V, mounts = map(np.asarray, zip(*observations))
    if not np.allclose(mounts, mounts[0]) or not np.isfinite(uv).all():
        raise ValueError("inconsistent mount or non-finite pixels")
    test = np.arange(len(A)) % 5 == 4
    train = ~test
    if len(np.unique(A[train].round(4), axis=0)) < 16:
        raise ValueError("vary the arm pose between captures")
    rotations = Rotation.from_matrix(A[train, :3, :3] @ A[0, :3, :3].T).as_rotvec()
    if np.linalg.svd(rotations, compute_uv=False)[1] < .2:
        raise ValueError("vary wrist orientation about at least two axes")
    k = Intrinsics.from_json(key["intrinsics"])
    obj, Y0 = square(key["size_m"]), mounts[0]
    initial = np.array([v @ inv(Y0) @ inv(a) for a, v in zip(A[train], V[train])])
    X0 = rigid(Rotation.from_matrix(initial[:, :3, :3]).mean().as_matrix(), np.median(initial[:, :3, 3], axis=0))

    def perturb(x):
        return rigid(cv2.Rodrigues(x[3:])[0], x[:3])

    # Default to the specified mount. If tolerances are supplied they constrain its correction.
    if mount_sd is not None:
        scales = np.repeat(np.asarray(mount_sd, float), 3)
        if scales.shape != (6,) or not np.isfinite(scales).all() or min(scales) <= 0:
            raise ValueError("mount tolerances must be positive (metres, radians)")

    def poses(x):
        return X0 @ perturb(x[:6]), Y0 if mount_sd is None else Y0 @ perturb(x[6:])

    def predicted(x):
        X, Y = poses(x)
        return X @ A @ Y

    def errors(x):
        return project(k, predicted(x), obj) - uv.reshape(-1, 8)

    # Robust initialisation, then alternate generalized least squares and variance-component ML.
    def residuals(x, W=None):
        e = errors(x)[train]
        e = e.ravel() if W is None else (W @ e[..., None]).ravel()
        return e if mount_sd is None else np.r_[e, x[6:] / scales]

    sol = least_squares(residuals, np.zeros(6 if mount_sd is None else 12), loss="soft_l1", x_scale="jac")
    sd = np.array([.25, .002, .01])
    for _ in range(4):
        e = errors(sol.x)[train]
        J = np.array([jacobian(k, T, obj) for T in predicted(sol.x)[train]])

        def loss(log_sd):
            S = covariance(J, np.exp(log_sd))
            w = np.linalg.solve(S, e[..., None])[..., 0]
            return float(np.mean(np.linalg.slogdet(S)[1] + (w*e).sum(1)))

        opt = minimize(loss, np.log(sd), method="L-BFGS-B",
                       bounds=np.log([[.04, 4], [1e-5, .03], [1e-5, .15]]))
        if not opt.success:
            raise ValueError("noise model did not converge")
        sd = np.exp(opt.x)
        W = np.linalg.inv(np.linalg.cholesky(covariance(J, sd)))
        sol = least_squares(residuals, sol.x, args=(W,), x_scale="jac")
    if not sol.success or np.linalg.cond(sol.jac) > 1e5 or np.min(predicted(sol.x)[:, 2, 3]) <= 0:
        raise ValueError("unconstrained or invalid eye-to-hand fit")
    X, Y = poses(sol.x)
    E = errors(sol.x)
    def rms(a):
        return float(np.sqrt(np.mean(a.reshape(-1, 4, 2)**2)*2))
    J = np.array([jacobian(k, T, obj) for T in predicted(sol.x)[test]])
    e = E[test]
    nis = (e * np.linalg.solve(covariance(J, sd), e[..., None])[..., 0]).sum(1)
    validation = dict(mount_sd_m_rad=mount_sd, n_train=int(train.sum()), n_test=int(test.sum()), train_rms_px=rms(E[train]),
                      test_rms_px=rms(e), test_mean_nis=float(nis.mean()), rejected=int((nis > 26.125).sum()))
    return Fit(**key, camera_arm=X.tolist(), nominal_end_tag=Y0.tolist(), end_tag=Y.tolist(), pixel_sd=sd[0],
               translation_sd_m=sd[1], rotation_sd_rad=sd[2], validation=validation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("marker")
    parser.add_argument("reports", type=Path, help="JSONL of stationary GET /fiducials reports")
    parser.add_argument("--mount-sd", type=float, nargs=2, metavar=("METRES", "RADIANS"),
                        help="also fit the mount with these Gaussian tolerances (default: fixed)")
    args = parser.parse_args()
    with args.reports.open() as records:
        fit = fit_reports((json.loads(line) for line in records if line.strip()), args.marker, args.mount_sd)
    print(fit.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
