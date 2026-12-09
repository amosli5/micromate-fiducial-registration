"""Simulation: random poses, simulated detections, and synthetic X-ray images.

Nothing here is used by the solver.  It exists to test the solver where the true pose is known.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation

from .geometry import BALL_DIAMETER_MM, CAD_FIDUCIALS_MM, apply_T, pose_to_T, project

# Fiducials as placed in all earlier experiments: the CAD points moved by the fixed offset used in the
# original repo's final notebook (rotation vector (pi/30, pi/18, pi/60) rad, translation (0.5, 1, 2) mm).
# Using it keeps results comparable with the Oct-Nov experiments.  Real data should use CAD_FIDUCIALS_MM.
SIM_MODEL = apply_T(pose_to_T(np.r_[np.pi / 30, np.pi / 18, np.pi / 60, 0.5, 1.0, 2.0]), CAD_FIDUCIALS_MM)


def random_pose(rng, rot_deg=20.0, trans_mm=15.0, full_rotation=False):
    """Rotation of exactly rot_deg about a uniformly random axis (or uniform over all orientations if
    full_rotation), plus a translation of exactly trans_mm in a uniformly random direction."""
    if full_rotation:
        rv = Rotation.random(random_state=int(rng.integers(1, 2**31 - 1))).as_rotvec()
    else:
        a = rng.normal(size=3)
        rv = a / np.linalg.norm(a) * np.radians(rot_deg)
    d = rng.normal(size=3)
    return np.r_[rv, d / np.linalg.norm(d) * trans_mm]


def simulate_detections(P_list, p_true, rng, model=SIM_MODEL, noise_px=0.5, drop=0, extra=0, same_missing=False,
                        clutter_margin_px=40.0):
    """Project the model at p_true, add Gaussian noise (sigma noise_px per coordinate), delete `drop` balls
    per view (random per view, or the same balls in every view), add `extra` false points uniformly in the
    cluster's bounding box + margin, and shuffle.  Returns a list of (M_k x 2) arrays."""
    model = np.asarray(model, float)
    X = apply_T(pose_to_T(p_true), model)
    fixed = rng.choice(len(model), drop, replace=False) if (same_missing and drop) else None
    out = []
    for P in P_list:
        uv = project(P, X) + rng.normal(scale=noise_px, size=(len(model), 2))
        keep = np.arange(len(model))
        if drop:
            gone = fixed if fixed is not None else rng.choice(len(model), drop, replace=False)
            keep = np.setdiff1d(keep, gone)
        u = uv[keep]
        if extra:
            lo, hi = uv.min(0) - clutter_margin_px, uv.max(0) + clutter_margin_px
            u = np.vstack([u, rng.uniform(lo, hi, size=(extra, 2))])
        out.append(u[rng.permutation(len(u))])
    return out


# ----------------------------------------------------------------------------- synthetic X-ray images
MU_GLASS = 0.044   # 1/mm, borosilicate glass near 70 keV (assumed)
MU_BONE = 0.04     # 1/mm, bone-like tube (assumed)
MU_BODY = 0.02     # 1/mm, water-equivalent body (assumed)


def render_view(uv, r_px, rng, n=976, I0=1e4, n_bones=2, body_mm=200.0, blur_px=1.0,
                diameter_mm=BALL_DIAMETER_MM, mm_per_px_object=0.2):
    """Synthetic projection in line-integral units:
        A(u) = A_body(u) + A_bone(u) + mu_glass * sum_i l_i(u)        (l_i = chord through ball i, mm)
        I(u) ~ Poisson(I0 exp(-A(u))),   image = -ln(I / I0)
    Body: 200 mm water with smooth +-15% thickness variation.  Bones: hollow tubes (inner radius 0.7 x outer)
    at random angles passing within 120 px of the ball cluster.  This model is NOT validated."""
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    A = MU_BODY * body_mm * (1 + 0.15 * ndi.gaussian_filter(rng.normal(size=(n, n)), 80) / 0.004)
    ctr = np.asarray(uv).mean(0)
    for _ in range(n_bones):
        th, off, rad = rng.uniform(0, np.pi), rng.uniform(-120, 120), rng.uniform(40, 70)
        d = (xx - ctr[0]) * np.sin(th) - (yy - ctr[1]) * np.cos(th) - off
        A += MU_BONE * mm_per_px_object * 2 * (np.sqrt(np.clip(rad ** 2 - d ** 2, 0, None))
                                               - np.sqrt(np.clip((0.7 * rad) ** 2 - d ** 2, 0, None)))
    for (cx, cy), r in zip(uv, r_px):
        chord_px = 2 * np.sqrt(np.clip(r ** 2 - (xx - cx) ** 2 - (yy - cy) ** 2, 0, None))
        A += MU_GLASS * chord_px * diameter_mm / (2 * r)       # chord in mm: 10 mm at the ball centre
    A = ndi.gaussian_filter(A, blur_px)
    counts = rng.poisson(I0 * np.exp(-A)).astype(float)
    return -np.log(np.clip(counts, 1, None) / I0)
