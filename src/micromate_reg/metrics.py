"""Error metrics.  TRE needs a ground-truth pose, so it is only available in simulation or with a reference."""
import numpy as np

from .geometry import apply_T, pose_to_T, rotation_angle_deg

# The original repo's target grid: 10 x 10 x 10 points filling the CT volume (416 x 424 x 416 voxels of
# 0.718 mm, i.e. about 299 x 304 x 299 mm), centred on the world origin.
_EXTENT_MM = np.array([416, 424, 416]) * 0.718


def target_grid(center_mm=(0.0, 0.0, 0.0), extent_mm=_EXTENT_MM, n=10):
    axes = [np.linspace(-e / 2, e / 2, n) for e in extent_mm]
    g = np.stack(np.meshgrid(*axes, indexing="xy"), -1).reshape(-1, 3)
    return g + np.asarray(center_mm, float)


DEFAULT_GRID = target_grid()


def tre_per_point(T_est, T_true, targets=DEFAULT_GRID):
    """|| T_est x - T_true x || for every target x (mm)."""
    return np.linalg.norm(apply_T(T_est, targets) - apply_T(T_true, targets), axis=1)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def rms_tre(p_est, p_true, targets=DEFAULT_GRID):
    """RMS target registration error over the targets (mm).  Success in this project: < 2 mm."""
    return rms(tre_per_point(pose_to_T(p_est), pose_to_T(p_true), targets))


def rotation_error_deg(p_est, p_true):
    """Angle of R_est R_true^T (degrees)."""
    Ra, Rb = pose_to_T(p_est)[:3, :3], pose_to_T(p_true)[:3, :3]
    return rotation_angle_deg(Ra @ Rb.T)


def translation_error_mm(p_est, p_true, model):
    """TRE at the model centroid (mm): the position error with little rotation mixed in."""
    c = np.asarray(model, float).mean(0)[None]
    return float(tre_per_point(pose_to_T(p_est), pose_to_T(p_true), c)[0])
