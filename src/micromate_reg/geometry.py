"""Geometry: fiducial model, rigid poses, pinhole projection, triangulation, simulated C-arm views.

Conventions
-----------
* A pose is a 6-vector p = (r, t): r is a Rodrigues rotation vector in radians, t a translation in mm.
  It maps model (robot / CAD) coordinates to world coordinates:  X_world = R(r) @ X_model + t.
* A view is a 3x4 projection matrix P (any overall scale or sign) mapping homogeneous world mm to pixels:
  [u*w, v*w, w]^T = P @ [X, Y, Z, 1]^T.   u = column, v = row, pixel centres at integer coordinates.
"""
import numpy as np
from scipy.linalg import rq
from scipy.spatial.transform import Rotation

# 5 glass balls of the MicroMate end effector, robot (CAD) frame, mm.  Source: cmaes_package/io.py of the
# original GitLab repo.  NB: CAD order differs from the Slicer markup order (CAD #1 = F-2, CAD #2 = F-1).
CAD_FIDUCIALS_MM = np.array([[-7.0, 45.0, 9.4],
                             [-1.5, 32.0, -21.1],
                             [-12.5, 19.0, 0.0],
                             [4.0, 8.2, 11.6],
                             [9.5, -1.5, -13.1]])
BALL_DIAMETER_MM = 10.0


# ----------------------------------------------------------------------------- rotations and poses
def rodrigues(r):
    """Rotation matrix from a rotation vector (axis * angle, radians)."""
    r = np.asarray(r, float).ravel()
    th = np.linalg.norm(r)
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def rotvec(R):
    """Rotation vector from a rotation matrix."""
    return Rotation.from_matrix(np.asarray(R, float)).as_rotvec()


def pose_to_T(p):
    """4x4 homogeneous transform from a pose vector (r, t)."""
    p = np.asarray(p, float).ravel()
    T = np.eye(4)
    T[:3, :3] = rodrigues(p[:3])
    T[:3, 3] = p[3:]
    return T


def T_to_pose(T):
    T = np.asarray(T, float)
    return np.r_[rotvec(T[:3, :3]), T[:3, 3]]


def apply_T(T, pts):
    pts = np.atleast_2d(np.asarray(pts, float))
    return pts @ T[:3, :3].T + T[:3, 3]


def rotation_angle_deg(R):
    """Angle of a rotation matrix, degrees."""
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))


# ----------------------------------------------------------------------------- projection
def project(P, X):
    """Project world points X (N x 3, mm) with a 3x4 matrix P -> N x 2 pixels."""
    X = np.atleast_2d(np.asarray(X, float))
    h = np.c_[X, np.ones(len(X))] @ np.asarray(P, float).T
    return h[:, :2] / h[:, 2:3]


def project_model(p, P, model):
    """Project the model points after moving them by pose p."""
    return project(P, apply_T(pose_to_T(p), model))


def camera_center(P):
    """X-ray source position (world mm): the null vector of P."""
    P = np.asarray(P, float)
    return -np.linalg.solve(P[:, :3], P[:, 3])


def intrinsics(P):
    """Upper-triangular K (K[2,2] = 1) and rotation R with P[:, :3] = s * K @ R (RQ decomposition)."""
    K, R = rq(np.asarray(P, float)[:, :3])
    S = np.diag(np.sign(np.diag(K)))          # make the diagonal of K positive
    K, R = K @ S, S @ R
    return K / K[2, 2], R


def focal_px(P):
    """Focal length in pixels (source-to-detector distance / pixel size)."""
    K, _ = intrinsics(P)
    return float(np.sqrt(abs(K[0, 0] * K[1, 1])))


def ball_radius_px(P, X, diameter_mm=BALL_DIAMETER_MM):
    """Projected radius (px) of balls centred at world points X: f * R / sqrt(d^2 - R^2)."""
    X = np.atleast_2d(np.asarray(X, float))
    d = np.linalg.norm(X - camera_center(P), axis=1)
    R = diameter_mm / 2
    return focal_px(P) * R / np.sqrt(np.maximum(d ** 2 - R ** 2, 1e-9))


def triangulate(P_list, uv_list):
    """Linear least-squares 3D point from one 2D point per view (direct linear triangulation).
    Each view adds two rows:  (u P3 - P1) . X~ = 0  and  (v P3 - P2) . X~ = 0."""
    A = []
    for P, (u, v) in zip(P_list, uv_list):
        P = np.asarray(P, float)
        A += [u * P[2] - P[0], v * P[2] - P[1]]
    A = np.asarray(A)
    return np.linalg.lstsq(A[:, :3], -A[:, 3], rcond=None)[0]


# ----------------------------------------------------------------------------- simulated C-arm views
SAD_MM, SDD_MM, PIXEL_MM, N_PIXELS = 600.0, 1200.0, 0.4, 976      # assumed geometry (not the real scanner's)


def orbit_view(angle_deg, sad_mm=SAD_MM, sdd_mm=SDD_MM, pixel_mm=PIXEL_MM, n_pixels=N_PIXELS):
    """Pinhole view on a circle of radius sad_mm in the x-z plane (rotation about y), aimed at the origin.
    Focal length = sdd_mm / pixel_mm, principal point at the image centre."""
    f, c = sdd_mm / pixel_mm, n_pixels / 2
    K = np.array([[f, 0, c], [0, f, c], [0, 0, 1.0]])
    t = np.radians(angle_deg)
    C = sad_mm * np.array([np.sin(t), 0.0, np.cos(t)])
    z = -C / np.linalg.norm(C)
    x = np.cross([0.0, 1.0, 0.0], z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return K @ np.c_[R, -R @ C]


def orbit_views(angles_deg, **kw):
    return [orbit_view(a, **kw) for a in angles_deg]
