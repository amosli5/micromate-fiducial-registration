import numpy as np
import pytest

from micromate_reg.geometry import (CAD_FIDUCIALS_MM, T_to_pose, apply_T, ball_radius_px, camera_center, focal_px,
                                    intrinsics, orbit_view, orbit_views, pose_to_T, project, rodrigues,
                                    rotation_angle_deg, rotvec, triangulate)


def test_rodrigues_is_rotation_and_inverts():
    rng = np.random.default_rng(0)
    for _ in range(20):
        r = rng.normal(size=3)
        r *= rng.uniform(0.01, 3.0) / np.linalg.norm(r)
        R = rodrigues(r)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(R), 1.0)
        assert np.allclose(rotvec(R), r, atol=1e-9)
        assert np.isclose(rotation_angle_deg(R), np.degrees(np.linalg.norm(r)))


def test_rodrigues_small_angle():
    assert np.allclose(rodrigues(np.zeros(3)), np.eye(3))
    assert np.allclose(rodrigues(np.r_[1e-12, 0, 0]), np.eye(3))


def test_pose_round_trip():
    p = np.r_[0.3, -0.2, 0.5, 4.0, -7.0, 12.0]
    assert np.allclose(T_to_pose(pose_to_T(p)), p)
    X = CAD_FIDUCIALS_MM
    assert np.allclose(apply_T(pose_to_T(p), X), X @ rodrigues(p[:3]).T + p[3:])


def test_projection_is_scale_invariant_and_geometry_is_right():
    P = orbit_view(180.0)
    assert np.allclose(project(P, np.zeros((1, 3))), [[488.0, 488.0]], atol=1e-6)   # isocentre -> image centre
    assert np.allclose(project(5 * P, CAD_FIDUCIALS_MM), project(P, CAD_FIDUCIALS_MM))
    assert np.isclose(np.linalg.norm(camera_center(P)), 600.0)                        # SAD
    assert np.isclose(focal_px(P), 3000.0)                                            # SDD / pixel
    K, R = intrinsics(P)
    assert np.allclose(R @ R.T, np.eye(3))
    assert np.isclose(K[2, 2], 1.0) and K[0, 0] > 0 and K[1, 1] > 0


def test_magnification_and_ball_radius():
    P = orbit_view(120.0)
    d = np.linalg.norm(project(P, [[0, 10.0, 0]])[0] - project(P, [[0, 0, 0]])[0])
    assert np.isclose(d, 50.0)               # 10 mm at the isocentre: 2x magnification / 0.4 mm px = 50 px
    r = ball_radius_px(P, np.zeros((1, 3)))
    assert np.isclose(r[0], 25.0, atol=0.1)  # 10 mm ball -> ~50 px across


def test_triangulation_exact():
    P_list = orbit_views([120, 180, 240])
    X = np.array([3.0, -8.0, 11.0])
    uv = [project(P, X[None])[0] for P in P_list]
    assert np.allclose(triangulate(P_list, uv), X, atol=1e-8)
    assert np.allclose(triangulate(P_list[:2], uv[:2]), X, atol=1e-8)
