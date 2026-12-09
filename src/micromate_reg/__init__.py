"""micromate_reg: register the MicroMate robot from unlabeled fiducial detections in 2+ X-ray views.

    from micromate_reg import solve_pose, load_case
    case = load_case("examples/example_case.json")
    res = solve_pose(case["P_list"], case["Y_list"], case["model"], pair_check=True)
    print(res.T, res.flag, res.flag_reason)
"""
from .geometry import (BALL_DIAMETER_MM, CAD_FIDUCIALS_MM, ball_radius_px, orbit_view, orbit_views,
                       pose_to_T, project, project_model, triangulate)
from .io import load_case, save_case, save_result
from .metrics import rms_tre, rotation_error_deg, target_grid
from .solver import PoseResult, solve_from_start, solve_pose, view_pair_check

__version__ = "0.3.0"
__all__ = ["solve_pose", "view_pair_check", "solve_from_start", "PoseResult", "load_case", "save_case",
           "save_result", "CAD_FIDUCIALS_MM", "BALL_DIAMETER_MM", "orbit_view", "orbit_views", "project",
           "project_model", "pose_to_T", "triangulate", "ball_radius_px", "rms_tre", "rotation_error_deg",
           "target_grid"]
