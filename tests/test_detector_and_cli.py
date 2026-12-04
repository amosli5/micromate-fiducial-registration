import json

import numpy as np
import pytest

from micromate_reg import cli, orbit_view
from micromate_reg.detector import detect, score_detections
from micromate_reg.geometry import apply_T, ball_radius_px, pose_to_T, project
from micromate_reg.simulate import SIM_MODEL, random_pose, render_view


def test_detector_finds_balls_on_clean_background():
    rng = np.random.default_rng(0)
    P = orbit_view(180.0)
    while True:                                # a pose where no two balls overlap in this view
        X = apply_T(pose_to_T(random_pose(rng)), SIM_MODEL)
        uv = project(P, X)
        D = np.linalg.norm(uv[:, None] - uv[None], axis=2) + 1e3 * np.eye(5)
        if D.min() > 70:
            break
    img = render_view(uv, ball_radius_px(P, X), rng, I0=1e5, n_bones=0)
    det, scores = detect(img, ball_radius_px(P, np.zeros((1, 3)))[0])
    recall, n_false, err = score_detections(det, uv)
    assert recall == 1.0
    assert n_false <= 1
    assert np.median(err) < 1.0


def test_score_detections():
    truth = np.array([[0.0, 0], [100, 0]])
    r, f, e = score_detections(np.array([[1.0, 0], [500, 500]]), truth)
    assert r == 0.5 and f == 1 and np.allclose(e, [1.0])


@pytest.mark.slow
def test_cli_simulate_and_register(tmp_path, capsys):
    case, out = tmp_path / "case.json", tmp_path / "res.json"
    assert cli.main(["simulate", str(case), "--drop", "1", "--extra", "1", "--seed", "4"]) == 0
    assert cli.main(["register", str(case), "-o", str(out)]) == 0
    r = json.loads(out.read_text())
    assert r["flag"] is False and r["truth_rms_tre_mm"] < 2.0
    assert np.array(r["T_model_to_world"]).shape == (4, 4)
