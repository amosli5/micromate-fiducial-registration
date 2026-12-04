import json

import numpy as np
import pytest

from micromate_reg import load_case, orbit_views, save_case, solve_pose
from micromate_reg.costs import (cost_all_balls, cost_detections_to_balls, make_cost_best_k, make_cost_capped)
from micromate_reg.metrics import rms_tre, rotation_error_deg, target_grid, tre_per_point
from micromate_reg.simulate import SIM_MODEL, random_pose, simulate_detections
from micromate_reg.solver import match_balls, refine_gated, solve_from_start, view_pair_check

VIEWS = orbit_views([120, 180, 240])


def _case(seed, **kw):
    rng = np.random.default_rng(seed)
    p = random_pose(rng)
    return p, simulate_detections(VIEWS, p, rng, **kw)


def test_costs_zero_at_truth_without_noise():
    p, Y = _case(0, noise_px=0.0)
    for c in (cost_all_balls, cost_detections_to_balls, make_cost_best_k(3), make_cost_capped(4.0)):
        assert c(p, VIEWS, Y, SIM_MODEL) < 1e-8


def test_best3_ignores_missing_balls_and_all_balls_does_not():
    p, Y = _case(1, noise_px=0.0, drop=2)
    assert make_cost_best_k(3)(p, VIEWS, Y, SIM_MODEL) < 1e-8
    assert cost_all_balls(p, VIEWS, Y, SIM_MODEL) > 1.0   # the 2 missing balls pay their distance to a neighbour


def test_capped_cost_bounded():
    p, Y = _case(2, noise_px=0.5)
    far = p + np.r_[0, 0, 0, 200, 0, 0]
    assert make_cost_capped(4.0)(far, VIEWS, Y, SIM_MODEL) <= 4.0 + 1e-9


def test_match_balls_one_to_one():
    p, Y = _case(3, noise_px=0.3, extra=2)
    pairs = match_balls(p, VIEWS, Y, SIM_MODEL, gate_px=5)
    assert len(pairs) == 15
    for k in range(3):
        dets = [j for v, _, j in pairs if v == k]
        balls = [i for v, i, _ in pairs if v == k]
        assert len(set(dets)) == len(dets) and len(set(balls)) == len(balls)


def test_refine_exact_on_noise_free_data():
    p, Y = _case(4, noise_px=0.0, drop=1, extra=1)
    q, pairs = refine_gated(VIEWS, Y, SIM_MODEL, p + np.r_[0.01, -0.01, 0.005, 0.5, -0.5, 0.3])
    assert rms_tre(q, p) < 1e-4
    assert len(pairs) == 12


def test_tre_metric():
    p = np.r_[0, 0, 0, 1.0, 2.0, 2.0]
    assert np.isclose(rms_tre(p, np.zeros(6)), 3.0)
    assert np.isclose(rotation_error_deg(np.r_[0, 0, np.radians(10), 0, 0, 0], np.zeros(6)), 10.0)
    assert target_grid().shape == (1000, 3)


def test_solve_from_start_with_missing_and_false():
    p, Y = _case(5, noise_px=0.5, drop=2, extra=2)
    q, pairs = solve_from_start(VIEWS, Y, p + np.r_[0.1, -0.1, 0.1, 5, -5, 3], SIM_MODEL, seed=0)
    assert rms_tre(q, p) < 2.0


def test_input_validation():
    with pytest.raises(ValueError):
        solve_pose(VIEWS[:1], [np.zeros((5, 2))], SIM_MODEL)
    with pytest.raises(ValueError):
        solve_pose(VIEWS, [np.zeros((1, 2))] * 2, SIM_MODEL)


@pytest.mark.slow
@pytest.mark.parametrize("seed,drop,extra", [(10, 0, 0), (11, 1, 1), (12, 2, 2)])
def test_solve_pose_without_ground_truth(seed, drop, extra):
    rng = np.random.default_rng(seed)
    p = random_pose(rng, full_rotation=True)                 # any orientation; solver gets no hint
    Y = simulate_detections(VIEWS, p, rng, noise_px=0.5, drop=drop, extra=extra)
    res = solve_pose(VIEWS, Y, SIM_MODEL, seed=seed)
    assert not res.flag
    assert rms_tre(res.pose, p) < 2.0


@pytest.mark.slow
def test_garbage_input_is_flagged():
    rng = np.random.default_rng(0)
    Y = [rng.uniform(300, 700, size=(5, 2)) for _ in VIEWS]
    res = solve_pose(VIEWS, Y, SIM_MODEL, seed=0, retries=0)
    assert res.flag


@pytest.mark.slow
def test_pair_check_agrees_on_good_case():
    rng = np.random.default_rng(21)
    p = random_pose(rng, full_rotation=True)
    Y = simulate_detections(VIEWS, p, rng, noise_px=0.5)
    res = solve_pose(VIEWS, Y, SIM_MODEL, seed=1)
    pc = view_pair_check(VIEWS, Y, res, SIM_MODEL, seed=1)
    assert pc["disagreement_mm"] < 2.0 and not pc["flag"]


def test_case_round_trip(tmp_path):
    p, Y = _case(6, drop=1)
    f = tmp_path / "case.json"
    save_case(f, VIEWS, Y, model=SIM_MODEL, truth={"pose": p.tolist()})
    c = load_case(f)
    assert np.allclose(c["P_list"][1], VIEWS[1]) and np.allclose(c["Y_list"][2], Y[2])
    assert np.allclose(c["model"], SIM_MODEL) and c["truth"]["pose"] == p.tolist()
    d = json.loads(f.read_text())
    del d["model_mm"]
    f.write_text(json.dumps(d))
    assert load_case(f)["model"].shape == (5, 3)            # defaults to the CAD model
