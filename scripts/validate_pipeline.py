"""Validation of the packaged pipeline (simulation only; nothing here uses real data).

  python scripts/validate_pipeline.py points  --n 15 --out results/validate_points.csv
      Simulated detections (true centres + noise, missing balls, false points) -> solve_pose(pair_check=True).
  python scripts/validate_pipeline.py images  --n 20 --out results/validate_images.csv
      End to end: synthetic X-ray images -> detector -> solve_pose(pair_check=True).

Every case uses a full random orientation (uniform over SO(3)) and a 15 mm offset, 3 views at 120/180/240 deg.
The solver never sees the true pose; it is used only to score the answer (RMS TRE over the 10x10x10 grid).
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

from micromate_reg import orbit_views, solve_pose
from micromate_reg.detector import detect, score_detections
from micromate_reg.geometry import apply_T, ball_radius_px, pose_to_T, project
from micromate_reg.metrics import rms_tre, rotation_error_deg
from micromate_reg.simulate import SIM_MODEL, random_pose, render_view, simulate_detections

VIEWS = [120.0, 180.0, 240.0]
POINT_CONDITIONS = [  # name, noise px, missing per view, false per view
    ("noise 0.5", 0.5, 0, 0), ("noise 1", 1.0, 0, 0), ("noise 2", 2.0, 0, 0),
    ("1 missing", 0.5, 1, 0), ("2 missing", 0.5, 2, 0),
    ("1 missing + 1 false", 0.5, 1, 1), ("2 missing + 2 false", 0.5, 2, 2),
]
IMAGE_CONDITIONS = [("clean background", 0), ("2 bones", 2)]


def _row(res, p_true):
    return {"rms_tre_mm": rms_tre(res.pose, p_true), "rot_err_deg": rotation_error_deg(res.pose, p_true),
            "flag": int(res.flag), "flag_reason": res.flag_reason, "n_matched": res.n_matched,
            "reproj_px": res.rms_reprojection_px,
            "pair_disagreement_mm": res.pair_check["disagreement_mm"] if res.pair_check else np.nan,
            "attempts": res.attempts, "seconds": res.seconds}


def run_points(n, seed0, writer):
    P_list = orbit_views(VIEWS)
    for ci, (name, noise, drop, extra) in enumerate(POINT_CONDITIONS):
        for t in range(n):
            rng = np.random.default_rng(1000 * ci + t + seed0)
            p = random_pose(rng, full_rotation=True)
            Y = simulate_detections(P_list, p, rng, noise_px=noise, drop=drop, extra=extra)
            res = solve_pose(P_list, Y, SIM_MODEL, seed=rng, pair_check=True)
            writer({"condition": name, "trial": t, **_row(res, p)})


def run_images(n, seed0, writer):
    P_list = orbit_views(VIEWS)
    for ci, (name, bones) in enumerate(IMAGE_CONDITIONS):
        for t in range(n):
            rng = np.random.default_rng(5000 + 1000 * ci + t + seed0)
            p = random_pose(rng, full_rotation=True)
            X = apply_T(pose_to_T(p), SIM_MODEL)
            Y, rec, fp, err = [], [], [], []
            for P in P_list:
                uv = project(P, X)
                img = render_view(uv, ball_radius_px(P, X), rng, I0=1e4, n_bones=bones)
                # expected radius from geometry only (robot assumed near the isocentre), no truth used
                d, _ = detect(img, ball_radius_px(P, np.zeros((1, 3)))[0])
                r, f, e = score_detections(d, uv)
                Y.append(d), rec.append(r), fp.append(f), err.extend(e)
            if sum(len(y) for y in Y) < 4 or sum(1 for y in Y if len(y)) < 2:
                writer({"condition": name, "trial": t, "rms_tre_mm": np.nan, "flag": 1,
                        "flag_reason": "too few detections", "recall": np.mean(rec), "false_per_view": np.mean(fp)})
                continue
            res = solve_pose(P_list, Y, SIM_MODEL, seed=rng, pair_check=True)
            writer({"condition": name, "trial": t, **_row(res, p), "recall": np.mean(rec),
                    "false_per_view": np.mean(fp), "det_err_px": float(np.mean(err)) if err else np.nan})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["points", "images"])
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    cols = ["condition", "trial", "rms_tre_mm", "rot_err_deg", "flag", "flag_reason", "n_matched", "reproj_px",
            "pair_disagreement_mm", "attempts", "seconds", "recall", "false_per_view", "det_err_px"]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()

        def writer(row):
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in row.items()})
            f.flush()
            print(row["condition"], row["trial"], f"{row.get('rms_tre_mm', np.nan):.3f}", row.get("flag"),
                  file=sys.stderr, flush=True)

        t0 = time.time()
        (run_points if a.mode == "points" else run_images)(a.n, a.seed, writer)
        print(f"done in {time.time() - t0:.0f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
