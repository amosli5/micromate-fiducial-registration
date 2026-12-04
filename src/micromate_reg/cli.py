"""Command line:
    micromate-reg register CASE.json [-o result.json] [--pair-check] [--seed N]
    micromate-reg simulate OUT.json [--views 120 180 240] [--drop 1] [--extra 1] [--noise 0.5] [--seed N]
"""
import argparse
import json
import sys

import numpy as np

from .geometry import orbit_views, pose_to_T
from .io import load_case, save_case, save_result
from .metrics import rms_tre, rotation_error_deg
from .simulate import SIM_MODEL, random_pose, simulate_detections
from .solver import solve_pose


def _register(a):
    case = load_case(a.case)
    res = solve_pose(case["P_list"], case["Y_list"], case["model"], seed=a.seed, pair_check=a.pair_check)
    extra = {"case": a.case}
    if case["truth"] is not None:                       # simulated case: report the true error too
        p_true = np.asarray(case["truth"]["pose"], float)
        extra["truth_rms_tre_mm"] = rms_tre(res.pose, p_true)
        extra["truth_rotation_error_deg"] = rotation_error_deg(res.pose, p_true)
    if a.output:
        save_result(a.output, res, extra)
    print(f"flag: {res.flag}  {res.flag_reason}")
    print(f"matched balls: {res.n_matched} (need {res.n_required}), per view {res.per_view_matched}")
    print(f"reprojection RMS: {res.rms_reprojection_px:.3f} px, time {res.seconds:.1f} s")
    if res.pair_check:
        print(f"view-pair disagreement: {res.pair_check['disagreement_mm']:.3f} mm")
    if "truth_rms_tre_mm" in extra:
        print(f"[truth] RMS TRE {extra['truth_rms_tre_mm']:.3f} mm, rotation error "
              f"{extra['truth_rotation_error_deg']:.3f} deg")
    print("T (model -> world):")
    print(np.array2string(res.T, precision=4, suppress_small=True))
    return 1 if res.flag else 0


def _simulate(a):
    rng = np.random.default_rng(a.seed)
    P_list = orbit_views(a.views)
    p = random_pose(rng, full_rotation=a.full_rotation)
    Y = simulate_detections(P_list, p, rng, model=SIM_MODEL, noise_px=a.noise, drop=a.drop, extra=a.extra)
    save_case(a.out, P_list, Y, model=SIM_MODEL, names=[f"view_{v:g}" for v in a.views],
              truth={"pose": p.tolist(), "T": pose_to_T(p).tolist(), "noise_px": a.noise, "drop": a.drop,
                     "extra": a.extra, "seed": a.seed})
    print(f"wrote {a.out}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="micromate-reg")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register", help="solve the pose for a case file")
    r.add_argument("case")
    r.add_argument("-o", "--output")
    r.add_argument("--pair-check", action="store_true", help="also run the view-pair consistency check (3+ views)")
    r.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("simulate", help="write a simulated case file with its true pose")
    s.add_argument("out")
    s.add_argument("--views", type=float, nargs="+", default=[120.0, 180.0, 240.0])
    s.add_argument("--noise", type=float, default=0.5)
    s.add_argument("--drop", type=int, default=0)
    s.add_argument("--extra", type=int, default=0)
    s.add_argument("--full-rotation", action="store_true")
    s.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    return _register(a) if a.cmd == "register" else _simulate(a)


if __name__ == "__main__":
    sys.exit(main())
