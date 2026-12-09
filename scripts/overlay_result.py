"""Sanity check on real data: draw the detections and the projected balls of a registration result.

    python scripts/overlay_result.py case.json result.json -o overlay.png [--images v0.png v1.png v2.png]

Circles = balls projected with the solved pose (radius from the geometry), x = detections, filled dot = a matched
detection. If the circles sit on the balls in the images, the P matrices, pixel convention and frames are consistent.
Images can be any format matplotlib reads (png, tif) or .npy arrays.
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from micromate_reg import ball_radius_px, load_case, project
from micromate_reg.geometry import apply_T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("result")
    ap.add_argument("-o", "--out", default="overlay.png")
    ap.add_argument("--images", nargs="*", default=[])
    a = ap.parse_args()
    case = load_case(a.case)
    res = json.load(open(a.result))
    T = np.array(res["T_model_to_world"])
    X = apply_T(T, case["model"])
    matched = {(k, j) for k, _, j in res["matches_view_ball_detection"]}
    n = len(case["P_list"])
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5), squeeze=False)
    for k, (P, Y, ax) in enumerate(zip(case["P_list"], case["Y_list"], axes[0])):
        uv, r = project(P, X), ball_radius_px(P, X)
        if k < len(a.images):
            img = np.load(a.images[k]) if a.images[k].endswith(".npy") else plt.imread(a.images[k])
            ax.imshow(img, cmap="gray")
        for (u, v), rr in zip(uv, r):
            ax.add_patch(plt.Circle((u, v), rr, fill=False, color="gold", lw=1.5))
        for i, (u, v) in enumerate(uv):
            ax.text(u + r[i], v - r[i], str(i + 1), color="gold", fontsize=9)
        if len(Y):
            m = np.array([(k, j) in matched for j in range(len(Y))])
            ax.scatter(Y[~m, 0], Y[~m, 1], marker="x", color="tomato", s=40, label="unmatched detection")
            ax.scatter(Y[m, 0], Y[m, 1], marker="o", color="deepskyblue", s=14, label="matched detection")
        lo, hi = uv.min(0) - 80, uv.max(0) + 80
        if k >= len(a.images):
            ax.set_xlim(lo[0], hi[0]); ax.set_ylim(hi[1], lo[1]); ax.set_aspect("equal")
        ax.set_title(f"{case['names'][k]}: {res['per_view_matched'][k]} matched")
        ax.legend(loc="lower left", fontsize=8)
    fig.suptitle(f"flag={res['flag']} {res['flag_reason']}  reprojection {res['rms_reprojection_px']:.2f} px")
    fig.savefig(a.out, dpi=130, bbox_inches="tight")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
