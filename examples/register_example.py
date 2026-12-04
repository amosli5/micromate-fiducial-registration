"""Python API example: load a case, register, print the result, compare with the stored truth."""
import os
import numpy as np
from micromate_reg import load_case, rms_tre, solve_pose

case = load_case(os.path.join(os.path.dirname(os.path.abspath(__file__)), "example_case.json"))
res = solve_pose(case["P_list"], case["Y_list"], case["model"], seed=0, pair_check=True)

print("flag:", res.flag, res.flag_reason)
print("matched", res.n_matched, "of", sum(len(y) for y in case["Y_list"]), "detections; per view",
      res.per_view_matched)
print("reprojection RMS %.2f px, view-pair disagreement %.2f mm, %.1f s"
      % (res.rms_reprojection_px, res.pair_check["disagreement_mm"], res.seconds))
print("T (model -> world):\n", np.round(res.T, 4))
if case["truth"]:
    print("true RMS TRE: %.3f mm" % rms_tre(res.pose, np.array(case["truth"]["pose"])))
