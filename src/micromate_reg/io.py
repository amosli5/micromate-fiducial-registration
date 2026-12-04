"""Case files (JSON) in and result files (JSON) out.

Case format:
{
  "model_mm": [[x, y, z], ...],          # optional; default = CAD fiducials (5 balls)
  "views": [
    {"name": "view_120",
     "P": [[...4 numbers...], [...], [...]],   # 3x4 projection matrix, pixels <- mm (any scale)
     "detections_px": [[u, v], ...]},          # unordered 2-D ball centres, may be missing / extra
    ...
  ]
}
Pixel convention: u = column, v = row, origin at the image's top-left pixel centre, as in the
projection matrices.  The pose found maps model coordinates into the frame the P matrices use.
"""
import json

import numpy as np

from .geometry import CAD_FIDUCIALS_MM


def load_case(path):
    with open(path) as f:
        d = json.load(f)
    model = np.asarray(d.get("model_mm", CAD_FIDUCIALS_MM), float)
    if model.ndim != 2 or model.shape[1] != 3 or len(model) < 4:
        raise ValueError("model_mm must be N x 3 with N >= 4")
    P_list, Y_list, names = [], [], []
    for i, v in enumerate(d["views"]):
        P = np.asarray(v["P"], float)
        if P.shape != (3, 4):
            raise ValueError(f"view {i}: P must be 3 x 4")
        Y = np.asarray(v.get("detections_px", []), float).reshape(-1, 2)
        P_list.append(P)
        Y_list.append(Y)
        names.append(v.get("name", f"view_{i}"))
    return {"model": model, "P_list": P_list, "Y_list": Y_list, "names": names, "truth": d.get("truth")}


def save_case(path, P_list, Y_list, model=None, names=None, truth=None):
    d = {}
    if model is not None:
        d["model_mm"] = np.asarray(model).tolist()
    d["views"] = [{"name": (names[i] if names else f"view_{i}"), "P": np.asarray(P).tolist(),
                   "detections_px": np.asarray(Y).tolist()} for i, (P, Y) in enumerate(zip(P_list, Y_list))]
    if truth is not None:
        d["truth"] = truth
    with open(path, "w") as f:
        json.dump(d, f, indent=1)


def save_result(path, result, extra=None):
    d = result.to_dict()
    if extra:
        d.update(extra)
    with open(path, "w") as f:
        json.dump(d, f, indent=1)
