"""Pose solver: finds the rigid pose of the fiducial model from unlabeled 2D detections in 2+ views.

Default pipeline (`solve_pose`), no ground truth anywhere:
  1. Rough position: triangulate the median detection of each view.
  2. Coarse rotation search: n_rot rotations spread uniformly over all orientations; each gets the
     translation that puts the model centroid at that position, then a robust translation correction
     (median offset from projected balls to their nearest detections, per view).
  3. Score every candidate with the best-3 cost; keep the n_keep best that are >= 25 deg apart.
  4. CMA-ES on the best-3 cost from each kept start; keep the lowest cost.
  5. Gated refinement: match each ball to its nearest detection if closer than gate_px (each detection
     used once), then least squares on all matched balls.
  6. Quality flag: fewer than min_per_view matched balls per view -> flagged; retry with a denser search.
Optional `view_pair_check`: re-solve with each pair of views and report how much the answers disagree.
"""
import itertools
import time
from dataclasses import dataclass, field

import cma
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .costs import distance_matrix, make_cost_best_k
from .geometry import (CAD_FIDUCIALS_MM, apply_T, pose_to_T, project_model, rodrigues,
                       rotation_angle_deg, triangulate)
from .metrics import rms, target_grid, tre_per_point

# CMA-ES search scale: one unit of z = 15 deg of rotation per axis or 5 mm of translation per axis.
STEP = np.r_[[np.deg2rad(15.0)] * 3, [5.0] * 3]


def _as_rng(seed):
    return seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)


def _clean(Y_list):
    return [np.asarray(Y, float).reshape(-1, 2) for Y in Y_list]


# ----------------------------------------------------------------------------- building blocks
def cmaes_minimize(cost, P_list, Y_list, model, p0, sigma0=1.0, popsize=100, maxiter=500, seed=None):
    """Minimise cost(p0 + STEP * z) over z with CMA-ES.  Returns (best pose, best cost, evaluations)."""
    p0 = np.asarray(p0, float)
    opts = {"maxiter": maxiter, "popsize": popsize, "verbose": -9, "verb_disp": 0, "verb_log": 0}
    if seed is not None:
        opts["seed"] = int(seed)
    es = cma.CMAEvolutionStrategy(np.zeros(6), sigma0, opts)
    best_z, best_f = np.zeros(6), cost(p0, P_list, Y_list, model)
    while not es.stop():
        Z = es.ask()
        F = [cost(p0 + np.asarray(z) * STEP, P_list, Y_list, model) for z in Z]
        es.tell(Z, F)
        i = int(np.argmin(F))
        if F[i] < best_f:
            best_f, best_z = F[i], np.array(Z[i])
    return p0 + best_z * STEP, float(best_f), int(es.countevals)


def match_balls(p, P_list, Y_list, model, gate_px=5.0):
    """Ball-detection pairs at pose p: each ball takes its nearest detection if closer than gate_px,
    best-matching balls first, each detection used at most once.  Returns [(view, ball, detection), ...]."""
    pairs = []
    for k, (P, Y) in enumerate(zip(P_list, Y_list)):
        if not len(Y):
            continue
        D = distance_matrix(p, P, Y, model)
        used = set()
        for i in np.argsort(D.min(1)):
            j = int(np.argmin(D[i]))
            if D[i, j] < gate_px and j not in used:
                used.add(j)
                pairs.append((k, int(i), j))
    return pairs


def refine_gated(P_list, Y_list, model, p, gate_px=5.0):
    """Fix the matches at pose p (match_balls), then least squares on every matched ball:
        p_hat = argmin_p  sum_{(k,i,j)}  || u_ki(p) - y_kj ||^2
    Needs >= 4 pairs (8 equations for 6 unknowns); otherwise p is returned unchanged."""
    model = np.asarray(model, float)
    pairs = match_balls(p, P_list, Y_list, model, gate_px)
    if len(pairs) < 4:
        return np.asarray(p, float), pairs

    def residuals(q):
        return np.concatenate([project_model(q, P_list[k], model[i:i + 1])[0] - Y_list[k][j] for k, i, j in pairs])

    q = least_squares(residuals, np.asarray(p, float), x_scale=np.r_[[0.01] * 3, [1.0] * 3]).x
    return q, match_balls(q, P_list, Y_list, model, gate_px)


def robust_translation(p, P_list, Y_list, model, iters=2):
    """Keep the rotation of p and correct its translation robustly.
    Per view: median 2D offset from each projected ball to its nearest detection.
    Then the 3D shift dt solving  J_k dt = median offset_k  (all views stacked, least squares), where
    J_k = (P_k[:2,:3] - u_k P_k[2,:3]) / w_k is the projection Jacobian at the model centroid."""
    p = np.array(p, float)
    model = np.asarray(model, float)
    for _ in range(iters):
        T = pose_to_T(p)
        c = apply_T(T, model.mean(0)[None])[0]
        A, b = [], []
        for P, Y in zip(P_list, Y_list):
            if not len(Y):
                continue
            uv = project_model(p, P, model)
            near = Y[np.argmin(np.linalg.norm(uv[:, None] - Y[None], axis=2), axis=1)]
            off = np.median(near - uv, axis=0)
            h = P @ np.r_[c, 1.0]
            u = h[:2] / h[2]
            A.append((P[:2, :3] - u[:, None] * P[2, :3]) / h[2])
            b.append(off)
        p[3:] += np.linalg.lstsq(np.vstack(A), np.concatenate(b), rcond=None)[0]
    return p


def coarse_starts(P_list, Y_list, model, rng, n_rot=2000, n_keep=5, min_sep_deg=25.0, k_best=3):
    """Ground-truth-free starting poses (steps 1-3 of the pipeline)."""
    model = np.asarray(model, float)
    cost = make_cost_best_k(k_best)
    seen = [(P, Y) for P, Y in zip(P_list, Y_list) if len(Y)]
    if len(seen) < 2:
        raise ValueError("need detections in at least two views")
    c = triangulate([P for P, _ in seen], [np.median(Y, 0) for _, Y in seen])
    xbar = model.mean(0)
    rvs = Rotation.random(n_rot, random_state=int(rng.integers(1, 2**31 - 1))).as_rotvec()
    cands = [robust_translation(np.r_[rv, c - rodrigues(rv) @ xbar], P_list, Y_list, model) for rv in rvs]
    f = np.array([cost(p, P_list, Y_list, model) for p in cands])
    keep = []
    for i in np.argsort(f):
        Ri = rodrigues(cands[i][:3])
        if all(rotation_angle_deg(Ri @ rodrigues(cands[j][:3]).T) > min_sep_deg for j in keep):
            keep.append(i)
        if len(keep) == n_keep:
            break
    return [cands[i] for i in keep], n_rot


# ----------------------------------------------------------------------------- results
@dataclass
class PoseResult:
    pose: np.ndarray                 # (rx, ry, rz [rad], tx, ty, tz [mm]); X_world = R X_model + t
    T: np.ndarray                    # 4x4 model -> world
    cost_px: float                   # best-3 cost of the CMA-ES answer (before refinement)
    rms_reprojection_px: float       # RMS (per coordinate) over matched balls, after refinement
    matches: list                    # [(view, ball, detection)] within the gate
    n_matched: int
    n_required: int
    flag: bool                       # True = do not trust this answer
    flag_reason: str
    attempts: int
    evals: int
    seconds: float
    per_view_matched: list = field(default_factory=list)
    pair_check: dict = None

    def to_dict(self):
        d = {k: getattr(self, k) for k in ("cost_px", "rms_reprojection_px", "n_matched", "n_required", "flag",
                                           "flag_reason", "attempts", "evals", "seconds", "per_view_matched")}
        d["pose_rotvec_rad"] = self.pose[:3].tolist()
        d["pose_translation_mm"] = self.pose[3:].tolist()
        d["rotation_matrix"] = self.T[:3, :3].tolist()
        d["T_model_to_world"] = self.T.tolist()
        d["matches_view_ball_detection"] = [list(m) for m in self.matches]
        d["pair_check"] = self.pair_check
        return d


def _reprojection_rms(p, P_list, Y_list, model, matches):
    if not matches:
        return float("nan")
    r = [project_model(p, P_list[k], model[i:i + 1])[0] - Y_list[k][j] for k, i, j in matches]
    return float(np.sqrt(np.mean(np.square(r))))


def _solve_once(P_list, Y_list, model, rng, n_rot, n_keep, popsize, maxiter, k_best, gate_px):
    starts, n = coarse_starts(P_list, Y_list, model, rng, n_rot, n_keep, k_best=k_best)
    cost = make_cost_best_k(k_best)
    best = None
    for p0 in starts:
        p, f, e = cmaes_minimize(cost, P_list, Y_list, model, p0, popsize=popsize, maxiter=maxiter,
                                 seed=rng.integers(1, 2**31 - 1))
        n += e
        if best is None or f < best[1]:
            best = (p, f)
    p, matches = refine_gated(P_list, Y_list, model, best[0], gate_px)
    return p, best[1], matches, n


# ----------------------------------------------------------------------------- main entry points
def solve_pose(P_list, Y_list, model=CAD_FIDUCIALS_MM, seed=0, n_rot=2000, n_keep=5, popsize=60, maxiter=300,
               k_best=3, gate_px=5.0, min_per_view=3, retries=2, pair_check=False, pair_threshold_mm=2.0):
    """Register the fiducial model to unlabeled 2D detections in two or more views.  No ground truth used.

    P_list  : list of 3x4 projection matrices (world mm -> pixels), one per view
    Y_list  : list of (M_k x 2) arrays of detected ball centres (pixels), any order, may miss balls or
              contain false detections
    model   : (N x 3) fiducial positions in the robot/CAD frame (mm); default = MicroMate CAD
    seed    : int or numpy Generator (results are reproducible for a fixed seed)
    Returns a PoseResult.  result.flag == True means the answer should not be trusted.
    """
    t0 = time.perf_counter()
    rng = _as_rng(seed)
    P_list = [np.asarray(P, float) for P in P_list]
    Y_list = _clean(Y_list)
    model = np.asarray(model, float)
    if len(P_list) != len(Y_list):
        raise ValueError("need one detection list per view")
    if len(P_list) < 2:
        raise ValueError("need at least two views")
    if sum(len(Y) for Y in Y_list) < 4:
        raise ValueError("need at least 4 detections in total")
    n_views = sum(1 for Y in Y_list if len(Y))
    need = min_per_view * n_views
    best, evals = None, 0
    for a in range(retries + 1):
        p, f, matches, e = _solve_once(P_list, Y_list, model, rng, n_rot * 2 ** a, n_keep + 3 * a,
                                       popsize, maxiter, k_best, gate_px)
        evals += e
        if best is None or len(matches) > len(best[2]):
            best = (p, f, matches)
        if len(matches) >= need:
            break
    p, f, matches = best
    per_view = [sum(1 for k, _, _ in matches if k == v) for v in range(len(P_list))]
    flag = len(matches) < need
    res = PoseResult(pose=p, T=pose_to_T(p), cost_px=f,
                     rms_reprojection_px=_reprojection_rms(p, P_list, Y_list, model, matches),
                     matches=matches, n_matched=len(matches), n_required=need, flag=flag,
                     flag_reason=(f"only {len(matches)} balls matched within {gate_px:g} px (need {need})"
                                  if flag else ""),
                     attempts=a + 1, evals=evals, seconds=0.0, per_view_matched=per_view)
    if pair_check and len(P_list) >= 3:
        res.pair_check = view_pair_check(P_list, Y_list, res, model, seed=rng, threshold_mm=pair_threshold_mm,
                                         k_best=k_best, gate_px=gate_px)
        if res.pair_check["flag"] and not res.flag:
            res.flag = True
            res.flag_reason = (f"view pairs disagree by {res.pair_check['disagreement_mm']:.2f} mm "
                               f"(threshold {pair_threshold_mm:g} mm)")
    res.seconds = time.perf_counter() - t0
    return res


def view_pair_check(P_list, Y_list, result, model=CAD_FIDUCIALS_MM, seed=0, threshold_mm=2.0, targets=None,
                    k_best=3, gate_px=5.0, popsize=60, maxiter=300):
    """Ground-truth-free consistency check (needs >= 3 views).
    Re-solve with every pair of views (best-k CMA-ES from the full answer, then gated refinement) and report
        s = max over pairs a<b of  RMS_x || T_a x - T_b x ||
    over a 300 mm grid of targets centred on the estimated robot position.  Flag if s > threshold_mm."""
    rng = _as_rng(seed)
    model = np.asarray(model, float)
    P_list = [np.asarray(P, float) for P in P_list]
    Y_list = _clean(Y_list)
    if targets is None:
        targets = target_grid(center_mm=apply_T(result.T, model.mean(0)[None])[0])
    cost = make_cost_best_k(k_best)
    poses = {}
    for a, b in itertools.combinations(range(len(P_list)), 2):
        Pp, Yp = [P_list[a], P_list[b]], [Y_list[a], Y_list[b]]
        p, _, _ = cmaes_minimize(cost, Pp, Yp, model, result.pose, popsize=popsize, maxiter=maxiter,
                                 seed=rng.integers(1, 2**31 - 1))
        p, _ = refine_gated(Pp, Yp, model, p, gate_px)
        poses[(a, b)] = p
    Ts = {k: pose_to_T(v) for k, v in poses.items()}
    keys = list(Ts)
    s = max(rms(tre_per_point(Ts[i], Ts[j], targets)) for i, j in itertools.combinations(keys, 2)) if len(keys) > 1 else 0.0
    to_full = {f"{a}-{b}": rms(tre_per_point(Ts[(a, b)], result.T, targets)) for a, b in keys}
    return {"disagreement_mm": float(s), "threshold_mm": float(threshold_mm), "flag": bool(s > threshold_mm),
            "pair_vs_full_mm": to_full}


def solve_from_start(P_list, Y_list, p0, model=CAD_FIDUCIALS_MM, seed=0, k_best=3, gate_px=5.0, popsize=100,
                     maxiter=500):
    """Best-k CMA-ES + gated refinement from a given start (used by experiments that isolate the cost)."""
    rng = _as_rng(seed)
    P_list = [np.asarray(P, float) for P in P_list]
    Y_list = _clean(Y_list)
    model = np.asarray(model, float)
    p, f, _ = cmaes_minimize(make_cost_best_k(k_best), P_list, Y_list, model, p0, popsize=popsize, maxiter=maxiter,
                             seed=rng.integers(1, 2**31 - 1))
    return refine_gated(P_list, Y_list, model, p, gate_px)
