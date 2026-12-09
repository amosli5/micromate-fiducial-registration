"""
mm.py -- self-contained MicroMate registration simulation (no dependency on the GitLab repo).

Re-implements the small pieces previously imported from cmaes_package (fiducials, Rodrigues transform,
orbit cameras, random pose, Stage 1) and adds this week's new parts:
  * capped-error cost with an annealed cap          (cost_capped, solve_capped)
  * gated least-squares refinement on fixed matches (refine_gated)
  * a starting guess that uses no ground truth      (init_free, solve_free)
"""
import numpy as np, cma
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

# ----------------------------------------------------------------------------- geometry
CAD = np.array([[-7.0, 45.0, 9.4], [-1.5, 32.0, -21.1], [-12.5, 19.0, 0.0], [4.0, 8.2, 11.6], [9.5, -1.5, -13.1]])
SAD, SDD, PIX, NPX = 600.0, 1200.0, 0.4, 976            # assumed C-arm geometry
BALL_R_MM = 5.0


def rodrigues(r):
    r = np.asarray(r, float).ravel(); th = np.linalg.norm(r)
    if th < 1e-12:
        return np.eye(3)
    k = r / th; Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def T_of(p):
    T = np.eye(4); T[:3, :3] = rodrigues(p[:3]); T[:3, 3] = np.asarray(p[3:], float).ravel(); return T


def apply_T(T, pts): return (T[:3, :3] @ pts.T).T + T[:3, 3]


XYZ = apply_T(T_of(np.r_[np.pi / 30, np.pi / 18, np.pi / 60, 0.5, 1.0, 2.0]), CAD)   # same fixed offset as before
K = np.array([[SDD / PIX, 0, NPX / 2], [0, SDD / PIX, NPX / 2], [0, 0, 1.0]])


def view_matrix(angle_deg, radius=SAD):
    """Pinhole camera on a circle in the x-z plane (rotation about y), looking at the origin."""
    t = np.radians(angle_deg); C = radius * np.array([np.sin(t), 0.0, np.cos(t)])
    z = -C / np.linalg.norm(C); x = np.cross([0.0, 1.0, 0.0], z); x /= np.linalg.norm(x); y = np.cross(z, x)
    R = np.stack([x, y, z]); return K @ np.c_[R, -R @ C]


def views(angles): return [view_matrix(a) for a in angles]


REAL3 = (120, 180, 240)
P3 = views(REAL3)


def camera_centre(P): return -np.linalg.solve(P[:, :3], P[:, 3])


def project_all(T, P, xyz):
    X = np.c_[xyz, np.ones(len(xyz))] @ T.T @ P.T
    return X[:, :2] / X[:, 2:3]


def ball_radii_px(T, P, xyz=XYZ):
    return BALL_R_MM * SDD / np.linalg.norm(apply_T(T, xyz) - camera_centre(P), axis=1) / PIX


# ----------------------------------------------------------------------------- poses, detections, metrics
def random_pose(rng, rot_deg=20.0, trans_mm=15.0, full_rotation=False):
    """Rotation of exactly rot_deg about a random axis (or uniform on SO(3)), shift of exactly trans_mm."""
    if full_rotation:
        rv = Rotation.random(random_state=int(rng.integers(1, 2**31 - 1))).as_rotvec()
    else:
        a = rng.normal(size=3); rv = a / np.linalg.norm(a) * np.radians(rot_deg)
    d = rng.normal(size=3); tv = d / np.linalg.norm(d) * trans_mm
    return np.r_[rv, tv]


def observe(P_list, T, rng, noise_px=0.5, drop=0, extra=0, same_missing=False):
    out = []
    fixed = rng.choice(len(XYZ), drop, replace=False) if (same_missing and drop) else None
    for P in P_list:
        uv = project_all(T, P, XYZ) + rng.normal(scale=noise_px, size=(len(XYZ), 2))
        keep = np.arange(len(XYZ))
        if drop:
            keep = np.setdiff1d(keep, fixed if fixed is not None else rng.choice(len(XYZ), drop, replace=False))
        u = uv[keep]
        if extra:
            lo, hi = uv.min(0) - 40, uv.max(0) + 40
            u = np.vstack([u, rng.uniform(lo, hi, size=(extra, 2))])
        out.append(u[rng.permutation(len(u))])
    return out


_L = np.array([416, 424, 416]) * 0.718
GRID = np.stack(np.meshgrid(*[np.linspace(-l / 2, l / 2, 10) for l in _L], indexing="xy"), -1).reshape(-1, 3)
def tre_per_point(Te, Tg, pts=GRID): return np.linalg.norm(apply_T(Te, pts) - apply_T(Tg, pts), axis=1)
def rms(x): return float(np.sqrt(np.mean(np.square(x))))
def rms_tre(p_est, p_gt): return rms(tre_per_point(T_of(p_est), T_of(p_gt)))
def rot_err_deg(p_est, p_gt):
    Rr = rodrigues(p_est[:3]) @ rodrigues(p_gt[:3]).T
    return float(np.degrees(np.arccos(np.clip((np.trace(Rr) - 1) / 2, -1, 1))))


# ----------------------------------------------------------------------------- costs (RMS per coordinate, px)
def dist_matrix(p, P, Y, xyz=XYZ):
    uv = project_all(T_of(p), P, xyz)
    return np.linalg.norm(uv[:, None, :] - np.asarray(Y)[None, :, :], axis=2)      # (balls, detections)


def _rms(d2_list):
    d2 = np.concatenate(d2_list) if d2_list else np.array([1e18])
    return float(np.sqrt(d2.sum() / (2 * len(d2))))


def cost_repo(p, P_list, Y_list):
    return _rms([dist_matrix(p, P, Y).min(1) ** 2 for P, Y in zip(P_list, Y_list) if len(Y)])


def make_cost_best(k):
    def cost(p, P_list, Y_list):
        out = []
        for P, Y in zip(P_list, Y_list):
            if len(Y):
                out.append(np.sort(dist_matrix(p, P, Y).min(1))[:min(k, len(Y))] ** 2)
        return _rms(out)
    return cost


def make_cost_capped(tau):
    """Every ball -> nearest detection, but no ball can contribute more than tau px.
    A ball further than tau from every detection is treated as 'not detected' at a fixed price."""
    def cost(p, P_list, Y_list):
        return _rms([np.minimum(dist_matrix(p, P, Y).min(1), tau) ** 2 for P, Y in zip(P_list, Y_list) if len(Y)])
    return cost


STEP = np.r_[[np.deg2rad(15.0)] * 3, [5.0] * 3]


def solve_cmaes(cost, P_list, Y_list, p0, sigma0=1.0, popsize=100, maxiter=500, seed=None):
    p0 = np.asarray(p0, float)
    opts = {"maxiter": maxiter, "popsize": popsize, "verbose": -9, "verb_disp": 0, "verb_log": 0}
    if seed is not None: opts["seed"] = seed
    es = cma.CMAEvolutionStrategy(np.zeros(6), sigma0, opts)
    best_z, best_f = np.zeros(6), cost(p0, P_list, Y_list)
    while not es.stop():
        Z = es.ask(); F = [cost(p0 + z * STEP, P_list, Y_list) for z in Z]; es.tell(Z, F)
        i = int(np.argmin(F))
        if F[i] < best_f: best_f, best_z = F[i], np.array(Z[i])
    return p0 + best_z * STEP, best_f, int(es.countevals)


def solve_capped(P_list, Y_list, p0, taus=(40.0, 12.0, 4.0), sigmas=(1.0, 0.3, 0.1), seed=None):
    """Capped cost with the cap tightened in stages, each stage starting from the previous answer."""
    p, n = np.asarray(p0, float), 0
    for j, (tau, s) in enumerate(zip(taus, sigmas)):
        p, f, e = solve_cmaes(make_cost_capped(tau), P_list, Y_list, p, sigma0=s, maxiter=500 if j == 0 else 150,
                              seed=None if seed is None else seed + j)
        n += e
    return p, f, n


def refine_gated(P_list, Y_list, p, gate_px=5.0):
    """Fix the matches at pose p (ball -> nearest detection, one-to-one, within gate_px),
    then least-squares on every matched ball. Uses all good balls, ignores the rest."""
    pairs = []
    for k, (P, Y) in enumerate(zip(P_list, Y_list)):
        if not len(Y): continue
        D = dist_matrix(p, P, Y); used = set()
        for i in np.argsort(D.min(1)):
            j = int(np.argmin(D[i]))
            if D[i, j] < gate_px and j not in used:
                used.add(j); pairs.append((k, int(i), j))
    if len(pairs) < 4:
        return np.asarray(p, float), len(pairs)
    def res(q):
        T = T_of(q); out = []
        for k, i, j in pairs:
            out.append(project_all(T, P_list[k], XYZ[i:i + 1])[0] - Y_list[k][j])
        return np.concatenate(out)
    return least_squares(res, np.asarray(p, float), x_scale=np.r_[[0.01] * 3, [1.0] * 3]).x, len(pairs)


# ----------------------------------------------------------------------------- starting guesses
def stage1_from_truth(rng, p_gt, P_list, Y_list, disp_deg=10.0, seed=None):
    """As in the repo: true rotation + uniform error per component; translation by centroid alignment (CMA-ES)."""
    r0 = np.asarray(p_gt[:3]) + np.radians(rng.uniform(-disp_deg, disp_deg, 3))
    R0 = rodrigues(r0); xb = XYZ.mean(0); ybar = [np.mean(Y, 0) for Y in Y_list]
    def f(t):
        X = np.r_[R0 @ xb + t, 1.0]; s = 0.0
        for P, yb in zip(P_list, ybar):
            h = P @ X; s += np.sum((h[:2] / h[2] - yb) ** 2)
        return s
    opts = {"maxiter": 200, "popsize": 50, "verbose": -9, "verb_disp": 0, "verb_log": 0}
    if seed is not None: opts["seed"] = seed
    es = cma.CMAEvolutionStrategy(np.zeros(3), 1.0, opts)
    while not es.stop():
        Z = es.ask(); es.tell(Z, [f(10.0 * np.array(z)) for z in Z])
    return np.r_[r0, 10.0 * np.array(es.result.xbest)]


def triangulate(P_list, uv_list):
    """Linear least-squares 3D point from one 2D point per view."""
    A = []
    for P, (u, v) in zip(P_list, uv_list):
        A += [u * P[2] - P[0], v * P[2] - P[1]]
    A = np.array(A); return np.linalg.lstsq(A[:, :3], -A[:, 3], rcond=None)[0]


def init_free(P_list, Y_list, rng, n_rot=3000, n_keep=3, min_sep_deg=25.0, cost=None):
    """Starting guesses with NO ground truth.
    1. Triangulate the mean detection of each view -> approximate 3D position of the ball cluster.
    2. Try n_rot rotations spread over all orientations; for each, place the CAD centroid at that position.
    3. Score every candidate with a tolerant cost (best 3 per view) and keep the best few distinct ones."""
    cost = cost or make_cost_best(3)
    c = triangulate(P_list, [np.mean(Y, 0) for Y in Y_list]); xb = XYZ.mean(0)
    rvs = Rotation.random(n_rot, random_state=int(rng.integers(1, 2**31 - 1))).as_rotvec()
    cands = [np.r_[rv, c - rodrigues(rv) @ xb] for rv in rvs]
    f = np.array([cost(p, P_list, Y_list) for p in cands]); keep = []
    for i in np.argsort(f):
        if all(rot_err_deg(cands[i], cands[j]) > min_sep_deg for j in keep):
            keep.append(i)
        if len(keep) == n_keep: break
    return [cands[i] for i in keep], n_rot


def solve_free(P_list, Y_list, rng, n_rot=3000, n_keep=3):
    """Ground-truth-free pipeline: coarse rotation search -> best-3 CMA-ES from each kept start ->
    pick the lowest cost -> gated refinement on all well-matched balls."""
    starts, n = init_free(P_list, Y_list, rng, n_rot, n_keep); best = None; c3 = make_cost_best(3)
    for p0 in starts:
        p, f, e = solve_cmaes(c3, P_list, Y_list, p0, maxiter=300, seed=int(rng.integers(1, 2**31 - 1))); n += e
        if best is None or f < best[1]: best = (p, f)
    p, n_in = refine_gated(P_list, Y_list, best[0])
    return p, best[1], n, n_in


# ----------------------------------------------------------------------------- v2 start: robust to false / missing points
def shift_translation(p, P_list, Y_list, iters=2):
    """Keep the rotation of p, re-estimate its translation robustly.
    Per view: median 2D offset from each projected ball to its nearest detection (median ignores a few bad matches).
    Then the 3D shift that best explains those per-view offsets (linearised projection, least squares)."""
    p = np.array(p, float)
    for _ in range(iters):
        T = T_of(p); c = apply_T(T, XYZ.mean(0)[None])[0]; A, b = [], []
        for P, Y in zip(P_list, Y_list):
            if not len(Y): continue
            uv = project_all(T, P, XYZ); Y = np.asarray(Y)
            near = Y[np.argmin(np.linalg.norm(uv[:, None] - Y[None], axis=2), axis=1)]
            off = np.median(near - uv, axis=0)
            h = P @ np.r_[c, 1.0]; u = h[:2] / h[2]
            A.append((P[:2, :3] - u[:, None] * P[2, :3]) / h[2]); b.append(off)
        p[3:] += np.linalg.lstsq(np.vstack(A), np.concatenate(b), rcond=None)[0]
    return p


def init_free_v2(P_list, Y_list, rng, n_rot=2000, n_keep=5, min_sep_deg=25.0):
    """Like init_free, but each rotation gets its own robust translation before it is scored,
    so a centroid pulled off by missing or false points no longer spoils the ranking."""
    cost = make_cost_best(3)
    c = triangulate(P_list, [np.median(Y, 0) for Y in Y_list]); xb = XYZ.mean(0)
    rvs = Rotation.random(n_rot, random_state=int(rng.integers(1, 2**31 - 1))).as_rotvec()
    cands = [shift_translation(np.r_[rv, c - rodrigues(rv) @ xb], P_list, Y_list) for rv in rvs]
    f = np.array([cost(p, P_list, Y_list) for p in cands]); keep = []
    for i in np.argsort(f):
        if all(rot_err_deg(cands[i], cands[j]) > min_sep_deg for j in keep): keep.append(i)
        if len(keep) == n_keep: break
    return [cands[i] for i in keep], n_rot * 3


def solve_pose(P_list, Y_list, rng, n_rot=2000, n_keep=5, popsize=60, min_per_view=3, retries=2):
    """DEFAULT PIPELINE (no ground truth anywhere). Runs _solve_once; if the answer is flagged
    (fewer than min_per_view matched balls per view on average), searches again with twice as many rotations
    and more kept starts, up to `retries` times, and returns the attempt that matched the most balls."""
    tot, best = 0, None
    for a in range(retries + 1):
        p, info = _solve_once(P_list, Y_list, rng, n_rot * 2 ** a, n_keep + 3 * a, popsize, min_per_view)
        tot += info["evals"]
        if best is None or info["n_matched"] > best[1]["n_matched"]: best = (p, info)
        if not info["flag"]: break
    best[1].update(evals=tot, attempts=a + 1); return best


def _solve_once(P_list, Y_list, rng, n_rot, n_keep, popsize, min_per_view):
    """One pass: coarse rotation search with robust translation -> best-3 CMA-ES from each kept start -> lowest cost wins
    -> gated least-squares refinement on all well-matched balls.
    Returns pose, info. info['flag'] is True when too few balls matched to trust the answer."""
    starts, n = init_free_v2(P_list, Y_list, rng, n_rot, n_keep); best = None; c3 = make_cost_best(3)
    for p0 in starts:
        p, f, e = solve_cmaes(c3, P_list, Y_list, p0, popsize=popsize, maxiter=300, seed=int(rng.integers(1, 2**31 - 1))); n += e
        if best is None or f < best[1]: best = (p, f)
    p, n_in = refine_gated(P_list, Y_list, best[0])
    need = min_per_view * sum(1 for Y in Y_list if len(Y))
    return p, dict(cost=best[1], evals=n, n_matched=n_in, expected=need, flag=n_in < need, starts=starts)
