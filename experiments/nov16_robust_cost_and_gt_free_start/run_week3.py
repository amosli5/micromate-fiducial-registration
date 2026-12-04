"""Week-3 experiments. Usage: python run_week3.py <out_dir> <A|B|C|D ...>
A  robust costs under missing + false detections        -> w3_costs.csv
B  starting guess with no ground truth                   -> w3_free_init.csv
C  two-view stress test (angle x visible balls x noise)  -> w3_two_view.csv
D  view-pair check on fresh data, fixed 2 mm threshold   -> w3_pair_check.csv
"""
import os, sys, time, itertools, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import mm

OUT = sys.argv[1]; WHICH = sys.argv[2:]; os.makedirs(OUT, exist_ok=True)
seed_of = lambda rng: int(rng.integers(1, 2**31 - 1))
B3, B4 = mm.make_cost_best(3), mm.make_cost_best(4)


def best3_refined(P, Y, p0, seed):
    p, f, n = mm.solve_cmaes(B3, P, Y, p0, seed=seed); p, n_in = mm.refine_gated(P, Y, p); return p, f, n, n_in


if "A" in WHICH:
    conds = [("all 5 detected", {}), ("1 missing", dict(drop=1)), ("2 missing", dict(drop=2)),
             ("same 2 missing in all views", dict(drop=2, same_missing=True)), ("2 false", dict(extra=2)),
             ("1 missing + 1 false", dict(drop=1, extra=1)), ("2 missing + 1 false", dict(drop=2, extra=1)),
             ("2 missing + 2 false", dict(drop=2, extra=2))]
    rows = []
    for cn, ck in conds:
        rng = np.random.default_rng(4040); t = time.time()
        for i in range(15):
            pg = mm.random_pose(rng); Y = mm.observe(mm.P3, mm.T_of(pg), rng, **ck)
            p0 = mm.stage1_from_truth(rng, pg, mm.P3, Y, seed=seed_of(rng)); s = seed_of(rng)
            res = {"best 4": mm.solve_cmaes(B4, mm.P3, Y, p0, seed=s)[0], "best 3": mm.solve_cmaes(B3, mm.P3, Y, p0, seed=s)[0],
                   "capped error": mm.solve_capped(mm.P3, Y, p0, seed=s)[0], "best 3 + refine": best3_refined(mm.P3, Y, p0, s)[0]}
            for m, p in res.items():
                rows.append(dict(condition=cn, method=m, trial=i, rms_tre=mm.rms_tre(p, pg), rot_err=mm.rot_err_deg(p, pg)))
        print(f"A {cn:30s} {time.time() - t:5.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "w3_costs.csv"), index=False)

if "B" in WHICH:
    conds = [("3 views, all 5", mm.REAL3, {}), ("3 views, 2 px noise", mm.REAL3, dict(noise_px=2.0)),
             ("3 views, 1 missing", mm.REAL3, dict(drop=1)), ("3 views, 1 missing + 1 false", mm.REAL3, dict(drop=1, extra=1)),
             ("3 views, 2 missing", mm.REAL3, dict(drop=2)), ("3 views, 2 missing + 2 false", mm.REAL3, dict(drop=2, extra=2)),
             ("2 views, all 5", (120, 180), {}), ("2 views, 1 missing", (120, 180), dict(drop=1))]
    rows = []
    for cn, ang, ck in conds:
        rng = np.random.default_rng(6060); P = mm.views(ang); t = time.time()
        for i in range(20):
            pg = mm.random_pose(rng, full_rotation=True); Y = mm.observe(P, mm.T_of(pg), rng, **ck)
            starts, _ = mm.init_free(P, Y, rng)
            p, f, n, n_in = mm.solve_free(P, Y, rng)
            rows.append(dict(condition=cn, trial=i, rms_tre=mm.rms_tre(p, pg), rot_err=mm.rot_err_deg(p, pg), final_cost=f,
                             n_matched=n_in, n_detected=sum(len(y) for y in Y), evals=n,
                             best_start_rot_err=min(mm.rot_err_deg(s, pg) for s in starts),
                             first_start_rot_err=mm.rot_err_deg(starts[0], pg)))
        print(f"B {cn:30s} {time.time() - t:5.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "w3_free_init.csv"), index=False)

if "C" in WHICH:
    setups = [("2 views, 30° apart", (120, 150)), ("2 views, 60° apart", (120, 180)), ("2 views, 90° apart", (120, 210)),
              ("3 views, 60° apart", mm.REAL3)]
    rows = []
    for (vn, ang), vis, noise in itertools.product(setups, (5, 3), (0.5, 1.0, 2.0)):
        rng = np.random.default_rng(7070); P = mm.views(ang); t = time.time()
        for i in range(15):
            pg = mm.random_pose(rng); Y = mm.observe(P, mm.T_of(pg), rng, noise_px=noise, drop=5 - vis)
            p0 = mm.stage1_from_truth(rng, pg, P, Y, seed=seed_of(rng))
            p, f, n, n_in = best3_refined(P, Y, p0, seed_of(rng))
            rows.append(dict(views=vn, visible=vis, noise_px=noise, trial=i, rms_tre=mm.rms_tre(p, pg), n_matched=n_in))
        print(f"C {vn} vis={vis} noise={noise} {time.time() - t:4.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "w3_two_view.csv"), index=False)

if "D" in WHICH:
    conds = [("0.5 px", dict(noise_px=.5)), ("1 px", dict(noise_px=1.)), ("2 px", dict(noise_px=2.)), ("4 px", dict(noise_px=4.)),
             ("1 missing, 0.5 px", dict(drop=1)), ("1 missing + 1 false, 0.5 px", dict(drop=1, extra=1))]
    pairs = [(0, 1), (0, 2), (1, 2)]; rows = []
    for cn, ck in conds:
        rng = np.random.default_rng(5151); t = time.time()
        for i in range(15):
            pg = mm.random_pose(rng); Y = mm.observe(mm.P3, mm.T_of(pg), rng, **ck)
            p0 = mm.stage1_from_truth(rng, pg, mm.P3, Y, seed=seed_of(rng))
            p, f, n, n_in = best3_refined(mm.P3, Y, p0, seed_of(rng))
            Tp = [mm.T_of(best3_refined([mm.P3[a], mm.P3[b]], [Y[a], Y[b]], p0, seed_of(rng))[0]) for a, b in pairs]
            spread = max(mm.rms(mm.tre_per_point(Tp[a], Tp[b])) for a, b in itertools.combinations(range(3), 2))
            rows.append(dict(condition=cn, trial=i, tre_3view=mm.rms_tre(p, pg), pair_spread=spread, n_matched=n_in))
        print(f"D {cn:30s} {time.time() - t:5.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "w3_pair_check.csv"), index=False)
print("DONE", WHICH, flush=True)
