"""E  default pipeline (solve_pose: clutter-tolerant start + retry) with NO ground truth -> w3_free_init_v2.csv
Usage: python run_free2.py <out_dir> <part 0|1>"""
import os, sys, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, mm
OUT, PART = sys.argv[1], int(sys.argv[2])
conds = [("3 views, all 5", mm.REAL3, {}), ("3 views, 2 px noise", mm.REAL3, dict(noise_px=2.0)),
         ("3 views, 1 missing", mm.REAL3, dict(drop=1)), ("3 views, 1 missing + 1 false", mm.REAL3, dict(drop=1, extra=1)),
         ("3 views, 2 missing", mm.REAL3, dict(drop=2)), ("3 views, 2 missing + 2 false", mm.REAL3, dict(drop=2, extra=2)),
         ("2 views, all 5", (120, 180), {}), ("2 views, 1 missing", (120, 180), dict(drop=1))]
rows = []
for ci, (cn, ang, ck) in enumerate(conds):
    if ci % 2 != PART: continue
    rng = np.random.default_rng(6161); P = mm.views(ang); t = time.time()
    for i in range(20):
        pg = mm.random_pose(rng, full_rotation=True); Y = mm.observe(P, mm.T_of(pg), rng, **ck)
        t0 = time.time(); p, info = mm.solve_pose(P, Y, rng)
        rows.append(dict(order=ci, condition=cn, trial=i, rms_tre=mm.rms_tre(p, pg), rot_err=mm.rot_err_deg(p, pg), n_matched=info["n_matched"],
                         expected=info["expected"], flag=info["flag"], attempts=info["attempts"], evals=info["evals"], seconds=time.time() - t0))
    print(f"E {cn:30s} {time.time() - t:5.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"w3_free_init_v2_part{PART}.csv"), index=False)   # merge the two parts into w3_free_init_v2.csv
print("DONE", flush=True)
parts = [os.path.join(OUT, f"w3_free_init_v2_part{k}.csv") for k in (0, 1)]
if all(os.path.exists(f) for f in parts):          # both halves done -> one file
    pd.concat([pd.read_csv(f) for f in parts]).sort_values(["order", "trial"]).to_csv(os.path.join(OUT, "w3_free_init_v2.csv"), index=False)
