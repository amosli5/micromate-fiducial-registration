# Experiments (frozen)

These folders keep the scripts and raw results behind the figures shown in lab meetings. They are kept
for reproducibility, not for reuse; the maintained code is `src/micromate_reg`.

| Folder | What it was | Runs without the GitLab code? |
|---|---|---|
| `nov06_detector_and_costs/` | First robust costs (trimmed / reverse), view-pair consistency, first classical detector, detector + old solver end to end. Ground-truth-seeded start. | No: imports `cmaes_package` from the lab GitLab repo. `detector.py` alone runs. |
| `nov16_robust_cost_and_gt_free_start/` | Best-3 cost, capped cost, gated refinement, ground-truth-free start (v1, v2 with retries), two-view stress test, view-pair check with a fixed 2 mm threshold. | Yes: `mm.py` is self-contained (numpy, scipy, cma, pandas). |

Re-running the Nov 16 set (2 cores, about 2 h):

    cd experiments/nov16_robust_cost_and_gt_free_start
    python run_week3.py results A B C D    # A-D
    python run_free2.py results 0 & python run_free2.py results 1   # E (two halves), merges itself
    python figs_week3.py results
