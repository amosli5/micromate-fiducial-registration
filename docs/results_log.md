# Results log (simulation only)

RMS TRE over a 10 × 10 × 10 grid filling the CT volume (≈ 300 mm cube). Success = RMS TRE < 2 mm.
Three views at 120°/180°/240° unless stated. Detection noise 0.5 px per coordinate unless stated.

## Dec 3, 2026: packaged pipeline (`scripts/validate_pipeline.py`)

Exactly the code in `src/micromate_reg`: `solve_pose(..., pair_check=True)`, any orientation (uniform over
SO(3)) plus a 15 mm offset, no ground truth given to the solver. Raw rows: `results/validate_points.csv`,
`results/validate_images.csv`.

**Simulated point detections, 15 poses each**

| Condition | < 2 mm | median TRE (mm) | flagged | bad and not flagged | good but flagged |
|---|---|---|---|---|---|
| 0.5 px | 15/15 | 0.37 | 0 | 0 | 0 |
| 1 px | 15/15 | 0.92 | 5 | 0 | 5 |
| 2 px | 6/15 | 2.11 | 14 | 1 | 6 |
| 1 missing | 15/15 | 0.52 | 0 | 0 | 0 |
| 2 missing | 15/15 | 0.47 | 0 | 0 | 0 |
| 1 missing + 1 false | 15/15 | 0.47 | 0 | 0 | 0 |
| 2 missing + 2 false | 15/15 | 0.58 | 0 | 0 | 0 |

**Synthetic images → detector → solver, 20 poses each (I0 = 1e4)**

| Background | recall | false blobs / view | centre error (px, median) | < 2 mm | median TRE (mm) | bad and not flagged | good but flagged |
|---|---|---|---|---|---|---|---|
| clean | 0.89 | 0.02 | 0.28 | 18/20 | 0.36 | 0 | 3 |
| 2 bone tubes | 0.70 | 2.98 | 2.67 | 8/20 | 2.77 | 0 | 8 |

Across all 145 cases one bad answer was not flagged (3.47 mm, 2 px noise, pair disagreement 1.85 mm).
Median run time 7.6 s with the pair check, slowest 34 s (retries). With bone tubes the limit is the
detector's centre error (bone edges inside the fit window), not missing or false blobs.

## Nov 16, 2026 (`experiments/nov16_robust_cost_and_gt_free_start`)

- **Costs, start near truth (true rotation ± 10° per axis), 15 poses**: best 4 fails with 2 missing + 1 or
  2 false (median 38.9 / 23.6 mm, 0/15). Best 3 + gated refinement: 15/15 in every condition, medians
  0.40–0.91 mm.
- **Ground-truth-free start (v2), 20 poses**: 20/20 in every 0.5 px condition (3 views, up to 2 missing +
  2 false; 2 views, up to 1 missing); 11/20 at 2 px with none flagged by the match count.
- **Two views, start near truth, 15 poses**: all 5 visible: 100% at 0.5 px; 73–93% at 1 px; 0–20% at
  2 px. Three views: 100 / 100 / 53%.
- **View-pair check, 90 cases**: caught 23 of 24 failures, flagged 10 of 66 good answers.

## Nov 6, 2026 (`experiments/nov06_detector_and_costs`)

First classical detector on synthetic images: ~93% recall and 0.1–0.5 px on a clean background; 65–72%
recall with 2.5–4.5 false hits per view when bone tubes cross the balls. All-balls squared cost fails
with missing balls (the minimum moves off the true pose).
