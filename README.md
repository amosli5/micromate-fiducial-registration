# micromate-fiducial-registration

Registers the MicroMate robot from its five 10 mm glass fiducial balls seen in two or more X-ray views.
The solver needs no labels (which blob is which ball), tolerates missing balls and false detections, and
uses no ground truth or prior pose. It returns the rigid transform from the robot CAD frame into the frame
of the projection matrices, plus a flag that says whether to trust it.

**Status (Dec 2026): tested in simulation only.** The C-arm geometry, pixel size, noise level and X-ray
images are assumptions. No real images or real projection matrices have been run yet.

## Install

```bash
git clone https://github.com/amosli5/micromate-fiducial-registration.git
cd micromate-fiducial-registration
pip install -e ".[dev]"        # numpy, scipy, cma (+ pytest)
pytest -q                      # fast tests; add  -m slow  for the full-pipeline ones
```

## Quick start

```bash
micromate-reg simulate examples/my_case.json --drop 1 --extra 1 --full-rotation   # a simulated case with truth
micromate-reg register examples/example_case.json -o result.json --pair-check
python scripts/overlay_result.py examples/example_case.json result.json -o overlay.png
```

```python
from micromate_reg import load_case, solve_pose
case = load_case("examples/example_case.json")
res = solve_pose(case["P_list"], case["Y_list"], case["model"], pair_check=True)
res.T, res.flag, res.flag_reason, res.n_matched, res.rms_reprojection_px, res.pair_check
```

## Input: a case file (JSON)

```json
{
  "model_mm": [[-7.0, 45.0, 9.4], "..."],
  "views": [
    {"name": "view_120",
     "P": [[p11, p12, p13, p14], [p21, p22, p23, p24], [p31, p32, p33, p34]],
     "detections_px": [[u, v], [u, v], "..."]}
  ]
}
```

- `model_mm` is optional; the default is the CAD fiducials (`micromate_reg.CAD_FIDUCIALS_MM`).
- `P` maps world mm to pixels, `u = (P1·X̃)/(P3·X̃)`, `v = (P2·X̃)/(P3·X̃)`. Any overall scale is fine.
- Detections are unordered, any number per view, in the same pixel grid as `P`
  (u = column, v = row, origin at the top-left pixel centre in the simulated views).
- At least two views and four detections in total. Three views are recommended.
- The output `T_model_to_world` maps CAD coordinates into the frame `P` uses.

## Output: result.json

`T_model_to_world` (4×4), `pose_rotvec_rad`, `pose_translation_mm`, `flag`, `flag_reason`, `n_matched`,
`per_view_matched`, `rms_reprojection_px`, `matches_view_ball_detection`, `pair_check`
(`disagreement_mm`, `threshold_mm`, `flag`), timing. A simulated case also gets `truth_rms_tre_mm`.

## How it works

1. **Detect** (optional, `micromate_reg.detector.detect`): background removal, scale-normalised LoG at the
   expected ball size, robust z-score, sub-pixel projected-sphere fit, physics checks.
2. **Start**: triangulate the median detection of each view; 2000 rotations uniform over SO(3); robust
   translation fix; keep the 5 best (best-3 cost) that are at least 25° apart.
3. **CMA-ES** from each start on the best-3 cost (each view counts only its 3 best-fitting balls).
4. **Gated refinement**: match every ball to a detection within 5 px, then least squares.
5. **Flag** if fewer than 3 balls per view match (after up to 2 denser retries). Optional **view-pair
   check**: re-solve with each pair of views and flag if they disagree by more than 2 mm.

All equations, in plain text: [docs/pipeline.md](docs/pipeline.md). Test results: [docs/results_log.md](docs/results_log.md).

## Repository layout

| Path | What |
|---|---|
| `src/micromate_reg/` | the package: `geometry`, `costs`, `solver`, `detector`, `simulate`, `metrics`, `io`, `cli` |
| `tests/` | pytest suite (fast unit tests + `slow` full-pipeline tests) |
| `examples/` | an example case file and scripts that make and register it |
| `scripts/validate_pipeline.py` | simulation validation: point detections, and images → detector → solver |
| `scripts/overlay_result.py` | draw a result over the detections (and images) to check it by eye |
| `results/` | validation outputs of the packaged pipeline |
| `docs/` | pipeline math and the results log |
| `experiments/` | frozen scripts and raw results behind earlier lab-meeting figures (Nov 6, Nov 16) |
| `notebooks/` | TRE figure notebook |

## Known limitations

- Simulated C-arm (600/1200 mm, 0.4 mm pixels); real pixel size unknown.
- Works at 0.5–1 px detection noise; at 2 px about half the three-view cases exceed 2 mm.
- The detector has only seen synthetic images; it assumes the robot is near the isocentre and does not
  separate two balls that overlap in a view.
- The view-pair check raises false alarms at ~1 px noise (10 of 66 good cases in the Nov 16 test).
