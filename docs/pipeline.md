# The registration pipeline, step by step

Equations are written in plain text so they paste cleanly anywhere. Notation:
`X̃ = (x, y, z, 1)` is a homogeneous 3-D point, `Pᵏ` is the 3×4 projection matrix of view k,
`Pᵏ₁, Pᵏ₂, Pᵏ₃` are its rows, `mᵢ` is ball i in the robot (CAD) frame, `y_kj` is detection j in view k.

## 0. What goes in and what comes out

In: one 3×4 projection matrix per view (mm → px), and an unordered list of 2-D ball centres per view.
Balls may be missing, there may be false detections, and nothing says which detection is which ball.

Out: the rigid transform T = [R t; 0 1] that moves the five CAD fiducials into the frame of the P matrices,
plus a trust flag.

## 1. Model and pose

Fiducials (mm, CAD frame): (−7, 45, 9.4), (−1.5, 32, −21.1), (−12.5, 19, 0), (4, 8.2, 11.6), (9.5, −1.5, −13.1).
Ten-millimetre glass balls.

Pose p = (r, t): r is a rotation vector (axis × angle, radians), t a translation (mm).

Rodrigues: with θ = ‖r‖ and k = r / θ,

    R = I + sin θ · [k]ₓ + (1 − cos θ) · [k]ₓ²

where [k]ₓ is the cross-product matrix of k. A ball moves to Xᵢ = R mᵢ + t.

## 2. Projection

    u = (Pᵏ₁ · X̃) / (Pᵏ₃ · X̃),    v = (Pᵏ₂ · X̃) / (Pᵏ₃ · X̃)

P = K [R_c | −R_c C] up to scale. Any scale works because it cancels in the ratio.

Simulated C-arm (assumed, not the real scanner): source-to-axis 600 mm, source-to-detector 1200 mm,
0.4 mm pixels, 976 × 976 image. So f = 1200 / 0.4 = 3000 px, principal point (488, 488), magnification
1200 / 600 = 2 at the isocentre. One millimetre at the robot is 2 / 0.4 = 5 px. A 10 mm ball is about 50 px across.

Projected ball radius (exact for a sphere): r_px = f · R / √(d² − R²), with R = 5 mm and d the
source-to-ball distance. At d = 600 mm that is 25.0 px.

## 3. Detecting balls in an image (classical detector)

Image in line-integral units: g = −ln(I / I₀).

1. Background removal: h = g − G₃ᵣ * g (subtract a Gaussian blur with σ = 3r).
2. Blob filter: L = −s² ∇²(G_s * h), with s = r / √2 (the scale where a disc of radius r responds most).
3. Candidates: local maxima of L with robust z-score z = (L − median L) / (1.4826 · MAD L) > 2.5.
4. Sub-pixel fit in a 1.3 r window (robust soft-L1 least squares):

       m(u) = a · √max(0, ρ² − ‖u − c‖²) + b₀ + b₁ dx + b₂ dy + b₃ dx² + b₄ dy² + b₅ dx dy

   A glass sphere's projection is its chord length times μ, which is exactly this square-root profile.
5. Physics checks: |ρ / r − 1| < 0.25 and 0.5 ≤ a ρ / (μ_glass · 10 mm) ≤ 1.8. Remove duplicates closer
   than r/2. Rank by z / (1 + 10 ε), ε = RMS fit residual / (a ρ). Keep the top 8.

The expected radius r comes from geometry alone (robot assumed near the isocentre), never from the truth.

## 4. Matching-free costs

Distance from projected ball i to its nearest detection in view k:

    e_ki(p) = min_j ‖u_ki(p) − y_kj‖

Old cost (all balls): C(p) = √( mean over k, i of e_ki² / 2 ). (Divide by 2 = RMS per coordinate.)
A missing ball still pays its distance to the nearest other detection, so the minimum moves.

Best-3 cost (default): in each view keep only the 3 smallest e_ki, then RMS:

    C₃(p) = √( Σ_k Σ_{i ∈ best3(k)} e_ki² / (2 · 3 · K) )

Up to two missing balls per view cost nothing at the true pose. False detections only help a ball if they
are closer than the real one.

Capped cost (tried, not default): C_τ(p) = √(mean min(e_ki, τ)² / 2), τ shrinking 40 → 12 → 4 px.

## 5. Ground-truth-free start

1. Rough position: triangulate the median detection of each view (DLT). For each view add the two rows

       (u P₃ − P₁) · X̃ = 0,    (v P₃ − P₂) · X̃ = 0

   and solve the stacked system by least squares.
2. 2000 rotations spread uniformly over all orientations. For each, set t = c − R m̄ so the model centroid m̄
   lands on the triangulated point c.
3. Robust translation fix: per view take the median 2-D offset from projected balls to their nearest
   detections, then solve J Δt = offset with the projection Jacobian at the centroid

       J_k = (P_k[0:2, 0:3] − u_k · P_k[2, 0:3]) / w_k,    w_k = P_k3 · X̃_c

   (all views stacked, least squares). Done twice.
4. Score every candidate with C₃. Keep the 5 best that are at least 25° apart (so they are really different).

## 6. CMA-ES

Search variable z ∈ ℝ⁶, pose p = p₀ + STEP ⊙ z, STEP = (15°, 15°, 15°, 5 mm, 5 mm, 5 mm), σ₀ = 1.
Population 60, at most 300 generations, one run from each of the 5 starts, keep the lowest C₃.

CMA-ES in one line: sample z ~ N(m, σ² C), keep the best half, move m toward them, stretch C along the
directions that worked, and grow or shrink σ depending on how far the mean is moving.

## 7. Gated refinement

At the CMA-ES answer, match each ball to its nearest detection if it is within 5 px, best balls first,
each detection used once. Then ordinary least squares on the matched pairs:

    p̂ = argmin_p Σ_(k,i,j) ‖u_ki(p) − y_kj‖²

Needs at least 4 pairs (8 equations for 6 unknowns). Re-match at the new pose for the final count.

## 8. Trust flag and retries

Flag if fewer than 3 balls per view are matched (3 · K in total). On a flag, retry with 2ᵃ × 2000 rotations
and 5 + 3a starts (a = 1, 2), keep the attempt with the most matches.

## 9. View-pair check (optional, needs 3+ views)

Re-solve with each pair of views (start from the full answer, C₃ CMA-ES, gated refinement), then

    s = max over pairs (a, b) of RMS over the target grid of ‖T_a x − T_b x‖

Flag if s > 2 mm. It needs no ground truth. In simulation it caught 23 of 24 failures and wrongly flagged
10 of 66 good answers (mostly at 1 px noise).

## 10. How we score (simulation only)

TRE at a target x: ‖T̂ x − T x‖. RMS TRE over a 10 × 10 × 10 grid filling the CT volume
(416 × 424 × 416 voxels × 0.718 mm ≈ 300 mm cube). Success: RMS TRE < 2 mm.
Rotation error: arccos((trace(R̂ Rᵀ) − 1) / 2).

Why a grid and not the fiducials: an error in rotation grows with distance from the robot, so a 0.2° error
costs ~0.5 mm at 150 mm away. The grid is what a surgeon would care about.
