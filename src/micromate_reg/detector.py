"""Classical fiducial detector (first pass): finds the glass balls in one X-ray view.

Input image must be in line-integral units, image = -ln(I / I0) (bright = more attenuation).
Steps:
  1. Background removal:  h = g - G_{3r} * g
  2. Scale-normalised Laplacian of Gaussian:  L = -s^2 lap(G_s * h),  s = r / sqrt(2)
  3. Candidates: local maxima of L with robust z-score  z = (L - median L) / (1.4826 MAD L) > z_thresh
  4. Sub-pixel fit in a 1.3 r window (robust soft-L1 least squares):
        m(u) = a sqrt(max(0, rho^2 - |u - c|^2)) + quadratic background
  5. Keep fits with |rho / r - 1| < 0.25 and 0.5 <= a rho / (mu_glass D) <= 1.8; drop duplicates;
     rank by z / (1 + 10 eps), eps = RMS fit residual / (a rho).
Performance on the (unvalidated) synthetic images: ~93% recall, 0.1-0.5 px on clean background;
65-72% recall with 2.5-4.5 false hits per view when bone edges cross the balls.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares, linear_sum_assignment

from .geometry import BALL_DIAMETER_MM
from .simulate import MU_GLASS


def _sphere_model(q, X, Yg, x0, y0):
    cx, cy, rho, a, b0, bx, by, bxx, byy, bxy = q
    dx, dy = X - x0, Yg - y0
    return (a * np.sqrt(np.clip(rho ** 2 - (X - cx) ** 2 - (Yg - cy) ** 2, 0, None))
            + b0 + bx * dx + by * dy + bxx * dx * dx + byy * dy * dy + bxy * dx * dy)


def detect(img, r_expected, max_candidates=8, n_raw=25, z_thresh=2.5, radius_tol=0.25, peak_tol=(0.5, 1.8),
           mu_glass=MU_GLASS, diameter_mm=BALL_DIAMETER_MM, window=1.3):
    """Return (centres N x 2 [u, v] in px, scores) for up to max_candidates detections, best first.
    r_expected: expected ball radius in px (geometry.ball_radius_px gives it from the projection matrix)."""
    img = np.asarray(img, float)
    expected_peak = mu_glass * diameter_mm
    hp = img - ndi.gaussian_filter(img, 3 * r_expected)
    s = r_expected / np.sqrt(2)
    resp = -ndi.gaussian_laplace(hp, s) * s ** 2
    peaks = (resp == ndi.maximum_filter(resp, size=max(int(r_expected), 3))) & (resp > 0)
    edge = int(3 * r_expected)
    peaks[:edge] = peaks[-edge:] = False
    peaks[:, :edge] = peaks[:, -edge:] = False
    med = np.median(resp)
    mad = np.median(np.abs(resp - med)) + 1e-12
    z = (resp - med) / (1.4826 * mad)
    ys, xs = np.nonzero(peaks & (z > z_thresh))
    o = np.argsort(-z[ys, xs])[:n_raw]
    ys, xs = ys[o], xs[o]
    out, sc = [], []
    H, W = img.shape
    w = int(np.ceil(window * r_expected))
    for x0, y0 in zip(xs, ys):
        sl = (slice(max(0, y0 - w), min(H, y0 + w + 1)), slice(max(0, x0 - w), min(W, x0 + w + 1)))
        patch = img[sl]
        Yg, X = np.mgrid[sl[0], sl[1]].astype(float)
        q0 = [x0, y0, r_expected, expected_peak / r_expected, np.median(patch), 0, 0, 0, 0, 0]
        lo = [x0 - r_expected / 2, y0 - r_expected / 2, .5 * r_expected, 0] + [-np.inf] * 6
        hi = [x0 + r_expected / 2, y0 + r_expected / 2, 1.5 * r_expected] + [np.inf] * 7
        fit = least_squares(lambda q: (_sphere_model(q, X, Yg, x0, y0) - patch).ravel(), q0, bounds=(lo, hi),
                            loss="soft_l1", f_scale=0.05)
        cx, cy, rho, a = fit.x[:4]
        peak = a * rho
        if abs(rho / r_expected - 1) > radius_tol:
            continue
        if not (peak_tol[0] * expected_peak <= peak <= peak_tol[1] * expected_peak):
            continue
        if any(np.hypot(cx - u, cy - v) < r_expected / 2 for u, v in out):
            continue
        eps = np.sqrt(np.mean(fit.fun ** 2)) / peak
        out.append([cx, cy])
        sc.append(z[y0, x0] / (1 + 10 * eps))
    o = np.argsort(-np.array(sc))[:max_candidates]
    return np.array(out, float).reshape(-1, 2)[o], np.array(sc, float)[o]


def score_detections(det, truth, tol_px=10.0):
    """One-to-one (Hungarian) matching of detections to true centres within tol_px.
    Returns (recall, number of false detections, centre errors of the matched ones in px)."""
    det, truth = np.asarray(det, float).reshape(-1, 2), np.asarray(truth, float).reshape(-1, 2)
    if len(det) == 0:
        return 0.0, 0, np.array([])
    D = np.linalg.norm(det[:, None] - truth[None], axis=2)
    r, c = linear_sum_assignment(D)
    ok = D[r, c] <= tol_px
    return ok.sum() / len(truth), int(len(det) - ok.sum()), D[r, c][ok]
