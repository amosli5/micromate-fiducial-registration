"""Stage-2 cost functions.  All return a per-coordinate RMS in pixels (like the original repo's cost).

Notation: u_ki(p) = model ball i projected into view k at pose p;  y_kj = detection j in view k (unlabeled).
          e_ki(p) = min_j || u_ki(p) - y_kj ||   (distance from ball i to its nearest detection)
"""
import numpy as np

from .geometry import project_model


def distance_matrix(p, P, Y, model):
    """|| u_ki(p) - y_kj || for one view: shape (n_balls, n_detections)."""
    uv = project_model(p, P, model)
    Y = np.asarray(Y, float).reshape(-1, 2)
    return np.linalg.norm(uv[:, None, :] - Y[None, :, :], axis=2)


def _rms(sq_list):
    """sqrt( sum of squared distances / (2 * number of terms) ): RMS per coordinate."""
    if not sq_list:
        return 1e9
    d2 = np.concatenate(sq_list)
    return float(np.sqrt(d2.sum() / (2 * len(d2))))


def cost_all_balls(p, P_list, Y_list, model):
    """Original repo cost: every ball to its nearest detection.  Fails when a ball is not detected."""
    return _rms([distance_matrix(p, P, Y, model).min(1) ** 2 for P, Y in zip(P_list, Y_list) if len(Y)])


def cost_detections_to_balls(p, P_list, Y_list, model):
    """Every detection to its nearest projected ball.  Tolerates missing balls, fails with false detections."""
    return _rms([distance_matrix(p, P, Y, model).min(0) ** 2 for P, Y in zip(P_list, Y_list) if len(Y)])


def make_cost_best_k(k=3):
    """Best k per view: in each view keep only the k smallest e_ki (or all of them if fewer detections)."""
    def cost(p, P_list, Y_list, model):
        out = []
        for P, Y in zip(P_list, Y_list):
            if len(Y):
                e = np.sort(distance_matrix(p, P, Y, model).min(1))
                out.append(e[:min(k, len(Y))] ** 2)
        return _rms(out)
    cost.__name__ = f"best_{k}"
    return cost


def make_cost_capped(tau_px):
    """Capped (truncated quadratic): every ball counts, but no ball contributes more than tau_px."""
    def cost(p, P_list, Y_list, model):
        return _rms([np.minimum(distance_matrix(p, P, Y, model).min(1), tau_px) ** 2
                     for P, Y in zip(P_list, Y_list) if len(Y)])
    cost.__name__ = f"capped_{tau_px:g}"
    return cost
