"""Independent likelihood identities on completed trajectories, never used for routing."""

from math import log
import numpy as np

from short_report_262 import require


def product(parts, observed, mode):
    """Check all prefix marginal probabilities and the posterior regret envelope."""
    require(mode in ("posterior", "pooled", "fixed")
            and type(parts) is np.ndarray and parts.ndim == 2 and parts.dtype == np.float64
            and type(observed) is np.ndarray and observed.shape == (parts.shape[0],)
            and observed.dtype == np.float64 and 1 <= len(parts) <= 256
            and 2 <= parts.shape[1] <= 24 and np.isfinite(parts).all()
            and np.isfinite(observed).all() and min(parts.min(), observed.min()) >= 0.,
            "bad proof dimensions or losses")
    m = parts.shape[1]-1
    if mode == "pooled":
        # First average the individual probabilities at each position.
        per_token = np.logaddexp.reduce(-parts[:, 1:], axis=1) - log(m)
        upper = np.stack((parts[:, 0], -per_token), axis=1)
    else:
        upper = parts
    terms = -upper if mode == "fixed" else -np.cumsum(upper, axis=0)
    terms[:, 0] -= log(2.)
    terms[:, 1:] -= log(2.*(upper.shape[1]-1))
    losses = -np.logaddexp.reduce(terms, axis=1)
    direct = np.cumsum(losses) if mode == "fixed" else losses
    measured = np.cumsum(observed)
    error = float(np.max(np.abs(measured - direct)))
    step_error = float(np.max(np.abs(observed - np.diff(np.r_[0., direct]))))
    excess = 0. if mode == "fixed" else float(np.max(measured[:, None] + terms))
    require(max(error, step_error, excess) <= 2.e-9, "wrong trajectory or prior regret")
    return error, step_error, max(0., excess)
