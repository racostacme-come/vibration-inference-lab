"""Original continuous-discrete oscillator inference baseline (SI units)."""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import expm


@dataclass(frozen=True)
class Oscillator:
    omega: float
    damping: float
    forcing: float
    measurement: float

    def __post_init__(self):
        values = np.array([self.omega, self.damping, self.forcing, self.measurement])
        if not np.all(np.isfinite(values)) or self.omega <= 0 or np.any(values[1:] < 0):
            raise ValueError("Require finite omega>0 and nonnegative damping/noise scales")

    @property
    def drift(self):
        return np.array([[0., 1.], [-self.omega**2, -2*self.damping*self.omega]])


def covariance(value):
    p = np.asarray(value, dtype=float)
    if p.shape != (2, 2) or not np.all(np.isfinite(p)):
        raise ValueError("Covariance must be finite 2x2")
    tol = 1e-12 * max(1., np.linalg.norm(p))
    if np.max(np.abs(p-p.T)) > tol or np.linalg.eigvalsh((p+p.T)/2).min() < -tol:
        raise ValueError("Covariance must be symmetric positive semidefinite")
    return (p+p.T)/2


def transition(model, dt, method="exact"):
    """Return F,Q for a single interval; Euler takes one step per interval.

    Exact uses a block exponential at a small step and covariance doubling.
    This avoids the growing inverse-drift block for large observation gaps.
    No eigenvalue clipping or covariance jitter is applied.
    """
    if not np.isfinite(dt) or dt < 0:
        raise ValueError("dt must be finite and nonnegative")
    a = model.drift
    d = np.diag([0., model.forcing**2])
    if method == "euler":
        f, q = np.eye(2)+dt*a, dt*d
    elif method == "exact":
        size = np.linalg.norm(a, 1)*dt
        if not np.isfinite(size) or size > 1e12:
            raise ValueError("Interval/drift scale exceeds supported range")
        n = max(0, int(np.ceil(np.log2(max(1., size)))))
        h = dt / 2**n
        block = expm(np.block([[a, d], [np.zeros((2, 2)), -a.T]])*h)
        f = block[:2, :2]
        q = block[:2, 2:] @ f.T
        for _ in range(n):
            q = q + f @ q @ f.T
            f = f @ f
    else:
        raise ValueError("method must be exact or euler")
    if not np.all(np.isfinite(f)):
        raise ValueError("Nonfinite transition")
    return f, covariance(q)


def likelihood(model, times, observations, mean, prior, method="exact"):
    """Gaussian innovations likelihood; mean/prior refer to times[0].

    NaN denotes a missing observation; infinities are invalid. Returns the
    predictive observation moments BEFORE each update, including missing rows.
    An entirely missing series has log likelihood zero and count zero.
    """
    t, y = np.asarray(times, float), np.asarray(observations, float)
    m, p = np.asarray(mean, float).copy(), covariance(prior)
    if (t.ndim != 1 or len(t) == 0 or y.shape != t.shape or
            not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0) or
            np.any(np.isinf(y)) or m.shape != (2,) or not np.all(np.isfinite(m))):
        raise ValueError("Invalid times, observations or initial mean")
    if method not in ("exact", "euler"):
        raise ValueError("method must be exact or euler")
    logp, count, predictions = 0., 0, []
    for i in range(len(t)):
        if i:
            f, q = transition(model, t[i]-t[i-1], method)
            m, p = f @ m, covariance(f @ p @ f.T + q)
        s = float(p[0, 0] + model.measurement**2)
        predictions.append([float(m[0]), s])
        if np.isnan(y[i]):
            continue
        if not np.isfinite(s) or s <= 0:
            raise ValueError("Observed innovation variance must be positive")
        residual = y[i]-m[0]
        logp -= .5*(np.log(2*np.pi*s)+residual**2/s)
        k = p[:, 0]/s
        m += k*residual
        b = np.eye(2)-np.outer(k, [1., 0.])
        p = covariance(b @ p @ b.T + np.outer(k, k)*model.measurement**2)
        count += 1
    if not np.isfinite(logp):
        raise ValueError("Nonfinite likelihood")
    return {"log_likelihood": float(logp), "observed_count": count,
            "predictions": predictions, "final_mean": m.tolist(), "final_covariance": p.tolist()}
