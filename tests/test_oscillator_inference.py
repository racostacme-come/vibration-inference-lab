"""Independent analytic/quadrature and dense Gaussian checks."""
import numpy as np
import pytest
from scipy.integrate import quad_vec
from scipy.linalg import expm
from scipy.stats import multivariate_normal
from oscillator_inference import Oscillator, transition, likelihood


def analytic_f(model, t):
    a = model.drift
    alpha = model.damping*model.omega
    b = a + alpha*np.eye(2)
    delta = model.omega**2-alpha**2
    if abs(delta) < 1e-14:
        c, s = 1., t
    elif delta > 0:
        w = np.sqrt(delta)
        c, s = np.cos(w*t), np.sin(w*t)/w
    else:
        w = np.sqrt(-delta)
        c, s = np.cosh(w*t), np.sinh(w*t)/w
    return np.exp(-alpha*t)*(c*np.eye(2)+s*b)


@pytest.mark.parametrize("zeta", [0., .05, .999999, 1., 1.000001, 2.])
@pytest.mark.parametrize("dt", [0., 1e-7, .01, .5, 2.])
def test_transition_against_analytic_and_quadrature(zeta, dt):
    model = Oscillator(2., zeta, .7, .05)
    f, q = transition(model, dt)
    ref, _ = quad_vec(lambda s: np.outer(analytic_f(model, s)[:, 1],
                                        analytic_f(model, s)[:, 1])*.7**2,
                      0., dt, epsabs=1e-13, epsrel=1e-13)
    np.testing.assert_allclose(f, analytic_f(model, dt), atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(q, ref, atol=1e-11, rtol=1e-10)
    assert np.linalg.eigvalsh(q).min() >= -1e-12
    fa, qa = transition(model, dt*.37)
    fb, qb = transition(model, dt*.63)
    np.testing.assert_allclose(f, fb @ fa, atol=1e-11, rtol=1e-10)
    np.testing.assert_allclose(q, fb @ qa @ fb.T + qb, atol=1e-11, rtol=1e-10)


@pytest.mark.parametrize("missing", [[], [0], [1, 3], [0, 1, 2, 3, 4]])
@pytest.mark.parametrize("method", ["exact", "euler"])
def test_likelihood_against_joint_gaussian(missing, method):
    model = Oscillator(2., .12, .4, .08)
    t = np.array([0., .03, .17, .9, 1.7])
    y = np.array([.1, -.02, .07, .09, -.12])
    y[missing] = np.nan
    m0, p0 = np.array([.03, -.01]), np.diag([.04, .09])
    # Construct every state as a linear map of independent initial/process
    # noise; no filtering recursion or production transition is used here.
    maps = [np.column_stack([np.eye(2), np.zeros((2, 2*(len(t)-1)))])]
    means = [m0]
    cov = np.zeros((2*len(t), 2*len(t)))
    cov[:2, :2] = p0
    for i, dt in enumerate(np.diff(t), start=1):
        f = expm(model.drift*dt) if method == "exact" else np.eye(2)+dt*model.drift
        q = (quad_vec(lambda s: np.outer(expm(model.drift*s)[:, 1],
                                         expm(model.drift*s)[:, 1])*model.forcing**2,
                      0., dt, epsabs=1e-13)[0] if method == "exact" else
             np.diag([0., model.forcing**2*dt]))
        cov[2*i:2*i+2, 2*i:2*i+2] = q
        mapping = f @ maps[-1]
        mapping[:, 2*i:2*i+2] = np.eye(2)
        maps.append(mapping)
        means.append(f @ means[-1])
    h = np.array([mapping[0] for mapping in maps])
    joint = h @ cov @ h.T + model.measurement**2*np.eye(len(t))
    observed = np.isfinite(y)
    ref = multivariate_normal.logpdf(y[observed], np.array(means)[observed, 0],
                                    joint[np.ix_(observed, observed)]) if observed.any() else 0.
    result = likelihood(model, t, y, m0, p0, method)
    assert result['log_likelihood'] == pytest.approx(ref, abs=1e-8, rel=1e-8)
    assert result['observed_count'] == observed.sum()


def test_zero_noise_and_large_gap():
    model = Oscillator(2., .1, 0., .1)
    f, q = transition(model, 1000.)
    np.testing.assert_allclose(q, 0., atol=0.)
    np.testing.assert_allclose(f, expm(model.drift*1000), atol=1e-12)
    result = likelihood(model, [0., .2], [np.nan, np.nan], [1., 0.], np.zeros((2, 2)))
    np.testing.assert_allclose(result['final_mean'], analytic_f(model, .2) @ [1., 0.])
    with pytest.raises(ValueError):
        likelihood(Oscillator(2., .1, 0., 0.), [0.], [1.], [0., 0.], np.zeros((2, 2)))


@pytest.mark.parametrize("values", [(0,.1,.4,.1),(2,-.1,.4,.1),(2,.1,-.4,.1),(2,.1,.4,-.1),(np.nan,.1,.4,.1)])
def test_invalid_model(values):
    with pytest.raises(ValueError): Oscillator(*values)


@pytest.mark.parametrize("dt", [-1., np.nan, np.inf])
def test_invalid_interval(dt):
    with pytest.raises(ValueError): transition(Oscillator(2., .1, .4, .1), dt)


@pytest.mark.parametrize("times,y,prior", [([0,0],[1,2],np.eye(2)),([0,1],[1,np.inf],np.eye(2)),
    ([0,1],[1,2],np.diag([-1,1])),([0,1],[1,2],[[1,1],[0,1]]),([],[],np.eye(2))])
def test_invalid_series(times,y,prior):
    with pytest.raises(ValueError): likelihood(Oscillator(2., .1, .4, .1),times,y,[0,0],prior)
