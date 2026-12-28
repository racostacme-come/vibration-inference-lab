"""Native kernels checked against independent oracles and Python outputs."""
import numpy as np
import pytest
from scipy.integrate import quad_vec
from scipy.linalg import expm
from scipy.stats import multivariate_normal
from oscillator_inference import Oscillator, transition, likelihood
from oscillator_inference import native


@pytest.mark.parametrize('zeta', [0., .05, .999999, 1., 1.000001, 2.])
@pytest.mark.parametrize('dt', [0., 1e-7, .01, .5, 2.])
def test_native_transition_independent(zeta, dt):
    model = Oscillator(2., zeta, .7, .05)
    f, q = native.transition(model, dt)
    refq = quad_vec(lambda s: np.outer(expm(model.drift*s)[:, 1],
                                      expm(model.drift*s)[:, 1])*.7**2,
                    0., dt, epsabs=1e-13, epsrel=1e-13)[0]
    np.testing.assert_allclose(f, expm(model.drift*dt), rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(q, refq, rtol=1e-10, atol=1e-11)
    fp, qp = transition(model, dt)
    np.testing.assert_allclose(f, fp, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(q, qp, rtol=1e-10, atol=1e-11)
    fa, qa = native.transition(model, dt*.37)
    fb, qb = native.transition(model, dt*.63)
    np.testing.assert_allclose(f, fb @ fa, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(q, fb @ qa @ fb.T+qb, rtol=1e-10, atol=1e-11)
    assert np.linalg.eigvalsh(q).min() >= -1e-12


@pytest.mark.parametrize('method', ['exact', 'euler'])
@pytest.mark.parametrize('missing', [[], [0], [1, 3], [0, 1, 2, 3, 4]])
def test_native_dense_gaussian_and_python(method, missing):
    model = Oscillator(2., .12, .4, .08)
    t = np.array([0., .03, .17, .9, 1.7])
    y = np.array([.1, -.02, .07, .09, -.12]); y[missing] = np.nan
    m, p = np.array([.03, -.01]), np.diag([.04, .09])
    # Joint Gaussian state blocks using independent expm/quadrature, then
    # condition directly; no native or Python production filtering used.
    blocks = np.zeros((5, 5, 2, 2)); blocks[0, 0] = p
    means = [m]
    for i, dt in enumerate(np.diff(t), 1):
        f = expm(model.drift*dt) if method == 'exact' else np.eye(2)+dt*model.drift
        q = (quad_vec(lambda s: np.outer(expm(model.drift*s)[:, 1],
                                         expm(model.drift*s)[:, 1])*.4**2, 0., dt)[0]
             if method == 'exact' else np.diag([0., dt*.4**2]))
        means.append(f @ means[-1])
        blocks[i, i] = f @ blocks[i-1, i-1] @ f.T+q
        for j in range(i):
            blocks[i, j] = f @ blocks[i-1, j]
            blocks[j, i] = blocks[i, j].T
    means = np.array(means)[:, 0]
    joint = blocks[:, :, 0, 0]+np.eye(5)*.08**2
    keep = np.isfinite(y)
    ref = multivariate_normal.logpdf(y[keep], means[keep], joint[np.ix_(keep, keep)]) if keep.any() else 0.
    result = native.likelihood(model, t, y, m, p, method)
    assert result['log_likelihood'] == pytest.approx(ref, abs=1e-8, rel=1e-8)
    for i, (mu, var) in enumerate(result['predictions']):
        before = np.flatnonzero(keep & (np.arange(5)<i))
        pm, pv = means[i], joint[i, i]
        if len(before):
            cov = joint[np.ix_(before, before)]
            cross = joint[i, before]
            pm += cross @ np.linalg.solve(cov, y[before]-means[before])
            pv -= cross @ np.linalg.solve(cov, cross)
        np.testing.assert_allclose([mu, var], [pm, pv], rtol=1e-10, atol=1e-11)
    reference = likelihood(model, t, y, m, p, method)
    for key in result:
        np.testing.assert_allclose(result[key], reference[key], rtol=1e-10, atol=1e-11)


def test_native_zero_noise_long_gap_and_input_ownership():
    model = Oscillator(2., .1, 0., .1)
    f, q = native.transition(model, 1000.)
    np.testing.assert_allclose(f, expm(model.drift*1000.), atol=1e-12)
    assert not q.any()
    t, y, m, p = np.array([0., .2]), np.full(2, np.nan), np.array([1., 0.]), np.zeros((2, 2))
    originals = [a.copy() for a in (t, y, m, p)]
    result = native.likelihood(model, t, y, m, p)
    np.testing.assert_allclose(result['final_mean'], expm(model.drift*.2) @ m, atol=1e-12)
    for a, old in zip((t, y, m, p), originals): np.testing.assert_array_equal(a, old)
    with pytest.raises(ValueError):
        native.likelihood(Oscillator(2., .1, 0., 0.), [0.], [1.], [0., 0.], p)


@pytest.mark.parametrize('dt', [-1., np.nan, np.inf, 1e13])
def test_native_invalid_interval(dt):
    with pytest.raises(ValueError): native.transition(Oscillator(2., .1, .4, .1), dt)


@pytest.mark.parametrize('times,y,mean,prior', [
    ([0, 0], [1, 2], [0, 0], np.eye(2)), ([0, 1], [1, np.inf], [0, 0], np.eye(2)),
    ([0, 1], [1, 2], [0, 0], np.diag([-1, 1])),
    ([0, 1], [1, 2], [0, 0], [[1, 1], [0, 1]]),
    ([], [], [0, 0], np.eye(2)), ([0], [0], [np.nan, 0], np.eye(2)),
    ([0], [[0]], [0, 0], np.eye(2)), ([0], [0], [0], np.eye(2)),
    ([np.nan], [0], [0, 0], np.eye(2))])
def test_native_invalid_series(times, y, mean, prior):
    with pytest.raises(ValueError):
        native.likelihood(Oscillator(2., .1, .4, .1), times, y, mean, prior)


def test_native_unknown_method():
    with pytest.raises(ValueError): native.transition(Oscillator(2., .1, .4, .1), .1, 'unknown')
    with pytest.raises(ValueError):
        native.likelihood(Oscillator(2., .1, .4, .1), [0], [0], [0, 0], np.eye(2), 'unknown')
