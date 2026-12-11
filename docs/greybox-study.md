# Irregular-sampling grey-box study: baseline, December 11

Research question: how does exact versus Euler stochastic propagation affect
damping inference and predictive uncertainty under irregular sampling and gaps?
This original extension is in progress. The released consolidation manuscript
remains supporting material; the new synthesis and C++ kernel are pending.

## Model and contract

State x=(displacement [m], velocity [m/s]). The SDE is
dx=A x dt + (0,sigma)^T dW, with A=[[0,1],[-omega^2,-2*zeta*omega]].
omega is rad/s, zeta is dimensionless, sigma is m/s^(3/2), and measurement
standard deviation r is metres. Observations are y=[1,0]x+epsilon,
epsilon~N(0,r^2). Initial mean/covariance are at the first timestamp and fixed
independently of candidate damping; the first observation is assimilated there.

F(h)=exp(Ah), Q(h)=integral_0^h exp(As) GG^T exp(A^T s) ds.
The Python implementation obtains both using a block exponential at a reduced
interval and doubles via Q(2h)=Q(h)+F(h)Q(h)F(h)^T. Euler uses I+hA and hGG^T,
one step per recorded interval, including missing rows. It is not expected to
be stable for all study intervals. There is no covariance clipping or jitter.
Inputs require finite positive frequency, nonnegative damping/noise scales,
strictly increasing finite timestamps and symmetric PSD initial covariance.
NaN skips an observation update, never propagation. Infinity is rejected.
Observed innovation variance must be positive; a singular observed Gaussian
is rejected. Roundoff tolerance for PSD/symmetry is 1e-12*max(1,norm(P)).
Extreme interval/drift scales above 1e12 are outside the supported interface.

The log likelihood sums -0.5*(log(2*pi*S)+innovation^2/S), with scalar
S=H P_pred H^T+r^2. The Joseph covariance update preserves symmetry without
subtracting nearly equal covariances. Returned predictive moments precede each
update, so subsequent coverage calculations cannot use assimilated residuals.

## Reproduction and architecture

From the repository root, after `python suite.py install`:

```
python -m pytest tests/test_oscillator_inference.py -q
python -m oscillator_inference
python -m oscillator_inference --check
```

`oscillator_inference` exposes `Oscillator`, `transition` and `likelihood`.
`protocol.json` freezes the synthetic study before fitting: 32 seeds, three
intervals, three sampling cases, two gaps, fixed initial prior and damping
bounds. Generate exact observations once and use identical arrays for both
methods. Report trajectory-level uncertainty, boundaries and failures. Future
work adds native C++17 propagation/filtering, one-parameter fitting/profile,
paired experiments and the <=5-page synthesis. No snapshot module is modified.

## Evidence and limits

Tests compare propagation with analytic under/critical/overdamped solutions and
adaptive covariance quadrature; test semigroups, PSD, deterministic zero-noise
limits and a large gap. A separate dense joint Gaussian construction checks
likelihoods including first/middle/all missing observations for both methods.
The versioned baseline binds source/test/protocol hashes and is reproduced in
Linux/Windows CI. Numerical values have scaled tolerances; hashes are exact.

These establish implementation consistency. Euler's local propagation error
is a discretization error. Damping estimator bias/variance and coverage remain
unmeasured until the frozen ensemble runs. Synthetic results cannot establish
physical validity; no experimental calibration or new-method claim is made.

Course topic provenance (read-only): DTU ATSA, Advanced Time Series Analysis,
grey-box linear SDE transitions and filtering; DTU MLSP, Machine Learning for
Signal Processing, Bayesian inference and newly inspected state-space/Kalman
lectures. Private slides, exercises, data and teaching code are not included.

Public references: [SciPy matrix exponential documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.expm.html);
S. Särkkä and L. Svensson, *Bayesian Filtering and Smoothing*, second edition,
2023 ([author-hosted text](https://users.aalto.fi/~ssarkka/pub/bfs_book_2023_online.pdf)).
Methods here are original implementations of standard mathematics under the
repository MIT license, not a novelty claim.
