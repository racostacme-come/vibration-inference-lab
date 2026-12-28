# Irregular-sampling grey-box study: native integration, December 28

Research question: how does exact versus Euler stochastic propagation affect
damping inference and predictive uncertainty under irregular sampling and gaps?
This original extension is in progress. The released consolidation manuscript
remains supporting material; the new synthesis and fitted ensemble are pending.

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
python suite.py native
python -m pytest tests/test_native_greybox.py tests/test_greybox_sampling.py -q
python -m oscillator_inference.native_validation --check
```

`oscillator_inference` exposes `Oscillator`, `transition` and `likelihood`.
`protocol.json` freezes the synthetic study before fitting: 32 seeds, three
intervals, three sampling cases, two gaps, fixed initial prior and damping
bounds. Generate exact observations once and use identical arrays for both
methods. Report trajectory-level uncertainty, boundaries and failures. Future
work adds one-parameter fitting/profile,
paired experiments and the <=5-page synthesis. No snapshot module is modified.

## Independent C++17 backend

`oscillator_inference.native` exposes the same `transition` and `likelihood`
signatures and result fields as the Python reference. The C ABI v1 is documented
in `cpp/greybox.h`: contiguous row-major caller-owned buffers, explicit lengths,
status codes and no exceptions or retained pointers across the boundary. The
ctypes adapter copies inputs, checks buffer shapes and requires the actual native
library; there is no silent reference fallback. NaN still denotes a missing
observation, and predictive moments are returned before assimilation.

The native exact solver scales h until ||hA||_1 <= 1/4, evaluates 32 Taylor
terms for F=exp(hA), and computes the integrated Lyapunov series
Q=h sum_{k>=0} L^k(D)/(k+1)!, where L(X)=(hA)X+X(hA)^T and D=GG^T.
It then repeatedly doubles F,Q using their semigroup identities. This is an
independent implementation from the Python/SciPy block exponential, without a
third-party matrix library. Scalar-observation filtering uses the Joseph update.
It symmetrizes within the stated tolerance but does not clip eigenvalues or add
jitter. Finite arithmetic and covariance checks reject invalid numerical states;
the interface does not promise accurate propagation throughout every extreme
scale below its 1e12 upper guard. Verified dimensionless scales are explicitly
listed in `results/greybox-native.json`.

For a short Windows build directory:

```powershell
python suite.py native --build-root ../../.native-vibration
$env:OSCILLATOR_NATIVE_LIBRARY = (Resolve-Path ../../.native-vibration/Release/greybox.dll).Path
python -m oscillator_inference.native_validation --check
```

Without an override, the adapter searches the default `build/native` library
and its `Release` subdirectory. A custom library path must be absolute.

`sampling.py` instantiates the unchanged frozen protocol using PCG64, initial
state normals, process normals in timestamp order, then measurement normals.
It constructs each schedule from complete multiplier cycles, rounds timestamps
to 12 decimal places, and includes exactly zero and the 40-second horizon.
Closed gaps mask completed observations; irregular and irregular-gap cases use
identical latent paths and measurement draws for a given seed. All fitting
methods must reuse those same observations. This schedule implementation detail
was established before fitting; no frozen parameter, seed or gap was changed.

The native CLI records 36 transition cases (including near-critical damping and
a 1000-second gap) and 18 complete trajectory comparisons at known true damping,
using only the first frozen seed across all nine interval/sampling cases and
both methods. Every predictive mean/variance, final state/covariance and complete
log likelihood is compared. The largest scaled discrepancy is 2.027e-11 against
a 1e-10 gate. Errors are scaled by max(1,abs(reference)). Source/test/protocol
hashes bind the result; CI checks the committed result and regenerates its own
runtime evidence. This is not a fitted-parameter or coverage experiment.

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
