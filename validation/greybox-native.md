# Native grey-box integration: December 28, 2026

The December 11 baseline is extended on `feat/native-greybox-inference`.
The requested December 12-18 break is excluded: December 28 is active calendar
day 11, beyond the break-adjusted December 24 target and December 26 planning
limit. No activity is backfilled for missed slots. This is a contribution,
not a release. The same project remains active until all acceptance gates pass.

Original additions: C++17 transition/process covariance and innovations
likelihood, explicit C ABI/ctypes adapter, reproducible synthetic schedules,
independent native and dense-Gaussian tests, source-bound trajectory validation,
and Linux/Windows CI orchestration that builds native code before Python tests.
Python reference sources, frozen protocol and imported snapshots are unchanged.

Local Windows evidence:

- 411 Python tests passed: 284 component plus 127 root, including 57 new checks.
- Five CTests passed with MSVC Release and warnings as errors; one new executable
  tests analytic covariance, critical damping, stationary limits, scalar
  likelihood, missing data and direct ABI failures.
- Native validation: 36 transition cases and 18 trajectory/method cases; largest
  scaled error 2.0266797628498658e-11, passing the 1e-10 implementation gate.
- Original baseline hashes and numerics reproduced. Both previous integration
  experiments and manuscript tables reproduced. All 209 imported hashes passed.
- Existing consolidation manuscript: nine hashes and three pages passed. The
  baseline CI manuscript archive digest and all nine inputs were checked; all
  three rendered pages were visually reviewed without layout defects.
- All 19 original component repositories inspected clean; no original histories
  or snapshot manifests changed.

The initial full regression caught a near-zero extra final sampling interval
caused by cumulative floating-point drift. Schedule construction now uses whole
multiplier cycles; the unchanged endpoint/gap tests and full suite pass. The
native numerical report was regenerated after that pre-publication correction.

Hosted CI status and exact commit are recorded in the major-project portfolio;
local success alone is not a hosted validation claim. Current measured evidence
is `results/greybox-native.json`, with runtime CI evidence separately uploaded.

Next scheduled contribution: December 31 at 23:00 Europe/Paris. Add bounded
damping fitting and dense-profile checks, then execute the frozen paired
32-seed study with trajectory-level bootstrap uncertainty. January 3 targets
independent validation and the <=5-page synthesis; January 6 is a conditional
release audit. These recovery slots do not reset the original cycle or promise
completion. Keep the project active if gates fail. No physical validation,
performance advantage or universal estimator superiority is claimed.
