# Grey-box baseline validation, scheduled contribution December 11, 2026

Run began December 11 at 23:56 Europe/Paris and continued after midnight.
This establishes day 1; no missed activity is backfilled. Next planned
contributions: December 14 native integration/experiments, December 17
validation/manuscript and conditional release. If release gates fail, retain
the project for December 20 recovery beyond the nine-day planning window.

Executed locally on Windows, Python 3.12, NumPy 2.5.4, SciPy 1.18.1:

- `suite.py test`: 354 passed (284 preserved component tests, 70 root tests).
- New independent oscillator tests: 52 of the 70 root tests.
- `suite.py native`: four existing CTests passed with MSVC Release.
- `suite.py verify`: 209 imported file hashes passed; no snapshot changes.
- `python -m oscillator_inference --check`: numerical and source-hash reproduction passed.
- `check_results.py`: both existing experiments and manuscript tables reproduced.
- `check_manuscript.py`: all nine existing manuscript hashes and three pages passed.
- All 19 original component repository working trees were clean on inspection.

The recorded five-interval baseline has maximum absolute transition-reference
error 2.55351295663786e-15 and covariance-quadrature error
1.2490009027033011e-15. These are implementation checks, not fitted inference
results or physical validation. All unfavorable Euler differences are retained.

The original consolidation paper was not changed or recompiled in this run.
The new synthesis, C++ inference kernel, fitted damping ensemble, independent
optimizer/profile checks and final release audit remain required. Hosted CI
is triggered by the feature push; its status must be checked separately.
