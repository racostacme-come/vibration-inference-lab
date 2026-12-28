# Seven-day major-project cycle

## Active grey-box recovery: December 28, 2026

The December 11 baseline now has independent C++17 propagation and likelihood,
owned-buffer Python bindings, and reproducible native trajectory verification.
Local checks passed: 411 Python tests, five CTests and 209 imported hashes.
[Evidence](validation/greybox-native.md) records the actual contribution and
the corrected sampling-endpoint defect. Hosted checks remain a separate gate.

December 12-18 was a requested break. The adjusted day-7 target was December 24,
and day-9 limit December 26. December 28 is active calendar day 11; the unfinished
study stays active. No work or completion is invented for intervening slots.
The once-every-three-days schedule remains 23:00 Europe/Paris:

1. December 31: damping fit/profile checks and the frozen paired ensemble.
2. January 3: independent validation, measured tables and <=5-page synthesis.
3. January 6: conditional final artifact review and release; retain the same
   project if any numerical, provenance, CI or manuscript gate fails.

These are recovery milestones, not a restarted cycle. Existing manuscript
source/PDF remain the released consolidation study until the new synthesis
is complete. Original component snapshots and histories are preserved.

## Historical consolidation plan

This release consolidates existing work; its historical development is not portrayed as seven new days of work.

Future substantive extensions use a seven-day target, with a permitted 5â€“9-day window:
1. State research question, acceptance criteria and shared-model assumptions.
2. Implement the first numerical improvement and independent oracle.
3. Integrate the second component and test interface failure cases.
4. Complete the end-to-end experiment and parameter sensitivity.
5. Verify convergence, regression tests and cross-platform builds.
6. Draft and compile the <=5-page paper, reproduce figures and inspect pages.
7. Release after evidence review; document limitations and next questions.

Days 8â€“9 are reserved for justified fixes. A missed acceptance criterion blocks a completed-release claim. Each day must record a meaningful contribution and push the corresponding branch. The series portfolio tracks the active cycle.

## Consolidation recovery contribution, 25 October 2026

The active recovery cycle began 21 October, targets 27 October, and permits justified repairs through 29 October. This actual day-5 contribution completes the preserved integration draft on `feat/independent-vibration-validation`: 209 original-blob matches, independent scalar dynamics/covariance and dense inference references, time refinement, dither checks, a prior-matched ensemble, four native CTests and a three-page synthesis. The failed single-realization improvement assertion was corrected without changing its seed. All 294 Python tests and four native tests pass locally.

Next: publish this branch, verify Linux/Windows/manuscript CI and portable checkouts, inspect the independent PDF, then release only after all evidence passes. On any external failure, preserve this branch and repair the same suite. No new research begins before all three consolidation suites are accepted. The portfolio records the exact commits, hosted results and next cycle.

Hosted run 40239408015 passed all three jobs. Downloaded results match local metrics; all six local/CI manuscript pages were reviewed. Portable clones pass all hashes. Final evidence documentation is ready; release only from the accepted tree. After this release, plan the next original Structural extension in the portfolio, retaining all component histories.

## Day 6: executable manuscript acceptance, 26 October 2026

Branch `feat/manuscript-evidence-gates` adds stale-table detection and a strict
nine-file manuscript manifest/page-count verifier, including independent CI PDF
inspection. Eight mutation/acceptance tests supplement the existing numerical
baseline. Local results: 302 Python tests, four C++17 CTests, 209 import hashes
and all recorded metrics pass. The numerical paper is unchanged and its three
pages were visually reviewed again. Final hosted evidence must pass before
merging and publishing v0.1.0. No original component files were changed.

Day-6 code CI 40409714131 passed all three jobs. Downloaded Linux/Windows metrics, all three artifact digests, portable checkouts and all six local/CI manuscript pages have been checked. Release may proceed after the evidence-only documentation commit is accepted; no numerical changes accompany that commit.
