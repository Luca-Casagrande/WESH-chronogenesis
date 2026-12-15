# WESH chronogenesis 2.1.0 verification record

**23/23 programs passed** in 25.116 seconds.
The run completed at `2026-12-15T23:06:37.861883+00:00` (UTC).

```sh
python -B run_all.py --jobs 1
```

The [run summary](run_summary.json) records the exit status and elapsed time
of each program. The [environment](tested_environment.json) was
`Linux-6.18.64-x86_64-with-glibc2.41` with Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0,
SymPy 1.14.0 and mpmath 1.3.0. The installed library versions
are listed in [requirements-tested.txt](requirements-tested.txt).

The [source manifest](source_manifest.json) identifies the manuscript and
the distributed scripts. The [2.0.0 verification record](https://github.com/Luca-Casagrande/WESH-chronogenesis/blob/v2.0.0/VERIFICATION_REPORT.md)
is preserved with the earlier release.

## Bilocal activity and response

| Program | Result | Recorded check |
|---|---|---|
| [`micro21.py`](zeno/micro21.py) | PASS | Normalized peak 0.12766077 at q = 0.49699150 for ε = 0.1 |
| [`transfer.py`](zeno/transfer.py) | PASS | Radial covariance ratio 0.66523276 for linear activity |
| [`sample_history.py`](zeno/sample_history.py) | PASS | Maximum relative covariance error below 5 × 10⁻¹³ on both grids |

See [the Zeno output guide](zeno/README.md) for parameters, data sources and
the distinction between the two normalizations.

## Program logs

Each program name links to the log from this run.

| Program | Result | Seconds |
|---|---|---:|
| [`appendixE/verify_wesh_appendixE.py`](appendixE/verify_wesh_appendixE.log) | PASS | 2.296 |
| [`appendixEG/verify_review_refinements.py`](appendixEG/verify_review_refinements.log) | PASS | 0.661 |
| [`appendixG/verify_wesh_appendixG.py`](appendixG/verify_wesh_appendixG.log) | PASS | 1.287 |
| [`extensions/verify_current_results.py`](extensions/verify_current_results.log) | PASS | 1.075 |
| [`section02/verify_lifts_and_primitives.py`](section02/verify_lifts_and_primitives.log) | PASS | 0.421 |
| [`section02/verify_section2.py`](section02/verify_section2.log) | PASS | 0.094 |
| [`section03/verify_event_record.py`](section03/verify_event_record.log) | PASS | 0.669 |
| [`section03/verify_section3.py`](section03/verify_section3.log) | PASS | 0.837 |
| [`section04/verify_matching.py`](section04/verify_matching.log) | PASS | 0.092 |
| [`section04/verify_time_change.py`](section04/verify_time_change.log) | PASS | 0.075 |
| [`section05/verify_additions.py`](section05/verify_additions.log) | PASS | 1.525 |
| [`section05/verify_section5.py`](section05/verify_section5.log) | PASS | 0.790 |
| [`section06/verify_section6_refinements.py`](section06/verify_section6_refinements.log) | PASS | 0.434 |
| [`section06/verify_wesh_section6.py`](section06/verify_wesh_section6.log) | PASS | 3.792 |
| [`section07/verify_section7_refinements.py`](section07/verify_section7_refinements.log) | PASS | 0.478 |
| [`section07/verify_wesh_section7.py`](section07/verify_wesh_section7.log) | PASS | 1.227 |
| [`section08/verify_section8_refinements.py`](section08/verify_section8_refinements.log) | PASS | 1.443 |
| [`section08/verify_wesh_section8.py`](section08/verify_wesh_section8.log) | PASS | 1.030 |
| [`section09/verify_wesh_section9.py`](section09/verify_wesh_section9.log) | PASS | 0.977 |
| [`section09/verify_wesh_section9_refinement.py`](section09/verify_wesh_section9_refinement.log) | PASS | 0.671 |
| [`zeno/micro21.py`](zeno/micro21.log) | PASS | 3.406 |
| [`zeno/sample_history.py`](zeno/sample_history.log) | PASS | 0.565 |
| [`zeno/transfer.py`](zeno/transfer.log) | PASS | 1.252 |

## Reproduced BBN benchmark

| Quantity | Value |
|---|---:|
| B(50) | 8383.376770994 |
| Nominal 95% one-history endpoint | 0.000111694662524 |
| Inherited species-equivalent rms at endpoint | 0.936378439244 |
| Inherited radiation-fraction rms at endpoint | 0.152433699412 |
| Linear speed-up rms at endpoint | 0.0762168497059 |

For constant activity the Section 5 checks apply this endpoint to
`sigma_eff^2 = (r_bi*w_bi^2/2)*q*(1-q)`:

| Amplitude-bound consequence | Reproduced value | Manuscript rounding |
|---|---:|---:|
| Coupling bound at q=1/2 | 9.980558108996e-08 | 1.0e-7 |
| q(1-q) bound at unit coupling | 2.495139527249e-08 | 2.5e-8 |
| Misaligned occupation bound near alignment, unit coupling | 1.247569763624e-08 | 1.25e-8 |

The last row is the near-alignment approximation stated in the manuscript;
the additions program also checks the exact root.

## Alignment and scope

The updated checks use the law average of negativity-weighted conditional pair
correlations, zero vertex response weights, no state-independent local floor,
and the finite identities for Propositions 4.5 and 5.3. Appendix C exercises
the updated finite constants and `W_1` flow estimates; the coupling exposure
`0.1` is intentional. `MANUSCRIPT_MAP.md` lists the corresponding stable labels.

The BBN benchmark uses the inputs and assumptions in `inputs/BBN_inputs.json`.
The optional publisher-PDF provenance check was not run in this execution.
The programs check consistency of the declared finite models and selected
numerical examples. The general analytic proofs remain in the manuscript.
