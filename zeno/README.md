# Bilocal activity and the conserved cosmological response

Run from the root of the WESH chronogenesis repository with the repository
dependencies installed. Keep Python assertions enabled.

```sh
python -B zeno/micro21.py
python -B zeno/transfer.py
python -B zeno/sample_history.py
```

All inputs are local. The scripts write beside their source files. Runs can
differ in the last floating-point digits across numerical libraries.

## Two-site dynamics (Sec. 5.5 and Appendix F.1)

`micro21.py` writes `micro21.json`. It compares the reduced equations with an
independent density-matrix integration and records a finite-step particle
diagnostic. The reduced solver evolves D = 1 − q from zero with the mean pair
count as a passive integral. All peak tests reuse the same gate and dynamics.

In `mixer_and_peak`, the projected double commutator is checked against
−√2 P² X / 3 at P = 1.7. For r = 1.5 the reported activity is A/(r w²) = C(1 − q).

| ε | Evaluation | Normalized activity | q at peak |
|---|---|---:|---:|
| 0.1 | Numerical peak | 0.12766077 | 0.49699150 |
| 1/8 | Numerical peak | 0.12916653 | 0.49520697 |
| 2 | Value at u = π/16 | 0.28966128 | — |

For the first two rows, the code checks the invariant region on 4,000 samples
over [0, 40], refines the largest sampled value by dense interpolation and
checks both the height and the position in q. Once q(40) < 1/2, the analytic
bound (1 + 16 ε²) q(40) (1 − q(40)) / 2 bounds all later activity in these
units. The code checks that it lies below the measured peak. The global proof
is in Appendix F.1. The last row is a separate numerical example outside the
hypothesis ε ≤ 1/8. Its value exceeds 1/4 at the specified time.

## Cosmological transfer (Sec. 10.2 and Appendix G.5)

`transfer.py` writes `transfer.json` and `epochs.csv`. The input
`desi_dr2_radial.csv` contains six radial D_H/r_d values and their quoted
standard deviations from DESI DR2 Results II, [Table IV](https://doi.org/10.1103/tr6y-kpc6).
The redshifts are in chronological order.

| Quantity | Field in transfer.json | Reference value |
|---|---|---:|
| Linear activity, radial covariance ratio | `radial.ratio` | 0.66523276 |
| Constant activity, radial covariance ratio | `stationary.ratio` | 1 |
| Matched rms Y at z = 0.934 | `dr2_radial.target_Y` | 0.03864554 |
| Inherited BBN dispersion, linear activity | `dr2_radial.linear_inherited_N` | 1.09810e−9 |
| Inherited BBN dispersion, matched constant activity | `dr2_radial.stationary_N_same_Y` | 4.48 |

Use `dr2_radial` for the worked example at σ_Z = 0.002. The field
`twice_logL_relative_to_null` stores twice the Gaussian log-likelihood
difference. The reference tables in `epochs.csv` and the top-level `bbn`
and `dust` calculations use σ_Z = 0.020. For the linear profile, divide
the corresponding rms values by ten to recover the worked normalization.
The radial example fixes the reference geometry and ruler and uses diagonal
measurement noise. The covariance ratio is a model prediction.

`sample_history.py` imports `transfer.py`, checks the implied response
covariance on two redshift grids and prints a seeded Gaussian sampling
diagnostic. It uses σ_Z = 0.002 and writes to standard output.
