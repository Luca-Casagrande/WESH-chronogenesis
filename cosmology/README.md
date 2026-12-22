# Paper II · Chronogenesis confronts cosmology

*Quantum-Zeno activity, causal covariance, and multi-probe tests of an age-weighted Everpresent Λ*

**Luca Casagrande** · [Repository map](../README.md) · [WESH v2.1](https://doi.org/10.5281/zenodo.25281822) · [Numerical revision `d04d38313a80`](https://github.com/Luca-Casagrande/WESH-chronogenesis/tree/d04d38313a80fc3a18a71356bca05a63f86c33b8/cosmology)

[Verify the files](#verify-the-snapshot-offline) · [Reproduce the checks](#reproduce-the-checks) · [Diagnostics by section](#paper-ii-diagnostics) · [Figures](#figures) · [Data sources](#inputs)

The first two studies derive the causal covariance and forecast what
DESI DR2 can resolve. The last two use measured distances, supernova
light curves, compressed Planck acoustic information and primordial
abundances. They treat the positive and zero mean cosmological terms
separately.

| Sprint | Calculation and technical notes (English) | Stored outputs |
|:---:|---|---|
| 0 | [Causal volumes, stochastic transfer and 13 mathematical checks](SPRINT0.txt) | [Convergence log](tests/test_sprint0_math.log) |
| 1 | [DESI DR2 forecasts, geometry and acoustic response](SPRINT1.txt) | [BAO](tests/test_sprint1_desi.log) · [Geometry and acoustic response](tests/test_sprint1_extensions.log) |
| 2 | [Joint inference with a positive mean term](SPRINT2.txt) | [Five-model comparison](tests/test_sprint2_fit.log) · [Prior sensitivity](tests/test_sprint2_sensitivity.log) · [Chains, covariance matrices and reconstructions](results/sprint2/) |
| 3 | [Coupled evolution with a zero mean term](SPRINT3.txt) | [Survival and acceleration](results/sprint3/prior.csv) · [Likelihood by rate](results/sprint3/rate.csv) · [Numerical diagnostics](tests/zero_summary.log) · [Tail checks](tests/zero_temper.log) |

## Verify the snapshot offline

Run from the repository root with Python 3.12. The command uses only the
standard library. It checks the distributed files, restores the Pantheon+
covariance from XZ if absent, and verifies the four sprint manifests
and the Paper II diagnostics.
An existing matrix is checked in place. A mismatch stops the verification.

~~~sh
python -B -m cosmology.verify_snapshot
~~~

The checkout includes all input data. The restored covariance is excluded
from Git. Its SHA-256 digest is the original release digest used by
[pantheon.py](pantheon.py). The manifest at the repository root covers the
compressed file. The individual manifests cover the analysis inputs.

## Reproduce the checks

The reference runs used Linux and Python 3.12.16. After verification,
use a fresh environment with the [pinned numerical dependencies](requirements-sprint2.txt).

~~~sh
python -m pip install -r cosmology/requirements-sprint2.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m cosmology.tests.test_sprint0_math
python -B -m cosmology.sprint1
python -B -m cosmology.tests.replay_sprint2
python -B -m cosmology.tests.replay_sprint3
~~~

The Sprint 1 command runs the DESI forecasts and acoustic checks in sequence.
It includes the Monte Carlo calibration. The two replay commands check stored
results. Sprint 3 also repeats one likelihood node. For full regeneration,
the Sprint 2 and Sprint 3 notes give commands that write to a separate
directory under `work/`. Keep the distributed outputs intact for comparison.

## Paper II diagnostics

| Section | Calculation | Output |
|---|---|---|
| 4.2, 6.2, 7.2 | [Noise-free power, history bound and mixing scale](limits.py) | [Limits](tests/limits.log) |
| 5.3 | [Sensitivity to omitting each probe](probe_omission.py) | [Geometry integrals](tests/probe_omission.log) |
| 5.4 | [Direct integration over five amplitude priors](prior_quadrature.py) | [Convergence](tests/prior_quadrature.log) |
| 5.5 | [Joint stress signs and increments of U](joint_crossing.py) | [Posterior probabilities](tests/joint_crossing.log) |

Run these commands after snapshot verification and installation of the Sprint 2 dependencies.
The grid command rebuilds only the WESH-Z transfer grid in a separate directory.
The posterior calculation uses the archived parameter weights and reconstructs the
cross-epoch covariance directly from the transfer equations.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m cosmology.sprint2_grid work/grid WESH-Z
python -B -m cosmology.limits
python -B -m cosmology.probe_omission work/grid
python -B -m cosmology.prior_quadrature work/grid
python -B -m cosmology.joint_crossing
~~~

The omission tests compare the same retained observations at fixed amplitude
and at zero, with the original geometry prior. Removing the acoustic angle alone
retains the marginal Planck density block. The effects of omitting
individual probes are not additive.
At `σ_Z = 0.002`, the geometry-integrated log likelihood gain changes
from **+1.732** to **−0.662** when DESI BAO are omitted.

The [joint reconstruction](joint_crossing.py) retains the covariance
between epochs. The following probabilities average over geometry.
Odds multipliers compare posterior and prior within WESH-Z.

| History event | Prior | Posterior | Odds multiplier |
|---|---:|---:|---:|
| Stress reversal, D(0.7) < 0 < D(0) | 22.18% | 49.19% | 3.40 |
| U(0.5) exceeds both U(1) and U(0) | 16.08% | 71.34% | 13.0 |

The second event measures a net rise and fall across two redshift
intervals. The crossing near z = 0.62 in Figure 4 refers to the mean history.

## Figures

Each image opens at full resolution. The links below it lead to the
numerical inputs.

| 1 · DESI DR2 forecast power | 2 · Acoustic response |
|:---:|:---:|
| [![Power as a function of Zeno amplitude and geometry constraints](figures/fig1.png)](figures/fig1.png) | [![Rms shifts of the acoustic scales at matched late response](figures/fig2.png)](figures/fig2.png) |
| [BAO forecast](tests/test_sprint1_desi.log) · [Geometry](tests/test_sprint1_extensions.log) | [Sound horizon and distances](tests/test_sprint1_extensions.log) |

| 3 · Geometry-integrated likelihood | 4 · Reconstructed history |
|:---:|:---:|
| [![Log likelihood relative to ΛCDM at fixed amplitude for WESH-Z and WESH-C](figures/fig3.png)](figures/fig3.png) | [![Source, response and equation of state on the reconstructed history](figures/fig4.png)](figures/fig4.png) |
| [Amplitude scan](tests/test_sprint2_sensitivity.log) | [Fields and pointwise intervals](results/sprint2/WESH-Z_path.csv) |

The [plotting script](make_figures.py) reads three logs and one CSV file.
Regenerate all four vector PDFs and 400 dpi PNGs without fitting a model.

~~~sh
python -m pip install matplotlib==3.10.8
python -B -m cosmology.make_figures --out work/figures
~~~

## Reading the results

* **Sprint 1.** F1 tests the Zeno law against ΛCDM with no stochastic signal. F2 tests two activity laws at matched late response. The power
  depends on which geometry parameters are known. With fixed geometry,
  `σ_Z = 0.002` and size 5%, F1 and F2 have 80.83% and 19.94% power.
  Restricting F2 to three radial contrasts (F3) gives 6.52% power.
* **Sprint 2.** Compare [maximum likelihood and evidence](tests/test_sprint2_fit.log)
  alongside the [calibration](tests/test_sprint2_calibration.log). The
  [Wiener reconstruction](results/sprint2/WESH-Z_path.csv) gives pointwise
  summaries. The low-multipole [ISW calculation](tests/test_sprint2_isw.log)
  is a separate sensitivity study.
* **Sprint 3.** The denominator for survival and acceleration is the number
  of histories started. The evidence uses all 117 nodes in
  [main.csv](results/sprint3/main.csv). The two low-ESS points in
  [stress.csv](results/sprint3/stress.csv) lie outside the integration range.
  Their [sequential sampling runs](results/sprint3/anneal/) check the tails
  separately. The two individual histories illustrate conditional fits.

## Inputs

* [DESI DR2](datasets.py) and [Pantheon+](pantheon.py) record the source
  commits, file names and SHA-256 digests.
* [Acoustic compression and CAMB tables](cmb_prior.py) and
  [primordial abundances](bbn.py) specify the observables and assumptions.
* Sprint 0 reads the six redshifts in the [v2.1 radial table](../zeno/desi_dr2_radial.csv).

The files cited as `c528960e14bd` in [Paper II](https://doi.org/10.5281/zenodo.25544255), Ref. 23,
are identical to those in [revision `d04d38313a80`](https://github.com/Luca-Casagrande/WESH-chronogenesis/tree/d04d38313a80fc3a18a71356bca05a63f86c33b8/cosmology).
The code, inputs, logs and chains on `main` match that revision.
