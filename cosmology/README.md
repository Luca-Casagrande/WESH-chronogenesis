# WESH | Paper II · Cosmological tests

**Luca Casagrande** · [WESH v2.1](https://doi.org/10.5281/zenodo.25281822)

The calculations follow the bilocal activity law from the two-site model to
observables on the past light cone. Sprint 1 uses simulated observations.
Sprints 2 and 3 use the measured BAO distances, supernova light curves,
compressed acoustic CMB information and primordial abundances.

| Sprint | Calculation and technical notes (English) | Stored outputs |
|:---:|---|---|
| 0 | [Causal volumes, stochastic transfer and 13 mathematical checks](SPRINT0.txt) | [Convergence log](tests/test_sprint0_math.log) |
| 1 | [DESI DR2 forecasts, geometry and acoustic response](SPRINT1.txt) | [BAO](tests/test_sprint1_desi.log) · [Geometry and acoustic response](tests/test_sprint1_extensions.log) |
| 2 | [Joint inference with a positive mean term](SPRINT2.txt) | [Five-model comparison](tests/test_sprint2_fit.log) · [Prior sensitivity](tests/test_sprint2_sensitivity.log) · [Chains, covariance matrices and reconstructions](results/sprint2/) |
| 3 | [Coupled evolution with a zero mean term](SPRINT3.txt) | [Survival and acceleration](results/sprint3/prior.csv) · [Likelihood by rate](results/sprint3/rate.csv) · [Numerical diagnostics](tests/zero_summary.log) · [Tail checks](tests/zero_temper.log) |

## Verify the snapshot offline

Run from the repository root with Python 3.12. The command uses only the
standard library. It checks the distributed files, restores the Pantheon+
covariance from XZ if absent, and verifies the four sprint manifests and the Paper II diagnostics.
An existing matrix is checked in place. A mismatch stops the verification.

~~~sh
python -B -m cosmology.verify_snapshot
~~~

The checkout includes all input data. The restored covariance is excluded
from Git. Its SHA-256 digest is the original release digest used by
[pantheon.py](pantheon.py). The manifest at the repository root covers the
compressed file. The individual manifests cover the analysis inputs.

## Reproduce the checks

The reference runs used Linux and Python 3.12.16. Use a fresh environment
with the [pinned numerical dependencies](requirements-sprint2.txt).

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
The first command rebuilds only the WESH-Z transfer grid in a separate directory.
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
and at zero, with the original geometry prior. Removing the angle alone
retains the marginal Planck density block. These changes do not add.
The sign and increment events refer to distinct pairs of contrasts of the
same history. Their odds ratios compare posterior and prior within WESH-Z.

[Figure source](make_figures.py) reads the archived forecasts and reconstruction.
To regenerate the four vector PDFs and 400 dpi PNGs, install Matplotlib 3.10.8
in the same environment and run the following command.

~~~sh
python -B -m cosmology.make_figures --out work/figures
~~~

## Reading the results

* **Sprint 1.** F1 tests for fluctuations against a fixed background without
  a signal. F2 tests two activity laws at matched late response. The power
  depends on which geometry parameters are known.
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

For an exact reference, cite the Git commit of this snapshot alongside the
[foundational paper](https://doi.org/10.5281/zenodo.25281822).
