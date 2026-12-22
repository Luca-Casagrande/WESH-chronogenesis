# WESH chronogenesis

**Luca Casagrande** · Independent researcher, Portogruaro, Italy · [ORCID 0009-0007-6645-2316](https://orcid.org/0009-0007-6645-2316)

The Weak Entanglement Symmetry Hypothesis (WESH) relates physical time
to discrete quantum events in a closed Wheeler–DeWitt system. For an
initially aligned pair in the quantum Zeno regime, local clocks retain
their rate while the bilocal event rate grows approximately linearly
with proper age. The two papers trace the consequences of this difference
from the two-site dynamics to cosmological observations.

| Paper | Theory and results | Reproduction |
|---|---|---|
| **I · WESH v2.1** | [Manuscript on Zenodo](https://doi.org/10.5281/zenodo.25281822) · [Equation map](MANUSCRIPT_MAP.md) | [Software v2.1.0][v21] · [23 checks](VERIFICATION_REPORT.md) |
| **II · Chronogenesis confronts cosmology** | [Numerical results](#paper-ii) · [Four figures](cosmology/README.md#figures) | [Analysis guide](cosmology/README.md) · [Numerical revision][snapshot] |

## Paper II

*Chronogenesis confronts cosmology: quantum-Zeno activity, causal covariance, and multi-probe tests of an age-weighted Everpresent Λ*

The joint analysis combines DESI DR2 distances, 1,590 Pantheon+ light
curves, compressed Planck acoustic constraints and primordial helium
and deuterium abundances. The joint likelihood averages over stochastic
histories shared by all four probes.

[![Figure 3. The geometry-integrated log likelihood peaks at +1.732 for age-weighted activity and decreases over the sampled constant-activity range.](cosmology/figures/fig3.png)](cosmology/tests/test_sprint2_sensitivity.log)

**Figure 3.** The [geometry-integrated likelihood](cosmology/tests/test_sprint2_sensitivity.log)
for WESH-Z peaks on the sampled grid at `σ_Z = 0.0020`, reaching
**5.65 times** the ΛCDM value.
Integrating over amplitude with the paper's main prior gives a
[Bayes factor of **3.77**](cosmology/tests/prior_quadrature.log).
The panels use different amplitude scales. Shading marks the range of
late-time rms response common to both models.

| Sprint | Technical notes | Numerical results |
|:---:|---|---|
| 0 | [Causal volumes and stochastic transfer](cosmology/SPRINT0.txt) | [13 mathematical checks](cosmology/tests/test_sprint0_math.log) |
| 1 | [DESI DR2 forecasts](cosmology/SPRINT1.txt) | [BAO power](cosmology/tests/test_sprint1_desi.log) · [Geometry and acoustic response](cosmology/tests/test_sprint1_extensions.log) · [Zero-noise limits](cosmology/tests/limits.log) |
| 2 | [Joint inference with a positive mean Λ](cosmology/SPRINT2.txt) | [Five models](cosmology/tests/test_sprint2_fit.log) · [Probe omissions](cosmology/tests/probe_omission.log) · [Joint history probabilities](cosmology/tests/joint_crossing.log) |
| 3 | [Coupled dynamics with zero mean Λ](cosmology/SPRINT3.txt) | [Survival and acceleration](cosmology/results/sprint3/prior.csv) · [Likelihood by rate](cosmology/results/sprint3/rate.csv) · [Evidence](cosmology/tests/zero_summary.log) |

### Verify the data

Run from the repository root in a fresh checkout. Python 3.12 and its
standard library suffice for the offline integrity check and restoration
of the Pantheon+ covariance.

```sh
python -B -m cosmology.verify_snapshot
```

The [analysis guide](cosmology/README.md) lists the dependencies and
commands for reproducing the figures, forecasts, fits and diagnostics.
Reference 23 of [Paper II](https://doi.org/10.5281/zenodo.25544255) cites `c528960e14bd`.
[Revision `d04d38313a80`][snapshot] has the identical Git tree.
The four plots on `main` were generated from these files.

## WESH v2.1

[*A dissipative time-field completion of Wheeler–DeWitt dynamics: chronogenesis and a conserved cosmological response*](https://doi.org/10.5281/zenodo.25281822)

The [manuscript map](MANUSCRIPT_MAP.md) links each verification program to
its equations and propositions. The [recorded run](run_summary.json) passed
**23 of 23 checks** with [Python 3.12.16](tested_environment.json).

| Subject | Code and data |
|---|---|
| Quantum events and local time | [Physical lifts](section02/) · [Entanglement gate](section03/) · [Time change and matching](section04/) · [Bell realization](section05/) |
| Gravitational response | [Conservation and geometry](section06/) · [FRW dynamics](section07/) · [Causal volumes and radiation](section08/) |
| Big Bang nucleosynthesis (BBN) | [Abundance calculations](section09/) · [Inputs](inputs/BBN_inputs.json) · [Duration sensitivity](section09/duration_sensitivity.csv) |
| Quantum Zeno regime | [Activity](zeno/micro21.py) · [Cosmological transfer](zeno/transfer.py) · [Joint sampling](zeno/sample_history.py) · [Output guide](zeno/README.md) |
| Additional checks | [Appendix E](appendixE/) · [Appendix G](appendixG/) · [E and G refinements](appendixEG/) · [Algebra and flow bounds](extensions/) |

<details>
<summary>Run the 23 programs in the v2.1.0 supplement</summary>

Use a fresh copy of the [v2.1.0 release][v21] and a Python 3.10+ virtual
environment. Verify the files first. The runner replaces the supplied
logs, numerical outputs and execution records.

```sh
python -B verify_integrity.py
python -m pip install -r requirements.txt
python -B run_all.py --jobs 1
```

For the recorded environment, use Python 3.12.16 and
[requirements-tested.txt](requirements-tested.txt). The programs run
locally on a CPU. See the [verification report](VERIFICATION_REPORT.md)
for individual logs and the [source manifest](source_manifest.json)
for the manuscript digest.

</details>

<details>
<summary>Radial BAO and primordial-abundance benchmarks</summary>

On the reference geometry, the predicted radial covariance ratio is
**0.66523** for linear activity and **1** for constant activity.
The [radial example](zeno/transfer.py) uses [six DESI redshifts](zeno/desi_dr2_radial.csv) and `sigma_Z = 0.002`.
The [epoch table](zeno/epochs.csv) uses `sigma_Z = 0.020`.
The [output guide](zeno/README.md) identifies the corresponding fields.

The BBN benchmark uses the BBN+Yp+D row of Table 2 and the central abundance
scalings in Eqs. (8)–(9) of [Yeh et al. (2026)](https://doi.org/10.3847/1538-4357/ae879c).
For fifty e-folds of ideal radiation, zero initial response and unit thermal
transfer, the one-history Gaussian compression gives the nominal 95%
endpoint `sigma_95 = 1.1169466252e-4` with `B(50) = 8383.37677099`.
The separate typical-history tolerance is approximately `1.82351e-5`.

```sh
python -B section09/verify_wesh_section9.py
```

An optional source-text check uses a local copy of the publisher PDF.

```sh
python -m pip install -r requirements-optional.txt
python -B section09/verify_wesh_section9_refinement.py --published-pdf PATH_TO_PDF
```

</details>

## Versions and citation

For Paper I, cite [WESH v2.1 on Zenodo](https://doi.org/10.5281/zenodo.25281822)
and [software v2.1.0][v21]. For Paper II, cite the numerical revision
[`d04d38313a80`][snapshot] alongside the manuscript.

[Paper I citation metadata](CITATION.cff) · [Paper I release history](RELEASE_NOTES.md) · [Version 2.0.0 archive][v20] · [File checksums](SHA256SUMS.txt)

[v21]: https://github.com/Luca-Casagrande/WESH-chronogenesis/tree/v2.1.0
[v20]: https://github.com/Luca-Casagrande/WESH-chronogenesis/tree/v2.0.0
[snapshot]: https://github.com/Luca-Casagrande/WESH-chronogenesis/tree/d04d38313a80fc3a18a71356bca05a63f86c33b8/cosmology
