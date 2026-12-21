# WESH chronogenesis

**Luca Casagrande** · Independent researcher, Portogruaro, Italy · [ORCID 0009-0007-6645-2316](https://orcid.org/0009-0007-6645-2316)

The Weak Entanglement Symmetry Hypothesis (WESH) relates the emergence of
physical time to discrete quantum events. This repository follows the
bilocal event rate from the two-site dynamics to its cosmological tests.

| Work | Read | Reproduce |
|---|---|---|
| **WESH v2.1** · Chronogenesis and the conserved cosmological response | [Paper on Zenodo](https://doi.org/10.5281/zenodo.25281822) · [Equations and code](MANUSCRIPT_MAP.md) | [Software v2.1.0][v21] · [23 verification programs](VERIFICATION_REPORT.md) |
| **Paper II** · Cosmological tests | [Analysis guide][guide] · [Results by sprint](#paper-ii) | [Numerical snapshot][snapshot] · [Working branch][branch] |

## Paper II

The numerical results are available while the manuscript is in preparation.
Sprint 1 uses simulated observations. Sprints 2 and 3 use DESI DR2 baryon acoustic
oscillations, Pantheon+ supernovae, compressed CMB acoustic constraints and
primordial abundances.

| Sprint | Analysis · technical notes in Italian | Results |
|:---:|---|---|
| 0 | [Light-cone volumes, causal covariance and transfer][s0] | [13 mathematical checks][log0] |
| 1 | [DESI DR2 forecasts, geometry and acoustic response][s1] | [BAO forecasts][bao] · [Acoustic response][acoustic] |
| 2 | [Joint inference with a positive mean cosmological term][s2] | [Five-model comparison][fit] · [Prior sensitivity][prior] · [Wiener reconstruction][path] |
| 3 | [Coupled evolution with a zero mean cosmological term][s3] | [Survival and acceleration][survival] · [Marginal likelihood by rate][rate] · [Numerical checks][checks] |

The table points to [commit `76eee12`][snapshot]. The [reproduction guide][guide]
covers offline data preparation, the [integrated Sprint 1 forecast][forecast] and the
stored results for Sprints 2 and 3.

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

For WESH v2.1, cite the [Zenodo paper](https://doi.org/10.5281/zenodo.25281822)
and the [software release][v21]. For the Paper II calculations, include the
[exact commit][snapshot] used for reproduction.

[Citation metadata](CITATION.cff) · [Release history](RELEASE_NOTES.md) · [Version 2.0.0 archive][v20] · [File checksums](SHA256SUMS.txt)

[v21]: https://github.com/Luca-Casagrande/WESH-chronogenesis/tree/v2.1.0
[v20]: https://github.com/Luca-Casagrande/WESH-chronogenesis/tree/v2.0.0
[branch]: https://github.com/Luca-Casagrande/WESH-chronogenesis/tree/paper-ii/cosmology
[snapshot]: https://github.com/Luca-Casagrande/WESH-chronogenesis/tree/76eee124c8321d54c016d0148a288bcbc6be57a6
[guide]: https://github.com/Luca-Casagrande/WESH-chronogenesis/blob/76eee124c8321d54c016d0148a288bcbc6be57a6/cosmology/README.md
[forecast]: https://github.com/Luca-Casagrande/WESH-chronogenesis/blob/76eee124c8321d54c016d0148a288bcbc6be57a6/cosmology/sprint1.py
[s0]: https://github.com/Luca-Casagrande/WESH-chronogenesis/blob/76eee124c8321d54c016d0148a288bcbc6be57a6/cosmology/SPRINT0.txt
[s1]: https://github.com/Luca-Casagrande/WESH-chronogenesis/blob/76eee124c8321d54c016d0148a288bcbc6be57a6/cosmology/SPRINT1.txt
[s2]: https://github.com/Luca-Casagrande/WESH-chronogenesis/blob/76eee124c8321d54c016d0148a288bcbc6be57a6/cosmology/SPRINT2.txt
[s3]: https://github.com/Luca-Casagrande/WESH-chronogenesis/blob/76eee124c8321d54c016d0148a288bcbc6be57a6/cosmology/SPRINT3.txt
[log0]: https://github.com/Luca-Casagrande/WESH-chronogenesis/blob/76eee124c8321d54c016d0148a288bcbc6be57a6/cosmology/tests/test_sprint0_math.log
[bao]: https://github.com/Luca-Casagrande/WESH-chronogenesis/blob/76eee124c8321d54c016d0148a288bcbc6be57a6/cosmology/tests/test_sprint1_desi.log
[acoustic]: https://github.com/Luca-Casagrande/WESH-chronogenesis/blob/76eee124c8321d54c016d0148a288bcbc6be57a6/cosmology/tests/test_sprint1_extensions.log
[fit]: https://github.com/Luca-Casagrande/WESH-chronogenesis/blob/76eee124c8321d54c016d0148a288bcbc6be57a6/cosmology/tests/test_sprint2_fit.log
[prior]: https://github.com/Luca-Casagrande/WESH-chronogenesis/blob/76eee124c8321d54c016d0148a288bcbc6be57a6/cosmology/tests/test_sprint2_sensitivity.log
[path]: https://github.com/Luca-Casagrande/WESH-chronogenesis/blob/76eee124c8321d54c016d0148a288bcbc6be57a6/cosmology/results/sprint2/WESH-Z_path.csv
[survival]: https://github.com/Luca-Casagrande/WESH-chronogenesis/blob/76eee124c8321d54c016d0148a288bcbc6be57a6/cosmology/results/sprint3/prior.csv
[rate]: https://github.com/Luca-Casagrande/WESH-chronogenesis/blob/76eee124c8321d54c016d0148a288bcbc6be57a6/cosmology/results/sprint3/rate.csv
[checks]: https://github.com/Luca-Casagrande/WESH-chronogenesis/blob/76eee124c8321d54c016d0148a288bcbc6be57a6/cosmology/tests/zero_summary.log
