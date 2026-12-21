# WESH chronogenesis

## Paper II · Cosmological tests

The [cosmology package](cosmology/README.md) contains the calculations,
observational inputs, numerical results and verification logs for Sprints 0–3.
From the repository root, run `python -B -m cosmology.verify_snapshot` to
verify the files and restore the Pantheon+ covariance offline.

The original [v2.1.0 supplement](https://github.com/Luca-Casagrande/WESH-chronogenesis/tree/v2.1.0)
remains available at its release tag. The sections below describe that supplement.

## Reproducibility supplement · Online Resource 1

**Luca Casagrande** · Independent researcher, Portogruaro, Italy  
ORCID: [0009-0007-6645-2316](https://orcid.org/0009-0007-6645-2316)

Computational companion to **A dissipative time-field completion of
Wheeler–DeWitt dynamics: chronogenesis and a conserved cosmological response**.

The **23 verification programs** cover the finite event model, the conserved
cosmological response, causal-volume statistics and the compressed
primordial-abundance benchmark.

## Version 2.1.0

Three programs in [zeno/](zeno/README.md) connect the bilocal event rate
to the time dependence of the source and its radial BAO covariance.
The original twenty programs and BBN inputs are unchanged.

- `micro21.py` checks the projected mixer, the reduced dynamics and the height
  and position of the activity peak (Sec. 5.5 and Appendix F.1).
- `transfer.py` compares the inherited BBN dispersion at a matched late
  response. The predicted radial covariance ratio is **0.66523** for linear
  activity and **1** for constant activity on the specified reference geometry.
- `sample_history.py` checks the covariance of the jointly sampled source
  and response (Sec. 10.2 and Appendix G.5).

The worked example uses `sigma_Z = 0.002`. The reference table in
`zeno/epochs.csv` uses `sigma_Z = 0.020`. See the [output guide](zeno/README.md)
for the corresponding JSON fields and the six DESI DR2 radial inputs.

**23/23 programs passed** in the [recorded run](run_summary.json) with Python 3.12.16.
See the [verification report](VERIFICATION_REPORT.md) for per-program logs
and the [source manifest](source_manifest.json) for the SHA-256 digest of the
WESH v2.1 manuscript.

## Version 2.0.0 archive

This version aligns six programs with `main_40_armonizzato.tex`; the other
fourteen programs and the BBN inputs are unchanged. The manuscript source is
identified by SHA-256 in `source_manifest.json` and is not redistributed.

- The entanglement gate averages conditional pair correlations, weighted by
  capped negativity, over the law and then takes one half the trace norm.
  It depends on the law, not just its barycenter.
- Vertex response weights are zero: vertex events calibrate time while edge
  innovations supply the curvature response (Proposition 4.5).
- The Bell realization has
  `sigma_eff^2 = (r_bi * w_bi^2 / 2) * q * (1-q)`, with no local floor.
  The aligned active stationary sector is checked through the finite identities
  of Proposition 5.3; its unique barycenter does not imply a unique phase law.
- The Appendix C examples use the updated finite constants and `W_1` estimates
  for frozen-flow approximation and initial-law stability. The short coupling
  exposure is intentionally `0.1`.

The BBN endpoint is unchanged. Its amplitude-bound consequences are approximately
`r_bi*w_bi^2 <= 1.0e-7` at `q=1/2`, `q*(1-q) <= 2.5e-8` at unit coupling,
and `(1-q)/2 <= 1.25e-8` near alignment at unit coupling.
See the [archived verification record](https://github.com/Luca-Casagrande/WESH-chronogenesis/blob/v2.0.0/VERIFICATION_REPORT.md) for that execution.

## Run the checks

Use Python 3.10 or newer in a virtual environment. To check a fresh copy
and then run all 23 programs, use

```sh
python -B verify_integrity.py
python -m pip install -r requirements.txt
python -B run_all.py --jobs 1
```

To reproduce the recorded environment, use Python 3.12.16 and install
`requirements-tested.txt` in place of `requirements.txt`.
All scientific checks run locally without network access or GPU/QPU
hardware. `run_all.py` works from any working directory. It verifies the explicit
script inventory, writes a log beside each program, regenerates the numerical
outputs and records execution status in `run_summary.json`. It exits nonzero on
missing, failed or timed-out checks. `tested_environment.json` records the actual
versions and platform. Re-running overwrites the supplied generated outputs.

On a freshly extracted copy, `python verify_integrity.py` checks the delivered
snapshot against `SHA256SUMS.txt`. Regenerating outputs changes execution times
and may change last-place floating-point digits, so verify integrity before
re-running the suite. See `VERIFICATION_REPORT.md` for the supplied run.

For example, to reproduce the BBN calculations alone:

```sh
python section09/verify_wesh_section9.py
```

## What the package contains

| Path | Content |
|---|---|
| `section02`–`section05` | Physical lifts, event law, time changes, matching and Bell realization |
| `section06`–`section09` | Conserved response, cosmology, inherited radiation and BBN calculations |
| `appendixE`, `appendixG`, `appendixEG` | Geometric modes, cosmological integrals and statistical checks |
| `extensions` | Current-manuscript algebra, flow bounds, activity/purity and relaxation checks |
| [`zeno/`](zeno/README.md) | Bilocal activity, response covariance, radial DESI DR2 inputs and outputs |
| `inputs/BBN_inputs.json` | Observational values and benchmark assumptions |
| `MANUSCRIPT_MAP.md` | Program-to-equation correspondence and exact coverage |
| `run_summary.json`, `tested_environment.json` | Recorded execution and environment for 2.1.0 |
| `SHA256SUMS.txt`, `source_manifest.json` | File integrity and input-source provenance |

## Primordial-abundance benchmark

The documented source is T.-H. Yeh et al., *The LBT Yp Project. V. Cosmological
Implications of a New Determination of Primordial 4He*, **Astrophysical Journal
1008, 241 (2026)**, DOI [10.3847/1538-4357/ae879c](https://doi.org/10.3847/1538-4357/ae879c).
The adopted input is Table 2, **BBN+Yp+D**, together with the central abundance
scalings in Eqs. (8)–(9). The BBN+CMB row is not used.

For fifty e-folds of ideal radiation, zero initial response and thermal transfer
factor one, the one-history Gaussian-compression test gives

```text
sigma_95 = 1.1169466252e-4
B(50)    = 8383.37677099
```

This is a nominal 95% confidence endpoint in the stated sampling model. The
separate typical-history tolerance is approximately `1.82351e-5`; the suite
reports both quantities and the associated coverage and template diagnostics.

The source PDF is not redistributed. Numerical inputs are explicitly recorded
in this package. An optional source-text check can be run on a separately
obtained publisher PDF:

```sh
python -m pip install -r requirements-optional.txt
python section09/verify_wesh_section9_refinement.py --published-pdf PATH_TO_PDF
```

The default suite does not re-fetch or re-verify the publisher PDF.

## Scope and citation

These are computational checks of the specified models and calculations. The
analytic proofs are in the manuscript. Synthetic samples are labelled in the
programs; the package contains no new observational measurements, hardware
experiments or nuclear-network/CMB likelihood calculation.

Please cite the manuscript and the exact archived release used for reproduction.
`CITATION.cff` supplies authorship and package metadata.
The package version is `2.1.0`. It carries no implication of manuscript acceptance.
