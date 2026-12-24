# WESH chronogenesis

**A closed universe has no clock outside it. Can it produce its own time? And if it does, does the process leave a mark on the expansion we observe?**

The two papers develop a single argument. Under the Weak Entanglement
Symmetry Hypothesis (WESH), two local clocks can tick steadily while
the variance of their difference grows. Paper I follows this distinction
from the Wheeler–DeWitt constraint to a prediction for cosmic expansion.
Paper II tests the prediction against observations at widely separated
epochs.

**Luca Casagrande** · Independent researcher, Portogruaro, Italy · [ORCID](https://orcid.org/0009-0007-6645-2316)

| Paper | Manuscript | Reproduce |
|---|---|---|
| **I · v2.1** | [A dissipative time-field completion of Wheeler–DeWitt dynamics][paper1] | [Equation-to-code map](MANUSCRIPT_MAP.md) |
| **II · v1.0** | [Chronogenesis confronts cosmology][paper2] | [Analysis guide](cosmology/README.md) |

[The argument](#the-argument) · [What the data say](#5-what-the-data-say) · [From expansion back to the clocks](#6-from-expansion-back-to-the-clocks) · [Code](#the-same-argument-in-code) · [Run it](#run-it) · [Cite](#cite)

## The argument

### 1. A universe without a clock

The Wheeler–DeWitt equation $\hat{\mathcal H}\Psi=0$ constrains the
physical state of a closed quantum universe. No external time appears
in it. One can choose part of the universe as a clock and read the rest
against it. We ask how a clock comes to tick in the first place.

Can a physical process within the constraint generate both the changes
of state and the measure of time by which we order them?

### 2. Time made by events

Paper I introduces a quantum time field on a graph that specifies
which sites are neighbours before there is a metric. At each site the
field momentum balances the gravitational–matter generator. Objective
reductions of the field, called **eigentimes**, preserve the
Wheeler–DeWitt constraint. Each generator conserves the global charges
by [WESH–Noether](section02/).

A site records a quadratic function of the field, a pair the difference
between two such records. Each event rate is proportional to the
variance of its record. The [entanglement gate](section03/verify_section3.py)
depends on the full law of conditional states. Two laws with the same
average density matrix can open the gate to different degrees. Separable pairs
contribute nothing, and opposite correlations carried by entangled
pairs can cancel. The law sets the gate. The events regenerate the law.

*Weak* refers to the symmetry of the event law. An individual history
need not share it. The distinction between a law and its realizations
also bears on the problem of time. In a steady laminar flow the pattern
stays fixed while each element of the fluid moves through it. In WESH
the law can remain stationary while individual histories are full of events.

### 3. The link between the two papers

Count the events in a channel $\alpha$. The count $N_\alpha$ splits into
its accumulated intensity $A_\alpha$ and a fluctuation $M_\alpha$ whose
future increments have zero mean given the record so far.

```math
\begin{aligned}
N_\alpha &= A_\alpha + M_\alpha, &
\mathbb{E}[M_\alpha] &= 0,\\
t &= \tau_T \sum_\alpha A_\alpha, &
\mathrm{d}\langle M_\alpha,M_\beta\rangle
&= \delta_{\alpha\beta}\,\mathrm{d} A_\alpha .
\end{aligned}
```

Each channel contributes $\tau_T A_\alpha$ to elapsed time. The same
$A_\alpha$ fixes the predictable quadratic variation of $M_\alpha$.
If time is produced this way, its production carries a noise that can
be calculated. Everything in Paper II starts here.

Which of these fluctuations gravitate? Even without entanglement,
local clocks can tick. In the effective matching of [Paper I, Proposition
4.5][paper1], requiring unentangled laws to produce no curvature noise
is equivalent to assigning zero curvature weight to active single-site
channels. The reason is simple. The counting fluctuations are orthogonal,
so their variances add and cannot cancel.

Single-site events calibrate local proper time. Any factor common to
all rates cancels. What survives is the activity of the pair relative
to its two clocks.

Fluctuations of the pair counts source a curvature term $\zeta$. For a flat, homogeneous and isotropic
universe with separately conserved matter, the response $U$ obeys
the Ahmed–Sorkin [trace equation](section07/) for **Everpresent Λ**,
with $H$ the expansion rate.

```math
\dot U+4HU=4H\zeta .
```

We came to this equation from the problem of time. The clocks now tell
us how the strength of its source can change with age.

### 4. Two clocks that keep the same pace

Take a maximally entangled pair in perfect alignment. The gate is open.
The two local records fluctuate, yet the variance of their difference
is zero. Both clocks tick and the pair is silent.

Coherent mixing takes the sites out of alignment. Frequent local events
slow the departure through the quantum Zeno effect. In the [Zeno regime](zeno/micro21.py)
the clocks retain their rates while, after a brief transient, the
activity of the pair grows in proportion to proper age,
$\mathcal A(\tau)\simeq\kappa_{\mathrm{Z}}\tau$.

With constant activity the radiation variance inherited at Big Bang
nucleosynthesis (BBN) grows with the duration of the preceding radiation
era. With the age law it remains finite back to the origin.

Set σ<sub>Z</sub> = 0.0020 and match both laws to the same 3.86% rms
fractional scatter in $H^2$ at $z=0.934$.

| [Early response at equal late scatter](cosmology/tests/test_sprint1_extensions.log) | Age law (WESH-Z) | Constant activity (WESH-C) |
|---|---:|---:|
| Inherited radiation at BBN, rms equivalent neutrino shift | **1.10 × 10⁻⁹** | 4.48 |
| Sound horizon at recombination, rms fractional shift | **0.0089%** | 21.1% |

For WESH-C, 50 e-folds of radiation domination before the one-second
epoch take the [linear extrapolation beyond its range of validity](cosmology/SPRINT1.txt).
The age law preserves the primordial acoustic ruler even as the distance
to it fluctuates.

The overlap of past light cones fixes which fluctuations two epochs
share. On prescribed nested cones the Gaussian source, conserved response
and distance integral form an [exact three-state Markov process](cosmology/state_space.py).
No separate correlation time is fitted.

At the six DESI DR2 radial redshifts, [Paper I][paper1]
predicts a ratio of baryon acoustic oscillation (BAO) signal covariances
of [**0.66523**](zeno/README.md) for the age law and **1** for constant activity on the
reference geometry. The overall gravitational weight cancels. Differencing
the distances also removes much of the shared signal. Paper II
[quantifies the loss](cosmology/tests/test_sprint1_desi.log) and uses
the full covariance of all thirteen distances in the fit.

### 5. What the data say

A fluctuation that shifts a radial BAO distance also changes the light
paths to more distant supernovae and to last scattering. We marginalize
over stochastic histories, each shared by DESI DR2, 1,590 Pantheon+
supernova light curves, Planck acoustic constraints and primordial
helium and deuterium abundances.

[![Paper II, Figure 3. The geometry-integrated log likelihood relative to ΛCDM peaks at +1.732 for WESH-Z and falls at both nonzero amplitudes tested for WESH-C.](cosmology/figures/fig3.png)](cosmology/tests/test_sprint2_sensitivity.log)

*Figure 3 of Paper II. The shaded region marks the range of late-time
scatter common to both laws. The horizontal scales differ.*

The [geometry-integrated likelihood](cosmology/tests/test_sprint2_sensitivity.log)
peaks at **5.65 times** its ΛCDM value near σ<sub>Z</sub> = 0.0020,
independently of any prior on the amplitude. For constant activity it
falls at both amplitudes tested.

The joint best fit lies at zero amplitude. A shared fluctuation allows
a wider range of geometries to fit the distances and acoustic angle
together. Integrating over geometry captures this gain. At σ<sub>Z</sub> = 0.0020,
[only the omission of DESI](cosmology/tests/probe_omission.log) reverses
the sign of the log likelihood gain, from +1.732 to −0.662.

WESH-Z adds one parameter to ΛCDM, the amplitude σ<sub>Z</sub>.
Integrating the curve over a [uniform prior](cosmology/tests/prior_quadrature.log)
from 0 to 0.004 gives a Bayes factor of **3.77** over ΛCDM.
WESH-Z has the highest
[Bayesian evidence](cosmology/tests/test_sprint2_fit.log) of the five
models in the main comparison.

| Model $M$ | Expansion history | Parameters $k$ | Bayes factor $B_{\mathrm{Z}/M}$ |
|---|---|---:|---:|
| **WESH-Z** | Age-weighted activity, conserved response, positive mean Λ | 4 | 1 |
| ΛCDM | Constant Λ | 3 | **3.77** |
| EPL-M1 | Constant activity, instantaneous response | 4 | 4.09 |
| WESH-C | Constant activity, conserved response | 4 | 7.67 |
| w₀wₐCDM | A two-parameter dark energy equation of state | 5 | 8.83 |

*The parameter count excludes the common supernova magnitude integrated out in all five models.*

<details>
<summary>How closely do the measured residuals follow the predicted correlations?</summary>

In a [separate calibration](cosmology/tests/test_sprint2_calibration.log)
on the same distance and acoustic data, 1,603 whitened contrasts give
$p=0.0178$ against 16,384 ΛCDM simulations. Projecting out the two
additional directions in the mean expansion available to w₀wₐCDM
gives $p=0.2146$. Part of the pattern picked up by the covariance can
also be fitted by a change in the mean.

</details>

On the [reconstructed mean history](cosmology/figures/fig4.png), the
source $\zeta$ falls below the response $U$ near $z=0.62$. The
compensating stress $D=U-\zeta$ changes sign. Since
$\mathrm{d}U/\mathrm{d}\ln a=-4D$, the response reaches a crest and
$w_{\mathrm{DE}}$ crosses **−1** from below, with no fitted
equation-of-state parameters.

For individual histories we ask whether $U$ at $z=0.5$ exceeds both
its earlier value at $z=1$ and its value today. The data raise the
probability of this rise and fall from **16.1% to 71.3%**,
[multiplying the odds by 13](cosmology/tests/joint_crossing.log).

### 6. From expansion back to the clocks

Can fluctuations alone sustain acceleration? With the mean Λ set to
zero, [5,019 of 16,384 histories](cosmology/results/sprint3/prior.csv)
accelerate today in the reference run (30.6%). Across the full grid,
the [best sampled history](cosmology/tests/limits.log) exceeds the ΛCDM
maximum in log likelihood (875.58 against 866.72). That particular
universe is decelerating today.

Here the distinction between a law and a realization matters again.
Few histories reproduce the acoustic angle and the late distances
together. Averaging over histories and parameters gives
[ln B = −10.14](cosmology/tests/zero_summary.log)
for the zero-mean model relative to WESH-Z. The origin of the positive
mean remains open.

The data also constrain how quickly pair activity grows. For WESH-Z
the posterior median of the slope is
$\kappa_{\mathrm{Z}}=9.81\times10^{-24}\,\mathrm{s}^{-1}$.
At the Planck clock scale with $r=1.5$ and $w=1$, this gives a
mixing energy $\hbar\omega_0=0.0136\,\mathrm{meV}$ ([Paper II, §7.2][paper2]).

The weight $w$ still has to be derived from the graph. A test against
the full microwave background spectra requires extending the
inhomogeneous response of Paper I from de Sitter to an evolving
Friedmann–Robertson–Walker background.

In seeking a falsifiable consequence of the proposed origin of physical
time, we arrived at a prediction for the correlated expansion of the
universe. We can now turn the question around and use the expansion of
the universe to test how physical time is generated.

## The same argument, in code

The [manuscript map](MANUSCRIPT_MAP.md) links each of the 23 programs
of Paper I to the equations and propositions it checks. For Paper II,
the [analysis guide](cosmology/README.md) links the calculations to
their inputs, numerical results and [four figures](cosmology/README.md#figures).

| Calculation | Paper | Code and results |
|---|---|---|
| Physical operators and conserved charges | I, §2 | [Time field](section02/) |
| Entanglement gate and event law | I, §3 | [Generator and records](section03/) |
| Elapsed time and gravitational matching | I, §4 | [Clock calibration](section04/verify_time_change.py) · [Curvature weights](section04/verify_matching.py) |
| Two-site dynamics | I, §5 | [Bell pair](section05/) |
| Quantum Zeno activity and radial covariance | I, §§5.5, 10.2 | [Activity](zeno/micro21.py) · [Transfer](zeno/transfer.py) · [Outputs](zeno/README.md) |
| Conserved gravitational response | I, §§6–7 | [Geometry](section06/) · [Expansion](section07/) |
| Past light cones and primordial abundances | I, §§8–9 | [Causal volumes](section08/) · [Nucleosynthesis](section09/) |
| Further checks | I, Apps. A–G | [E](appendixE/) · [G](appendixG/) · [E–G](appendixEG/) · [Extensions](extensions/) |
| From event counts to correlated distances | II, §§2–3 | [Notes](cosmology/SPRINT0.txt) · [Propagation](cosmology/state_space.py) · [13 checks](cosmology/tests/test_sprint0_math.log) |
| What DESI DR2 can resolve | II, §4 | [Forecasts](cosmology/SPRINT1.txt) · [Power](cosmology/tests/test_sprint1_desi.log) · [Acoustic response](cosmology/tests/test_sprint1_extensions.log) |
| Joint inference across five models | II, §5 | [Methods](cosmology/SPRINT2.txt) · [Fits](cosmology/tests/test_sprint2_fit.log) · [Priors](cosmology/tests/prior_quadrature.log) · [Histories](cosmology/tests/joint_crossing.log) |
| Coupled evolution with zero mean Λ | II, §6 | [Methods](cosmology/SPRINT3.txt) · [Acceleration](cosmology/results/sprint3/prior.csv) · [Evidence](cosmology/tests/zero_summary.log) |

## Run it

### Verify the files

```sh
git clone https://github.com/Luca-Casagrande/WESH-chronogenesis.git
cd WESH-chronogenesis
python -B -m cosmology.verify_snapshot
```

After cloning, verification runs offline with the Python 3.12 standard
library. It checks the [file digests](SHA256SUMS.txt), restores the
Pantheon+ covariance if absent and verifies the Paper II manifests.

### Paper I

[All 23 programs passed](VERIFICATION_REPORT.md) in the recorded run.
The programs rewrite their logs. From the repository root, use a
separate working tree for [release v2.1.0][v21] and a fresh Python 3.12
environment. The [recorded environment](tested_environment.json) used Python 3.12.16.

```sh
(
  set -e
  git worktree add --detach ../WESH-v2.1.0 v2.1.0
  cd ../WESH-v2.1.0
  python -B verify_integrity.py
  python -m pip install -r requirements-tested.txt
  python -B run_all.py --jobs 1
)
```

### Paper II

The [analysis guide](cosmology/README.md#reproduce-the-checks) gives the
commands for the forecasts, replay of the archived results and
[figure generation](cosmology/README.md#figures). To regenerate the
fits and coupled histories, follow the notes for [positive mean Λ](cosmology/SPRINT2.txt)
and [zero mean Λ](cosmology/SPRINT3.txt).

## Terms used here

| Term | Meaning |
|---|---|
| Eigentime | One objective reduction of the time field at a site or on a pair. |
| Gate | The factor that controls how far a pair channel opens. It measures the net entanglement-weighted correlation across realizations. |
| Activity | In the two-site model, the mean pair event rate divided by the sum of the local rates, multiplied by the squared gravitational weight. |
| σ<sub>Z</sub>, σ<sub>C</sub> | Fluctuation amplitudes for age-weighted and constant activity, respectively. |
| Everpresent Λ | A cosmological model relating fluctuations in Λ to the four-volume in the causal past. |

## Cite

**Paper I** · L. Casagrande, *A dissipative time-field completion of Wheeler–DeWitt dynamics: chronogenesis and a conserved cosmological response*, Zenodo, v2.1 (2026). [DOI 10.5281/zenodo.25281822][paper1] · [Software v2.1.0][v21].

**Paper II** · L. Casagrande, *Chronogenesis confronts cosmology: quantum-Zeno activity, causal covariance, and multi-probe tests of an age-weighted Everpresent Λ*, Zenodo, v1.0 (2026). [DOI 10.5281/zenodo.25544255][paper2] · [Numerical revision d04d38313a80][snapshot].

[Release notes](RELEASE_NOTES.md) · [Verification report](VERIFICATION_REPORT.md) · [Checksums](SHA256SUMS.txt)

[paper1]: https://doi.org/10.5281/zenodo.25281822
[paper2]: https://doi.org/10.5281/zenodo.25544255
[v21]: https://github.com/Luca-Casagrande/WESH-chronogenesis/tree/v2.1.0
[snapshot]: https://github.com/Luca-Casagrande/WESH-chronogenesis/tree/d04d38313a80fc3a18a71356bca05a63f86c33b8/cosmology
