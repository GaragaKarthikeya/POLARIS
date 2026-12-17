# Changelog

## v1.3.0

Code and data for the revised paper.

* Repository layout: `polaris/` (agent and shared modules), `simulation/` (everything that runs the simulator),
  `analysis/` (everything computed from `data/`), `figures/`, `benchmarks/`, `harness/`.
* Learner comparison and ablations (Table II): Ordinal-Prior, App-Only, numeric linear and quadratic features,
  GP-BO, linear SARSA and tabular Q-learning (gamma = 0.5 and 0), fixed Lagrange multipliers, a fixed-interval
  reward, and error in the measured slowdown.
* 2-core simulations and POLARIS-MC (Table III).
* Online slowdown sensing: ASM and MISE estimates against the true slowdown, and live runs driven by ASM.
* Fixed-window reward noise (Fig. 1(b)).
* C++ timing of the decision path.
* Fig. 4 is drawn from the learner-comparison run behind Table II.
* Every simulator run warms up each CPU trace for the length COSM's simulator uses for that trace.
* `harness/ramulator2_polaris.patch`: simulator extensions used by the new experiments (off by default).

## v1.2.0

The overview figure says "intervals" instead of "epochs", in line with the time-based reward of the paper.
README, citation and Zenodo metadata describe the current agent configuration. Results and data are unchanged
from v1.1.0.

## v1.1.0

Evaluation over all twelve CPU applications (v1.0.0 covered four).

## v1.0.0

First release.
