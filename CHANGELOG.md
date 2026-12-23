# Changelog

## v2.0.0

The evaluation of the paper as resubmitted, and a repository that contains everything it needs.

* **Live runs:** POLARIS now runs inside one continuous simulation, in which kernels follow each other and the applications never stop. The replay of kernels that were simulated one at a time is gone; it remains in v1.4.1.
* **Simulator included:** `simulator/` is COSM's artifact with our changes, documented in `simulator/CHANGES.md`. PIM transfers now wait for CPU writes whose row is open, in every experiment. Two corrections to the counting of CPU requests keep long runs from stalling.
* **Several applications:** all 15 pairs of the six phone applications, with one slowdown model and one budget per application, in addition to the applications alone.
* **POLARIS:** settings are excluded beyond twice the budget (before: 1.25 times), and a pair starts from the saved models of its two applications.
* **New experiments:** kernel independence, budgets of 1 to 5%, different budgets in a pair, application switching in one simulation, SARSA with discount factors up to 0.95, two Gaussian-process optimizers, a feedback controller, and POLARIS with ASM's slowdown estimate.
* **Data:** all 6,295 runs, one entry per kernel launch, in 16 MB. `python -m analysis.paper` recomputes the numbers of the paper and compares them.

## v1.4.1

Figures 1 and 3 as in the resubmitted paper.

* Fig. 3 is a dot plot: one row per application, throughput and slowdown side by side for each LLM, hollow
  markers where COSM-Default exceeds the budget, and a tick at TM's 2.27% minimum on Qwen2.
* `analysis/replay.py`: a single-application replay aims at the budget the application can reach, as the
  learner comparison (Table II) does. Only TM on Qwen2 changes (minimum 2.27%): 104.5% of Per-App Oracle at
  2.32% slowdown, matching Table II. The other 35 pairs are unchanged.
* Fig. 1 relaid with larger text and one labeled bar for COSM's fixed setting.

## v1.4.0

Code and data for the paper as resubmitted.

* The agent never chooses a setting whose posterior-mean slowdown exceeds 1.25 times the budget (spike cap).
* Every replay, the learner comparison (Table II, Fig. 4) and the C++ timing are rerun with the spike cap
  (26–28 µs of host time per token).
* Fig. 5 replays a phone usage trace: 30 application sessions in random order with lognormal lengths
  (mean 72 s), with per-session throughput, slowdown and 95th-percentile slowdown.
* `analysis/observations.py` uses each application's effective budget, as Table II does.
* `analysis/understand/`: scripts that explain the results (why no shared setting fits, knob effects, the
  learning curve, feature families, the two-core sensitivity shift, ASM error).
* Figs. 1 to 5 redrawn for the resubmitted paper.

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
