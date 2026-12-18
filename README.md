# POLARIS: Per-Kernel Online Tuning of Concurrent PIM/CPU Memory Controllers

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23093490.svg)](https://doi.org/10.5281/zenodo.23093490)

This repository contains POLARIS and the scripts that reproduce every result in the paper
*"POLARIS: Per-Kernel Online Tuning of Concurrent PIM/CPU Memory Controllers on Mobile Devices"*.

POLARIS is a runtime agent that sets the five parameters of COSM's concurrent PIM/CPU memory controller
(PIM command length `n_PTL`, `pred_th`, `bus_th`, `io_send_interval`, `idle_th`) for each PIM kernel type at
every decode step. It learns from each kernel's latency and the CPU slowdown it caused, keeps one model per CPU
application, and enforces a CPU-slowdown budget.

POLARIS runs on top of COSM's public artifact (Ramulator 2.0 based, MIT license). It adds a copy of COSM's
simulation driver with one decision per PIM kernel, and simulator extensions (off by default) that the 2-core,
online-sensing and window-noise experiments use. COSM's scheduling is not changed.

## Layout

| Path | Contents |
|---|---|
| `polaris/` | `polaris_agent.py`: the agent (Bayesian linear models over one-hot parameter features with per-kernel offsets, Thompson sampling, Lagrangian CPU budget with a cap on single-step spikes: settings predicted above 1.25x the budget are never chosen). `workloads.py`: the three LLMs, twelve CPU applications, trace rotations and the 405-setting grid. `sweepdata.py`: loader for `data/sweep.json`. |
| `harness/` | `simulator_polaris.patch`: turns COSM's `Simulator.py` into `Simulator_polaris.py`. `ramulator2_polaris.patch`: simulator extensions against COSM's artifact (online slowdown observer, multi-core CPU-only reference runs, per-window PIM log), all off by default. |
| `simulation/` | Everything that runs the simulator (needs `COSM_ROOT`): setup, the 72,900-run sweep, live POLARIS runs, 2-core runs, online sensing, fixed-window reward noise. `cosm.py` configures and runs single PIM kernels for the last three. |
| `analysis/` | Everything computed from `data/` without the simulator: replay of POLARIS, cost of a static setting, the learner comparison, POLARIS-MC, window-noise statistics, live vs. replay. `analysis/understand/`: scripts that explain the results. |
| `figures/` | Plot scripts (output in `figures/out/`) and the TikZ sources of Figs. 1 and 2. |
| `benchmarks/` | C++ timing of POLARIS's decision path and the measured output. |
| `data/` | All results the paper reports (see below). |

## Paper results and how to reproduce them

All commands run from the repository root. The commands without `COSM_ROOT` use only `data/` and finish in
minutes; all of them together take about 7 minutes on 16 cores.

| Paper | Command | Data |
|---|---|---|
| Sec. II: cost of a static setting, replay variability, parameter interactions | `python3 analysis/static_gap.py --budgets 1.5,2,3,5,100`<br>`python3 analysis/static_gap.py --select abc --evaluate de`<br>`python3 analysis/observations.py` | `data/sweep.json` |
| Fig. 1(b): fixed-window reward noise | `python3 analysis/window_noise.py` | `data/window_noise/` |
| Fig. 3: all 36 LLM/application pairs | `bash analysis/replay_all.sh 16`, then `python3 figures/fig_all.py` | `data/replay/` |
| Fig. 4: learning from an empty model | `python3 figures/fig_converge.py` | `data/replay/*_converge_*.json` |
| Fig. 5: phone usage trace (30 app sessions, mean 72 s) | `python3 figures/fig_switch.py` | `data/replay/*_usage.json` (round-robin stress test: `*_switch.json`) |
| Table II: learners and ablations | `python3 analysis/learner_comparison.py` | `data/learner_comparison.json` |
| Table III: 2 cores | `python3 analysis/two_core.py`<br>`python3 analysis/two_core_diagnostic.py` | `data/two_core_runs.json`, `data/two_core_summary.json`, `data/two_core_diagnostic.txt` |
| Online sensing (ASM, MISE) | `python3 analysis/online_sensing.py` | `data/online_sensing.json` (simulated before the spike cap; the result is the accuracy of the slowdown estimators, which the cap does not change) |
| Live runs vs. replay | `python3 analysis/compare_live.py ...` (needs the live runs) | `data/live/` (simulated before the spike cap; it validates the replay, which every number above uses) |
| Run time and memory | `bash benchmarks/run_timing.sh` | `benchmarks/timing.txt` |
| Budget sweep (response to reviewers) | `python3 figures/fig_budget.py` | `data/sweep.json` |

Every simulator result can be regenerated:

| Data | Command |
|---|---|
| `data/sweep.json` | `python3 simulation/sweep.py --jobs 24`, then `python3 simulation/parse_sweep.py` |
| `data/live/` | `python3 simulation/run_polaris.py --tag conv --seed 1 --app 10 --decodes 60` (one run) |
| `data/two_core_runs.json` | `python3 simulation/run_two_core.py` |
| `data/online_sensing.json` | `python3 simulation/run_online_sensing.py` |
| `data/window_noise/` | `python3 simulation/run_window_noise.py` |

each with `COSM_ROOT` set (see Setup).

## Requirements

* Linux, x86-64. GCC 12+ and CMake 3.30+ (as required by COSM's artifact).
* Python 3.10+ with `numpy`, `scipy`, `matplotlib`, `pyyaml` (`pip install -r requirements.txt`).
* COSM's artifact: <https://doi.org/10.5281/zenodo.19660293>.
* The full sweep takes about 20 hours on 24 cores and about 10 GB of disk (only `simulation.log` is kept per run).

## Setup

```bash
# unpack COSM's artifact somewhere, then
export COSM_ROOT=/path/to/cosm-artifact
bash simulation/setup.sh 16          # 16 = make jobs
```

## Notes on variability

* COSM's simulator replays a CPU trace from the same point for every PIM kernel. Every setting is therefore
  simulated on five rotations of each CPU trace (`simulation/make_rotations.py`) and the analyses use the mean.
* COSM's PIM trace generator places PIM operands in randomly drawn rows without a fixed seed, so repeated runs of
  the same setting differ slightly. `Simulator_polaris.py` accepts `--trace-seed` to fix this.
* COSM's simulator occasionally crashes (segmentation fault) for `n_PTL = 16` with a long idle threshold; the
  analyses average each setting over the rotations it has.
* Simulator results reproduce statistically, not bit for bit. Everything under `analysis/` and `figures/` is
  deterministic given `data/`.

## Authors

* Karthikeya Garaga [![ORCID](https://img.shields.io/badge/ORCID-0009--0005--7519--9362-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0005-7519-9362)
* Madhav Rao [![ORCID](https://img.shields.io/badge/ORCID-0000--0003--2278--9148-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0000-0003-2278-9148)

Department of Electronics and Communication Engineering, International Institute of Information Technology Bangalore, India

## Citation

If you use this artifact, please cite it as:

> K. Garaga and M. Rao, "POLARIS: Per-Kernel Online Tuning of Concurrent PIM/CPU Memory Controllers on Mobile Devices (artifact)," Zenodo, 2026. doi:10.5281/zenodo.23093490 (all versions)

GitHub's "Cite this repository" button (from `CITATION.cff`) gives the same reference in BibTeX and APA.

## License

MIT (see `LICENSE`). COSM and Ramulator 2.0 are distributed under their own MIT license.
