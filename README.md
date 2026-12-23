# POLARIS: Per-Kernel Online Tuning of Concurrent PIM/CPU Memory Controllers

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23093490.svg)](https://doi.org/10.5281/zenodo.23093490)

Code and data of the paper *"POLARIS: Per-Kernel Online Tuning of Concurrent PIM/CPU Memory Controllers on Mobile Devices"*.

Processing-in-memory (PIM) in mobile DRAM decodes large language models in the same banks that applications use. COSM, a scheduler for such memory, arbitrates between both sides with five parameters. POLARIS is a software agent that sets these parameters while the model decodes. It picks a setting for every PIM kernel, observes the latency of the kernel and the slowdown of each running application, and learns the fastest settings that keep every application within its slowdown budget.

This repository is complete: it contains POLARIS, COSM's simulator with our changes, the experiments, and the data of all 6,295 runs behind the paper.

## Check the results of the paper

The data is included, so no simulation is needed. This takes a few seconds:

```bash
pip install -r requirements.txt
python -m analysis.paper                                    # recomputes 89 numbers of the paper and compares them
python -m figures.fig3_throughput                           # draws Fig. 3 into figures/out/
```

| Result | Command |
|---|---|
| Every measured number in the text and tables | `python -m analysis.paper` |
| COSM's default, the best shared setting, and all budgets (Secs. II and IV) | `python -m analysis.compare` |
| Table I, effect of each parameter | `python -m analysis.parameters` |
| Kernel independence (Sec. II) | `python -m analysis.independence` |
| Table II, other learners and the feedback controller | `python -m analysis.learners` |
| Application switching (Sec. IV) | `python -m analysis.switching` |
| Online slowdown estimates (Sec. IV) | `python -m analysis.estimates` |
| Longer training of the RL agents (response to the reviewers) | `python -m analysis.emulator` |
| Variation per kernel and per time window (response to the reviewers) | `python -m analysis.variation` |
| Implementation cost (Sec. III) | `polaris/cost/decision_cost.cpp`, compile as described in the file |
| Figs. 3, 4, and 5 | `python -m figures.fig3_throughput`, `figures.fig4_budgets`, `figures.fig5_switching` |
| Figs. 1 and 2 | `pdflatex fig1_overview.tex` and `fig2_parameters.tex` in `figures/` |

## Run simulations

The simulator needs Linux, GCC 12 or later, and CMake 3.30 or later. The build downloads four open-source libraries.

```bash
(cd simulator && ./build.sh 8)                              # 8 compiler processes, a few minutes

python -m experiments.live alone 10 --cycles 60e6           # Tencent Meeting without PIM, the reference for its slowdown
python -m experiments.live run qwen2 10 polaris --steps 20  # POLARIS decodes 20 tokens of Qwen2 next to it
```

The second run takes about a minute and writes `runs/live/qwen2_10_polaris_b2_s1/log.jsonl`, one line per kernel. `python -m experiments.live --help` lists the policies, and [polaris/workloads.py](polaris/workloads.py) lists models and applications. Two applications run together as `10+22`; POLARIS then starts from the models that it saved next to each of them.

All simulations of the paper, including the references without PIM, are 6,341 runs and take about one day on 24 threads:

```bash
python -m experiments.run_all -j 24
POLARIS_DATA=mydata python -m analysis.data pack            # packs the results into mydata/
POLARIS_DATA=mydata python -m analysis.compare              # any analysis or figure, now with your runs
```

The simulator is deterministic. In our tests, repeated runs matched the published ones launch by launch.

## Contents

| Folder | Contents |
|---|---|
| `polaris/` | `agents.py`: POLARIS and the policies that it is compared with. `settings.py`: the five parameters and their 405 combinations. `workloads.py`: three LLMs, six phone applications, and six benchmarks. `cost/`: C++ version of the decision path and its timing. |
| `simulator/` | COSM's artifact (Ramulator 2.0) with our changes. [CHANGES.md](simulator/CHANGES.md) explains each one. |
| `experiments/` | `live.py`: one continuous simulation of an LLM next to applications. `switching.py`: applications that take turns. `run_all.py`: all runs of the paper. `simulator.py`: configuration, and generation of the PIM commands with COSM's generator. |
| `analysis/` | Everything computed from the data. `data.py` describes the data format. |
| `figures/` | Plot scripts and TikZ sources. |
| `data/` | All runs of the paper, one entry per kernel launch (16 MB). |

## Good to know

* **CPU writes:** COSM's artifact checks only for waiting CPU reads before a PIM transfer. In all experiments, for every policy, transfers also wait for a CPU write whose row is open ([CHANGES.md](simulator/CHANGES.md)).
* **Warm-up:** As in COSM, an application first runs once through its trace without PIM. This does not fill the last-level cache, which is full after about five decode steps. The results of fixed settings therefore start at step 4, those of POLARIS in Fig. 3 are its last 30 of 100 steps, and all policies share the same first steps.
* **Slowdown:** It compares the applications with a run without PIM over the same instructions, so it does not include what two applications cost each other.
* **Best fixed settings:** We did not simulate all 405 settings on all workloads. `analysis/compare.py` predicts them from runs with random settings, and we simulated the most promising ones, 2,857 runs in total.
* **Feedback controller:** `experiments/controller_lists.json` holds the lists of settings that it used.
* **Earlier version:** Release v1.4.1 contains the evaluation of the first submission, which replayed kernels that had been simulated one at a time.

## Authors

* Karthikeya Garaga [![ORCID](https://img.shields.io/badge/ORCID-0009--0005--7519--9362-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0005-7519-9362)
* Madhav Rao [![ORCID](https://img.shields.io/badge/ORCID-0000--0003--2278--9148-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0000-0003-2278-9148)

Department of Electronics and Communication Engineering, International Institute of Information Technology Bangalore, India

## Citation

> K. Garaga and M. Rao, "POLARIS: Per-Kernel Online Tuning of Concurrent PIM/CPU Memory Controllers on Mobile Devices (artifact)," Zenodo, 2026. doi:10.5281/zenodo.23093490 (all versions)

GitHub's "Cite this repository" button gives the same reference in BibTeX and APA. Please also cite COSM and Ramulator 2.0 if you use the simulator ([THIRD_PARTY.md](THIRD_PARTY.md)).

## License

MIT, see [LICENSE](LICENSE). The simulator is the work of the authors of COSM and Ramulator 2.0 and is distributed under their MIT license, see [THIRD_PARTY.md](THIRD_PARTY.md).
