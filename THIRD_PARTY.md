# Third-party material

## In this repository

`simulator/` is the public artifact of COSM, with the changes listed in [simulator/CHANGES.md](simulator/CHANGES.md):

> COSM artifact, Zenodo, [doi:10.5281/zenodo.19660293](https://doi.org/10.5281/zenodo.19660293). MIT License.

It builds on Ramulator 2.0:

> Ramulator 2.0, <https://github.com/CMU-SAFARI/ramulator2>. MIT License, Copyright (c) 2023 SAFARI Research Group at ETH Zurich and Carnegie Mellon University.

The license text is in [simulator/LICENSE](simulator/LICENSE). The CPU traces in `simulator/simulations/traces/` (phone applications, PolyBench, and SPEC CPU2017) and the generator of the PIM commands in `simulator/simulations/llm/` are part of COSM's artifact.

If you use the simulator, please cite both papers:

> Y. Zhao, F. Liu, O. Mutlu, M. Gao, J. Liu, H. Guan, and L. Jiang, "COSM: A Cooperative Scheduling Framework for Concurrent PIM and CPU Execution on Mobile Devices," ISCA 2026.

> H. Luo, Y. C. Tuğrul, F. N. Bostancı, A. Olgun, A. G. Yağlıkçı, and O. Mutlu, "Ramulator 2.0: A Modern, Modular, and Extensible DRAM Simulator," IEEE Computer Architecture Letters, 2024.

## Downloaded when the simulator is built

| Library | Version | License |
|---|---|---|
| [yaml-cpp](https://github.com/jbeder/yaml-cpp) | 0.7.0 | MIT |
| [spdlog](https://github.com/gabime/spdlog) | 1.11.0 | MIT |
| [argparse](https://github.com/p-ranav/argparse) | 2.9 | MIT |
| [DRAMPower](https://github.com/tukl-msd/DRAMPower), which downloads DRAMUtils and nlohmann/json | 5.4.1 | BSD 3-Clause |
