COMET: Cooperative Scheduling for Concurrent PIM/CPU Execution

This repository contains the experimental framework for COMET, a cooperative scheduling framework designed for concurrent Processing-In-Memory (PIM) and CPU execution on mobile devices. Built upon the Ramulator2 simulator, COMET implements a low-interference PIM control interface and an idle-aware scheduling methodology.

## Overview

COMET aims to solve the interference problem between PIM tasks (like LLM inference) and CPU tasks (mobile apps) when they share memory resources.

- PIM Throughput Improvement: Up to 2.8x.

- Minimal CPU Impact: Performance loss maintained under 5.0%.

## Artifact Check-list (Meta-information)
| Category | Details |
| --- | --- |
Main Algorithms | Idle-aware PIM scheduling, Low-interference PIM control, PEQ/PRWQ management.
Program | Modified Ramulator2 (C++20), Trace generation scripts (Python 3.12+).
Data Sets | LLM traces (DeepSeek-R1-1.5B) & Mobile app traces (YouTube, Browser).
Hardware | x86_64 CPU (8+ cores recommended), ~64GB RAM.
Environment | Linux (Ubuntu 20.04/22.04 recommended).
Build Tools | GCC 12+, CMake 3.30+, Bash.
Runtime | 1-2 hours for complete experiments.
Disk Space | 10-20 GB (mostly for memory traces).
License | MIT License.

## Getting Started

1. Prerequisites

    Ensure your system has the following installed:

    - Compiler: GCC 12 or higher (must support C++20).
    - Build System: CMake 3.30+.
    - Scripting: Python 3.12+.

2. Installation

    The installation follows the standard Ramulator2 build procedure:

    ```bash
    # Run the automated build script
    chmod +x build.sh
    ./build.sh [parallelism (default 8)]
    ```

    Note: If the build fails, try removing the line ext/DRAMPower/src/DRAMPower/DRAMPower/dram/Interface.h:24 and rebuild. To verify the installation: `./build/ramulator2 --help`
3. Data Sets
    - CPU Workloads: Collected from a Xiaomi 11 Pro (YouTube, Browser, etc.).
    - PIM Workloads: Generated LLM inference traces (DeepSeek-R1-1.5B). 

## Running Experiments
The evaluation reproduces the key results for Figures 8, 10, and 12 in the paper.

- Step 1: Execution
 
    Navigate to the simulations directory and use the automation script:

    ```Bash
    cd simulations/

    # To reproduce Figure 8 results
    ./run_script.sh figure8 [parallelism (default 8)]

    # To reproduce Figure 10 results
    ./run_script.sh figure10 [parallelism (default 8)]
    ```

    This will generate CSV files in the `simulations/scripts_result_processor/` directory.

- Step 2: Visualization

    We provide Excel templates for data analysis:

    Locate `plot_figure8_ae.xlsx` or `plot_figure10_ae.xlsx` in `simulations/scripts_result_processor/`.
        
    Open the generated CSV (e.g., `summary_figure8.csv`).
    
    Copy the CSV content and paste it into the "Summary" sheet of the Excel template.
    
    The "Chart" sheet will automatically update to reflect the results.
    
## Project Structure

- `src/`: Modified Ramulator2 source code.
    - `dram_controller/impl/plugin/pim/pim_arbiter_cpu_first_o3_pred.cpp`: COMET scheduling logic.
    - `dram/impl/LPDDR5-PIM.cpp`: PIM control interface.
- `simulations/`: Scripts, traces, and result processors.

## Contact & DOI

<!-- Zenodo DOI: [Insert DOI here] -->

For questions, please refer to the paper's methodology section.