# Changes to COSM's simulator

This folder is COSM's artifact ([doi:10.5281/zenodo.19660293](https://doi.org/10.5281/zenodo.19660293), based on Ramulator 2.0) with the changes that the live runs of POLARIS need. The first commit that adds the folder contains the artifact as released, and the next one contains all changes, so `git log -- simulator` shows them line by line. The six largest CPU traces are stored compressed.

COSM's scheduler and its five parameters are unchanged. With all options off, the simulator gave the same results as the original artifact in COSM's own setup (one kernel per simulation): 18 runs with two LLM kernels, seven applications, and six settings were identical in all 83 statistics.

## CPU writes and PIM transfers

Before a PIM transfer, COSM checks whether a waiting CPU request needs the data bus. Its paper describes the check for all outstanding CPU requests; the artifact counts reads. Writes matter once the last-level cache is full, because applications then write to DRAM. A CPU write has to wait longer after a PIM transfer than the next PIM transfer does. As long as transfers follow each other, the write cannot send its data, its row stays open, and reads to other rows of the bank wait as well.

| Option | Where | Effect |
|---|---|---|
| `hold_for_writes: true` | `PIMArbiter_CPUFirstO3Predict` | PIM transfers wait while a CPU write whose row is open has not sent its data. **All experiments of the paper use this option, for every policy.** |
| `check_writes: true` | `QueueAnalizer_CycleAccurate` | The bus check counts waiting CPU writes in the same way as reads. An alternative that follows the text of COSM's paper; not used in the paper. |

## Counting of CPU requests (always active)

The arbiter counts the CPU requests of every bank to decide when PIM may use it. Two situations left a count above zero for good, after which PIM never ran in that bank again:

* A CPU request that finds the queue full is sent again later. Plugins, scheduler, and predictor were informed at every attempt. They now learn of a request when it enters the queue (`pim_dram_controller.cpp`).
* The arbiter moved a request between two counts depending on the count of its bank, so interleaved reads and writes could leave each other's count. It now remembers the state of each request (`arb_acted` in `request.h`).

Short runs are rarely affected. In 18 live runs with COSM's default setting and without these corrections, thirteen gave the same result, three differed by up to 2.3% in PIM throughput, and two stopped making progress.

## Live runs

| Option | Where | Effect |
|---|---|---|
| `agent_to`, `agent_from`, `agent_delay` | front end | A program outside the simulator picks the setting of every PIM kernel over two pipes. `src/base/live_agent.h` describes the messages. |
| `pim_trace: <file>.lib` | front end | A list of kernels instead of one trace. The kernels run over and over, each after the previous one has finished in every bank (`pim_core.h`). |
| `asm_counters: true` | controller | Counts the cycles in which the oldest read of each core waits, and waits behind PIM, for the slowdown estimate of ASM. |
| `cpu_schedules` | front end | Applications take turns on a core, one line `<trace> <instructions>` per visit (`cpu_core.cpp`). |
| `llc_fair: true` | front end | With several cores, the one that got its last miss slot least recently goes first. Otherwise, core 0 always does. |
| `progress_log`, `progress_every` | front end | Instructions that every core has executed, sampled at fixed intervals. |
| `window_log`, `window_len` | arbiter | PIM loads and stores issued in every window. |

## Speed and robustness (no effect on results)

* Names of timings and commands are looked up once or cached (`spec.h`, `cycle_accurate_predictor.cpp`), and the predictor keeps its answer until the clock or the queue changes.
* Debug output that grew with the length of a run is off (`DEBUG_IDLE_CYCLES`, `DEBUG_PENDING_ROWS`).
* The record of a served request is deleted, so that memory does not grow during long runs (`CCPCPU.cpp`).
* A run without the power model (`drampower_enable`) no longer fails at the end of the warm-up.
* `build.sh` passes the option that CMake 4 needs for an older dependency.
