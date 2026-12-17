"""Direct runs of COSM's simulator (Ramulator 2.0), shared by the 2-core, online-sensing and window-noise
experiments. Each PIM kernel is one simulator run, configured as COSM's Simulator.py configures a run
(LPDDR5-6400, 2 channels x 2 ranks, Cortex-A78-like cores, COSM's arbiter and scheduler), with the
POLARIS extensions of harness/ramulator2_polaris.patch available as options.

Needs COSM_ROOT: COSM's artifact with harness/ramulator2_polaris.patch applied and built (simulation/setup.sh).
"""
import os, random, re, subprocess, sys
import numpy as np
import yaml

COSM_ROOT = os.environ['COSM_ROOT']
BIN = os.path.join(COSM_ROOT, 'build', 'ramulator2')
sys.path.insert(0, os.path.join(COSM_ROOT, 'simulations'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'polaris'))
from common import LPDDR5PIM_8Gb_x16
from llm import get_network
from workloads import MODELS

DRAM = LPDDR5PIM_8Gb_x16(n_channel=2, n_rank=2, cpu_clk_ratio=LPDDR5PIM_8Gb_x16.cpu_clk_ratio * 8)
CYC_TO_MS = (1.0 / 1e6 / DRAM.cpu_clk_ratio * DRAM.dram_clk_ratio) * DRAM.t_clk / 1000.0   # CPU cycles -> ms


def base_config():
    return yaml.safe_load(open(os.path.join(COSM_ROOT, 'simulations', 'simulator', 'config.yaml')))


def warmup_trace(cpu_file):
    """Warm-up length COSM's Simulator.py uses for a CPU trace, chosen by the trace's name (the last match wins)."""
    w = 10000
    if '60' in cpu_file or '51' in cpu_file:
        w = 1000
    if '30' in cpu_file:
        w = 0
    if 'sp' in cpu_file:
        w = 100000
    return w


def gen_pim_traces(work, llm, nptl_vals, seed=42):
    """PIM traces of one decode step of `llm` (a key of workloads.MODELS), generated once per n_PTL with a fixed seed.
    Returns {n_PTL: [(kernel, trace path, weight, scale)]}; weight = times the kernel runs per decode step."""
    sim_model, layers = MODELS[llm]
    traces = {}
    for nptl in nptl_vals:
        tdir = os.path.join(work, f'pim_{llm}_nptl_{nptl}')
        os.makedirs(tdir, exist_ok=True)

        class A:
            model = sim_model; N = 1024; trace_type = 'commandreg'; pim_arbiter = 'PIMArbiter_CPUFirstO3Predict'
            pim_task_length = nptl; pim_bitwidth = 16; auto_division = False; trace_seed = seed; trace_part = None
        np.random.seed(seed)
        random.seed(seed)
        dc = LPDDR5PIM_8Gb_x16(n_channel=2, n_rank=2, cpu_clk_ratio=LPDDR5PIM_8Gb_x16.cpu_clk_ratio * 8)
        dc.pim_task_length = nptl; dc.pim_wire_width = 16
        dnn = get_network(A(), dc, print_func=lambda *a, **k: None)
        lp, tp = dnn.gen_trace(tdir + '/', '', block_size=4194304)
        traces[nptl] = [(n, os.path.join(p, 'pim.trace'), layers, s) for n, p, s in lp] + \
                       [(n, os.path.join(p, 'pim.trace'), 1, s) for n, p, s in tp]
    return traces


def make_config(base, cpu_files, pim_trace, mode, setting, work, num_insts=34699, per_core_insts=None,
                obs_mode=0, mise=(10000, 500, 150), window_log=None, window_len=4000):
    """Simulator configuration for one PIM kernel.
    mode            'concurrent' (CPU + PIM) or 'cpu' (CPU-only reference)
    setting         'n_PTL:pred_th:bus_th:io_send_interval:idle_th'
    per_core_insts  CPU-only reference with several cores: instructions each core must retire; finished cores
                    keep running so that CPU-CPU contention is preserved
    warm-up         each core warms up on its own trace for COSM's length for that trace (warmup_trace)
    obs_mode        slowdown observer in concurrent runs: 0 off, 1 ASM counters, 2 MISE probes
    mise            MISE probe (interval, probe length, warm-up) in DRAM cycles
    window_log      file prefix: log PIM tasks issued per window of window_len cycles"""
    nptl, pred, bus, io, idle = map(int, setting.split(':'))
    cfg = yaml.safe_load(yaml.safe_dump(base))
    fe = cfg['Frontend']
    fe['cpu_traces'] = [os.path.join(COSM_ROOT, 'simulations', 'traces', f) for f in cpu_files]
    fe['pim_trace'] = pim_trace
    fe['clock_ratio'] = DRAM.cpu_clk_ratio
    fe['inst_window_depth'] = DRAM.cpu_clk_ratio // LPDDR5PIM_8Gb_x16.cpu_clk_ratio * 160
    fe['ipc'] = 4
    fe['test_mode'] = mode
    fe['num_expected_insts'] = int(per_core_insts[0]) if per_core_insts is not None else int(num_insts)
    fe['cpu_warmup_round'] = 1
    warm = [warmup_trace(f) for f in cpu_files]
    fe['max_warmup_trace'] = max(warm)
    if len(warm) > 1:
        fe['max_warmup_trace_per_core'] = warm
    if per_core_insts is not None:
        fe['num_expected_insts_per_core'] = [int(x) for x in per_core_insts]
        fe['keep_running_after_target'] = True
    ms = cfg['MemorySystem']
    ms['clock_ratio'] = DRAM.dram_clk_ratio
    ms['PIMDRAM']['org']['channel'] = 2
    ms['PIMDRAM']['org']['rank'] = 2
    ms['PIMDRAM']['org']['pim_bitwidth'] = 16
    ms['PIMDRAM']['timing']['nPTL'] = nptl
    ms['PIMDRAM']['timing']['nPTPL'] = 8
    ms['PIMDRAM']['timing']['nBL64'] = 16
    ms['PIMDRAM']['drampower_enable'] = 'true'
    pc = ms['PIMController']
    pc['PIMScheduler']['impl'] = 'PIMScheduler_Cluster'   # the same scheduler for concurrent and reference runs
    pc['QueueAnalizer']['pred_th'] = pred
    pc['QueueAnalizer']['bus_th'] = bus
    pc['QueueAnalizer']['io_send_interval'] = io
    pc['slow_obs_mode'] = obs_mode if mode == 'concurrent' else 0
    if obs_mode == 2:
        pc['slow_obs_interval'], pc['slow_obs_probe'], pc['slow_obs_warm'] = mise
    if mode == 'cpu':
        pc['plugins'] = []
    else:
        arb = {'impl': 'PIMArbiter_CPUFirstO3Predict', 'polling_interval': 100, 'idle_threshold': idle,
               'pim_task_file_name': os.path.join(work, f'pim_task_{os.getpid()}')}
        if window_log:
            arb.update(window_log=window_log, window_len=window_len)
        pc['plugins'] = [{'PIMControllerPlugin': arb}]
    return cfg


def run(cfg, yaml_path):
    """Run the simulator on one configuration; returns its statistics, or None if the simulator failed."""
    yaml.safe_dump(cfg, open(yaml_path, 'w'))
    p = subprocess.run([BIN, '-f', yaml_path], cwd=COSM_ROOT, capture_output=True, text=True)
    if p.returncode != 0:
        return None
    stats = {}
    for line in p.stdout.splitlines():
        m = re.match(r'\s*([A-Za-z0-9_]+):\s+([-0-9.eE+]+)', line)
        if m:
            stats[m.group(1)] = float(m.group(2))
    return stats


def core_ms(stats, core, scale):
    """Run time of `core` in ms, per kernel invocation (the trace covers `scale` invocations)."""
    return (stats[f'cycles_recorded_core_{core}'] - stats['simulation_start_clk']) * CYC_TO_MS / scale


def asm_slowdown(stats, core):
    """ASM estimate of a core's slowdown: S = (1 - alpha) + alpha / (1 - f), with alpha the fraction of cycles
    the ROB head waits on memory and f the share of the core's memory wait spent behind PIM (capped at 0.9).
    Returns (1 - 1/S, alpha, f)."""
    t_tot = stats[f'cycles_recorded_core_{core}'] - stats['simulation_start_clk']
    alpha = stats.get(f'rob_stall_cycles_core_{core}', 0.0) / max(1.0, t_tot)
    wait = stats.get(f'obs_wait_cyc_c{core}_0', 0.0) + stats.get(f'obs_wait_cyc_c{core}_1', 0.0)
    pim = stats.get(f'obs_pim_cyc_c{core}_0', 0.0) + stats.get(f'obs_pim_cyc_c{core}_1', 0.0)
    f = min(0.9, pim / wait) if wait > 0 else 0.0
    S = (1.0 - alpha) + alpha / (1.0 - f)
    return max(0.0, 1.0 - 1.0 / S), alpha, f
