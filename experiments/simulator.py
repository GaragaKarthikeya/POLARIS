"""Configures COSM's simulator for live runs and generates the PIM commands of every kernel.

CPU model: COSM lets one application drive eight 2.1 GHz cores, modelled as one core with eight times the clock and
instruction window. Two applications get four of these cores each and share the 4 MB last-level cache and its 16 miss slots."""
import contextlib
import io
import json
import lzma
import os
import pathlib
import random
import shutil
import sys
import tempfile

import numpy as np
import yaml

from polaris.settings import DEFAULT, LEVELS
from polaris.workloads import APPS, LLMS

ROOT = pathlib.Path(__file__).resolve().parent.parent
SIMULATOR = ROOT / 'simulator'
BINARY = pathlib.Path(os.environ.get('RAMULATOR', SIMULATOR / 'build' / 'ramulator2'))
RUNS = pathlib.Path(os.environ.get('POLARIS_RUNS', ROOT / 'runs'))      # everything that the experiments write
CORES, LLC_MB, MISS_SLOTS = 8, 4, 16

# Protection of CPU writes from PIM transfers: options of the arbiter and of the bus check (see simulator/CHANGES.md)
WRITE_RULES = {'hold': (True, False),       # all experiments of the paper: transfers wait for a CPU write whose row is open
               'check': (False, True),      # the bus check counts waiting CPU writes like reads, as COSM's paper describes it
               'none': (False, False)}      # COSM's artifact as released

sys.path.insert(0, str(SIMULATOR / 'simulations'))
from common import LPDDR5PIM_8Gb_x16 as DRAM      # noqa: E402  (COSM's modules)
from llm import get_network                       # noqa: E402


def cpu_clock_ratio(n_apps):
    return DRAM.cpu_clk_ratio * (CORES // n_apps)


def ms_per_cycle(n_apps):
    """Length of a cycle of the modelled core."""
    return (1.0 / 1e6 / cpu_clock_ratio(n_apps) * DRAM.dram_clk_ratio) * DRAM.t_clk / 1000.0


def app_trace(app):
    """Path of an application's trace; the large ones are stored compressed and unpacked on first use."""
    path = SIMULATOR / 'simulations' / 'traces' / APPS[app][1]
    if not path.exists():
        with lzma.open(f'{path}.xz') as packed, tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
            shutil.copyfileobj(packed, out)
        os.chmod(out.name, 0o644)
        os.replace(out.name, path)
    return str(path)


def pim_kernels(llm):
    """PIM commands of all kernel types of one decode step, generated once for every nPTL with COSM's trace generator.
    Returns {kernel: {'weight': launches per token, 'scale': launches that one trace covers, 'trace': {nPTL: path}}}."""
    folder = RUNS / 'pim_kernels' / llm
    if not (folder / 'kernels.json').exists():
        folder.parent.mkdir(parents=True, exist_ok=True)
        temporary = pathlib.Path(tempfile.mkdtemp(prefix=f'{llm}.', dir=folder.parent))      # several runs may get here at once
        model, layers = LLMS[llm]
        kernels = {}
        for nptl in LEVELS[0]:
            class Options:
                N = 1024
                trace_type = 'commandreg'
                pim_arbiter = 'PIMArbiter_CPUFirstO3Predict'
                pim_task_length = nptl
                pim_bitwidth = 16
                auto_division = False
                trace_seed = 42
                trace_part = None
            Options.model = model
            np.random.seed(42)
            random.seed(42)
            dram = DRAM(n_channel=2, n_rank=2, cpu_clk_ratio=cpu_clock_ratio(1))
            dram.pim_task_length = nptl
            dram.pim_wire_width = 16
            target = temporary / f'nPTL_{nptl}'
            target.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):
                per_layer, per_token = get_network(Options(), dram, print_func=lambda *a, **k: None).gen_trace(f'{target}/', '', block_size=4194304)
            for weight, parts in ((layers, per_layer), (1, per_token)):
                for kernel, path, scale in parts:
                    k = kernels.setdefault(kernel, dict(weight=weight, scale=scale, trace={}))
                    k['trace'][str(nptl)] = os.path.relpath(os.path.join(path, 'pim.trace'), temporary)
        (temporary / 'kernels.json').write_text(json.dumps(kernels, indent=1))
        try:
            temporary.rename(folder)
        except OSError:                                            # another run was faster
            shutil.rmtree(temporary)
    kernels = json.loads((folder / 'kernels.json').read_text())
    for k in kernels.values():
        k['trace'] = {nptl: str(folder / path) for nptl, path in k['trace'].items()}
    return kernels


def write_kernel_list(path, kernels, launches):
    """Input of a live run: the kernels in the order of their launches, over and over (simulator/src/.../pim_core.h)."""
    lines = [f'{kernel} {nptl} {trace}' for kernel, k in kernels.items() for nptl, trace in k['trace'].items()]
    path.write_text('\n'.join(lines + [f'launches {launches}', '']))


def config(apps, folder, pim_trace, alone=False, write_rule='hold', asm_counters=False):
    """Simulator configuration: COSM's own, for LPDDR5-6400 with two channels and two ranks, its arbiter and its scheduler.
    alone: without PIM, as a reference."""
    n = len(apps)
    nptl, pred, bus, io, idle = map(int, DEFAULT.split(':'))       # until the agent sends its first setting
    hold_for_writes, check_writes = WRITE_RULES[write_rule]
    c = yaml.safe_load((SIMULATOR / 'simulations' / 'simulator' / 'config.yaml').read_text())
    c['Frontend'].update(
        cpu_traces=[app_trace(a) for a in apps], pim_trace=str(pim_trace), test_mode='cpu' if alone else 'concurrent',
        num_expected_insts=2000000000, clock_ratio=cpu_clock_ratio(n), ipc=4, inst_window_depth=160 * (CORES // n),
        cpu_warmup_round=1, max_warmup_trace=4000000,              # COSM's warm-up: one pass over the trace, at most 4M instructions
        llc_capacity_per_core=f'{LLC_MB // n}MB', llc_num_mshr_per_core=MISS_SLOTS // n, llc_fair=True)
    m = c['MemorySystem']
    m['clock_ratio'] = DRAM.dram_clk_ratio
    m['PIMDRAM']['org'].update(channel=2, rank=2, pim_bitwidth=16)
    m['PIMDRAM']['timing'].update(nPTL=nptl, nPTPL=8, nBL64=16)
    controller = m['PIMController']
    controller['PIMScheduler']['impl'] = 'PIMScheduler_Cluster'
    controller['QueueAnalizer'].update(pred_th=pred, bus_th=bus, io_send_interval=io, check_writes=check_writes)
    controller['asm_counters'] = asm_counters
    controller['plugins'] = [] if alone else [{'PIMControllerPlugin': dict(
        impl='PIMArbiter_CPUFirstO3Predict', polling_interval=100, idle_threshold=idle, hold_for_writes=hold_for_writes,
        pim_task_file_name=str(folder / 'pim_task'))}]
    return c
