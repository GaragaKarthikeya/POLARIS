"""One continuous simulation: an LLM decodes, kernel after kernel, next to one or two applications that never stop, and a
policy picks the setting of every kernel from what it has measured so far.

  python -m experiments.live alone 10+22                                the applications without PIM: the reference for slowdowns
  python -m experiments.live run qwen2 10+22 polaris --steps 60 --seed 1 --budget 2

Workloads and policies: polaris/workloads.py and POLICIES below. Results go to runs/live/<run>/ (or $POLARIS_RUNS/live):
  run.json    what was run, and weight and scale of every kernel type
  log.jsonl   one line per launch: step, kernel, setting, length in CPU cycles, CPU cycles that each application needed
              without PIM for the same instructions, and the counters for ASM [stall, read wait, wait behind PIM]
  model.json  POLARIS only: the model to start from when the application returns or runs in a pair
  finished    an empty file, written at the end of a complete run
  windows_ch<channel>.txt   with --windows: PIM loads and stores issued in every window of 4000 DRAM cycles"""
import argparse
import contextlib
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np
import yaml

from polaris import agents
from polaris.workloads import name
from . import simulator

LIVE = simulator.RUNS / 'live'
LISTS = pathlib.Path(__file__).with_name('controller_lists.json')
SEED_SHIFT = 777777       # CPU cycles by which the first kernel starts later from one seed to the next

POLICIES = {
    'polaris': 'POLARIS; a pair starts from the saved models of its two applications',
    'polaris-empty': 'POLARIS for a pair, from an empty model',
    'app-only': 'one setting for all kernel types',
    'fixed-penalty': 'multipliers fixed at 5',
    'quadratic': 'a linear and a quadratic feature per parameter',
    'hill-climbing': 'one parameter at a time, from the default of COSM',
    'sarsa-0': 'SARSA with discount factor 0; also sarsa-0.5 and sarsa-0.95',
    'gp-joint': 'Gaussian process with one covariance for all parameters',
    'gp-per-parameter': 'Gaussian process with one covariance per parameter',
    'controller': 'feedback controller on a list profiled on other applications',
    'controller-other-llms': 'the same, on a list profiled on the other two LLMs',
    'random': 'a random setting for every launch',
    'static:<setting>': 'one setting for the whole run'}


def run_name(llm, apps, policy, budget='2', seed=1, slowdown='measured', write_rule='hold', windows=False):
    extra = ('_asm' if slowdown == 'asm' else '') + ('' if write_rule == 'hold' else f'_{write_rule}') + ('_windows' if windows else '')
    return f"{llm}_{apps}_{policy.replace(':', '_')}{extra}_b{budget}_s{seed}"


# ---------------------------------------------------------------- the applications without PIM

def alone_path(apps):
    return simulator.RUNS / 'alone' / f'{apps}.npz'


def simulate(config, folder):
    path = folder / 'config.yaml'
    path.write_text(yaml.safe_dump(config))
    return subprocess.Popen([str(simulator.BINARY), '-f', str(path)], cwd=simulator.BINARY.parent.parent, stdout=subprocess.DEVNULL, stderr=open(folder / 'errors.txt', 'w'))


def read_progress(path):
    """Progress log of the simulator -> [cycle, core, instructions, application], without an unfinished last line."""
    text = path.read_bytes()
    return np.array(text[:text.rfind(b'\n') + 1].split(), dtype=np.int64).reshape(-1, 4)


def run_alone(apps, cycles):
    folder = simulator.RUNS / 'alone' / apps
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / 'progress.txt'
    log.write_text('')
    c = simulator.config(apps.split('+'), folder, next(iter(simulator.pim_kernels('qwen2').values()))['trace']['128'], alone=True)
    c['Frontend'].update(progress_log=str(log), progress_every=1000)
    process = simulate(c, folder)
    while process.poll() is None:
        time.sleep(1)
        with open(log, 'rb') as f:
            f.seek(max(0, os.path.getsize(log) - 400))
            tail = f.read().split(b'\n')
        if len(tail) > 2 and int(tail[-2].split()[0]) >= cycles:
            process.terminate()
            process.wait()
    p = read_progress(log)
    n = apps.count('+') + 1
    p = p[:len(p) // n * n]
    if not len(p) or p[-1, 0] < cycles:
        sys.exit(f'the simulator stopped early: {(folder / "errors.txt").read_text()[-500:]}')
    np.savez_compressed(alone_path(apps), **{f'cycles{i}': p[p[:, 1] == i, 0] for i in range(n)}, **{f'insts{i}': p[p[:, 1] == i, 2] for i in range(n)})
    log.unlink()


class Alone:
    """Progress of the applications without PIM."""
    def __init__(self, apps):
        if not alone_path(apps).exists():
            sys.exit(f'first run: python -m experiments.live alone {apps}')
        data = np.load(alone_path(apps))
        self.cycles = [data[f'cycles{i}'] for i in range(apps.count('+') + 1)]
        self.insts = [data[f'insts{i}'] for i in range(apps.count('+') + 1)]

    def time(self, i, first, last):
        """CPU cycles that application i needs alone from one instruction to another; None beyond the end of the reference."""
        if self.insts[i][-1] <= last:
            return None
        t = np.interp([first, last], self.insts[i], self.cycles[i])
        return float(t[1] - t[0])


# ---------------------------------------------------------------- policies

def make_policy(policy, llm, apps, budget, seed, slowdown='measured', write_rule='hold'):
    parts = apps.split('+')
    n = len(parts)
    budgets = [float(b) for b in budget.split('-')]
    budgets = [b / 100 for b in (budgets if len(budgets) == n else budgets * n)]
    if policy == 'polaris' and n > 1:
        saved = []
        for a, b in zip(parts, budgets):
            path = LIVE / run_name(llm, a, 'polaris', f'{100 * b:g}', (seed - 1) % 3 + 1, slowdown, write_rule) / 'model.json'
            if not path.exists():
                sys.exit(f'a pair starts from the saved models of its applications; first run POLARIS next to {name(a)} alone ({path} is missing)')
            saved.append(json.loads(path.read_text()))
        return agents.Polaris(n, budgets, seed, saved=saved)
    if policy.startswith('static:'):
        return agents.Static(n, budgets, seed, policy.split(':', 1)[1])
    if policy.startswith('sarsa-'):
        return agents.Sarsa(n, budgets, seed, gamma=float(policy.split('-')[1]))
    if policy.startswith('controller'):
        return agents.FeedbackController(n, budgets, seed, json.loads(LISTS.read_text())[policy][f'{llm}_{apps}'])
    return {'polaris': lambda: agents.Polaris(n, budgets, seed),
            'polaris-empty': lambda: agents.Polaris(n, budgets, seed),
            'app-only': lambda: agents.Polaris(n, budgets, seed, app_only=True),
            'fixed-penalty': lambda: agents.Polaris(n, budgets, seed, fixed_penalty=5.),
            'quadratic': lambda: agents.Polaris(n, budgets, seed, quadratic=True),
            'hill-climbing': lambda: agents.HillClimbing(n, budgets, seed),
            'gp-joint': lambda: agents.GaussianProcess(n, budgets, seed),
            'gp-per-parameter': lambda: agents.GaussianProcess(n, budgets, seed, per_parameter=True),
            'random': lambda: agents.Random(n, budgets, seed + sum(map(ord, ''.join(parts))))}[policy]()


def asm_slowdown(stall, wait, pim_wait, cycles):
    """ASM's estimate: the core stalls on memory in a share a of its cycles, and PIM causes a share f of its read waits."""
    a = stall / cycles
    f = min(.9, pim_wait / wait) if wait > 0 else 0.
    return max(0., 1 - 1 / (1 - a + a / (1 - f)))


# ---------------------------------------------------------------- one live run

@contextlib.contextmanager
def connect(folder, config, delay):
    """Starts the simulator and yields the pipes between it and the policy: (lines from the simulator, settings to it, process)."""
    to, back = folder / 'to_agent', folder / 'from_agent'
    for p in (to, back):
        p.unlink(missing_ok=True)
        os.mkfifo(p)
    config['Frontend'].update(agent_to=str(to), agent_from=str(back), agent_delay=delay)
    process = simulate(config, folder)
    try:
        with open(to) as lines, open(back, 'w') as settings:
            yield lines, settings, process
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        to.unlink()
        back.unlink()


def to_simulator(setting):
    """nPTL:pred_th:bus_th:io_int:idle_th in the order that the simulator reads."""
    nptl, *others = setting.split(':')
    return ' '.join(others + [nptl]) + '\n'


def run(llm, apps, policy, steps=60, budget='2', seed=1, slowdown='measured', write_rule='hold', windows=False):
    folder = LIVE / run_name(llm, apps, policy, budget, seed, slowdown, write_rule, windows)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'finished').unlink(missing_ok=True)
    n = apps.count('+') + 1
    kernels = simulator.pim_kernels(llm)
    order = list(kernels)
    alone = Alone(apps)
    agent = make_policy(policy, llm, apps, budget, seed, slowdown, write_rule)
    simulator.write_kernel_list(folder / 'kernels.lib', kernels, steps * len(order))
    config = simulator.config(apps.split('+'), folder, folder / 'kernels.lib', write_rule=write_rule, asm_counters=slowdown == 'asm' or policy == 'random')
    if windows:
        config['MemorySystem']['PIMController']['plugins'][0]['PIMControllerPlugin'].update(window_log=str(folder / 'windows'), window_len=4000)
    (folder / 'run.json').write_text(json.dumps(dict(
        llm=llm, apps=apps, policy=policy, steps=steps, budget=budget, seed=seed, slowdown=slowdown, write_rule=write_rule, ms_per_cycle=simulator.ms_per_cycle(n),
        kernels={k: [v['weight'], v['scale']] for k, v in kernels.items()})))
    launches, settings = 0, {}
    with connect(folder, config, (seed - 1) * SEED_SHIFT) as (lines, reply, process), open(folder / 'log.jsonl', 'w') as log:
        for line in lines:
            if line.strip() != 'start':
                launch, start, end, *counters = map(float, line.split())
                kernel = order[int(launch) % len(order)]
                cycles = end - start
                cores = [counters[5 * i:5 * i + 5] for i in range(n)]     # instructions at start and end, stall, wait, wait behind PIM
                t_alone = [alone.time(i, c[0], c[1]) for i, c in enumerate(cores)]
                if None in t_alone:
                    break
                ms = simulator.ms_per_cycle(n) / kernels[kernel]['scale']
                if slowdown == 'asm':
                    seen = [cycles * ms * (1 - asm_slowdown(*c[2:], cycles)) for c in cores]
                else:
                    seen = [t * ms for t in t_alone]
                agent.update(kernel, settings[kernel], cycles * ms, seen, kernels[kernel]['weight'])
                log.write(json.dumps(dict(step=launches // len(order), kernel=kernel, setting=settings[kernel], cycles=int(cycles), alone=t_alone, asm=[c[2:] for c in cores])) + '\n')
                launches += 1
                if launches % len(order) == 0:
                    agent.end_step()
                    log.flush()
            if launches == steps * len(order):
                break
            if launches % len(order) == 0:
                settings = {k: agent.choose(k) for k in order}
            reply.write(to_simulator(settings[order[launches % len(order)]]))
            reply.flush()
        else:
            process.wait()
    if launches < steps * len(order):
        sys.exit(f'{folder.name} stopped after {launches} launches: ' + ('the reference without PIM is too short' if process.returncode in (0, -9) else (folder / 'errors.txt').read_text()[-500:]))
    model = agent.save()
    if model:
        (folder / 'model.json').write_text(json.dumps(model))
    (folder / 'finished').touch()
    return folder


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, epilog='policies:\n' + '\n'.join(f'  {k:24s}{v}' for k, v in POLICIES.items()))
    sub = p.add_subparsers(dest='what', required=True)
    q = sub.add_parser('alone')
    q.add_argument('apps')
    q.add_argument('--cycles', type=float, default=500e6, help='length in CPU cycles; 100 steps need up to 300M')
    q = sub.add_parser('run')
    q.add_argument('llm')
    q.add_argument('apps')
    q.add_argument('policy')
    q.add_argument('--steps', type=int, default=60)
    q.add_argument('--budget', default='2', help='slowdown budget in percent; two applications may have different ones, e.g. 2-5')
    q.add_argument('--seed', type=int, default=1)
    q.add_argument('--slowdown', choices=['measured', 'asm'], default='measured', help='what the policy sees: the true slowdown, or the online estimate of ASM')
    q.add_argument('--write-rule', choices=list(simulator.WRITE_RULES), default='hold', help='how PIM transfers treat CPU writes, see simulator.py')
    q.add_argument('--windows', action='store_true', help='also log the PIM progress in time windows')
    a = p.parse_args()
    if a.what == 'alone':
        run_alone(a.apps, a.cycles)
    else:
        print(run(a.llm, a.apps, a.policy, a.steps, a.budget, a.seed, a.slowdown, a.write_rule, a.windows))
