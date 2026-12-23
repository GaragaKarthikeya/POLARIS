"""Application switching inside one continuous simulation. The six phone applications take turns on the cores for three rounds,
and the cache keeps what the previous application left. The runtime knows which application runs, as the operating system
does, and changes to its model at the next kernel. The one kernel that spans a switch is not used for learning.

  python -m experiments.switching alone                      the same schedule without PIM: the reference for slowdowns
  python -m experiments.switching run qwen2 polaris --seed 1

policies: polaris, polaris-empty (a new model at every visit), best (each application's best fixed setting), static:<setting>
Results go to runs/switching/<run>/log.jsonl, one line per launch as in live.py, with the visit and the application."""
import argparse
import bisect
import json
import pathlib
import sys
import time

import numpy as np

from polaris import agents
from polaris.workloads import PHONE
from . import simulator
from .live import SEED_SHIFT, connect, read_progress, simulate, to_simulator

FOLDER = simulator.RUNS / 'switching'
BEST = pathlib.Path(__file__).with_name('best_settings.json')         # written by analysis/compare.py
ROUNDS, STEPS = 3, 16                                                  # steps per visit, on average
VISITS = ROUNDS * len(PHONE)
# Length of a decode step (million CPU cycles, mean of the LLMs) and instructions per cycle without PIM
STEP_LENGTH = {'10': 2.10, '22': 2.39, '30': 3.69, '40': 1.88, '51': 2.92, '60': 2.85}
IPC = {'10': .283, '22': .370, '30': .317, '40': .702, '51': .274, '60': .293}


def config(folder, pim_trace, alone=False):
    schedule = folder / 'schedule.txt'
    schedule.write_text(''.join(f'{simulator.app_trace(a)} {int(STEPS * STEP_LENGTH[a] * IPC[a] * 1e6)}\n' for a in PHONE))
    c = simulator.config([PHONE[0]], folder, pim_trace, alone=alone)
    c['Frontend']['cpu_schedules'] = [str(schedule)]
    return c


def run_alone():
    folder = FOLDER / 'alone'
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / 'progress.txt'
    log.write_text('')
    c = config(folder, next(iter(simulator.pim_kernels('qwen2').values()))['trace']['128'], alone=True)
    c['Frontend'].update(progress_log=str(log), progress_every=1000)
    process, end = simulate(c, folder), None
    while process.poll() is None:
        time.sleep(5)
        p = read_progress(log)
        starts = np.flatnonzero(np.diff(p[:, 3])) + 1
        if end is None and len(starts) >= VISITS:
            end = p[-1, 0] + 12e6                                      # a little further: the last kernel may run over
        if end is not None and p[-1, 0] > end:
            process.terminate()
            process.wait()
    if end is None:
        sys.exit(f'the simulator stopped early: {(folder / "errors.txt").read_text()[-500:]}')
    p = read_progress(log)
    starts = np.flatnonzero(np.diff(p[:, 3])) + 1
    np.savez_compressed(FOLDER / 'alone.npz', cycles=np.r_[0, p[:, 0]], insts=np.r_[0, p[:, 2]], visits=np.r_[0, p[starts, 2]])
    log.unlink()


class Alone:
    """Progress of the schedule without PIM, and the instruction at which every visit starts."""
    def __init__(self):
        if not (FOLDER / 'alone.npz').exists():
            sys.exit('first run: python -m experiments.switching alone')
        data = np.load(FOLDER / 'alone.npz')
        self.cycles, self.insts, self.visits = (data[k].tolist() for k in ('cycles', 'insts', 'visits'))

    def at(self, x):
        j = min(max(bisect.bisect_right(self.insts, x), 1), len(self.insts) - 1)
        a, b = self.insts[j - 1], self.insts[j]
        return self.cycles[j - 1] + (self.cycles[j] - self.cycles[j - 1]) * (x - a) / max(b - a, 1)

    def visit(self, x):
        return bisect.bisect_right(self.visits, x) - 1


def run(llm, policy, seed=1, visits=VISITS):
    folder = FOLDER / f"{llm}_{policy.replace(':', '_')}_s{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'finished').unlink(missing_ok=True)
    kernels = simulator.pim_kernels(llm)
    order = list(kernels)
    alone = Alone()
    saved = {}

    def agent_for(visit):
        app = PHONE[visit % len(PHONE)]
        if policy == 'polaris':
            return saved.setdefault(app, agents.Polaris(1, .02, seed + 100 * PHONE.index(app)))
        if policy == 'polaris-empty':
            return agents.Polaris(1, .02, seed + 100 * visit)
        return agents.Static(1, .02, seed, json.loads(BEST.read_text())[f'{llm}_{app}'] if policy == 'best' else policy.split(':', 1)[1])

    simulator.write_kernel_list(folder / 'kernels.lib', kernels, VISITS * 400 * len(order))       # more than enough
    (folder / 'run.json').write_text(json.dumps(dict(
        llm=llm, policy=policy, seed=seed, ms_per_cycle=simulator.ms_per_cycle(1), kernels={k: [v['weight'], v['scale']] for k, v in kernels.items()})))
    visit, first, launches = 0, 0, 0                                   # first: launch at which the current visit started
    agent = agent_for(0)
    with connect(folder, config(folder, folder / 'kernels.lib'), (seed - 1) * SEED_SHIFT) as (lines, reply, process), open(folder / 'log.jsonl', 'w') as log:
        for line in lines:
            if line.strip() == 'start':
                settings = {k: agent.choose(k) for k in order}
            else:
                launch, start, end, i0, i1, *_ = map(float, line.split())
                kernel = order[int(launch) % len(order)]
                cycles, t_alone = end - start, alone.at(i1) - alone.at(i0)
                v0, v1 = alone.visit(i0), alone.visit(i1)
                ms = simulator.ms_per_cycle(1) / kernels[kernel]['scale']
                if v0 == visit == v1:
                    agent.update(kernel, settings[kernel], cycles * ms, [t_alone * ms], kernels[kernel]['weight'])
                log.write(json.dumps(dict(visit=visit, app=PHONE[visit % len(PHONE)], step=(launches - first) // len(order), kernel=kernel, setting=settings[kernel],
                                          cycles=int(cycles), alone=[t_alone], spans_switch=v0 != v1)) + '\n')
                launches += 1
                if v1 >= visits:
                    break
                if v1 != visit:
                    agent.restart_step()
                    visit, first = v1, launches
                    agent = agent_for(visit)
                    agent.restart_step()
                    settings = {k: agent.choose(k) for k in order}
                elif (launches - first) % len(order) == 0:
                    agent.end_step()
                    settings = {k: agent.choose(k) for k in order}
                    log.flush()
            reply.write(to_simulator(settings[order[launches % len(order)]]))
            reply.flush()
        else:
            sys.exit(f'{folder.name} stopped early: {(folder / "errors.txt").read_text()[-500:]}')
    (folder / 'finished').touch()
    return folder


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='what', required=True)
    sub.add_parser('alone')
    q = sub.add_parser('run')
    q.add_argument('llm')
    q.add_argument('policy')
    q.add_argument('--seed', type=int, default=1)
    q.add_argument('--visits', type=int, default=VISITS, help='stop after this many visits')
    a = p.parse_args()
    if a.what == 'alone':
        run_alone()
    else:
        print(run(a.llm, a.policy, a.seed, a.visits))
