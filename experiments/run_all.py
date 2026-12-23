"""All simulations of the paper: 6341 runs, about one day on 24 threads.

  python -m experiments.run_all --list                    shows how many runs each part has
  python -m experiments.run_all -j 8                      runs everything, eight simulations at a time; run it again to continue
  python -m experiments.run_all -j 8 --llm qwen2 --apps 10 22 10+22 --only polaris random      a part of it

Finished runs are skipped. Afterwards, `POLARIS_DATA=<folder> python -m analysis.data pack` packs the results, and with the same
variable, analysis/ and figures/ use them instead of the published data."""
import argparse
import collections
import concurrent.futures
import subprocess
import sys

from analysis.data import load
from polaris.settings import DEFAULT, STATIC_SHARED
from polaris.workloads import BENCH, LLMS, PAIRS, PHONE
from . import live, simulator, switching

LEARNERS = ['app-only', 'fixed-penalty', 'quadratic', 'hill-climbing', 'gp-joint', 'gp-per-parameter', 'sarsa-0', 'sarsa-0.5', 'sarsa-0.95', 'controller', 'controller-other-llms']
SEEDS = (1, 2, 3)


def jobs():
    """-> (stage, part, LLM, applications, output file, arguments). A stage needs the results of the ones before it."""
    out = []

    def add(stage, part, llm, apps, policy, steps, seed, budget='2', slowdown='measured'):
        out.append((stage, part, llm, apps, live.LIVE / live.run_name(llm, apps, policy, budget, seed, slowdown),
                    ['experiments.live', 'run', llm, apps, policy, '--steps', steps, '--seed', seed, '--budget', budget, '--slowdown', slowdown]))

    for apps in PHONE + PAIRS + BENCH:
        out.append((0, 'alone', None, apps, live.alone_path(apps), ['experiments.live', 'alone', apps, '--cycles', 320e6 if '+' in apps else 500e6]))
    out.append((0, 'switching', None, None, switching.FOLDER / 'alone.npz', ['experiments.switching', 'alone']))
    for llm in LLMS:
        for apps in PHONE + PAIRS + BENCH:
            add(1, 'random', llm, apps, 'random', 60, 1)
        for apps in PHONE + PAIRS:
            stage = 2 if '+' in apps else 1                              # pairs start from the models of their applications
            for seed in SEEDS:
                add(stage, 'polaris', llm, apps, 'polaris', 100, seed)
                for budget in ('1', '3', '5') + (('2-5', '5-2') if '+' in apps else ()):
                    add(stage, 'budgets', llm, apps, 'polaris', 60, seed, budget)
                if '+' in apps:
                    add(1, 'learners', llm, apps, 'polaris-empty', 60, seed)
                for policy in LEARNERS:
                    add(1, 'learners', llm, apps, policy, 60, seed)
            add(stage, 'asm', llm, apps, 'polaris', 60, 1, slowdown='asm')
            if '+' not in apps:
                name = live.run_name(llm, apps, 'static:' + DEFAULT, windows=True)
                out.append((1, 'windows', llm, apps, live.LIVE / name, ['experiments.live', 'run', llm, apps, 'static:' + DEFAULT, '--steps', 8, '--windows']))
        for policy in ('polaris', 'polaris-empty', 'best', 'static:' + DEFAULT, 'static:' + STATIC_SHARED, 'static:128:8:12:960:0'):
            for seed in SEEDS:
                out.append((1, 'switching', llm, None, switching.FOLDER / f"{llm}_{policy.replace(':', '_')}_s{seed}", ['experiments.switching', 'run', llm, policy, '--seed', seed]))
    for llm, apps, policy, _, seed in load('fixed'):                      # the settings that the search in analysis/compare.py led to
        add(1, 'fixed', llm, apps, policy, 25, seed)
    return out


def finished(path):
    return path.exists() if path.suffix == '.npz' else (path / 'finished').exists()


def execute(job):
    _, part, _, _, path, arguments = job
    r = subprocess.run([sys.executable, '-m', *map(str, arguments)], cwd=simulator.ROOT, capture_output=True, text=True)
    return part, path.name, r.returncode, r.stderr[-300:]


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('-j', type=int, default=4, help='simulations at a time; each needs one core and less than 1 GB of memory')
    p.add_argument('--llm', nargs='*', default=list(LLMS))
    p.add_argument('--apps', nargs='*', default=PHONE + PAIRS + BENCH)
    p.add_argument('--only', nargs='*', help='parts: alone, random, fixed, polaris, budgets, learners, asm, switching, windows')
    p.add_argument('--list', action='store_true')
    a = p.parse_args()
    parts = a.only and set(a.only) | {'alone'}
    chosen = [j for j in jobs() if (j[2] in a.llm or j[2] is None) and (j[3] in a.apps or j[3] is None) and (not parts or j[1] in parts)]
    if a.list:
        for part, n in collections.Counter(j[1] for j in chosen).items():
            print(f'{part:10s}{n:6d} runs, {sum(finished(j[4]) for j in chosen if j[1] == part)} finished')
        sys.exit()
    for llm in a.llm:
        simulator.pim_kernels(llm)
    failed = 0
    for stage in range(3):
        waiting = [j for j in chosen if j[0] == stage and not finished(j[4])]
        with concurrent.futures.ThreadPoolExecutor(a.j) as pool:
            for n, (part, name, code, error) in enumerate(pool.map(execute, waiting), 1):
                failed += code != 0
                print(f'stage {stage + 1} of 3, {n} of {len(waiting)}: {part} {name}' + (f' FAILED {error}' if code else ''), flush=True)
    sys.exit(failed > 0)
