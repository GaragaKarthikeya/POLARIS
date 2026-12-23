"""A fast stand-in for the simulator, for runs that would take too long: latency and slowdowns come from the additive model of a
workload (analysis/compare.py), plus the residuals of a random launch of the same kernel type from the runs with random settings.

Used for one question of the reviewers: does an RL agent with a long horizon catch up if it trains longer than 60 steps?

  python -m analysis.emulator          SARSA with three discount factors and POLARIS, 400 steps each"""
import concurrent.futures

import numpy as np

from polaris import agents
from polaris.settings import INDEX, ONE_HOT
from polaris.workloads import WORKLOADS
from .compare import SEEDS, additive_model, geomean, oracle
from .data import load

POLICIES = {'SARSA, gamma = 0': lambda *a: agents.Sarsa(*a), 'SARSA, gamma = 0.5': lambda *a: agents.Sarsa(*a, gamma=.5),
            'SARSA, gamma = 0.95': lambda *a: agents.Sarsa(*a, gamma=.95), 'POLARIS': lambda *a: agents.Polaris(*a)}
STEPS, WINDOWS = 400, [(0, 10), (30, 60), (90, 120), (190, 220), (370, 400)]


class Emulator:
    def __init__(self, llm, apps):
        self.kernels, self.W = additive_model(llm, apps)
        r = load('random')[llm, apps, 'random', '2', 1]
        self.weight = dict(zip(r.kernels, r.weight))
        used = slice(len(r.kernels), None)
        Y = np.c_[np.log(r.latency), 1 - r.alone / r.latency[:, None]][used]
        self.residuals = {}
        for j, k in enumerate(self.kernels):
            chosen = r.kernel[used] == r.kernels.index(k)
            self.residuals[k] = Y[chosen] - ONE_HOT[r.setting[used][chosen]] @ self.W[:17] - self.W[17 + j]

    def run(self, agent, steps, seed):
        """-> tokens/s of every step"""
        rng, speed = np.random.default_rng(1000 + seed), []
        for _ in range(steps):
            settings, total = {k: agent.choose(k) for k in self.kernels}, 0
            for j, k in enumerate(self.kernels):
                residuals = self.residuals[k]
                y = ONE_HOT[INDEX[settings[k]]] @ self.W[:17] + self.W[17 + j] + residuals[rng.integers(len(residuals))]
                latency = float(np.exp(y[0]))
                agent.update(k, settings[k], latency, [latency * (1 - s) for s in y[1:]], self.weight[k])
                total += self.weight[k] * latency
            agent.end_step()
            speed.append(1000 / total)
        return np.array(speed)


def job(case):
    llm, apps, seed = case
    emulator, n = Emulator(llm, apps), apps.count('+') + 1
    best = oracle(llm, apps)[1]
    speeds = [emulator.run(make(n, [.02] * n, seed), STEPS, seed) for make in POLICIES.values()]
    return [[1 / np.mean(1 / s[a:b]) / best for a, b in WINDOWS] for s in speeds]


def long_runs():
    """[policy][window]: throughput in percent of Per-Workload Oracle, mean over 63 workloads and three seeds"""
    with concurrent.futures.ProcessPoolExecutor() as pool:
        r = np.array(list(pool.map(job, [(*w, s) for w in WORKLOADS for s in SEEDS], chunksize=2)))
    return {p: [100 * geomean(r[:, i, j]) for j in range(len(WINDOWS))] for i, p in enumerate(POLICIES)}


if __name__ == '__main__':
    print(f"{'steps':22s}" + ''.join(f'{f"{a + 1}-{b}":>10s}' for a, b in WINDOWS))
    for policy, shares in long_runs().items():
        print(f'{policy:22s}' + ''.join(f'{x:9.1f}%' for x in shares))
