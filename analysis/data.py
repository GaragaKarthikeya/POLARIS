"""The live runs behind the paper, one file per kind of run in data/:

  fixed.npz      fixed settings, 25 steps each                  random.npz     a random setting for every launch, 60 steps
  polaris.npz    POLARIS at all budgets, 60 or 100 steps        learners.npz   the learners of Table II, 60 steps
  asm.npz        POLARIS with ASM's slowdown estimate           switching.npz  application switching (Fig. 5)
  windows.npz    PIM loads and stores in every window of 4000 DRAM cycles (analysis/variation.py)

All files except the last hold one entry per launch, run after run:
  setting   index into polaris.settings.SETTINGS
  cycles    length of the launch in cycles of the modelled core
  alone     cycles that each application would have needed without PIM for the instructions that it executed meanwhile
  asm       counters for ASM's estimate, per application: stall cycles, read wait, wait behind PIM (random and asm only)
  visit, step, kernel, spans_switch     (switching only; elsewhere the kernels follow each other in a fixed order)
and as JSON texts: `runs`, a list with the workload, policy, budget, seed and number of launches of every run, and
`kernels`, for every LLM the kernel types in the order of their launches with their weight (launches per token) and scale
(launches of the real kernel that one simulated launch covers).

  python -m analysis.data pack       packs your own runs (runs/, see experiments/) into $POLARIS_DATA"""
import functools
import json
import os
import pathlib
import sys

import numpy as np

from polaris.settings import INDEX, SETTINGS

DATA = pathlib.Path(os.environ.get('POLARIS_DATA', pathlib.Path(__file__).resolve().parent.parent / 'data'))


class Run:
    def __init__(self, meta, kernels, ms_per_cycle, columns):
        self.__dict__.update(meta)                      # llm, apps, policy, budget, seed, slowdown, multipliers
        self.kernels = [k[0] for k in kernels]
        n = len(columns['setting'])
        self.n_apps = self.apps.count('+') + 1 if self.apps else 1
        self.kernel = columns['kernel'].astype(int) if 'kernel' in columns else np.arange(n) % len(kernels)
        self.setting = columns['setting'].astype(int)
        self.cycles = columns['cycles'].astype(float)
        scale = np.array([k[2] for k in kernels])[self.kernel]
        self.weight = np.array([k[1] for k in kernels], float)[self.kernel]
        self.latency = self.cycles * (ms_per_cycle / scale)                                     # ms
        self.alone = columns['alone'][:, :self.n_apps].astype(float) * (ms_per_cycle / scale)[:, None]      # ms
        for c in ('asm', 'visit', 'step', 'spans_switch'):
            if c in columns:
                setattr(self, c, columns[c])

    @functools.cached_property
    def steps(self):
        """One row per decode step: tokens/s, then the slowdown of every application in percent."""
        k = len(self.kernels)
        n = len(self.setting) // k * k
        latency = (self.weight * self.latency)[:n].reshape(-1, k).sum(1)
        alone = (self.weight[:, None] * self.alone)[:n].reshape(-1, k, self.n_apps).sum(1)
        return np.column_stack([1000 / latency, 100 * (1 - alone / latency[:, None])])

    def window(self, first=None, last=None):
        """Tokens/s and slowdowns over a range of steps, weighted by time, as a user would see them."""
        s = self.steps[first:last]
        t = 1 / s[:, 0]
        return np.r_[len(s) / t.sum(), (s[:, 1:] * t[:, None]).sum(0) / t.sum()]


@functools.lru_cache(None)
def load(group):
    """All runs of a file, as {(llm, apps, policy, budget, seed): Run}."""
    with np.load(DATA / f'{group}.npz') as f:
        columns = {k: f[k] for k in f.files}
    runs, kernels = json.loads(str(columns.pop('runs'))), json.loads(str(columns.pop('kernels')))
    out, start = {}, 0
    for r in runs:
        n = r.pop('launches')
        out[r['llm'], r['apps'], r['policy'], r['budget'], r['seed']] = Run(r, kernels[r['llm']], r.pop('ms_per_cycle'), {k: v[start:start + n] for k, v in columns.items()})
        start += n
    return out


def write(group, records, kernels, folder=None):
    """records: (meta, {column: values}), one per run."""
    columns = {c: np.concatenate([np.asarray(r[1][c]) for r in records]) for c in records[0][1]}
    types = dict(setting=np.uint16, cycles=np.uint32, alone=np.float32, asm=np.uint32, visit=np.uint8, step=np.uint16, kernel=np.uint8, spans_switch=bool)
    np.savez_compressed((folder or DATA) / f'{group}.npz', runs=json.dumps([{**m, 'launches': len(c['setting'])} for m, c in records]), kernels=json.dumps(kernels),
                        **{c: v.astype(types[c]) for c, v in columns.items()})


def group_of(policy, slowdown):
    if slowdown == 'asm':
        return 'asm'
    return 'fixed' if policy.startswith('static:') else policy if policy == 'random' else 'polaris' if policy.startswith('polaris') else 'learners'


def pad(values):
    """One or two applications -> always two columns."""
    v = np.asarray(values, float)
    return v if v.shape[1] == 2 else np.concatenate([v, np.full_like(v, np.nan if v.ndim == 2 else 0)], 1)


def pack(runs):
    groups, kernels, windows = {}, {}, {}
    for folder in sorted([*(runs / 'live').glob('*/'), *(runs / 'switching').glob('*/')]):
        if not (folder / 'finished').exists():
            print('skipped, not finished:', folder)
            continue
        meta = json.loads((folder / 'run.json').read_text())
        log = [json.loads(line) for line in open(folder / 'log.jsonl')]
        if not log or meta.get('write_rule', 'hold') != 'hold':
            continue
        if (folder / 'windows_ch0.txt').exists():
            for c in (0, 1):
                windows[f"{meta['llm']}_{meta['apps']}_ch{c}"] = np.loadtxt(folder / f'windows_ch{c}.txt', ndmin=2)[:, 1].astype(np.uint16)
            continue
        switching = folder.parent.name == 'switching'
        kernels[meta['llm']] = [[k, *v] for k, v in meta['kernels'].items()]
        columns = dict(setting=[INDEX[x['setting']] for x in log], cycles=[x['cycles'] for x in log], alone=pad([x['alone'] for x in log]))
        r = dict(llm=meta['llm'], apps=meta.get('apps', ''), policy=meta['policy'], budget=meta.get('budget', '2'), seed=meta['seed'], ms_per_cycle=meta['ms_per_cycle'])
        group = 'switching' if switching else group_of(meta['policy'], meta['slowdown'])
        if switching:
            order = list(meta['kernels'])
            columns.update(visit=[x['visit'] for x in log], step=[x['step'] for x in log], kernel=[order.index(x['kernel']) for x in log], spans_switch=[x['spans_switch'] for x in log])
        if group in ('random', 'asm'):
            columns['asm'] = pad([x['asm'] for x in log])
        if (folder / 'model.json').exists():
            r['multipliers'] = json.loads((folder / 'model.json').read_text())['mu']
        groups.setdefault(group, []).append((r, columns))
    DATA.mkdir(parents=True, exist_ok=True)
    for group, records in groups.items():
        write(group, records, kernels)
        print(f'{group}: {len(records)} runs, {(DATA / f"{group}.npz").stat().st_size / 1e6:.1f} MB')
    if windows:
        np.savez_compressed(DATA / 'windows.npz', **windows)
        print(f'windows: {len(windows) // 2} runs')


if __name__ == '__main__':
    if sys.argv[1:] != ['pack'] or 'POLARIS_DATA' not in os.environ:
        sys.exit(__doc__ + '\n\nSet POLARIS_DATA to a new folder first, so that the published data stays as it is.')
    from experiments.simulator import RUNS
    pack(RUNS)
