"""POLARIS with the online slowdown estimate of ASM instead of the measured slowdown (Sec. IV, Online slowdown estimates).

  python -m analysis.estimates"""
import numpy as np

from polaris.workloads import WORKLOADS, name
from .compare import TOLERANCE, geomean
from .data import load


def outcome():
    """Tokens/s relative to POLARIS with the measured slowdown and true slowdown of the most affected application, steps 31-60."""
    rows = []
    for w in WORKLOADS:
        estimated, measured = load('asm')[(*w, 'polaris', '2', 1)].window(30, 60), load('polaris')[(*w, 'polaris', '2', 1)].window(30, 60)
        rows.append((estimated[0] / measured[0], estimated[1:].max()))
    return np.array(rows)


def error(llm, apps):
    """Estimated minus true slowdown of every application, mean over the steps, in points."""
    r = load('asm')[llm, apps, 'polaris', '2', 1]
    out = []
    for i in range(r.n_apps):
        stall, wait, pim = r.asm[:, i].astype(float).T
        a, f = stall / r.cycles, np.minimum(.9, np.divide(pim, wait, out=np.zeros_like(wait), where=wait > 0))
        estimate = np.maximum(0, 1 - 1 / (1 - a + a / (1 - f)))
        k = len(r.kernels)
        step = lambda x: (r.weight * x).reshape(-1, k).sum(1)
        out.append(100 * np.mean((step(r.latency * estimate) - (step(r.latency) - step(r.alone[:, i]))) / step(r.latency)))
    return out


if __name__ == '__main__':
    o = outcome()
    print(f"with ASM's estimate: {100 * geomean(o[:, 0]):.1f}% of the throughput, over a 2% budget on {(o[:, 1] > 2 + TOLERANCE).sum()} of 63 workloads, by up to {o[:, 1].max() - 2:.1f} points")
    for app in ('10', '30'):
        print(f'error of the estimate for {name(app)} alone:', ', '.join(f'{llm} {error(llm, app)[0]:+.1f}' for llm in ('bloom', 'deepseek', 'qwen2')))
