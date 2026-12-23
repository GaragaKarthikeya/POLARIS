"""How much the outcome of one setting varies: from kernel to kernel, and from one time window to the next. COSM's default next to
the six phone applications, one at a time.

data/windows.npz holds the PIM loads and stores that each channel issued in every window of 4000 DRAM cycles (option window_log of
the arbiter).

  python -m analysis.variation"""
import numpy as np

from polaris.settings import DEFAULT
from polaris.workloads import SINGLE
from .data import DATA, load


def per_kernel():
    """Coefficient of variation of the latency of each kernel type, in percent."""
    out = []
    for w in SINGLE:
        r = load('fixed')[(*w, 'static:' + DEFAULT, '2', 1)]
        k = len(r.kernels)
        latency = r.latency.reshape(-1, k)[3:]
        out += list(100 * latency.std(0, ddof=1) / latency.mean(0))
    return np.array(out)


def per_window():
    """Coefficient of variation of the PIM progress per window, in percent: one value per workload, mean of the channels."""
    out = []
    with np.load(DATA / 'windows.npz') as f:
        for llm, apps in SINGLE:
            counts = [f[f'{llm}_{apps}_ch{c}'] for c in (0, 1)]
            counts = [x[np.nonzero(x)[0][0]:np.nonzero(x)[0][-1] + 1].astype(float) for x in counts]
            out.append(100 * np.mean([x.std() / x.mean() for x in counts]))
    return np.array(out)


def latency_range():
    """Largest ratio between the mean latencies of two kernel types of the same LLM."""
    r = [load('fixed')[(*w, 'static:' + DEFAULT, '2', 1)] for w in SINGLE]
    means = [x.latency.reshape(-1, len(x.kernels))[3:].mean(0) for x in r]
    return max(m.max() / m.min() for m in means)


if __name__ == '__main__':
    k, w = per_kernel(), per_window()
    print(f'latency of a kernel: varies by {k.min():.0f}-{k.max():.0f}% (median {np.median(k):.0f}%)')
    print(f'PIM progress per window: varies by {w.min():.0f}-{w.max():.0f}% (median {np.median(w):.0f}%)')
    print(f'mean latencies of the kernel types of an LLM differ by up to {latency_range():.0f}x')
