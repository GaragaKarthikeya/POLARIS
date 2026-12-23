"""Fig. 4: (a) learning at a 2% budget, (b) throughput at different budgets relative to Static-Shared at 2%.

  python -m figures.fig4_budgets"""
import matplotlib.pyplot as plt
import numpy as np

from analysis.compare import SHARED, compare, fixed, geomean
from analysis.learners import curve
from polaris.settings import STATIC_SHARED
from polaris.workloads import PAIRED, SINGLE
from . import style

BUDGETS = ['1', '2', '3', '5']

if __name__ == '__main__':
    style.apply()
    fig = plt.figure(figsize=(style.COL, 1.38))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], height_ratios=[1.45, 1], wspace=.36, hspace=.12, left=.105, right=.985, top=.90, bottom=.185)
    speed = fig.add_subplot(grid[0, 0])
    slowdown = fig.add_subplot(grid[1, 0], sharex=speed)
    budgets = fig.add_subplot(grid[:, 1])
    for method, workloads, color, line, title in (('polaris', SINGLE, style.NAVY, '-', '1 app, empty model'), ('polaris', PAIRED, style.ORANGE, '-', '2 apps, saved models'),
                                                  ('polaris-empty', PAIRED, style.ORANGE, (0, (2, 1.2)), '2 apps, empty model')):
        t, s = curve(method, workloads)
        steps = np.arange(1, len(t) + 1)
        speed.plot(steps, 100 * t, color=color, ls=line, lw=1.0, label=title)
        slowdown.plot(steps, s, color=color, ls=line, lw=.9)
    speed.axhline(100, color='black', lw=.6, ls='--')
    speed.set_ylim(45, 108)
    speed.set_ylabel('Thp. (% of oracle)', fontsize=6.2, labelpad=1.5)
    speed.tick_params(labelbottom=False)
    speed.legend(fontsize=5.4, loc='lower right', frameon=False, handlelength=1.8, borderpad=.1, labelspacing=.25)
    slowdown.axhspan(0, 2, color=style.TARGET, lw=0, zorder=0)
    slowdown.set_ylim(0, 3.9)
    slowdown.set_yticks([0, 2])
    slowdown.set_xlim(1, 60)
    slowdown.set_xticks([1, 20, 40, 60])
    slowdown.set_xlabel('Decode step', labelpad=1.5)
    slowdown.set_ylabel('Slow. (%)', fontsize=6.2, labelpad=5)

    ours, shared = [], []
    for b in BUDGETS:
        r = compare([b])
        reference = np.array([fixed(llm, apps)[STATIC_SHARED][0] for llm, apps, _ in r['cases']])
        s = r['shared'][SHARED]['setting']
        ours.append(geomean(r['speed'] / reference))
        shared.append(geomean(np.array([fixed(llm, apps)[s][0] for llm, apps, _ in r['cases']]) / reference))
    x = [float(b) for b in BUDGETS]
    budgets.plot(x, ours, '-o', color=style.NAVY, ms=3.4, label='POLARIS')
    budgets.plot(x, shared, '-D', color=style.LAVENDER, mec='black', mew=.4, ms=3, label='Shared, per budget')
    budgets.axhline(1, color=style.LAVENDER, lw=1, ls='--', label='Static-Shared (2%)')
    budgets.set_xticks([1, 2, 3, 5])
    budgets.set_xticklabels(BUDGETS)
    budgets.set_xlabel('Slowdown budget (%)', labelpad=1.5)
    budgets.set_ylabel('Relative PIM throughput', fontsize=6.2, labelpad=1.5)
    budgets.set_ylim(.88, 1.62)
    budgets.set_yticks([1, 1.2, 1.4])
    budgets.legend(fontsize=5.4, loc='upper left', frameon=False, handlelength=1.6, borderpad=.1, labelspacing=.25)
    speed.set_title('(a) Learning', fontsize=6.6, pad=2)
    budgets.set_title('(b) Budgets', fontsize=6.6, pad=2)
    style.save(fig, 'fig4_budgets')
