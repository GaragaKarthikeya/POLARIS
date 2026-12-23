"""Fig. 3: PIM throughput and CPU slowdown of COSM's default, Static-Shared and POLARIS on all 63 workloads.

  python -m figures.fig3_throughput"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from analysis.compare import fixed, geomean, oracle, polaris
from polaris.settings import DEFAULT, STATIC_SHARED
from polaris.workloads import LLM_NAMES, PAIRS, PHONE, name
from . import style

STYLES = {'default': dict(marker='s', s=10, color=style.RED, edgecolor=style.RED, lw=.6, zorder=4),
          'shared': dict(marker='D', s=9, color=style.LAVENDER, edgecolor='black', lw=.4, zorder=5),
          'polaris': dict(marker='o', s=14, color=style.NAVY, edgecolor='black', lw=.4, zorder=6)}


def points(llm, apps):
    """policy -> (throughput relative to Per-Workload Oracle, slowdown of the most affected application)"""
    f, best = fixed(llm, apps), oracle(llm, apps)[1]
    return {k: (w[0] / best, w[1:].max()) for k, w in (('default', f[DEFAULT]), ('shared', f[STATIC_SHARED]), ('polaris', polaris(llm, apps)))}


def label(ax, x, text):
    ax.text(x, -.88, text, ha='right', va='center', fontsize=5.6, zorder=7, bbox=dict(facecolor='white', edgecolor='none', pad=.3, alpha=.9))


if __name__ == '__main__':
    style.apply()
    workloads = PHONE + PAIRS
    n = len(workloads)
    mean_row = n + 1.15
    y = np.r_[np.arange(6), np.arange(6, n) + .5, mean_row]
    fig = plt.figure(figsize=(style.DCOL + .16, 2.36))
    grid = fig.add_gridspec(1, 8, width_ratios=[1, .86, .13, 1, .86, .13, 1, .86], wspace=.10, left=.098, right=.995, top=.885, bottom=.108)
    for g, llm in enumerate(('bloom', 'deepseek', 'qwen2')):
        speed, slowdown = fig.add_subplot(grid[0, 3 * g]), fig.add_subplot(grid[0, 3 * g + 1])
        rows = [points(llm, a) for a in workloads]
        values = {k: np.array([r[k] for r in rows]) for k in STYLES}
        for ax, i in ((speed, 0), (slowdown, 1)):
            x = {k: np.r_[v[:, i], geomean(v[:, 0]) if i == 0 else v[:, 1].mean()] for k, v in values.items()}
            both = np.vstack(list(x.values()))
            ax.hlines(y, both.min(0), both.max(0), color=style.MID, lw=.6, zorder=2)
            ax.axhspan(mean_row - .5, mean_row + .5, color=style.SHADE, zorder=0, lw=0)
            ax.set_ylim(mean_row + .65, -1.35)
            ax.set_yticks(list(y))
            ax.grid(axis='y', color='#E3E3E3', lw=.4, ls='-')
            ax.grid(axis='x', visible=False)
            ax.tick_params(axis='y', length=0)
            for k, s in STYLES.items():
                if k == 'default' and i == 0:             # hollow where the default is over the budget
                    over = np.r_[values[k][:, 1] > 2.1, False]
                    ax.scatter(x[k][~over], y[~over], **s)
                    ax.scatter(x[k][over], y[over], **{**s, 'color': 'white'})
                else:
                    ax.scatter(x[k], y, **s)
        speed.axvline(1, color='black', lw=.6, ls='--', zorder=1)
        speed.set_xlim(.55, 1.52)
        speed.set_xticks([.6, .8, 1, 1.2, 1.4])
        speed.set_xticklabels(['0.6', '0.8', '1', '1.2', '1.4'])
        speed.set_xlabel('Norm. PIM throughput', labelpad=1.5, fontsize=6.4)
        slowdown.axvspan(-1, 2, color=style.TARGET, zorder=0, lw=0)
        slowdown.axvline(2, color='black', lw=.6, ls='--', zorder=1)
        slowdown.set_xlim(-.1, 4.9)
        slowdown.set_xticks([0, 1, 2, 3, 4])
        slowdown.set_xlabel('CPU slowdown (%)', labelpad=1.5, fontsize=6.4)
        slowdown.set_yticklabels([])
        if g == 0:
            speed.set_yticklabels([name(a) for a in workloads] + ['Mean'], fontsize=5.9)
            speed.get_yticklabels()[-1].set_fontweight('bold')
            label(slowdown, 1.92, '2% budget')
            label(speed, .985, 'Per-Workload Oracle')
        else:
            speed.set_yticklabels([])
        fig.text((speed.get_position().x0 + slowdown.get_position().x1) / 2, .893, LLM_NAMES[llm], ha='center', va='bottom', fontsize=7, fontweight='bold')
    marks = [Line2D([], [], ls='', marker='s', color=style.RED, mec=style.RED, ms=3.6), Line2D([], [], ls='', marker='s', color='white', mec=style.RED, mew=.6, ms=3.6),
             Line2D([], [], ls='', marker='D', color=style.LAVENDER, mec='black', mew=.4, ms=3.3), Line2D([], [], ls='', marker='o', color=style.NAVY, mec='black', mew=.4, ms=4)]
    fig.legend(marks, ['COSM-Default', 'COSM-Default over 2% budget', 'Static-Shared', 'POLARIS'], loc='upper center', bbox_to_anchor=(.545, 1.005), ncol=4,
               frameon=False, handletextpad=.2, columnspacing=1.4)
    style.save(fig, 'fig3_throughput')
