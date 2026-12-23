"""Fig. 5: six applications take turns for three rounds. (a) All visits, (b) the first decode steps after a switch in rounds 2 and 3.

  python -m figures.fig5_switching"""
import matplotlib.pyplot as plt
import numpy as np

from analysis.switching import LATER, table
from polaris.settings import DEFAULT, STATIC_SHARED
from polaris.workloads import PHONE, name
from . import style

if __name__ == '__main__':
    style.apply()
    fig = plt.figure(figsize=(style.COL, 1.48))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.75, 1], height_ratios=[1.35, 1], wspace=.30, hspace=.12, left=.105, right=.99, top=.90, bottom=.235)
    speed = fig.add_subplot(grid[0, 0])
    slowdown = fig.add_subplot(grid[1, 0], sharex=speed)
    first = fig.add_subplot(grid[0, 1])
    first_slowdown = fig.add_subplot(grid[1, 1], sharex=first)
    x = np.arange(18) + np.repeat([0, .6, 1.2], 6)
    for policy, color, marker, title, order in (('static:' + DEFAULT, style.RED, 's', 'COSM-Default', 3), ('static:' + STATIC_SHARED, style.LAVENDER, 'D', 'Static-Shared', 4),
                                                ('polaris', style.NAVY, 'o', 'POLARIS', 5)):
        t, s, _, _ = table(policy)
        t, s = 100 * np.exp(np.log(t).mean(0)), s.mean(0)
        kind = dict(color=color, marker=marker, ms=2.9, lw=.7, mec=color if title == 'COSM-Default' else 'black', mew=.35, zorder=order)
        for r in range(3):
            visits = slice(6 * r, 6 * r + 6)
            speed.plot(x[visits], t[visits], label=title if r == 0 else None, **kind)
            slowdown.plot(x[visits], s[visits], **kind)
    for policy, color, line, title in (('polaris-empty', style.ORANGE, (0, (2, 1.2)), 'empty model'), ('polaris', style.NAVY, '-', 'saved model')):
        _, _, f, fs = table(policy)
        steps = np.arange(1, 11)
        first.plot(steps, 100 * np.exp(np.nanmean(np.log(f[:, LATER]), (0, 1)))[:10], color=color, ls=line, lw=1, label=title)
        first_slowdown.plot(steps, np.nanmean(fs[:, LATER], (0, 1))[:10], color=color, ls=line, lw=1)
    for ax in (speed, first):
        ax.axhline(100, color='black', lw=.6, ls='--', zorder=1)
        ax.tick_params(labelbottom=False)
    for ax in (slowdown, first_slowdown):
        ax.axhspan(0, 2, color=style.TARGET, lw=0, zorder=0)
        ax.set_ylim(0, 4.4)
        ax.set_yticks([0, 2, 4])
    speed.set_ylim(76, 127)
    speed.set_yticks([80, 100, 120])
    speed.set_ylabel('Thp. (% of oracle)', fontsize=6.2, labelpad=1.5)
    slowdown.set_ylabel('Slow. (%)', fontsize=6.2, labelpad=6)
    slowdown.set_xticks(x)
    slowdown.set_xticklabels([name(PHONE[i % 6]) for i in range(18)], rotation=90, fontsize=5)
    slowdown.tick_params(axis='x', length=0, pad=1.5)
    speed.legend(fontsize=5.2, loc='upper center', bbox_to_anchor=(.5, 1.01), ncol=3, frameon=False, handlelength=1.3, columnspacing=.8, handletextpad=.3, borderpad=0)
    first.legend(fontsize=5.4, loc='lower right', frameon=False, handlelength=1.8, borderpad=.1, labelspacing=.25)
    first_slowdown.set_xticks([1, 5, 10])
    first_slowdown.set_xlabel('Decode step after a switch', labelpad=1.5, fontsize=6.4)
    speed.set_title('(a) Visits of six applications in turn', fontsize=6.6, pad=2)
    first.set_title('(b) After a switch', fontsize=6.6, pad=2)
    for r in (1, 2):
        for ax in (speed, slowdown):
            ax.axvline(x[6 * r] - .8, color=style.MID, lw=.5, ls=':', zorder=1)
    style.save(fig, 'fig5_switching')
