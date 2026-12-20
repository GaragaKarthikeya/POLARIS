"""Fig. 3: all 36 LLM/application pairs under a 2% CPU-slowdown budget. Top: PIM throughput relative to the
Per-App Oracle for COSM-Default, Static-Shared and POLARIS. Bottom: CPU slowdown, with the budget shaded.
usage: python3 figures/fig_all.py [data/sweep.json] [data/replay]"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'polaris'))
import paper_style as ps
ps.apply()
import matplotlib.pyplot as plt
import matplotlib.transforms as mtrans
from matplotlib.lines import Line2D
from sweepdata import Sweep, eff_budget, pick_single
from workloads import MODEL_NAMES, WORKLOADS, COSM_DEFAULT

S = Sweep(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'data', 'sweep.json'))
EMU = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', 'data', 'replay')
B, LAST = 2.0, 20
SHORT = {'10': 'TM', '22': 'Browser', '30': 'X', '40': 'Note', '51': 'Video', '60': 'Music', 'pa0': 'Ludcmp',
         'pa1': 'Covar.', 'pa2': 'Floyd', 'sp70': 'lbm', 'sp71': 'omnetpp', 'sp72': 'povray'}
models = [m for m in ('bloom', 'deepseek', 'qwen2') if m in S.models()]

rows = []
for m in models:
    apps = [t for t in WORKLOADS if t in S.D[m]]
    T = {t: S.table(m, t) for t in apps}
    EB = {t: eff_budget(T[t], B) for t in apps}
    best = {t: max((c for c in T[t] if T[t][c][1] <= EB[t]), key=lambda c: T[t][c][0]) for t in apps}
    single, _ = pick_single({t: T[t] for t in apps}, EB, best)
    for t in apps:
        f = os.path.join(EMU, f'{m}_converge_{t}.json')
        if os.path.exists(f):
            d = json.load(open(f))
            pol = float(np.mean(np.array(d['thp'])[:, -LAST:])) / T[t][best[t]][0]
            pcpu = float(np.mean(np.array(d['slow'])[:, -LAST:]))
        else:
            pol, pcpu = np.nan, np.nan
        rows.append((m, t, T[t][COSM_DEFAULT][0] / T[t][best[t]][0], T[t][single][0] / T[t][best[t]][0], pol,
                     T[t][COSM_DEFAULT][1], T[t][single][1], pcpu, T[t][COSM_DEFAULT][1] > EB[t]))

gm = lambda v: float(np.exp(np.nanmean(np.log(v))))

# Dot plot: one row per application, one pair of panels (throughput | slowdown) per LLM, a mean row at the bottom.
APPS = [t for t in WORKLOADS if any(r[1] == t for r in rows)]
NR = len(APPS)
Y = {t: i for i, t in enumerate(APPS)}
YM = NR + 0.55                      # mean row, set apart

fig = plt.figure(figsize=(ps.DCOL + 0.16, 1.88))
gs = fig.add_gridspec(1, 8, width_ratios=[1.0, 0.86, 0.13, 1.0, 0.86, 0.13, 1.0, 0.86], wspace=0.10,
                      left=0.072, right=0.995, top=0.835, bottom=0.15)
POL = dict(marker='o', s=15, color=ps.NAVY, edgecolor='black', lw=0.4, zorder=6, label='POLARIS')
SHR = dict(marker='D', s=10, color=ps.LAVENDER, edgecolor='black', lw=0.4, zorder=5, label='Static-Shared')
DEF = dict(marker='s', s=11, color=ps.RED, edgecolor=ps.RED, lw=0.6, zorder=4, label='COSM-Default')
axes = []
for gi, m in enumerate(models):
    at = fig.add_subplot(gs[0, 3 * gi]); asl = fig.add_subplot(gs[0, 3 * gi + 1])
    axes += [at, asl]
    mr = [r for r in rows if r[0] == m]
    y = np.array([Y[r[1]] for r in mr] + [YM])
    d = np.array([r[2] for r in mr] + [gm([r[2] for r in mr])])
    sh = np.array([r[3] for r in mr] + [gm([r[3] for r in mr])])
    po = np.array([r[4] for r in mr] + [gm([r[4] for r in mr])])
    cd = np.array([r[5] for r in mr] + [np.mean([r[5] for r in mr])])
    cs = np.array([r[6] for r in mr] + [np.mean([r[6] for r in mr])])
    cp = np.array([r[7] for r in mr] + [np.nanmean([r[7] for r in mr])])
    over = np.array([r[8] for r in mr] + [False])
    for ax, a3 in ((at, (d, sh, po)), (asl, (cd, cs, cp))):
        lo, hi = np.nanmin(np.vstack(a3), axis=0), np.nanmax(np.vstack(a3), axis=0)
        ax.hlines(y, lo, hi, color=ps.MID, lw=0.6, zorder=2)
        ax.axhspan(YM - 0.5, YM + 0.5, color=ps.SHADE, zorder=0, lw=0)
        ax.set_ylim(YM + 0.65, -1.4)
        ax.set_yticks(list(range(NR)) + [YM])
        ax.grid(axis='y', color='#E3E3E3', lw=0.4, ls='-')
        ax.grid(axis='x', visible=False)
        ax.tick_params(axis='y', length=0)
    # throughput: hollow red squares where COSM-Default exceeds the budget
    at.scatter(d[~over], y[~over], **DEF)
    at.scatter(d[over], y[over], **{**DEF, 'color': 'white', 'label': None})
    at.scatter(sh, y, **SHR); at.scatter(po, y, **POL)
    at.axvline(1.0, color='black', lw=0.6, ls='--', zorder=1)
    at.set_xlim(0.6, 1.33); at.set_xticks([0.75, 1.0, 1.25]); at.set_xticklabels(['0.75', '1', '1.25'])
    at.set_xlabel('Norm. PIM throughput', labelpad=1.5, fontsize=6.4)
    # slowdown: the budget band
    asl.axvspan(-1, B, color=ps.TARGET, zorder=0, lw=0)
    asl.axvline(B, color='black', lw=0.6, ls='--', zorder=1)
    asl.scatter(cd, y, **{**DEF, 'label': None}); asl.scatter(cs, y, **{**SHR, 'label': None})
    asl.scatter(cp, y, **{**POL, 'label': None})
    for r in mr:
        eb = eff_budget(S.table(m, r[1]), B)
        if abs(eb - B) > 1e-9:
            asl.plot([eb, eb], [Y[r[1]] - 0.42, Y[r[1]] + 0.42], color='black', lw=1.0, zorder=3)
    asl.set_xlim(-0.25, 4.6); asl.set_xticks([0, 2, 4])
    asl.set_xlabel('CPU slowdown (%)', labelpad=1.5, fontsize=6.4)
    asl.set_yticklabels([])
    if gi == 0:
        at.set_yticklabels([SHORT[t] for t in APPS] + ['Mean'], fontsize=6.2)
        at.get_yticklabels()[-1].set_fontweight('bold')
    else:
        at.set_yticklabels([])
    # LLM title centered over its pair of panels
    x0 = at.get_position().x0; x1 = asl.get_position().x1
    fig.text((x0 + x1) / 2, 0.85, MODEL_NAMES[m], ha='center', va='bottom', fontsize=7.0, fontweight='bold')
    if gi == 0:
        asl.text(B - 0.08, -0.95, '2% budget', ha='right', va='center', fontsize=5.6, color=ps.INK, zorder=7,
                 bbox=dict(facecolor='white', edgecolor='none', pad=0.3, alpha=0.9))
        at.text(0.985, -0.95, 'Per-App Oracle', ha='right', va='center', fontsize=5.6, color=ps.INK, zorder=7,
                bbox=dict(facecolor='white', edgecolor='none', pad=0.3, alpha=0.9))

h = [Line2D([], [], ls='', marker='s', color=ps.RED, mec=ps.RED, ms=3.6),
     Line2D([], [], ls='', marker='s', color='white', mec=ps.RED, mew=0.6, ms=3.6),
     Line2D([], [], ls='', marker='D', color=ps.LAVENDER, mec='black', mew=0.4, ms=3.3),
     Line2D([], [], ls='', marker='o', color=ps.NAVY, mec='black', mew=0.4, ms=4.0)]
fig.legend(h, ['COSM-Default', 'COSM-Default over 2% budget', 'Static-Shared', 'POLARIS'], loc='upper center',
           bbox_to_anchor=(0.535, 1.0), ncol=4, frameon=False, handletextpad=0.2, columnspacing=1.4)
os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(HERE, 'out', f'fig_all.{ext}'), dpi=300)
for m in models:
    mr = [r for r in rows if r[0] == m]
    print(f'{MODEL_NAMES[m]:17s} default {gm([r[2] for r in mr]):.3f} (over {sum(r[8] for r in mr)}/{len(mr)}) | '
          f'shared {gm([r[3] for r in mr]):.3f} (mean CPU {np.mean([r[6] for r in mr]):.2f}%) | '
          f'POLARIS {gm([r[4] for r in mr]):.3f} (CPU {np.nanmean([r[7] for r in mr]):.2f}%)')
