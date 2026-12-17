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

xs, labels, groups = [], [], []
x = 0.0
for m in models:
    mr = [r for r in rows if r[0] == m]
    for r in mr:
        xs.append(x); labels.append(SHORT[r[1]]); x += 1
    xs.append(x); labels.append('Mean'); groups.append((m, xs[-len(mr) - 1], x)); x += 1.6

gm = lambda v: float(np.exp(np.nanmean(np.log(v))))
vals = {k: [] for k in ('d', 's', 'p', 'cd', 'cs', 'cp', 'over')}
for m in models:
    mr = [r for r in rows if r[0] == m]
    for r in mr:
        for k, v in zip(('d', 's', 'p', 'cd', 'cs', 'cp', 'over'), r[2:]):
            vals[k].append(v)
    for k, i in zip(('d', 's', 'p'), (2, 3, 4)):
        vals[k].append(gm([r[i] for r in mr]))
    vals['cd'].append(float(np.mean([r[5] for r in mr])))
    vals['cs'].append(float(np.mean([r[6] for r in mr])))
    vals['cp'].append(float(np.nanmean([r[7] for r in mr])))
    vals['over'].append(False)
xs = np.array(xs)

fig, (a, b) = plt.subplots(2, 1, figsize=(ps.DCOL, 2.12), sharex=True, gridspec_kw={'height_ratios': [1.45, 1.0]})
w = 0.27

# COSM-Default (///), Static-Shared (\\\), POLARIS (solid)
SPECS = (
    ('d', 'cd', ps.RED,      '////', 'COSM-Default'),
    ('s', 'cs', ps.LAVENDER, '\\\\\\\\', 'Static-Shared'),
    ('p', 'cp', ps.NAVY,     '',     'POLARIS'),
)
for k, (k_t, k_c, col, hat, lab) in enumerate(SPECS):
    a.bar(xs + (k - 1) * w, vals[k_t], w, color=col, hatch=hat, edgecolor='black', lw=0.45, label=lab, zorder=3)
    b.bar(xs + (k - 1) * w, vals[k_c], w, color=col, hatch=hat, edgecolor='black', lw=0.45, zorder=3)

# 'x' where COSM-Default exceeds the 2% budget
over = np.array(vals['over'])
a.scatter(xs[over] - w, np.array(vals['d'])[over] + 0.055, marker='x', s=11, color=ps.RED, lw=0.95, zorder=4)

# geomean columns and LLM group titles
for m, x0, x1 in groups:
    for ax in (a, b):
        ax.add_patch(plt.Rectangle((x1 - 0.5, -10), 1.0, 20, facecolor=ps.SHADE, edgecolor='#C5C5C5', hatch='////', lw=0, zorder=1))
    b.text((x0 + x1) / 2, -0.92, MODEL_NAMES[m], ha='center', va='top', fontsize=7.0, fontweight='bold',
           transform=mtrans.blended_transform_factory(b.transData, b.transAxes))

# top panel, with the callout on Qwen2 lbm
a.axhline(1.0, color='black', lw=0.7, ls='--', zorder=2)
a.set_ylim(0.45, 1.38)
a.set_yticks([0.5, 0.75, 1.0, 1.25])
a.set_ylabel('Norm. PIM\nthroughput', labelpad=4, fontsize=6.4)
q_lbm_idx = len(xs) - 4  # Qwen2 lbm bar
q_lbm_x = xs[q_lbm_idx]
q_lbm_y = vals['s'][q_lbm_idx]
a.annotate('$-$32%', xy=(q_lbm_x, q_lbm_y + 0.02), xytext=(q_lbm_x, 1.24),
           ha='center', va='center', fontsize=6.1, fontweight='bold', color=ps.INK,
           bbox=dict(facecolor='white', edgecolor=ps.INK, lw=0.45, pad=0.9),
           arrowprops=dict(arrowstyle='->', color=ps.INK, lw=0.65, shrinkA=0, shrinkB=1), zorder=6)

h, l = a.get_legend_handles_labels()
h.append(Line2D([], [], marker='x', ls='', color=ps.RED, markersize=4.2, mew=0.95))
l.append('COSM-Default > 2% budget')
a.legend(h, l, loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=4)

# bottom panel: budget band and the unused-budget callout on the BLOOM geomean
b.set_xlim(xs[0] - 0.75, xs[-1] + 0.75)
b.set_ylim(0, 4.65)
b.set_yticks([0, 2, 4])
ps.shade_budget(b, B, label='2% budget', lx=xs[0] - 0.55, ha='left')
b.set_ylabel('CPU\nslowdown (%)', labelpad=4, fontsize=6.4)
b.set_xticks(xs)
b.set_xticklabels(labels, rotation=90, fontsize=5.8)

# callout on the BLOOM geomean Static-Shared slowdown, placed over omnetpp/povray
bl_gm_x = groups[0][2]
b.annotate('Static-Shared uses\nhalf the budget', xy=(bl_gm_x, vals['cs'][12] + 0.08), xytext=(bl_gm_x - 2.3, 3.35),
           ha='center', va='center', fontsize=5.6, fontweight='bold', color=ps.INK,
           bbox=dict(facecolor='white', edgecolor=ps.INK, lw=0.45, pad=0.9),
           arrowprops=dict(arrowstyle='->', color=ps.INK, lw=0.6, shrinkA=0, shrinkB=1), zorder=6)

# near-zero slowdowns (e.g., 520.omnetpp) would otherwise look like missing bars
for xi, cd_, cs_, cp_ in zip(xs, vals['cd'], vals['cs'], vals['cp']):
    if max(cd_, cs_, cp_) < 0.15:   # all three bars below 0.15% (negative = noise around zero)
        b.text(xi, 0.12, r'$\approx$0', ha='center', va='bottom', fontsize=6.0, color=ps.INK, zorder=5)

fig.tight_layout(pad=0.25, h_pad=0.30)
fig.align_ylabels([a, b])
os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(HERE, 'out', f'fig_all.{ext}'), dpi=300)
for m in models:
    mr = [r for r in rows if r[0] == m]
    print(f'{MODEL_NAMES[m]:17s} default {gm([r[2] for r in mr]):.3f} (over {sum(r[8] for r in mr)}/{len(mr)}) | '
          f'shared {gm([r[3] for r in mr]):.3f} (mean CPU {np.mean([r[6] for r in mr]):.2f}%) | '
          f'POLARIS {gm([r[4] for r in mr]):.3f} (CPU {np.nanmean([r[7] for r in mr]):.2f}%)')
