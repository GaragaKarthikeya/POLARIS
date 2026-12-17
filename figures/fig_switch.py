"""Fig. 5: the OS switches round-robin across all 12 applications (15 decode steps per slice, 4 rounds), per LLM:
throughput relative to the Per-App Oracle, with the Static-Shared average for reference, and CPU slowdown.
usage: python3 figures/fig_switch.py [data/replay]"""
import json, os, statistics as st, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'polaris'))
import paper_style as ps
ps.apply()
import matplotlib.pyplot as plt
import matplotlib.transforms as mtrans
from workloads import MODEL_NAMES

DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'data', 'replay')
B = 2.0
SHORT = {'10': 'TM', '22': 'Brw', '30': 'X', '40': 'Note', '51': 'Vid', '60': 'Mus', 'pa0': 'Lud', 'pa1': 'Cov',
         'pa2': 'Flo', 'sp70': 'lbm', 'sp71': 'omn', 'sp72': 'pov'}
sty = {m: (ps.LLM_COLORS[m], ls) for m, ls in (('bloom', '-'), ('deepseek', '--'), ('qwen2', '-.'))}


def smooth(v, k=3):
    return np.array([v[max(0, i - k + 1): i + 1].mean() for i in range(len(v))])


fig, (a, b) = plt.subplots(2, 1, figsize=(ps.DCOL, 1.62), sharex=True, gridspec_kw={'height_ratios': [1.32, 1.0]})
sched = None
single_means = []
for m in ('bloom', 'deepseek', 'qwen2'):
    f = os.path.join(DIR, f'{m}_switch.json')
    if not os.path.exists(f):
        continue
    d = json.load(open(f))
    sched, S = d['schedule'], d['static']
    apps = list(dict.fromkeys(sched))
    EB = {t: max(B, min(v[1] for v in S[t].values())) for t in apps}
    best = {t: max((c for c in S[t] if S[t][c][1] <= EB[t]), key=lambda c: S[t][c][0]) for t in apps}
    common = set.intersection(*[set(S[t]) for t in apps])
    single = max(common, key=lambda c: (-sum(S[t][c][1] > EB[t] for t in apps),
                                        st.geometric_mean([S[t][c][0] / S[t][best[t]][0] for t in apps])))
    q = np.array(d['thp']) / np.array([S[t][best[t]][0] for t in sched])
    s = np.array(d['slow'])
    single_means.append(float(np.mean([S[t][single][0] / S[t][best[t]][0] for t in sched])))
    c, ls = sty[m]
    x = np.arange(1, len(sched) + 1)
    a.plot(x, smooth(q.mean(0)), color=c, ls=ls, lw=1.05, label=MODEL_NAMES[m], zorder=4)
    b.plot(x, smooth(s.mean(0)), color=c, ls=ls, lw=1.05, zorder=4)

starts = [i for i in range(len(sched)) if i == 0 or sched[i] != sched[i - 1]] + [len(sched)]
apps = list(dict.fromkeys(sched))
for k, (i0, i1) in enumerate(zip(starts[:-1], starts[1:])):
    # alternating tint per application slice
    if k % 2 == 0:
        a.axvspan(i0 + 0.5, i1 + 0.5, facecolor='#F3F3F3', lw=0, zorder=0)
    for ax in (a, b):
        ax.axvline(i0 + 0.5, color='#D9D9D9', lw=0.35, zorder=1)
    if k < len(apps):   # application names once, over round 1 (the order repeats every round)
        a.text((i0 + i1) / 2 + 0.5, 1.02 if k % 2 == 0 else 1.13, SHORT[sched[i0]], ha='center', va='bottom', fontsize=5.6,
               transform=mtrans.blended_transform_factory(a.transData, a.transAxes))

for r in range(1, len(starts[:-1]) // len(apps)):
    x0 = starts[r * len(apps)] + 0.5
    for ax in (a, b):
        ax.axvline(x0, color='black', lw=0.85, zorder=5)
    a.text(x0 + 4, 0.52, f'Round {r + 1}', ha='left', va='center', fontsize=6.0, fontweight='bold',
           bbox=dict(facecolor='white', edgecolor='none', pad=0.5, alpha=0.85), zorder=6)
a.text(4, 0.52, 'Round 1 (cold start)', ha='left', va='center', fontsize=6.0, fontweight='bold',
       bbox=dict(facecolor='white', edgecolor='none', pad=0.5, alpha=0.85), zorder=6)

# Per-App Oracle (1.0) and Static-Shared average, with the callout on the gap
ss_mean = float(np.mean(single_means))
a.axhline(1.0, color='black', lw=0.65, ls='-', zorder=2)
a.axhline(ss_mean, color=ps.LAVENDER, lw=1.15, ls=':', zorder=3, label='Static-Shared avg')
a.annotate('', xy=(455, 1.005), xytext=(455, ss_mean - 0.005),
           arrowprops=dict(arrowstyle='<->', color=ps.INK, lw=0.9), zorder=6)
a.annotate('+10–15% vs. Static-Shared', xy=(455, 0.945), xytext=(455, 0.67),
           ha='center', va='center', fontsize=5.8, fontweight='bold', color=ps.INK,
           bbox=dict(facecolor='white', edgecolor=ps.INK, lw=0.45, pad=0.9),
           arrowprops=dict(arrowstyle='->', color=ps.INK, lw=0.65), zorder=6)

a.set_ylim(0.45, 1.36)   # the 3-step mean peaks at 1.29 in round 1
a.set_yticks([0.5, 0.75, 1.0, 1.25])
a.set_ylabel('Norm. PIM\nthroughput', labelpad=4, fontsize=6.3)

b.set_xlim(0.5, len(sched) + 0.5)
b.set_ylim(0, 4.55)
b.set_yticks([0, 2, 4])
ps.shade_budget(b, B, label='2% budget', lx=352, ha='right')
h_, l_ = a.get_legend_handles_labels()
a.legend(h_, l_, loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=4, fontsize=6.0,
         handlelength=1.8, columnspacing=0.9, borderaxespad=0.2)   # above rounds 2-4, clear of the round-1 labels
b.set_ylabel('CPU\nslowdown (%)', labelpad=4, fontsize=6.3)
b.set_xlabel('Decode step (OS switches applications every 15 steps)')

fig.tight_layout(pad=0.25, h_pad=0.30)
fig.align_ylabels([a, b])
os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(HERE, 'out', f'fig_switch.{ext}'), dpi=300)
print(f'Static-Shared mean across 3 LLMs = {ss_mean:.3f}')
