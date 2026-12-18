"""Fig. 4: single-core learning from an empty model (2% budget), per LLM: throughput relative to the Per-App Oracle
(top; geometric mean over the 12 applications, band: min-max) and mean CPU slowdown (bottom), on a logarithmic step
axis. Same run as Table II (analysis/learner_comparison.py, row POLARIS (One-Hot), 10 seeds x 200 steps).
usage: python3 figures/fig_converge.py [data/learner_comparison.json]"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'polaris'))
import paper_style as ps
ps.apply()
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, ScalarFormatter
from workloads import MODEL_NAMES

PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'data', 'learner_comparison.json')
RUN = json.load(open(PATH))['detailed']['POLARIS (One-Hot)']
B = 2.0
sty = {
    'bloom':    (ps.LLM_COLORS['bloom'],    's', '-',  ps.LLM_LIGHT['bloom']),
    'deepseek': (ps.LLM_COLORS['deepseek'], 'o', '--', ps.LLM_LIGHT['deepseek']),
    'qwen2':    (ps.LLM_COLORS['qwen2'],    '^', '-.', ps.LLM_LIGHT['qwen2']),
}
MARK_STEPS = [0, 1, 4, 9, 24, 59, 119, 199]  # 0-based indices for steps 1, 2, 5, 10, 25, 60, 120, 200


fig, (a, b) = plt.subplots(2, 1, figsize=(ps.COL, 1.78), sharex=True, gridspec_kw={'height_ratios': [1.45, 1.0]})
for m in ('bloom', 'deepseek', 'qwen2'):
    Q = [RUN[m][app]['curve_thp'] for app in RUN[m]]
    Sl = [RUN[m][app]['curve_slow'] for app in RUN[m]]
    Q, Sl = np.array(Q), np.array(Sl)
    g = np.exp(np.log(Q).mean(0))
    x = np.arange(1, Q.shape[1] + 1)
    c, mk, ls, light = sty[m]
    a.fill_between(x, Q.min(0), Q.max(0), color=light, alpha=0.35, lw=0, zorder=1)
    a.plot(x, g, color=c, ls=ls, lw=1.25, marker=mk, markevery=MARK_STEPS, ms=3.8,
           mec='black', mew=0.45, label=MODEL_NAMES[m], zorder=3)
    b.plot(x, Sl.mean(0), color=c, ls=ls, lw=1.25, marker=mk, markevery=MARK_STEPS, ms=3.8,
           mec='black', mew=0.45, zorder=3)
    print(f'{MODEL_NAMES[m]:17s} step 3 {g[2]:.3f}, step 5 {g[4]:.3f}, min from step 5 {g[4:].min():.3f}, '
          f'first 10 {g[:10].mean():.3f}, last 20 {g[-20:].mean():.3f}')

for ax in (a, b):
    ax.set_xscale('log')
    ax.set_xlim(1, 200)
    ax.axvline(7, color=ps.DARK, lw=0.65, ls=':', zorder=2)

a.axhline(1.0, color='black', lw=0.7, ls='--', zorder=2)
a.annotate('Within 5% of Per-App\nOracle from step 7\n(91.5% mean, steps 1-10)', xy=(7.1, 0.97), xytext=(15.0, 0.68),
           ha='left', va='center', fontsize=5.8, fontweight='bold', color=ps.INK,
           bbox=dict(facecolor='white', edgecolor=ps.INK, lw=0.45, pad=0.9),
           arrowprops=dict(arrowstyle='->', color=ps.INK, lw=0.65, connectionstyle='arc3,rad=-0.16'), zorder=6)
a.set_ylabel('Norm. PIM\nthroughput', labelpad=4, fontsize=6.3)
a.set_ylim(0.5, 1.4)
a.set_yticks([0.6, 0.8, 1.0, 1.2])
ps.top_legend(a, 3, handlelength=1.7, columnspacing=0.6)

b.set_ylim(0, 4.4)
b.set_yticks([0, 2, 4])
ps.shade_budget(b, B, label='2% budget', lx=190, ha='right')
b.set_ylabel('CPU\nslowdown (%)', labelpad=4, fontsize=6.3)
b.set_xlabel('Decode step (log scale)')
b.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 25, 50, 100, 200]))
fmt = ScalarFormatter()
fmt.set_scientific(False)
b.xaxis.set_major_formatter(fmt)
b.xaxis.set_minor_locator(FixedLocator([]))

fig.tight_layout(pad=0.25, h_pad=0.28)
fig.align_ylabels([a, b])
os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(HERE, 'out', f'fig_converge.{ext}'), dpi=300)
