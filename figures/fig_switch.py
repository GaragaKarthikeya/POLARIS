"""Fig. 5: a phone usage trace (30 app sessions in random order, lognormal length with a 72 s mean), per LLM.
Left: each session's mean throughput relative to Per-App Oracle (Static-Shared average for reference) and mean CPU
slowdown, over time. Right: the first 40 decode steps after an app switch, averaged over all switches and seeds.
usage: python3 figures/fig_switch.py [data/replay]"""
import json, os, statistics as st, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'polaris'))
import paper_style as ps
ps.apply()
import matplotlib.pyplot as plt
from workloads import MODEL_NAMES

DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'data', 'replay')
B = 2.0
HEAD = 40
sty = {m: (ps.LLM_COLORS[m], ls) for m, ls in (('bloom', '-'), ('deepseek', '--'), ('qwen2', '-.'))}

fig, ax = plt.subplots(2, 2, figsize=(ps.DCOL, 1.50), sharex='col', sharey='row',
                       gridspec_kw={'width_ratios': [3.1, 1.0], 'height_ratios': [1.25, 1.0], 'wspace': 0.05})
(a, ra), (b, rb) = ax
ss_all, bounds, p95, gains = [], None, [], []
for m in ('bloom', 'deepseek', 'qwen2'):
    f = os.path.join(DIR, f'{m}_usage.json')
    if not os.path.exists(f):
        continue
    d = json.load(open(f))
    S, sess = d['static'], d['sessions']
    apps = list(S)
    EB = {t: max(B, min(v[1] for v in S[t].values())) for t in apps}
    best = {t: max((c for c in S[t] if S[t][c][1] <= EB[t]), key=lambda c: S[t][c][0]) for t in apps}
    common = set.intersection(*[set(S[t]) for t in apps])
    single = max(common, key=lambda c: (-sum(S[t][c][1] > EB[t] for t in apps),
                                        st.geometric_mean([S[t][c][0] / S[t][best[t]][0] for t in apps])))
    w = np.array([s_['steps'] for s_ in sess], float)
    ss_all.append(float(np.average([S[s_['app']][single][0] / S[s_['app']][best[s_['app']]][0] for s_ in sess], weights=w)))
    # session times in minutes (identical across LLMs: the same draws, converted with each LLM's step time)
    t0 = np.concatenate([[0], np.cumsum([s_['steps'] * s_['ms'] for s_ in sess])]) / 60000
    bounds = t0
    R = d['runs']
    q = np.array([[r[i]['thp'] / S[s_['app']][best[s_['app']]][0] for i, s_ in enumerate(sess)] for r in R]).mean(0)
    sl = np.array([[r[i]['slow'] for i in range(len(sess))] for r in R]).mean(0)
    gains.append(float(np.average(q, weights=w)) / ss_all[-1] - 1)
    c, ls = sty[m]
    a.stairs(q, t0, color=c, ls=ls, lw=1.0, label=MODEL_NAMES[m], zorder=4, baseline=None)
    b.stairs(sl, t0, color=c, ls=ls, lw=1.0, zorder=4, baseline=None)
    # first HEAD steps after each switch (all sessions but the first), averaged over switches and seeds
    hq = np.array([[np.pad(np.array(r[i]['head_thp']) / S[s_['app']][best[s_['app']]][0], (0, HEAD), constant_values=np.nan)[:HEAD]
                    for r in R] for i, s_ in enumerate(sess) if i > 0]).reshape(-1, HEAD)
    hs = np.array([[np.pad(np.array(r[i]['head_slow'], float), (0, HEAD), constant_values=np.nan)[:HEAD]
                    for r in R] for i in range(1, len(sess))]).reshape(-1, HEAD)
    x = np.arange(1, HEAD + 1)
    ra.plot(x, np.nanmean(hq, 0), color=c, ls=ls, lw=1.0, zorder=4)
    rb.plot(x, np.nanmean(hs, 0), color=c, ls=ls, lw=1.0, zorder=4)
    rb.plot(x, np.nanpercentile(hs, 95, 0), color=c, ls=ls, lw=0.6, alpha=0.75, zorder=3)
    p95.append(np.nanpercentile(hs, 95, 0))

for k, (u0, u1) in enumerate(zip(bounds[:-1], bounds[1:])):
    if k % 2 == 0:
        for z in (a, b):
            z.axvspan(u0, u1, facecolor='#F3F3F3', lw=0, zorder=0)

ss_mean = float(np.mean(ss_all))
for z in (a, ra):
    z.axhline(1.0, color='black', lw=0.65, zorder=2)
    z.axhline(ss_mean, color=ps.LAVENDER, lw=1.15, ls=':', zorder=3, label='Static-Shared avg' if z is a else None)
a.set_ylim(0.8, 1.15)
a.set_yticks([0.8, 0.9, 1.0])
a.set_ylabel('Norm. PIM\nthroughput', labelpad=4, fontsize=6.3)
a.set_title('Phone usage: 30 app sessions (session means)', fontsize=6.3, pad=2.5)
ra.set_title('First 40 steps after a switch', fontsize=6.3, pad=2.5)

b.set_ylim(0, 4.0)
b.set_yticks([0, 2, 4])
b.set_xlim(0, bounds[-1])
b.set_xlabel('Time (min)')
b.set_ylabel('CPU\nslowdown (%)', labelpad=4, fontsize=6.3)
ps.shade_budget(b, B, label='2% budget', lx=bounds[-1] * 0.985, ha='right')
ps.shade_budget(rb, B)
rb.set_xlim(1, HEAD)
rb.set_xticks([1, 10, 20, 30, 40])
rb.set_xlabel('Decode step')
ra.annotate('', xy=(31, 1.0), xytext=(31, ss_mean),
            arrowprops=dict(arrowstyle='<->', color=ps.INK, lw=0.8), zorder=6)
a.annotate('', xy=(22.6, 1.0), xytext=(22.6, ss_mean), arrowprops=dict(arrowstyle='<->', color=ps.INK, lw=0.9), zorder=6)
a.text(22.9, (1.0 + ss_mean) / 2, f'+{100 * min(gains):.0f}–{100 * max(gains):.0f}% vs.\nStatic-Shared', ha='left', va='center', fontsize=5.8, fontweight='bold',
       color=ps.INK, bbox=dict(facecolor='white', edgecolor=ps.INK, lw=0.45, pad=0.9), zorder=6)
rb.text(39, 2.95, '95th percentile', ha='right', va='bottom', fontsize=5.6, color=ps.INK, zorder=6)
h_, l_ = a.get_legend_handles_labels()
a.legend(h_, l_, loc='lower left', ncol=4, fontsize=6.0, handlelength=1.8, columnspacing=0.9,
         borderaxespad=0.25, frameon=True, framealpha=0.9, edgecolor='none')

fig.subplots_adjust(left=0.068, right=0.995, top=0.895, bottom=0.23, wspace=0.05, hspace=0.24)
fig.align_ylabels([a, b])
os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(HERE, 'out', f'fig_switch.{ext}'), dpi=300)
print(f'Static-Shared mean across 3 LLMs = {ss_mean:.3f}')
