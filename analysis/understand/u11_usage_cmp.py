"""Usage trace, two agent settings: throughput vs. Per-App Oracle and Static-Shared gain, slowdown, CPU time over
budget, and each application's first (cold) session: its first 40 steps."""
import json, sys, statistics as st
import numpy as np
def load(f):
    d = json.load(open(f)); S = d['static']; B = 100 * d['budget']; ses = d['sessions']
    apps = list(dict.fromkeys(s['app'] for s in ses))
    EB = {t: max(B, min(v[1] for v in S[t].values())) for t in apps}
    best = {t: max((c for c in S[t] if S[t][c][1] <= EB[t]), key=lambda c: S[t][c][0]) for t in apps}
    from collections import Counter
    # Static-Shared over these apps (fewest over budget, then geomean)
    common = set.intersection(*[set(S[t]) for t in apps])
    ss = max(common, key=lambda c: (-sum(S[t][c][1] > EB[t] for t in apps), st.geometric_mean([S[t][c][0] / S[t][best[t]][0] for t in apps])))
    w = np.array([s['steps'] for s in ses], float)
    thp, slow, extra, mins, cold_s, cold_t, head_s = [], [], [], [], [], [], []
    for run in d['runs']:
        seen = set()
        q = np.array([r['thp'] / S[s['app']][best[s['app']]][0] for r, s in zip(run, ses)])
        thp.append(np.average(q, weights=w)); slow.append(np.average([r['slow'] for r in run], weights=w))
        extra.append(sum(r['extra_ms'] for r in run)); mins.append(sum(r['ms'] for r in run) / 60000)
        for r, s in zip(run, ses):
            h = np.array(r['head_slow']) - EB[s['app']]
            ht = np.array(r['head_thp']) / S[s['app']][best[s['app']]][0]
            if s['app'] not in seen: seen.add(s['app']); cold_s.append(h); cold_t.append(ht)
            head_s.append(h)
    ss_thp = np.average([S[s['app']][ss][0] / S[s['app']][best[s['app']]][0] for s in ses], weights=w)
    C = np.array(cold_s); T = np.array(cold_t)
    return (np.mean(thp), np.mean(thp) / ss_thp - 1, np.mean(slow),
            np.mean(extra) / np.mean(mins), (C > 0.1).mean(), C.max(), T.mean())
print(f'{"run":28s} {"thp":>5s} {"vs SS":>6s} {"slow":>5s} {"ms/min over":>11s} | cold first 40: {"over":>5s} {"worst":>6s} {"thp":>5s}')
for f in sys.argv[1:]:
    r = load(f)
    print(f'{"/".join(f.split("/")[-2:]):28s} {r[0]:5.3f} {100*r[1]:+5.1f}% {r[2]:5.2f} {r[3]:11.1f} | {"":15s}{100*r[4]:4.0f}% {r[5]:+6.2f} {r[6]:5.3f}')
