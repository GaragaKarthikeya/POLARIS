import json, sys, numpy as np
def m(f, B=2.0, sl=15):
    d = json.load(open(f)); sched, S = d['schedule'], d['static']
    apps = list(dict.fromkeys(sched))
    EB = {t: max(B, min(v[1] for v in S[t].values())) for t in apps}
    best = {t: max((c for c in S[t] if S[t][c][1] <= EB[t]), key=lambda c: S[t][c][0]) for t in apps}
    q = np.array(d['thp']) / np.array([S[t][best[t]][0] for t in sched]); s = np.array(d['slow'])
    eb = np.array([EB[t] for t in sched]); over = s > eb + 0.1
    n = len(sched); r1 = min(n, len(apps) * sl) if len(apps) > 1 else min(n, 30)
    out = {}
    for name, sel in (('cold', slice(0, r1)), ('warm', slice(r1, n))):
        if sel.start >= sel.stop: continue
        ss = s[:, sel]; e = eb[sel]
        nsl = (sel.stop - sel.start) // sl
        slice_mean = ss[:, :nsl*sl].reshape(ss.shape[0], nsl, sl).mean(2); slice_eb = e[:nsl*sl].reshape(nsl, sl)[:, 0]
        out[name] = dict(thp=q[:, sel].mean(), slow=ss.mean(), over=over[:, sel].mean(),
                         slice_over=(slice_mean > slice_eb + 0.1).mean(), p99=np.percentile(ss - e, 99), mx=(ss - e).max())
    return out
for f in sys.argv[1:]:
    o = m(f)
    print(f.split('/')[-1][:-5].ljust(28), ' | '.join(f"{k}: thp {v['thp']:.3f} slow {v['slow']:.2f} over {v['over']:.0%} sliceOver {v['slice_over']:.0%} p99+{v['p99']:.2f} max+{v['mx']:.2f}" for k, v in o.items()))
