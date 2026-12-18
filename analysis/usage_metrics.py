import json, sys, numpy as np
def runs(sched):
    out, i = [], 0
    while i < len(sched):
        j = i
        while j < len(sched) and sched[j] == sched[i]: j += 1
        out.append((sched[i], i, j)); i = j
    return out
for f in sys.argv[1:]:
    d = json.load(open(f)); sched, S, B = d['schedule'], d['static'], 100 * d['budget']
    apps = list(dict.fromkeys(sched))
    EB = {t: max(B, min(v[1] for v in S[t].values())) for t in apps}
    best = {t: max((c for c in S[t] if S[t][c][1] <= EB[t]), key=lambda c: S[t][c][0]) for t in apps}
    q = np.array(d['thp'], dtype=np.float32) / np.array([S[t][best[t]][0] for t in sched], dtype=np.float32)
    s = np.array(d['slow'], dtype=np.float32); eb = np.array([EB[t] for t in sched], dtype=np.float32)
    ex = s - eb; R = runs(sched); seen = set(); first20, cold, sess_over, w_over = [], [], [], []
    for t, i, j in R:
        first20.append(ex[:, i:min(j, i + 20)])
        if t not in seen: cold.append(ex[:, i:j]); seen.add(t)
        sess_over.append((s[:, i:j].mean(1) > EB[t] + 0.1))
        n = (j - i) // 100
        if n: w_over.append((s[:, i:i + 100 * n].reshape(s.shape[0], n, 100).mean(2) > EB[t] + 0.1).ravel())
    f20 = np.concatenate(first20, 1); cd = np.concatenate(cold, 1)
    print(f.split('/')[-1][:-5].ljust(22),
          f"thp {q.mean():.3f} | slow {s.mean():.2f}% | steps over {(ex > .1).mean():.1%} | 100-step windows over {np.concatenate(w_over).mean():.1%}"
          f" | sessions over {np.concatenate(sess_over).mean():.1%} | first 20 steps after switch: over {(f20 > .1).mean():.0%}, worst +{f20.max():.1f} | cold sessions: over {(cd > .1).mean():.1%}")
