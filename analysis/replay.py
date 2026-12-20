"""Replay of POLARIS over the sweep results (Fig. 4, Fig. 5 and the replay numbers of Section IV).
Every kernel invocation draws one CPU-trace rotation and receives the latency and CPU-alone latency that the
simulator measured for that (application, setting, rotation, kernel). Because each kernel is simulated as an
independent run, this reproduces what the simulator returns for the same decisions (up to operand placement).
usage:
  python3 analysis/replay.py --app 10 --decodes 200 --seeds 10                 # one application
  python3 analysis/replay.py --schedule 10,22,51,sp70 --slice 40 --rounds 3    # OS switches applications
  python3 analysis/replay.py --usage 30 --model qwen2                  # phone usage: 30 app sessions, mean 72 s
Output: per-decode expected throughput (CPU-phase averaged) of the settings POLARIS chose, written as JSON."""
import argparse, json, os, random, sys
import multiprocessing as mp
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'polaris'))
from polaris_agent import Agent, CONFIGS

ap = argparse.ArgumentParser()
ap.add_argument('--data', default=os.path.join(HERE, '..', 'data', 'sweep.json'))
ap.add_argument('--model', default='bloom')
ap.add_argument('--app', default='')
ap.add_argument('--schedule', default='')
ap.add_argument('--slice', type=int, default=40, help='decode steps per OS time slice')
ap.add_argument('--rounds', type=int, default=3)
ap.add_argument('--decodes', type=int, default=200)
ap.add_argument('--seeds', type=int, default=10)
ap.add_argument('--budget', type=float, default=0.02)
ap.add_argument('--mode', default='ts')
ap.add_argument('--agent-kw', default='', help="extra Agent kwargs 'k=v,...'")
ap.add_argument('--usage', type=int, default=0, help='usage trace: number of app sessions (random order, no repeat)')
ap.add_argument('--dwell-s', type=float, default=72.0, help='mean session length in seconds (lognormal)')
ap.add_argument('--dwell-sigma', type=float, default=1.0, help='lognormal shape of the session length')
ap.add_argument('--apps', default='10,22,30,40,51,60,pa0,pa1,pa2,sp70,sp71,sp72')
ap.add_argument('--trace-seed', type=int, default=0)
ap.add_argument('--out', default='')
a = ap.parse_args()
from sweepdata import Sweep, eff_budget
SW = Sweep(a.data)
MODEL = a.model
D = SW.D[MODEL]
KERNELS = sorted(next(iter(next(iter(D[next(iter(D))].values())).values()))['L'])
W = {k: SW.weight(MODEL, k) for k in KERNELS}
ROT = {t: {c: sorted(v) for c, v in D[t].items()} for t in D}     # rotations each setting has (a few runs crash in COSM)
# One application: the agent aims at the budget that application can reach (TM on Qwen2: its 2.27% minimum), as in
# the learner comparison (Table II). Schedules and usage traces share one agent and keep the nominal budget.
AGENT_BUDGET = eff_budget(SW.table(MODEL, a.app), 100 * a.budget) / 100 if a.app else a.budget

def expected(app, choice):
    lat = sum(W[k] * np.mean([D[app][choice[k]][r]['L'][k][0] for r in ROT[app][choice[k]]]) for k in KERNELS)
    cl = sum(W[k] * np.mean([D[app][choice[k]][r]['L'][k][1] for r in ROT[app][choice[k]]]) for k in KERNELS)
    return 1000 / lat, 100 * (1 - cl / lat)

def run(args):
    schedule, seed = args
    kw = {}
    for kv in filter(None, a.agent_kw.split(',')):
        k, v = kv.split('=')
        kw[k] = float(v) if v.replace('.', '', 1).replace('-', '', 1).isdigit() else v
    agent = Agent(seed=seed, mode=a.mode, budget=AGENT_BUDGET, **kw)
    env = random.Random(7919 * seed + 17)
    out = []
    for app in schedule:
        choice = {}
        for k in KERNELS:
            ctx = f'{app}|{k}'
            c = agent.choose(ctx)
            r = env.choice(ROT[app][c])
            lat, cpu = D[app][c][r]['L'][k]
            agent.update(ctx, c, lat, cpu, W[k])
            choice[k] = c
        agent.end_decode()
        out.append(expected(app, choice) + (agent.best(f'{app}|{KERNELS[0]}'),))
    return out

if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    if a.usage:
        # a phone user's app sessions: random order, lognormal length (mean dwell_s), converted to decode steps with
        # the step time of the application's Per-App Oracle setting
        apps = a.apps.split(',')
        rng = np.random.default_rng(a.trace_seed)
        step_ms = {}
        for t in apps:
            st_ = {c: expected(t, {k: c for k in KERNELS}) for c in CONFIGS if c in D[t]}
            eb = max(100 * a.budget, min(v[1] for v in st_.values()))
            step_ms[t] = 1000 / max(v[0] for v in st_.values() if v[1] <= eb)
        schedule, prev = [], None
        mu_ln = np.log(a.dwell_s) - a.dwell_sigma ** 2 / 2
        for _ in range(a.usage):
            t = rng.choice([x for x in apps if x != prev]); prev = t
            n = max(1, int(round(rng.lognormal(mu_ln, a.dwell_sigma) * 1000 / step_ms[t])))
            schedule += [str(t)] * n
        print('usage trace:', len(schedule), 'steps;', {t: round(v, 2) for t, v in step_ms.items()}, 'ms/step')
    elif a.schedule:
        apps = a.schedule.split(',')
        schedule = [t for _ in range(a.rounds) for t in apps for _ in range(a.slice)]
    else:
        schedule = [a.app] * a.decodes
    with mp.get_context('fork').Pool(min(a.seeds, os.cpu_count())) as p:
        R = p.map(run, [(schedule, s) for s in range(1, a.seeds + 1)])
    static = {t: {c: expected(t, {k: c for k in KERNELS}) for c in CONFIGS if c in D[t]} for t in set(schedule)}
    if a.usage:
        # compact output per session: the full trace is 10^5-10^6 steps. Per seed and session: mean throughput and
        # slowdown, steps over the effective budget, the worst 100-step mean slowdown, and the first 40 steps.
        EB = {t: max(100 * a.budget, min(v[1] for v in static[t].values())) for t in static}
        starts = [i for i in range(len(schedule)) if i == 0 or schedule[i] != schedule[i - 1]] + [len(schedule)]
        sess = [dict(app=schedule[i], start=i, steps=j - i, ms=step_ms[schedule[i]]) for i, j in zip(starts[:-1], starts[1:])]
        per = []
        for r in R:
            th = np.array([x[0] for x in r]); sl = np.array([x[1] for x in r]); row = []
            for i, j in zip(starts[:-1], starts[1:]):
                e = EB[schedule[i]]; n = (j - i) // 100
                row.append(dict(thp=float(th[i:j].mean()), slow=float(sl[i:j].mean()),
                                over=int((sl[i:j] > e + 0.1).sum()), p95=float(np.percentile(sl[i:j], 95)),
                                extra_ms=float((np.clip(sl[i:j] - e, 0, None) / 100 * 1000 / th[i:j]).sum()),
                                ms=float((1000 / th[i:j]).sum()),
                                win100=float(sl[i:i + 100 * n].reshape(n, 100).mean(1).max()) if n else float(sl[i:j].mean()),
                                head_thp=th[i:i + 40].round(3).tolist(), head_slow=sl[i:i + 40].round(4).tolist()))
            per.append(row)
        res = dict(model=a.model, budget=a.budget, mode=a.mode, agent_kw=a.agent_kw, dwell_s=a.dwell_s,
                   dwell_sigma=a.dwell_sigma, trace_seed=a.trace_seed, sessions=sess, runs=per,
                   static={t: {c: v for c, v in s.items()} for t, s in static.items()})
        out = a.out or os.path.join(HERE, '..', 'data', 'replay', f'{a.model}_usage.json')
        json.dump(res, open(out, 'w'))
        print('wrote', out, f'({len(schedule)} steps, {len(sess)} sessions)')
        sys.exit(0)
    res = dict(model=a.model, schedule=schedule, budget=a.budget, agent_budget=AGENT_BUDGET, mode=a.mode,
               thp=[[x[0] for x in r] for r in R], slow=[[x[1] for x in r] for r in R], believed=[] if a.usage else [[x[2] for x in r] for r in R],
               static={t: {c: v for c, v in s.items()} for t, s in static.items()})
    out = a.out or os.path.join(HERE, '..', 'data', 'replay', f'{a.model}_{a.mode}_{a.app or "switch"}_{a.budget:g}.json')
    json.dump(res, open(out, 'w'))
    q = np.array(res['thp'])
    for t in sorted(set(schedule)):
        ok = [c for c in static[t] if static[t][c][1] <= max(100 * a.budget, min(v[1] for v in static[t].values()))]
        best = max(ok, key=lambda c: static[t][c][0])
        idx = [i for i, x in enumerate(schedule) if x == t]
        print(f'{t:5s} best static {best} {static[t][best][0]:.1f} | POLARIS first 10 {q[:, idx[:10]].mean():.1f}, last 20 {q[:, idx[-20:]].mean():.1f} '
              f'({q[:, idx[-20:]].mean() / static[t][best][0]:.1%}) | CPU last 20 {np.array(res["slow"])[:, idx[-20:]].mean():.2f}%')
    print('wrote', out)
