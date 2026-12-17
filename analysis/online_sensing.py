"""Online slowdown sensing (Sec. V of the paper; full table in the response to reviewers), from
data/online_sensing.json (written by simulation/run_online_sensing.py).

Part A: error of the ASM estimate and of the two MISE estimates (IPC ratio, read-latency ratio) against the
true slowdown at 4 applications x 9 settings, and the PIM latency the MISE probes add.
Part B: live POLARIS runs (25 decode steps, 2 seeds) learning from the true slowdown or from ASM only;
throughput, true slowdown and ASM estimate over the last 10 steps.
usage: python3 analysis/online_sensing.py [data/online_sensing.json]
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'polaris'))
from workloads import NAMES

PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'online_sensing.json')
APPS = ['10', '22', '51', 'sp70']


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)).astype(float), np.argsort(np.argsort(y)).astype(float)
    return 0.0 if np.std(rx) == 0 or np.std(ry) == 0 else float(np.corrcoef(rx, ry)[0, 1])


def part_a(rows, name):
    t = np.array([r['s_true'] for r in rows])
    a, mi, ml = (np.array([r[k] for r in rows]) for k in ('s_asm', 's_mise_ipc', 's_mise_lat'))
    ovh = np.mean([r['mise_ovh'] for r in rows])
    print(f'  {name:16s} ASM MAE {np.mean(np.abs(a - t)):5.2f} pp, bias {np.mean(a - t):+5.2f} pp, rho {spearman(t, a):4.2f} | '
          f'MISE IPC MAE {np.mean(np.abs(mi - t)):5.2f} pp, latency MAE {np.mean(np.abs(ml - t)):5.2f} pp, PIM overhead {ovh:+5.2f}% | '
          f'true s {t.min():.2f}-{t.max():.2f}%')


d = json.load(open(PATH))
print('Part A: estimates vs. true slowdown (9 settings per application)')
for app in APPS:
    part_a(list(d['val'][app].values()), NAMES[app])
part_a([r for app in APPS for r in d['val'][app].values()], 'all 36 points')

print('\nPart B: live runs, last 10 of 25 steps, 2 seeds (tok/s, true s, ASM estimate)')
last = lambda runs, k: float(np.mean([[x[k] for x in r[-10:]] for r in runs]))
for app in APPS:
    o, a = d['live'][app]['oracle'], d['live'][app]['asm']
    print(f'  {NAMES[app]:16s} true s: {last(o, "thp"):6.1f} tok/s, s {last(o, "s_true"):.2f}%, ASM {last(o, "s_asm"):.2f}% | '
          f'ASM only: {last(a, "thp"):6.1f} tok/s, s {last(a, "s_true"):.2f}%, ASM {last(a, "s_asm"):.2f}%')
