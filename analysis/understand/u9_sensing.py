"""Where does ASM's slowdown error come from? Per application over the decode points: true vs. ASM slowdown,
the bias (mean signed error), and whether the error tracks the true slowdown (scale) or is a constant offset."""
import os, json
import numpy as np
from collections import defaultdict
H = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(H, '..', '..', 'data', 'online_sensing.json')))['val']
NM = {'10': 'TM', '22': 'Browser', '40': 'Note', '51': 'Video', 'sp70': '519.lbm', '30': 'X', '60': 'Music', 'pa0': 'Ludcmp', 'pa1': 'Covar', 'pa2': 'Floyd', 'sp71': 'omnetpp', 'sp72': 'povray'}
print(f'{"app":10s} {"n":>3s} {"true s":>7s} {"ASM s":>6s} {"bias":>6s} {"slope":>6s} {"corr":>5s} {"alpha":>6s} {"MISE s":>7s}')
allt, alla = [], []
for t, pts in d.items():
    tr = np.array([v['s_true'] for v in pts.values()]); asm = np.array([v['s_asm'] for v in pts.values()])
    mi = np.array([v['s_mise_ipc'] for v in pts.values()])
    al = np.mean([k['alpha'] for v in pts.values() for k in v['kernels'].values()])
    sl = np.polyfit(tr, asm, 1)[0] if np.ptp(tr) > 0.2 else np.nan
    print(f'{NM.get(t, t):10s} {len(tr):3d} {tr.mean():7.2f} {asm.mean():6.2f} {np.mean(asm - tr):+6.2f} {sl:6.2f} {np.corrcoef(tr, asm)[0,1] if np.ptp(tr) > 0.2 else float("nan"):5.2f} {al:6.2f} {mi.mean():7.2f}')
    allt += list(tr); alla += list(asm)
allt, alla = np.array(allt), np.array(alla)
print(f'all: MAE {np.mean(abs(alla - allt)):.2f} pp, bias {np.mean(alla - allt):+.2f}, corr {np.corrcoef(allt, alla)[0,1]:.2f}')
