"""2-core simulations behind Table III: two CPU applications run concurrently with Qwen2-0.5B decoding.

For each of the four mixes and each of the 56 settings below, every PIM kernel of one decode step is simulated
twice in Ramulator 2.0 with COSM's scheduler: concurrently with both CPU cores, and as a CPU-only reference in
which each core retires the same instructions it retired in the concurrent run (finished cores keep running, so
CPU-CPU contention is preserved). Per-core slowdown s_i = 1 - T_alone,i / T_conc. The online ASM estimate of
each core's slowdown is recorded alongside.

The 56 settings: a 4 x 3 x 3 grid over n_PTL x io_send_interval x idle_th, a pred_th x bus_th grid at two
points, COSM's default, each application's single-core best setting, and the single-core Static-Shared setting.
POLARIS-MC is replayed over these runs by analysis/two_core.py.

Requires the simulator extensions in harness/ramulator2_polaris.patch.
usage: COSM_ROOT=/path/to/cosm-artifact python3 simulation/run_two_core.py   (writes data/two_core_runs.json)
"""
import json, os, sys, time
import multiprocessing as mp

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(REPO, 'polaris'))
import cosm
from sweepdata import Sweep, eff_budget, pick_single
from workloads import WORKLOADS, NAMES, COSM_DEFAULT

WORK = os.environ.get('POLARIS_WORK', os.path.join(cosm.COSM_ROOT, 'simulations', 'results_two_core'))
OUT_JSON = os.path.join(REPO, 'data', 'two_core_runs.json')

MIXES = [
    ("lbm+TM",      "sp70", "10"),   # streaming (below 1% alone) + the most sensitive application (above 2% alone)
    ("Browser+Vid", "22",   "51"),   # browsing + video playback
    ("TM+Note",     "10",   "40"),   # video call + note taking
    ("lbm+Browser", "sp70", "22"),   # streaming + browsing
]

def build_config_subset(sw, model="qwen2"):
    """The 56 simulated settings (see module docstring), each application's single-core best, and Static-Shared."""
    cfgs = set()
    cfgs.add(COSM_DEFAULT)
    # 4 x 3 x 3 grid over n_PTL x io_send_interval x idle_th at pred_th=16, bus_th=12
    for nptl in (16, 64, 128, 256):
        for io in (240, 480, 960):
            for idle in (0, 50, 150):
                cfgs.add(f"{nptl}:16:12:{io}:{idle}")
    # pred_th x bus_th grid at two points
    for pred in (8, 16, 32):
        for bus in (2, 6, 12):
            cfgs.add(f"128:{pred}:{bus}:480:0")
            cfgs.add(f"64:{pred}:{bus}:960:50")
    # each application's single-core best setting under a 2% budget
    solo_best = {}
    for app in set(a for _, a, b in MIXES) | set(b for _, a, b in MIXES):
        T = sw.table(model, app)
        eb = eff_budget(T, 2.0)
        best_c = max((c for c in T if T[c][1] <= eb), key=lambda c: T[c][0])
        solo_best[app] = best_c
        cfgs.add(best_c)
    # single-core Static-Shared setting
    apps = [t for t in WORKLOADS if t in sw.D[model]]
    T_all = {t: sw.table(model, t) for t in apps}
    EB_all = {t: eff_budget(T_all[t], 2.0) for t in apps}
    best_all = {t: max((c for c in T_all[t] if T_all[t][c][1] <= EB_all[t]), key=lambda c: T_all[t][c][0]) for t in apps}
    single_c, _ = pick_single(T_all, EB_all, best_all)
    cfgs.add(single_c)
    return sorted(cfgs), solo_best, single_c

BASE_CFG = None
TRACES = None


def _init_worker(traces):
    global BASE_CFG, TRACES
    BASE_CFG = cosm.base_config()
    TRACES = traces


def _sim_one_mix_cfg(args):
    """All PIM kernels of one decode step for one mix and setting: concurrent run, then CPU-only reference."""
    mix_name, app0, app1, setting = args
    nptl = int(setting.split(':')[0])
    files = [WORKLOADS[app0][0], WORKLOADS[app1][0]]
    jdir = os.path.join(WORK, 'runs', f"{mix_name}_{setting.replace(':', '_')}")
    os.makedirs(jdir, exist_ok=True)
    kernels = {}
    tot_lat = tot_c0 = tot_c1 = asm_num0 = asm_num1 = 0.0
    for kname, ptrace, weight, scale in TRACES[nptl]:
        sc = cosm.run(cosm.make_config(BASE_CFG, files, ptrace, 'concurrent', setting, WORK, obs_mode=1),
                      os.path.join(jdir, f'{kname}_conc.yaml'))
        if sc is None or 'cycles_recorded_core_0' not in sc:
            return (mix_name, setting, None)
        insts = [max(1, int(sc['insts_retired_core_0'])), max(1, int(sc['insts_retired_core_1']))]
        sr = cosm.run(cosm.make_config(BASE_CFG, files, ptrace, 'cpu', setting, WORK, per_core_insts=insts),
                      os.path.join(jdir, f'{kname}_ref.yaml'))
        if sr is None or 'cycles_recorded_core_0' not in sr:
            return (mix_name, setting, None)
        lat, c0, c1 = cosm.core_ms(sc, 0, scale), cosm.core_ms(sr, 0, scale), cosm.core_ms(sr, 1, scale)
        asm0, asm1 = cosm.asm_slowdown(sc, 0)[0], cosm.asm_slowdown(sc, 1)[0]
        kernels[kname] = dict(lat=lat, c0=c0, c1=c1, w=weight, asm0=asm0, asm1=asm1)
        tot_lat += weight * lat; tot_c0 += weight * c0; tot_c1 += weight * c1
        asm_num0 += weight * lat * asm0; asm_num1 += weight * lat * asm1
    s0 = 100.0 * (1.0 - tot_c0 / tot_lat)
    s1 = 100.0 * (1.0 - tot_c1 / tot_lat)
    return (mix_name, setting, dict(thp=1000.0 / tot_lat, lat=tot_lat, s0=s0, s1=s1, s_avg=0.5 * (s0 + s1),
                                    s_max=max(s0, s1), asm0=100.0 * asm_num0 / tot_lat,
                                    asm1=100.0 * asm_num1 / tot_lat, kernels=kernels))


def main():
    t0 = time.time()
    os.makedirs(WORK, exist_ok=True)
    sw = Sweep(os.path.join(REPO, "data", "sweep.json"))
    cfgs, solo_best, single_c = build_config_subset(sw, "qwen2")
    nptl_vals = sorted(set(int(c.split(":")[0]) for c in cfgs))
    print(f"{len(cfgs)} settings x {len(MIXES)} mixes = {len(cfgs) * len(MIXES)} runs; PIM traces for n_PTL={nptl_vals}")
    traces = cosm.gen_pim_traces(WORK, "qwen2", nptl_vals)

    jobs = [(name, a0, a1, c) for (name, a0, a1) in MIXES for c in cfgs]
    with mp.get_context("fork").Pool(min(24, mp.cpu_count()), initializer=_init_worker, initargs=(traces,)) as pool:
        out = pool.map(_sim_one_mix_cfg, jobs)
    data = {}
    for mix_name, setting, res in out:
        if res is not None:
            data.setdefault(mix_name, {})[setting] = res
    print(f"simulated {sum(len(v) for v in data.values())}/{len(jobs)} runs in {time.time() - t0:.0f} s")

    # single-setting baselines of Table III (the 2-core oracles and POLARIS-MC are computed by analysis/two_core.py)
    summary = {}
    for mix_name, a0, a1 in MIXES:
        md = data[mix_name]
        summary[mix_name] = dict(apps=[a0, a1], default=md[COSM_DEFAULT], shared_1c=md[single_c],
                                 solo0=md[solo_best[a0]], solo1=md[solo_best[a1]],
                                 solo0_cfg=solo_best[a0], solo1_cfg=solo_best[a1])
        print(f"{mix_name:12s} ({NAMES[a0]} + {NAMES[a1]}): {len(md)} settings")
    json.dump(dict(configs=cfgs, solo_best=solo_best, single_1c=single_c, summary=summary, data=data),
              open(OUT_JSON, "w"), indent=2)
    print(f"wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
