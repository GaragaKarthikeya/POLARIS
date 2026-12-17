"""Online slowdown sensing: accuracy of ASM and MISE estimates, and live POLARIS runs driven by ASM.

Part A (estimator accuracy). Four applications x nine settings on Qwen2-0.5B. Each PIM kernel of one decode
step is simulated three times in Ramulator 2.0:
  - concurrently, with the ASM counters on (no pause of PIM work): ROB-stall fraction and the share of the
    core's memory wait spent behind PIM;
  - as a CPU-only reference retiring the same instructions (true slowdown s);
  - concurrently with MISE probes (PIM paused 500 of every 10,000 cycles) to measure the probes' cost.

Part B (live runs). POLARIS runs for 25 decode steps (2 seeds) on each application, learning either from the
true slowdown or from the ASM estimate only.

Requires the simulator extensions in harness/ramulator2_polaris.patch.
usage: COSM_ROOT=/path/to/cosm-artifact python3 simulation/run_online_sensing.py   (writes data/online_sensing.json;
       analysis/online_sensing.py computes the errors and the live-run summary)
"""
import json, os, random, sys, time
import multiprocessing as mp

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(REPO, 'polaris'))
import cosm
from workloads import WORKLOADS, COSM_DEFAULT
from polaris_agent import Agent

WORK = os.environ.get('POLARIS_WORK', os.path.join(cosm.COSM_ROOT, 'simulations', 'results_online_sensing'))
OUT_JSON = os.path.join(REPO, 'data', 'online_sensing.json')

APPS = ["10", "22", "51", "sp70"]  # TM, Browser, Video, 519.lbm
VAL_CONFIGS = [
    "16:32:2:960:150",   # least PIM pressure
    "32:16:6:960:50",
    "64:16:12:960:0",
    "64:16:6:480:50",
    "128:16:12:960:0",
    "128:16:12:480:0",   # COSM default
    "128:8:12:240:0",
    "256:16:12:480:0",
    "256:8:12:240:0",    # most PIM pressure
]

def config(cpu_file, ptrace, mode, setting, **kw):
    return cosm.make_config(BASE_CFG, [cpu_file], ptrace, mode, setting, WORK, **kw)


BASE_CFG = None
TRACES = None

def _init_w(traces):
    global BASE_CFG, TRACES
    BASE_CFG = cosm.base_config()
    TRACES = traces

def _eval_val_point(args):
    """One application and setting: ASM run, CPU-only reference and MISE run for every kernel of a decode step."""
    app, setting = args
    nptl = int(setting.split(':')[0])
    cpu_file = WORKLOADS[app][0]
    jdir = os.path.join(WORK, 'val', f"{app}_{setting.replace(':', '_')}")
    os.makedirs(jdir, exist_ok=True)
    tot_l = tot_c = tot_l_mise = asm_weighted = alpha_w = 0.0
    mise_ish = mise_csh = mise_isi = mise_csi = 0.0
    mise_lsh = mise_nsh = mise_lsi = mise_nsi = 0.0
    per_kernel = {}
    for kname, ptrace, w, scale in TRACES[nptl]:
        # concurrent run with the ASM counters (no pause of PIM work)
        sc = cosm.run(config(cpu_file, ptrace, 'concurrent', setting, obs_mode=1), os.path.join(jdir, f'{kname}_asm.yaml'))
        if sc is None: return (app, setting, None)
        # CPU-only reference retiring the same instructions: true slowdown
        sr = cosm.run(config(cpu_file, ptrace, 'cpu', setting, num_insts=max(1, int(sc['insts_retired_core_0']))),
                      os.path.join(jdir, f'{kname}_ref.yaml'))
        if sr is None: return (app, setting, None)
        # concurrent run with MISE probes (PIM paused 500 of every 10,000 cycles)
        sm = cosm.run(config(cpu_file, ptrace, 'concurrent', setting, obs_mode=2, mise=(10000, 500, 150)),
                      os.path.join(jdir, f'{kname}_mise.yaml'))
        if sm is None: return (app, setting, None)
        lat, cl, lat_m = cosm.core_ms(sc, 0, scale), cosm.core_ms(sr, 0, scale), cosm.core_ms(sm, 0, scale)
        s_asm, alpha, _ = cosm.asm_slowdown(sc, 0)
        per_kernel[kname] = dict(w=w, scale=scale, lat=lat, cpu_lat=cl, lat_mise=lat_m, s_asm=s_asm, alpha=alpha)
        tot_l += w * lat
        tot_c += w * cl
        tot_l_mise += w * lat_m
        asm_weighted += w * lat * s_asm
        alpha_w += w * lat * alpha
        mise_ish += w / scale * sm.get('mise_insts_sh_core_0', 0.0)
        mise_csh += w / scale * sm.get('mise_cyc_sh_core_0', 0.0)
        mise_isi += w / scale * sm.get('mise_insts_si_core_0', 0.0)
        mise_csi += w / scale * sm.get('mise_cyc_si_core_0', 0.0)
        mise_lsh += w / scale * (sm.get('obs_lat_sh_c0_0', 0.0) + sm.get('obs_lat_sh_c0_1', 0.0))
        mise_nsh += w / scale * (sm.get('obs_n_sh_c0_0', 0.0) + sm.get('obs_n_sh_c0_1', 0.0))
        mise_lsi += w / scale * (sm.get('obs_lat_si_c0_0', 0.0) + sm.get('obs_lat_si_c0_1', 0.0))
        mise_nsi += w / scale * (sm.get('obs_n_si_c0_0', 0.0) + sm.get('obs_n_si_c0_1', 0.0))

    s_true = 100.0 * (1.0 - tot_c / tot_l)
    s_asm_tot = 100.0 * asm_weighted / tot_l
    s_mise_ipc = 0.0
    if mise_ish > 0 and mise_csh > 0 and mise_isi > 0 and mise_csi > 0:
        s_mise_ipc = 100.0 * max(0.0, 1.0 - (mise_ish / mise_csh) / (mise_isi / mise_csi))
    s_mise_lat = 0.0
    if mise_nsh > 0 and mise_nsi > 0:
        a_mean = alpha_w / tot_l
        S_ml = (1.0 - a_mean) + a_mean * max(1.0, (mise_lsh / mise_nsh) / (mise_lsi / mise_nsi))
        s_mise_lat = 100.0 * (1.0 - 1.0 / S_ml)
    mise_ovh = 100.0 * (tot_l_mise / tot_l - 1.0)
    return (app, setting, dict(
        thp=1000.0 / tot_l, s_true=s_true, s_asm=s_asm_tot,
        s_mise_ipc=s_mise_ipc, s_mise_lat=s_mise_lat, mise_ovh=mise_ovh, kernels=per_kernel
    ))


def _live_polaris_session(args):
    """One live POLARIS run; the agent learns from the true slowdown (use_asm=False) or the ASM estimate."""
    app, mode_name, use_asm, seed, decodes, budget = args
    cpu_prefix = WORKLOADS[app][1]
    rots = [f"{cpu_prefix}_r{r}.txt" for r in "abcde"]
    agent = Agent(budget=budget, seed=seed, mode="ts")
    env = random.Random(9001 * seed + sum(map(ord, app)) % 97)   # stable across runs (hash() is salted)
    jdir = os.path.join(WORK, "live", f"{app}_{mode_name}_s{seed}")
    os.makedirs(jdir, exist_ok=True)

    hist = []
    for step in range(decodes):
        tot_l = tot_c = tot_asm_num = 0.0
        rot_file = env.choice(rots)
        # kernel list from the n_PTL=128 traces (the same kernels for every n_PTL)
        knames = [x[0] for x in TRACES[128]]
        for ki, kname in enumerate(knames):
            ctx = f"{app}|{kname}"
            setting = agent.choose(ctx)
            _, ptrace, w, scale = TRACES[int(setting.split(':')[0])][ki]
            sc = cosm.run(config(rot_file, ptrace, 'concurrent', setting, obs_mode=1), os.path.join(jdir, f's{step}_{ki}_c.yaml'))
            if sc is None:
                # COSM's simulator occasionally crashes at n_PTL=16; that kernel falls back to the default setting
                setting = COSM_DEFAULT
                _, ptrace, w, scale = TRACES[int(setting.split(':')[0])][ki]
                sc = cosm.run(config(rot_file, ptrace, 'concurrent', setting, obs_mode=1), os.path.join(jdir, f's{step}_{ki}_c.yaml'))
            sr = cosm.run(config(rot_file, ptrace, 'cpu', setting, num_insts=max(1, int(sc['insts_retired_core_0']))),
                          os.path.join(jdir, f's{step}_{ki}_r.yaml'))
            lat, cl_true = cosm.core_ms(sc, 0, scale), cosm.core_ms(sr, 0, scale)
            s_asm = cosm.asm_slowdown(sc, 0)[0]
            cl_fed = lat * (1.0 - s_asm) if use_asm else cl_true
            agent.update(ctx, setting, lat, cl_fed, w)
            tot_l += w * lat
            tot_c += w * cl_true
            tot_asm_num += w * lat * s_asm
        agent.end_decode()
        hist.append(dict(step=step, thp=1000.0 / tot_l, s_true=100.0 * (1.0 - tot_c / tot_l),
                         s_asm=100.0 * tot_asm_num / tot_l))
    return (app, mode_name, seed, hist)


def main():
    t0 = time.time()
    os.makedirs(WORK, exist_ok=True)
    traces = cosm.gen_pim_traces(WORK, "qwen2", [16, 32, 64, 128, 256])

    print("Part A: 4 applications x 9 settings")
    val_jobs = [(app, cfg) for app in APPS for cfg in VAL_CONFIGS]
    with mp.get_context("fork").Pool(min(24, mp.cpu_count()), initializer=_init_w, initargs=(traces,)) as pool:
        val_out = pool.map(_eval_val_point, val_jobs)

    val_data = {}
    for app, cfg, res in val_out:
        if res is not None:
            val_data.setdefault(app, {})[cfg] = res

    print("Part B: live runs, 4 applications x 2 seeds x {true slowdown, ASM}")
    live_jobs = []
    for app in APPS:
        bud = 0.0227 if app == "10" else 0.02   # TM: lowest reachable slowdown (2.27%) on Qwen2
        for seed in (1, 2):
            live_jobs.append((app, "oracle", False, seed, 25, bud))
            live_jobs.append((app, "asm", True, seed, 25, bud))
    with mp.get_context("fork").Pool(min(16, mp.cpu_count()), initializer=_init_w, initargs=(traces,)) as pool:
        live_out = pool.map(_live_polaris_session, live_jobs)

    live_data = {}
    for app, mname, seed, hist in live_out:
        live_data.setdefault(app, {}).setdefault(mname, []).append(hist)

    json.dump(dict(val=val_data, live=live_data), open(OUT_JSON, "w"), indent=2)
    print(f"wrote {OUT_JSON} ({time.time() - t0:.0f} s); summary: python3 analysis/online_sensing.py")

if __name__ == "__main__":
    main()
