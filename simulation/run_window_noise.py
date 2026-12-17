"""Fixed-window reward noise behind Fig. 1(b): COSM's default setting, held fixed, on every LLM x CPU application
for one decode step (all PIM kernels), logging the PIM tasks issued in each 4,000-cycle window on both channels.

Writes data/window_noise/<llm>-<app>/window_ch{0,1}.txt (one block per kernel, '# clk pim_tasks' header);
analysis/window_noise.py computes the CV across windows. Requires the simulator extensions in
harness/ramulator2_polaris.patch.
usage: COSM_ROOT=/path/to/cosm-artifact python3 simulation/run_window_noise.py [--jobs 18] [--window 4000]
"""
import argparse, os, shutil, sys
import multiprocessing as mp

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(REPO, 'polaris'))
import cosm
from workloads import MODELS, WORKLOADS, COSM_DEFAULT

WORK = os.environ.get('POLARIS_WORK', os.path.join(cosm.COSM_ROOT, 'simulations', 'results_window_noise'))
OUT = os.path.join(REPO, 'data', 'window_noise')
NPTL = int(COSM_DEFAULT.split(':')[0])


def run_pair(args):
    """All kernels of one decode step for one (LLM, application), in order, appending to the window logs."""
    llm, app, traces, window = args
    cpu_file = WORKLOADS[app][0]
    out = os.path.join(OUT, f'{llm}-{app}')
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    jdir = os.path.join(WORK, f'{llm}-{app}')
    os.makedirs(jdir, exist_ok=True)
    base = cosm.base_config()
    done = 0
    for kname, ptrace, _, _ in traces:
        cfg = cosm.make_config(base, [cpu_file], ptrace, 'concurrent', COSM_DEFAULT, WORK,
                               window_log=os.path.join(out, 'window'),
                               window_len=window)
        done += cosm.run(cfg, os.path.join(jdir, f'{kname}.yaml')) is not None
    return f'{llm}-{app}: {done}/{len(traces)} kernels'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=18)
    ap.add_argument('--window', type=int, default=4000, help='window length (memory cycles)')
    a = ap.parse_args()
    os.makedirs(WORK, exist_ok=True)
    traces = {llm: cosm.gen_pim_traces(WORK, llm, [NPTL])[NPTL] for llm in MODELS}
    jobs = [(llm, app, traces[llm], a.window) for llm in MODELS for app in WORKLOADS]
    with mp.get_context('fork').Pool(a.jobs) as pool:
        for line in pool.imap(run_pair, jobs):
            print(line, flush=True)
