"""Recomputes every measured number of the paper (and of the response to the reviewers) from data/ and compares it with the
published value.

  python -m analysis.paper           prints a table and fails if a number differs"""
import sys

import numpy as np

from polaris.settings import DEFAULT, NAMES
from polaris.workloads import LLMS, PAIRED, SINGLE, WORKLOADS
from . import estimates, independence, learners, parameters, switching, variation
from .compare import SEEDS, SHARED, TOLERANCE, compare, excess, fixed, geomean, polaris

rows = []


def check(place, what, published, *values, digits=1):
    """published: the text in the paper; values: what the data gives"""
    computed = '--'.join(f'{v:.{digits}f}'.replace('-0.0', '0.0') if not isinstance(v, str) else v for v in values)
    rows.append((place, what, published, computed))


def spread(x):
    return min(x), max(x)


def compute():
    # --------------------------------------------------------------------------- COSM's default and shared settings
    default = {w: fixed(*w)[DEFAULT] for w in WORKLOADS}
    over = lambda ws: sum(excess(default[w], '2') > TOLERANCE for w in ws)
    check('Abstract, Fig. 3', "COSM's default over a 2% budget, of 63 workloads", '45', over(WORKLOADS), digits=0)
    check('Sec. II', '   next to one application, of 18', '11', over(SINGLE), digits=0)
    check('Sec. II', '   next to two, of 45', '34', over(PAIRED), digits=0)
    check('Sec. I', '   mean slowdown next to one application (%)', '2.1', np.mean([default[w][1] for w in SINGLE]))
    check('Sec. I', '   range (%)', '0.9--3.0', *spread([default[w][1] for w in SINGLE]))
    check('Sec. I', '   highest slowdown next to two (%)', '4.4', max(default[w][1:].max() for w in PAIRED))
    check('Sec. III', '   mean slowdown of an application in a pair (%)', '2.6', np.mean([default[w][1:].mean() for w in PAIRED]))
    at2 = compare(['2'])
    shared = at2['shared'][SHARED]
    check('Sec. II, IV', 'Static-Shared', '64:16:12:960:0', shared['setting'])
    check('Abstract', '   throughput (% of Per-Workload Oracle)', '89.9', shared['share'])
    check('Sec. I, IV', '   mean slowdown (%)', '1.2', shared['slowdown'])

    # --------------------------------------------------------------------------- Table I
    effects = parameters.main_effects()
    for name, published in zip(('nPTL', 'idle_th', 'pred_th', 'bus_th', 'io_int'), ('+127 +0.8', '-8 -0.2', '-5 -0.6', '+28 -0.4', '-24 -2.7')):
        speed, slowdown = parameters.raising(effects, NAMES.index(name))
        check('Table I', f'{name}: throughput (%) and slowdown (points)', published, f'{speed:+.0f} {slowdown:+.1f}')
    speed, slowdown = parameters.raising(effects, parameters.BUS, 2, 0)
    by_io = parameters.bus_by_io()
    check('Sec. II', 'bus_th 12 -> 2: slowdown (points)', '0.4', slowdown)
    check('Sec. II', '   throughput (%)', '-22', speed, digits=0)
    check('Sec. II', '   slowdown if transfers are forced after 960, 480, 240 cycles', '0.2 0.4 0.6', ' '.join(f'{by_io[io]:.1f}' for io in (960, 480, 240)))

    # --------------------------------------------------------------------------- kernel independence
    study = independence.study()[1]
    check('Sec. I, II', 'Kernels in the test of independence', '26973', study['launches'], digits=0)
    check('Sec. I', '   latency variation explained by the own setting (%)', '88.7', study['latency']['own'])
    check('Sec. II', '   by the setting of the preceding kernel (%)', '0.41', study['latency']['previous'], digits=2)
    check('Sec. II', '   by shuffled settings (%)', '0.43', study['latency']['shuffled'], digits=2)
    check('Sec. II', '   p, latency', '0.69', study['latency']['p'], digits=2)
    check('Sec. II', '   p, slowdown', '0.92', study['slowdown']['p'], digits=2)
    check('Sec. III', '   slowdown variation explained by the own setting (%)', '39', study['slowdown']['own'], digits=0)
    check('Sec. III', 'Latencies of the kernel types of an LLM differ by up to (x)', '68', variation.latency_range(), digits=0)

    # --------------------------------------------------------------------------- throughput within the budget
    check('Abstract', 'POLARIS at 2%: throughput (% of Per-Workload Oracle)', '99.4', at2['share'])
    check('Sec. IV', '   mean slowdown (%)', '2.0', at2['slowdown'])
    check('Sec. IV', '   faster than Static-Shared by (%)', '10.5', shared['gain'])
    check('Sec. IV', '   95% interval', '9.0--12.0', shared['low'], shared['high'])
    check('Sec. IV', '   over budget, of 63 workloads', '5', at2['over'], digits=0)
    check('Sec. IV', '   by at most (points)', '0.21', at2['excess'], digits=2)
    check('Sec. IV', '   in a single run', '4--11', *spread([sum(excess(polaris(*w, '2', (s,)), '2') > TOLERANCE for w in WORKLOADS) for s in SEEDS]), digits=0)
    check('Sec. IV', '   faster than a shared setting that is never over budget (%)', '22.9', at2['shared']['never over budget']['gain'])
    check('Sec. IV', '   faster than one that is over budget as often (%)', '4.5', at2['shared']['over budget no more often than POLARIS']['gain'])
    check('Response', '   throughput next to two applications (% of the oracle)', '99.3', compare(['2'], PAIRED)['share'])

    # --------------------------------------------------------------------------- other budgets
    at = {b: compare([b]) for b in '135'}
    for b, gain in (('3', '4.7'), ('5', '9.0')):
        check('Sec. IV', f'Budget {b}%: faster than the best shared setting by (%)', gain, at[b]['shared'][SHARED]['gain'])
    check('Sec. IV', '   share of the budget that this setting uses, 3% and 5%', '70 60', ' '.join(f"{100 * at[b]['shared'][SHARED]['slowdown'] / float(b):.0f}" for b in '35'))
    check('Sec. IV', 'Budget 1%: POLARIS over budget, of 63 workloads', '31', at['1']['over'], digits=0)
    check('Sec. IV', '   by up to (points)', '0.9', at['1']['excess'])
    check('Sec. IV', '   shared settings that hold it', 'none', 'none' if at['1']['shared']['never over budget'] is None else 'some')
    speedup = lambda b, ws=PAIRED: geomean([polaris(*w, b)[0] / polaris(*w)[0] for w in ws])
    check('Sec. IV', 'Pairs with 5% for both applications: faster by (%)', '22', 100 * (speedup('5') - 1), digits=0)
    check('Sec. IV', '   with 5% for only one (%)', '1.3', 100 * (np.sqrt(speedup('2-5') * speedup('5-2')) - 1))
    check('Response', '   slowdown of the other application (%)', '2.0', np.mean([polaris(*w, b)[1 + b.split('-').index('2')] for w in PAIRED for b in ('2-5', '5-2')]))
    check('Sec. IV', '   correlation of the two slowdowns over settings, median', '0.96', np.median([np.corrcoef(*np.array([v[1:] for v in fixed(*w).values()]).T)[0, 1] for w in PAIRED]), digits=2)
    mixed = compare(['2-5', '5-2'])
    for title, r, published in (('1%', at['1'], '0.85 1.20 31 4.4'), ('2%', at2, '1.00 2.00 5 10.5'), ('3%', at['3'], '1.07 2.98 5 4.7'), ('5%', at['5'], '1.20 4.57 12 9.0'), ('2% and 5%', mixed, '1.01 2.23 9 9.4')):
        relative = geomean([x / polaris(l, a)[0] for x, (l, a, _) in zip(r['speed'], r['cases'])])
        check('Response, table', f'Budget {title}: relative throughput, slowdown (%), over budget, gain (%)', published, f"{relative:.2f} {r['slowdown']:.2f} {r['over']} {r['shared'][SHARED]['gain']:.1f}")

    # --------------------------------------------------------------------------- learning, switching
    check('Sec. IV', 'Within 5% of the oracle next to a new application from step', '5', learners.reaches_95('polaris', SINGLE), digits=0)
    check('Sec. IV', 'Pairs, first ten steps: with saved models (%)', '96.4', learners.summary('polaris', PAIRED)['first10'])
    check('Sec. IV', '   without (%)', '81.0', learners.summary('polaris-empty', PAIRED)['first10'])
    s = switching.summary()
    check('Sec. IV', 'Switching: steps per visit', '15', s['steps'], digits=0)
    check('Sec. IV', '   first step after a switch, saved model (%)', '98.6', switching.first_step('polaris'))
    check('Sec. IV', '   from an empty model (%)', '69.9', switching.first_step('polaris-empty'))
    check('Sec. IV', '   rounds 2 and 3: throughput (%)', '98.8', s['share'])
    check('Sec. IV', '   slowdown (%)', '2.0', s['slowdown'])
    check('Sec. IV', '   over budget, of 18, and by at most (points)', '2 0.15', f"{s['over']} {s['excess']:.2f}")
    check('Sec. IV', '   faster than Static-Shared by (%)', '11.7', switching.faster('static:' + shared['setting'])[0])
    check('Sec. IV', '   faster than the best shared setting for single applications (%)', '3.5', switching.faster(switching.BEST_FOR_SINGLE)[0])

    # --------------------------------------------------------------------------- Table II, other learners, feedback control
    published = {'polaris': '93.8 99.0 1.99 5', 'polaris-empty': '82.8 98.6 1.99 5', 'app-only': '75.5 98.4 1.97 3', 'fixed-penalty': '84.4 100.5 2.12 31', 'hill-climbing': '100.7 99.1 2.34 51',
                 'sarsa-0': '80.3 93.3 2.00 23', 'sarsa-0.5': '81.5 93.2 1.93 14', 'sarsa-0.95': '73.2 86.4 1.94 16', 'gp-joint': '77.2 97.6 2.00 7', 'gp-per-parameter': '83.5 99.0 2.01 7',
                 'quadratic': '80.2 98.8 2.02 9', 'controller': '96.8 96.4 1.86 0'}
    table = {m: learners.summary(m) for m in published}
    for m, text in published.items():
        check('Table II', learners.METHODS[m].strip(), text, '{first10:.1f} {share:.1f} {slowdown:.2f} {over}'.format(**table[m]))
    check('Sec. IV', 'Final multipliers', '2--21', *spread(learners.multipliers()), digits=0)
    check('Sec. IV', 'App-Only: steps 31-60, below POLARIS by (points)', '0.6', table['polaris']['share'] - table['app-only']['share'])
    check('Sec. IV', '   first ten steps, per run (%)', '66--85', *spread(learners.first10_per_run('app-only')), digits=0)
    check('Sec. IV', '   POLARIS without saved models (%)', '82--83', *spread(learners.first10_per_run('polaris-empty')), digits=0)
    check('Sec. IV', 'Feedback controller: POLARIS is faster next to two applications by (%)', '3.5', learners.faster('controller', PAIRED)[0])
    check('Sec. IV', '   larger slowdown per step, and larger mean (%)', '2.0 1.8', '%.1f %.1f' % learners.controller_slowdowns())
    check('Sec. IV', '   list from the other two LLMs: throughput (%)', '95.8', learners.summary('controller-other-llms')['share'])
    check('Response', '   POLARIS is then faster next to two applications by (%)', '4.4', learners.faster('controller-other-llms', PAIRED)[0])

    # --------------------------------------------------------------------------- slowdown estimates
    o = estimates.outcome()
    check('Sec. IV', "With ASM's estimate: share of the throughput (%)", '92.6', 100 * geomean(o[:, 0]))
    check('Sec. IV', '   over budget, of 63 workloads', '15', int((o[:, 1] > 2 + TOLERANCE).sum()), digits=0)
    check('Sec. IV', '   by up to (points)', '1.6', o[:, 1].max() - 2)
    check('Sec. IV', '   Tencent Meeting alone, overestimated by (points)', '1.2--1.9', *spread([estimates.error(llm, '10')[0] for llm in LLMS]))
    check('Sec. IV', '   X alone, underestimated by (points)', '1.5--1.6', *spread([-estimates.error(llm, '30')[0] for llm in LLMS]))
    check('Response', 'Variation of PIM progress per 4000-cycle window (%)', '66--137', *spread(variation.per_window()), digits=0)
    check('Response', '   of the latency of a kernel (%)', '2--18', *spread(variation.per_kernel()), digits=0)


if __name__ == '__main__':
    compute()
    wrong = 0
    for place, what, text, computed in rows:
        same = text == computed
        wrong += not same
        print(f"{place:17s}{what:75s}{text:>20s}{'' if same else '   data: ' + computed}")
    print(f'\n{len(rows)} results, ' + ('all as published' if not wrong else f'{wrong} DIFFERENT'))
    sys.exit(wrong > 0)
