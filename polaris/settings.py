"""The five parameters of COSM that POLARIS sets at run time, and the 405 settings that combine their values."""
import numpy as np

NAMES = ['nPTL', 'pred_th', 'bus_th', 'io_int', 'idle_th']
LEVELS = [[16, 32, 64, 128, 256],   # nPTL: length of a PIM task (cycles)
          [8, 16, 32],              # pred_th: margin of the prediction that ends a PIM task early
          [2, 6, 12],               # bus_th: margin of the bus check before a PIM transfer
          [240, 480, 960],          # io_int: longest wait of a PIM transfer before it is sent regardless
          [0, 50, 150]]             # idle_th: cycles that a bank has to be idle before PIM uses it

# A setting is written nPTL:pred_th:bus_th:io_int:idle_th
SETTINGS = [f'{a}:{b}:{c}:{d}:{e}' for a in LEVELS[0] for b in LEVELS[1] for c in LEVELS[2] for d in LEVELS[3] for e in LEVELS[4]]
INDEX = {setting: i for i, setting in enumerate(SETTINGS)}
DEFAULT = '128:16:12:480:0'          # COSM's default
STATIC_SHARED = '64:16:12:960:0'     # the best shared setting (analysis/compare.py)

_level = [[LEVELS[j].index(int(x)) for j, x in enumerate(setting.split(':'))] for setting in SETTINGS]

# POLARIS's features of a setting: one 0/1 feature per value of each parameter (17)
ONE_HOT = np.array([[float(level[j] == i) for j in range(5) for i in range(len(LEVELS[j]))] for level in _level])

# The parameters as numbers in [-1, 1], on a log scale where the values grow geometrically (for learners that use their order)
def _scaled(j):
    v = np.array(LEVELS[j], float)
    v = np.log2(v) if j in (0, 1, 3) else v
    return 2 * (v - v.min()) / (v.max() - v.min()) - 1

NUMERIC = np.array([[_scaled(j)[level[j]] for j in range(5)] for level in _level])
QUADRATIC = np.column_stack([f for j in range(5) for f in (NUMERIC[:, j], NUMERIC[:, j] ** 2)])
