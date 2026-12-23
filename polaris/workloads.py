"""LLMs and applications of the evaluation. The applications are the traces in COSM's artifact (simulator/simulations/traces)."""
import itertools

# LLM: (name in COSM's trace generator, transformer layers). Kernels of a layer run once per layer and token, the output
# projection once per token.
LLMS = {'bloom': ('bloom_sd', 16), 'deepseek': ('deepseek_sd', 28), 'qwen2': ('qwen2_sd', 24)}
LLM_NAMES = {'bloom': 'BLOOM-1B1', 'deepseek': 'DeepSeek-R1-1.5B', 'qwen2': 'Qwen2-0.5B'}

# application: (name, trace)
APPS = {'10': ('TM', '10_tencentmeet_silent.txt'), '22': ('Browser', '22_xiaomibrowser_loading.txt'), '30': ('X', '30_weibo_front.txt'),
        '40': ('Note', '40_xiaominote.txt'), '51': ('Video', '51_bilibili_video.txt'), '60': ('Music', '60_music_play.txt'),
        'pa0': ('Ludcmp', 'pa0_ludcmp.txt'), 'pa1': ('Covariance', 'pa1_covariance.txt'), 'pa2': ('Floyd', 'pa2_floyd.txt'),
        'sp70': ('519.lbm', 'sp70_519_lbm.txt'), 'sp71': ('520.omnetpp', 'sp71_520_omnetpp.txt'), 'sp72': ('511.povray', 'sp72_511_povray.txt')}

PHONE = ['10', '22', '30', '40', '51', '60']                              # phone applications
BENCH = ['pa0', 'pa1', 'pa2', 'sp70', 'sp71', 'sp72']                     # PolyBench and SPEC, only in the test of kernel independence
PAIRS = ['+'.join(p) for p in itertools.combinations(PHONE, 2)]           # two phone applications at once
WORKLOADS = [(llm, apps) for llm in ('qwen2', 'bloom', 'deepseek') for apps in PHONE + PAIRS]   # the 63 workloads
SINGLE = [w for w in WORKLOADS if '+' not in w[1]]
PAIRED = [w for w in WORKLOADS if '+' in w[1]]


def name(apps):
    return '+'.join(APPS[a][0] for a in apps.split('+'))
