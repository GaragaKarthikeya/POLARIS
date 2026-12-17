"""Figure style shared by all plots: Linux Libertine (as in the paper), IEEE column widths so figures are
included unscaled, and a palette whose fills stay distinguishable in grayscale (with hatches)."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# Linux Libertine OpenType fonts from TeX Live (the font of the paper and of the TikZ figures)
_OTF = "/usr/share/texlive/texmf-dist/fonts/opentype/public/libertine/"
for _f in ("LinLibertine_R.otf", "LinLibertine_RB.otf", "LinLibertine_RI.otf", "LinLibertine_RBI.otf"):
    try:
        font_manager.fontManager.addfont(_OTF + _f)
    except OSError:
        pass

COL = 3.48     # IEEE single column width (inches), included unscaled
DCOL = 7.12    # IEEE double column width (inches), included unscaled
FS, FS_S = 7.0, 6.2

# palette: fills remain distinguishable in grayscale
NAVY     = "#08306B"   # POLARIS (darkest, solid fill)
RED      = "#D7301F"   # COSM-Default and budget violations (/// hatch)
LAVENDER = "#9E9AC8"   # Static-Shared (\\\ hatch)
ORANGE   = "#E08214"   # third LLM curve
# LLM curves (Figs. 4-5): hues no policy uses; adjacent pairs >= 11 OKLab dE under protan/deutan/tritan simulation
LLM_COLORS = {"bloom": "#525252", "deepseek": "#D95F02", "qwen2": "#1B9E77"}
LLM_LIGHT  = {"bloom": "#D9D9D9", "deepseek": "#FDD0A2", "qwen2": "#B7E4D5"}
INK, DARK, MID, LIGHT = "#000000", "#4D4D4D", "#8C8C8C", "#D9D9D9"
TARGET   = "#EAEAEA"   # slowdown band within budget
SHADE    = "#EFEFEF"   # alternating slices, geomean columns


def apply():
    plt.rcParams.update({
        "font.family": "Linux Libertine O",
        "font.size": FS,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Linux Libertine O",
        "mathtext.it": "Linux Libertine O:italic",
        "mathtext.bf": "Linux Libertine O:bold",
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#000000",
        "axes.titlesize": FS,
        "axes.titlelocation": "left",
        "axes.titlepad": 3.0,
        "axes.labelsize": FS,
        "xtick.labelsize": FS_S,
        "ytick.labelsize": FS_S,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.minor.size": 1.3,
        "ytick.minor.size": 1.3,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.linewidth": 0.45,
        "grid.linestyle": ":",
        "grid.color": "#BDBDBD",
        "lines.linewidth": 1.25,
        "lines.markersize": 3.8,
        "lines.markeredgewidth": 0.5,
        "legend.fontsize": FS_S,
        "legend.frameon": True,
        "legend.framealpha": 1.0,
        "legend.edgecolor": "#000000",
        "legend.fancybox": False,
        "legend.borderpad": 0.28,
        "legend.handlelength": 1.6,
        "legend.handleheight": 0.72,
        "legend.columnspacing": 0.85,
        "legend.handletextpad": 0.4,
        "patch.linewidth": 0.5,
        "patch.edgecolor": "#000000",
        "hatch.linewidth": 0.45,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.015,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def shade_group(ax, x0, x1):
    """Subtle hatched background behind GMEAN summary columns."""
    lo, hi = ax.get_ylim()
    ax.add_patch(Rectangle((x0, lo), x1 - x0, hi - lo, facecolor=SHADE,
                           edgecolor="#C5C5C5", hatch="////", lw=0.0, zorder=0))


def shade_budget(ax, budget=2.0, label=None, lx=None, ha="right"):
    """Shade the CPU slowdown within budget and draw the budget as a dashed line."""
    ax.axhspan(0.0, budget, facecolor=TARGET, edgecolor="none", zorder=0)
    ax.axhline(budget, color=INK, lw=0.75, ls="--", zorder=2)
    if label:
        x0, x1 = ax.get_xlim()
        xp = lx if lx is not None else (x1 - 0.01 * (x1 - x0) if ha == "right" else x0 + 0.01 * (x1 - x0))
        ax.text(xp, budget + 0.14, label, ha=ha, va="bottom", fontsize=5.8, color=INK,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.85), zorder=5)


def panel_title(ax, letter, text=""):
    ax.set_title(f"$\\bf{{({letter})}}$ {text}" if letter else text, pad=3.0)


def top_legend(ax, ncol, **kw):
    return ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=ncol, **kw)
