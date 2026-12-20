import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (light -> dark = small -> large)
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BLUES = ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]

def ramp(k: int) :
    assert k <= len(BLUES), "too many ordinal steps for the ramp"
    idx = [round(i * (len(BLUES)-1) / max(k-1, 1)) for i in range(k)]

    return [BLUES[i] for i in idx]

def setup() :
    plt.rcParams.update({
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2, "font.size": 10, "legend.frameon": False,
    })
