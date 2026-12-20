import csv
import sys
import numpy as np
import matplotlib.pyplot as plt

from model.codes import build_H, build_L_rep, pl_majority
from model.bp_float import decode
from model.sim import run_point, ldpc_decoder, wilson
from scripts.plotting import setup, ramp, INK2

NS = list(range(5, 22, 2))
PS = [0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3]
SEED = 2026
CSV_PATH = "results/rep_float_PL.csv"
PNG_PATH = "results/rep_float_PL.png"


# --- Sweep ---
# Sweep compares bp_float.py's decode() with ldpc's built-in min-sum as a cross check for each n in NS list
def sweep() :
    rows = []
    for n in NS :
        H = build_H(n)
        L = build_L_rep(n)
        for i, p in enumerate(PS) :
            rng = np.random.default_rng(seed=[SEED, n, i])
            decoders = {"float": lambda s: decode(H=H, s=s, p=p, max_iter=2*n),
                        "ldpc": ldpc_decoder(H=H, p=p, max_iter=2*n)}
            shots, stats = run_point(H=H, L=L, p=p, decoders=decoders, rng=rng)

            fails = stats["float"]["fails"]
            lo, hi = wilson(k=fails, N=shots)
            row = {"n": n, "p": p, "shots": shots, "fails": fails, "P_L": fails/shots, "ci_lo": lo, "ci_hi": hi,
                   "P_L_majority": pl_majority(n=n, p=p), "mean_iters": stats["float"]["iters"]/shots,
                   "ldpc_fails": stats["ldpc"]["fails"], "ldpc_disagree": stats["ldpc"]["disagree"],
                   "seed": f"{SEED}-{n}-{i}"}
            rows.append(row)
            print(f"n={n:2d} p={p:.2f}  shots={shots:7d} fails={fails:4d}  P_L={row['P_L']:.2e}  "
                  f"majority={row['P_L_majority']:.2e}  ldpc_disagree={row['ldpc_disagree']}", flush=True)

    return rows

def write_csv(rows: list) :
    with open(CSV_PATH, "w", newline="") as f :
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

# Reads a sweep back with numbers as numbers, so the plots can be redrawn without rerunning
def read_csv() :
    def num(x: str) :
        try :
            return int(x)
        except ValueError :
            try :
                return float(x)
            except ValueError :
                return x
    with open(CSV_PATH) as f :
        return [{k: num(v) for k, v in row.items()} for row in csv.DictReader(f)]


# --- Plot ---
def plot(rows: list) :
    setup()
    fig, ax = plt.subplots(figsize=(7, 5))
    p_fine = np.logspace(np.log10(PS[0]), np.log10(PS[-1]), 100)

    for n, color in zip(NS, ramp(len(NS))) :
        pts = [r for r in rows if r["n"] == n and r["fails"] > 0]
        ax.plot(p_fine, [pl_majority(n=n, p=p) for p in p_fine], color=color, linewidth=1, linestyle="--")
        x = np.array([r["p"] for r in pts])
        y = np.array([r["P_L"] for r in pts])
        yerr = [y - np.array([r["ci_lo"] for r in pts]), np.array([r["ci_hi"] for r in pts]) - y]
        ax.errorbar(x, y, yerr=yerr, color=color, marker="o", markersize=5, linestyle="none", capsize=2, label=f"n={n}")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-7, 1)
    ax.set_xticks(PS)
    ax.set_xticklabels([f"{p:g}" for p in PS])
    ax.minorticks_off()
    ax.legend(loc="upper left", ncol=3, fontsize=8)
    ax.set_xlabel("physical error rate p")
    ax.set_ylabel("logical error rate $P_L$")
    ax.set_title("Repetition codes, float min-sum BP vs. majority vote", loc="left", pad=18)
    ax.text(0, 1.01, "dots: Monte Carlo with 95% Wilson intervals   dashed: analytic majority vote   T_max = 2n",
            transform=ax.transAxes, fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(PNG_PATH, dpi=150)


if __name__ == "__main__" :
    if "--plot-only" in sys.argv :
        rows = read_csv()
    else :
        rows = sweep()
        write_csv(rows)
    plot(rows)

    measured = [r for r in rows if r["fails"] > 0]
    inside = sum(r["ci_lo"] <= r["P_L_majority"] <= r["ci_hi"] for r in measured)
    print(f"\nanalytic inside the 95% interval: {inside}/{len(measured)} points with failures")
    print(f"ldpc disagreements: {sum(r['ldpc_disagree'] for r in rows)} across all shots")
    print(f"wrote {CSV_PATH} and {PNG_PATH}")
