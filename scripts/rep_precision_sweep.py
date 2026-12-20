import csv
import sys
import numpy as np
import matplotlib.pyplot as plt

from model.codes import build_H, build_L_rep
from model.bp_float import decode
from model.bp_fixed import choose_delta, quantize_prior, decode_fixed
from model.sim import run_point, wilson, paired_gap
from scripts.plotting import setup, ramp, INK, INK2
from scripts.metrics import log_metric

NS = [5, 11, 21]
PS = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3]
QS = list(range(3, 9))
RULES = ["mid", "unit"]  # mid: lam_q = 2^(q-2) (roadmap), unit: lam_q = 1 (all headroom)
P_GAP = 0.2  # where the gap plot and the headline numbers are quoted
SEED = 2026
CSV_PATH = "results/rep_precision.csv"
PNG_PATH = "results/rep_precision.png"
GAP_PNG_PATH = "results/rep_precision_gap.png"


# --- Prior scaling ---
def prior_for(rule: str, p: float, q: int) :
    if rule == "mid" :
        delta = choose_delta(p=p, q=q)
    else :
        delta = np.log((1-p)/p)

    return quantize_prior(p=p, q=q, delta=delta)


# --- Sweep ---
# Sweep compares the following decoders bp_float.py's decode(), and the fixed point decode_fixed()
# for each mid_q3 through 8, and then unit_q3 through 8 for comparison (can be seen in results/rep_precision.png)
def sweep() :
    rows = []
    for n in NS :
        H = build_H(n)
        L = build_L_rep(n)
        for i, p in enumerate(PS) :
            rng = np.random.default_rng(seed=[SEED, n, i])
            decoders = {"float": lambda s: decode(H=H, s=s, p=p, max_iter=2*n)}
            priors = {}
            for rule in RULES :
                for q in QS :
                    lam_q = prior_for(rule=rule, p=p, q=q)
                    priors[f"{rule}_q{q}"] = (rule, q, lam_q)
                    decoders[f"{rule}_q{q}"] = lambda s, lam_q=lam_q, q=q: decode_fixed(H=H, s=s, lam_q=lam_q, q=q, max_iter=2*n)
            shots, stats = run_point(H=H, L=L, p=p, decoders=decoders, rng=rng)

            fails_ref = stats["float"]["fails"]
            for name in decoders :
                st = stats[name]
                rule, q, lam_q = priors.get(name, ("float", "", ""))
                lo, hi = wilson(k=st["fails"], N=shots)
                diff, se = paired_gap(only_this=st["only_this"], only_ref=st["only_ref"], N=shots)
                p_ref = fails_ref / shots
                rows.append({"n": n, "p": p, "decoder": name, "rule": rule, "q": q, "lam_q": lam_q,
                             "M": 2**(q-1) - 1 if q != "" else "", "shots": shots, "fails": st["fails"],
                             "P_L": st["fails"]/shots, "ci_lo": lo, "ci_hi": hi,
                             "gap_pct": 100*diff/p_ref if fails_ref else float("nan"),
                             "gap_pct_se": 100*se/p_ref if fails_ref else float("nan"),
                             "disagree_vs_float": st["disagree"], "mean_iters": st["iters"]/shots,
                             "seed": f"{SEED}-{n}-{i}"})
            print(f"n={n:2d} p={p:.2f} shots={shots:7d} float_fails={fails_ref:4d}  " +
                  " ".join(f"{name}:{stats[name]['fails']}" for name in decoders if name != "float"), flush=True)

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


# --- Plots ---
def plot_curves(rows: list) :
    setup()
    fig, axes = plt.subplots(len(RULES), len(NS), figsize=(12, 7), sharex=True, sharey=True)
    colors = ramp(len(QS))

    for r_i, rule in enumerate(RULES) :
        for n_i, n in enumerate(NS) :
            ax = axes[r_i, n_i]
            ref = [r for r in rows if r["n"] == n and r["decoder"] == "float" and r["fails"] > 0]
            ax.plot([r["p"] for r in ref], [r["P_L"] for r in ref], color=INK, linewidth=1.5,
                    linestyle="--", marker="s", markersize=4, label="float", zorder=3)
            for q, color in zip(QS, colors) :
                pts = [r for r in rows if r["n"] == n and r["decoder"] == f"{rule}_q{q}" and r["fails"] > 0]
                ax.plot([r["p"] for r in pts], [r["P_L"] for r in pts], color=color, marker="o", markersize=4, label=f"q={q}")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks(PS)
            ax.set_xticklabels([f"{p:g}" for p in PS])
            ax.xaxis.set_minor_locator(plt.NullLocator())
            ax.set_title(f"n={n}, " + ("$\\tilde\\lambda = 2^{q-2}$ (mid-range)" if rule == "mid" else "$\\tilde\\lambda = 1$"),
                         loc="left", fontsize=10)
            if r_i == len(RULES) - 1 :
                ax.set_xlabel("physical error rate p")
            if n_i == 0 :
                ax.set_ylabel("$P_L$")

    axes[0, -1].legend(loc="lower right", fontsize=8)
    fig.text(0.01, 0.005, "lines that coincide are hidden under the float curve or each other: those widths decode identically",
             fontsize=8, color=INK2)
    fig.suptitle("Fixed-point min-sum vs. float on repetition codes, by message width q", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(PNG_PATH, dpi=150)

def plot_gap(rows: list) :
    setup()
    fig, axes = plt.subplots(1, len(RULES), figsize=(11, 4), sharey=True)
    colors = ramp(len(NS))

    for r_i, rule in enumerate(RULES) :
        ax = axes[r_i]
        for n, color, marker in zip(NS, colors, ["o", "s", "^"]) :
            pts = [r for r in rows if r["n"] == n and r["p"] == P_GAP and r["rule"] == rule]
            ax.errorbar([r["q"] for r in pts], [r["gap_pct"] for r in pts], yerr=[1.96*r["gap_pct_se"] for r in pts],
                        color=color, marker=marker, markersize=6, capsize=2, label=f"n={n}")
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.set_xticks(QS)
        ax.set_xlim(QS[0] - 0.3, QS[-1] + 0.3)
        ax.set_xlabel("message width q (bits)")
        ax.set_title("$\\tilde\\lambda = 2^{q-2}$ (mid-range)" if rule == "mid" else "$\\tilde\\lambda = 1$", loc="left", fontsize=10)
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].set_ylabel("$(P_L^{(q)} - P_L^{float}) / P_L^{float}$  (%)")
    fig.suptitle(f"Precision gap at p = {P_GAP}, paired samples, 95% error bars", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(GAP_PNG_PATH, dpi=150)


if __name__ == "__main__" :
    if "--plot-only" in sys.argv :
        rows = read_csv()
    else :
        rows = sweep()
        write_csv(rows)
    plot_curves(rows)
    plot_gap(rows)

    for rule in RULES :
        for n in NS :
            pts = [r for r in rows if r["n"] == n and r["p"] == P_GAP and r["rule"] == rule]
            print(f"{rule:4s} n={n:2d} p={P_GAP}: " + "  ".join(f"q{r['q']}={r['gap_pct']:+.1f}±{1.96*r['gap_pct_se']:.1f}%" for r in pts))

    # Headline numbers go in metrics.csv only when asked
    if "--log" in sys.argv :
        for rule in RULES :
            r = [r for r in rows if r["n"] == 21 and r["p"] == P_GAP and r["decoder"] == f"{rule}_q4"][0]
            log_metric(phase="1", code="rep21", metric=f"precision_gap_q4_{rule}", value=round(r["gap_pct"], 2), unit="%",
                       command="python -m scripts.rep_precision_sweep --log",
                       notes=f"p={P_GAP} shots={r['shots']} se={r['gap_pct_se']:.2f}% lam_q={r['lam_q']} code-capacity")
    print(f"wrote {CSV_PATH}, {PNG_PATH}, {GAP_PNG_PATH}")
