import argparse
import csv
import numpy as np
import matplotlib.pyplot as plt

from model.codes import BB72, build_H_bb, build_L_css
from model.bp_fixed import decode_fixed_batch
from model.sim import run_point, wilson, paired_gap
from scripts.plotting import setup, ramp, INK, INK2
from scripts.metrics import log_metric

PS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08]
QS = list(range(3, 9))
P_HEAD = 0.01  # where the headline numbers are quoted
EXACT_Q = 40  # unsaturated while 2^(T+1) < M, so for T <= EXACT_Q - 3
MAX_ITER = 32
ITERS = [64, 32, 16, 8]  # first is the reference of the iteration study
ITERS_PS = [0.01, 0.03]
ITERS_QS = [4, 5]
ITERS_TOL = 5  # % of extra failures allowed vs T = 64 (upper 95% bound)
ITERS_FAILS = 1000  # finer gaps than the main sweep's 200, for the T decision
SEED = 72
CSV_PATH = "results/bb_PL.csv"
PNG_PATH = "results/bb_PL.png"
GAP_PNG_PATH = "results/bb_precision.png"
ITERS_CSV_PATH = "results/bb_iters.csv"
ITERS_PNG_PATH = "results/bb_iters.png"


# --- Code ---
# Z errors decoded with H_X; L = logical X operators
def bb_code() :
    H_X, H_Z = build_H_bb(**BB72)

    return H_X, build_L_css(H_X=H_X, H_Z=H_Z)


# --- Sweep ---
# One CSV row per decoder, gaps paired against ref
def to_rows(shots: int, stats: dict, ref: str, info: dict, p: float, seed: str) :
    rows = []
    fails_ref = stats[ref]["fails"]
    for name in info :
        st = stats[name]
        lo, hi = wilson(k=st["fails"], N=shots)
        diff, se = paired_gap(only_this=st["only_this"], only_ref=st["only_ref"], N=shots)
        p_ref = fails_ref / shots
        rows.append({"p": p, "decoder": name, **info[name], "shots": shots, "fails": st["fails"],
                     "P_L": st["fails"]/shots, "ci_lo": lo, "ci_hi": hi,
                     "gap_pct": 100*diff/p_ref if fails_ref else float("nan"),
                     "gap_pct_se": 100*se/p_ref if fails_ref else float("nan"),
                     "ref": ref, "disagree_vs_ref": st["disagree"], "nonconv": st["nonconv"],
                     "nonconv_rate": st["nonconv"]/shots, "mean_iters": st["iters"]/shots, "seed": seed})

    return rows

# exact min-sum (reference) and the lam_q = 1 widths, all on the same shots
def point(H: np.ndarray, L: np.ndarray, p: float, max_iter: int, rng: np.random.Generator, seed: str,
          max_shots: int = 1_000_000) :
    assert max_iter <= EXACT_Q - 3, "exact min-sum is only provably unsaturated for T <= EXACT_Q - 3"
    decoders = {"exact": lambda S: decode_fixed_batch(H=H, S=S, lam_q=1, q=EXACT_Q, max_iter=max_iter)}
    info = {"exact": {"q": EXACT_Q, "lam_q": 1, "max_iter": max_iter}}
    for q in QS :
        decoders[f"unit_q{q}"] = lambda S, q=q: decode_fixed_batch(H=H, S=S, lam_q=1, q=q, max_iter=max_iter)
        info[f"unit_q{q}"] = {"q": q, "lam_q": 1, "max_iter": max_iter}
    shots, stats = run_point(H=H, L=L, p=p, decoders={}, batch_decoders=decoders, rng=rng,
                             batch=min(10_000, max_shots), max_shots=max_shots)

    return to_rows(shots=shots, stats=stats, ref="exact", info=info, p=p, seed=seed)

def sweep(max_iter: int) :
    H, L = bb_code()
    rows = []
    for i, p in enumerate(PS) :
        pts = point(H=H, L=L, p=p, max_iter=max_iter, rng=np.random.default_rng(seed=[SEED, 0, i]), seed=f"{SEED}-0-{i}")
        rows += pts
        print_point(rows=pts)

    return rows

# Each width against itself at T = 64 (exact min-sum can't run unsaturated that long)
def iters_study() :
    H, L = bb_code()
    rows = []
    for i, p in enumerate(ITERS_PS) :
        for q in ITERS_QS :
            decoders = {}
            info = {}
            for T in ITERS :
                decoders[f"q{q}_T{T}"] = lambda S, T=T, q=q: decode_fixed_batch(H=H, S=S, lam_q=1, q=q, max_iter=T)
                info[f"q{q}_T{T}"] = {"q": q, "lam_q": 1, "max_iter": T}
            # same seed for every q, so both widths see the same shots
            shots, stats = run_point(H=H, L=L, p=p, decoders={}, batch_decoders=decoders, rng=np.random.default_rng(seed=[SEED, 1, i]),
                                     target_fails=ITERS_FAILS)
            pts = to_rows(shots=shots, stats=stats, ref=f"q{q}_T{ITERS[0]}", info=info, p=p, seed=f"{SEED}-1-{i}")
            rows += pts
            print_point(rows=pts)

    return rows

def print_point(rows: list) :
    r0 = rows[0]
    print(f"p={r0['p']:.3f} shots={r0['shots']:7d} {r0['decoder']}: P_L={r0['P_L']:.3e} nonconv={100*r0['nonconv_rate']:.1f}% iters={r0['mean_iters']:.2f}  " +
          "  ".join(f"{r['decoder']}:{r['gap_pct']:+.1f}±{1.96*r['gap_pct_se']:.1f}% d={r['disagree_vs_ref']}" for r in rows[1:]), flush=True)

# Smallest T whose extra failures vs T = 64 stay under ITERS_TOL at every p
def smallest_T(rows: list, q: int) :
    for T in sorted(ITERS) :
        pts = [r for r in rows if r["q"] == q and r["max_iter"] == T]
        if all(r["gap_pct"] + 1.96*r["gap_pct_se"] <= ITERS_TOL for r in pts) :
            return T

    return None


# --- CSV ---
def write_csv(rows: list, path: str) :
    with open(path, "w", newline="") as f :
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def read_csv(path: str) :
    def num(x: str) :
        try :
            return int(x)
        except ValueError :
            try :
                return float(x)
            except ValueError :
                return x
    with open(path) as f :
        return [{k: num(v) for k, v in row.items()} for row in csv.DictReader(f)]


# --- Plots ---
def plot_pl(rows: list) :
    setup()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))

    for q, color in zip(QS, ramp(len(QS))) :
        pts = [r for r in rows if r["decoder"] == f"unit_q{q}" and r["fails"] > 0]
        ax.plot([r["p"] for r in pts], [r["P_L"] for r in pts], color=color, marker="o", markersize=4, label=f"q={q}")
    ref = [r for r in rows if r["decoder"] == "exact" and r["fails"] > 0]
    ax.errorbar([r["p"] for r in ref], [r["P_L"] for r in ref],
                yerr=[[r["P_L"] - r["ci_lo"] for r in ref], [r["ci_hi"] - r["P_L"] for r in ref]],
                color=INK, linewidth=1.5, linestyle="--", marker="s", markersize=4, capsize=2, label="exact min-sum", zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(PS)
    ax.set_xticklabels([f"{p:g}" for p in PS])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("physical error rate p (Z errors, code capacity)")
    ax.set_ylabel("$P_L$")
    ax.legend(loc="lower right", fontsize=8)
    fig.text(0.01, 0.005, "widths that decode like exact min-sum are hidden under its curve", fontsize=8, color=INK2)
    fig.suptitle(f"[[72,12,6]] BB code, min-sum with $\\tilde\\lambda = 1$, T = {rows[0]['max_iter']}", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(PNG_PATH, dpi=150)

def plot_gap(rows: list) :
    setup()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    offsets = np.linspace(-0.25, 0.25, len(PS))  # dodge, so the bars don't overlap

    for p, color, dx in zip(PS, ramp(len(PS)), offsets) :
        pts = [r for r in rows if r["p"] == p and r["decoder"].startswith("unit_q")]
        ax.errorbar([r["q"] + dx for r in pts], [r["gap_pct"] for r in pts], yerr=[1.96*r["gap_pct_se"] for r in pts],
                    color=color, marker="o", markersize=4, linewidth=1, capsize=2, label=f"p={p:g}")
    ax.axhline(0, color=INK2, linewidth=0.8)
    span = max([1] + [abs(r["gap_pct"]) + 1.96*r["gap_pct_se"] for r in rows if r["decoder"].startswith("unit_q")])
    ax.set_ylim(-1.1*span, 1.1*span)  # at least ±1%, so a flat result reads as flat
    ax.set_xticks(QS)
    ax.set_xlabel("message width q (bits)")
    ax.set_ylabel("$(P_L^{(q)} - P_L^{exact}) / P_L^{exact}$  (%)")
    ax.legend(loc="upper right", fontsize=8)
    fig.suptitle("Precision gap vs exact min-sum, paired samples, 95% error bars", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(GAP_PNG_PATH, dpi=150)

def plot_iters(rows: list) :
    setup()
    fig, axes = plt.subplots(1, len(ITERS_PS), figsize=(10, 4))

    for ax, p in zip(axes, ITERS_PS) :
        for q, color, marker in zip(ITERS_QS, ramp(len(ITERS_QS)), ["o", "s"]) :
            pts = sorted([r for r in rows if r["p"] == p and r["q"] == q], key=lambda r: r["max_iter"])
            ax.errorbar([r["max_iter"] for r in pts], [r["gap_pct"] for r in pts], yerr=[1.96*r["gap_pct_se"] for r in pts],
                        color=color, marker=marker, markersize=5, capsize=2, label=f"q={q}")
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.axhline(ITERS_TOL, color=INK2, linewidth=0.8, linestyle=":")
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(ITERS))
        ax.set_xticklabels([str(T) for T in sorted(ITERS)])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xlabel("iteration cap T")
        ax.set_title(f"p = {p:g}", loc="left", fontsize=10)
    axes[0].set_ylabel(f"extra failures vs T = {ITERS[0]}  (%)")
    axes[0].legend(loc="center right", fontsize=8)
    fig.text(0.01, 0.005, f"paired samples, 95% error bars; dotted line = {ITERS_TOL}% tolerance; q=4 is hidden under q=5 where they match",
             fontsize=8, color=INK2)
    fig.suptitle("[[72,12,6]] BB code, cost of a lower iteration cap", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(ITERS_PNG_PATH, dpi=150)


# --- Headline metrics ---
def log_headline(rows: list, q: int, max_iter: int) :
    assert all(r["max_iter"] == max_iter for r in rows), "bb_PL.csv was swept at a different T"
    command = f"python -m scripts.bb_sweep --max-iter {max_iter}"
    head = {r["decoder"]: r for r in rows if r["p"] == P_HEAD}
    r_q = head[f"unit_q{q}"]
    shots_all = sum(r["shots"] for r in rows if r["decoder"] == "exact")
    disagree_all = sum(r["disagree_vs_ref"] for r in rows if r["decoder"] == f"unit_q{q}")

    log_metric(phase="5", code="bb72", metric="msg_width_q", value=q, unit="bits", command=command,
               notes=f"lam_q=1; chosen from the gap vs exact min-sum (q={EXACT_Q}), code-capacity Z errors")
    iters_note = ""
    try :
        it = read_csv(path=ITERS_CSV_PATH)
        iters_note = "; ".join(f"p={r['p']:g} gap vs T={ITERS[0]} {r['gap_pct']:+.1f}±{1.96*r['gap_pct_se']:.1f}%"
                               for r in it if r["q"] == q and r["max_iter"] == max_iter)
    except FileNotFoundError :
        pass
    log_metric(phase="5", code="bb72", metric="max_iter", value=max_iter, unit="iterations",
               command="python -m scripts.bb_sweep --study iters", notes=f"q={q} {iters_note}".strip())
    for qq in [q, q - 1] :
        r = head.get(f"unit_q{qq}")
        if r :
            log_metric(phase="5", code="bb72", metric=f"precision_gap_q{qq}", value=round(r["gap_pct"], 2), unit="%", command=command,
                       notes=f"p={P_HEAD} shots={r['shots']} se={r['gap_pct_se']:.2f}% vs exact min-sum, lam_q=1, T={max_iter}")
    log_metric(phase="5", code="bb72", metric=f"disagree_q{q}", value=disagree_all, unit="shots", command=command,
               notes=f"decisions differing from exact min-sum over {shots_all} shots, p={PS[0]:g}..{PS[-1]:g}")
    for name in ["exact", f"unit_q{q}"] :
        r = head[name]
        log_metric(phase="5", code="bb72", metric=f"P_L_{name}", value=f"{r['P_L']:.3e}", unit="", command=command,
                   notes=f"p={P_HEAD} fails={r['fails']} shots={r['shots']} 95% CI [{r['ci_lo']:.3e}, {r['ci_hi']:.3e}] T={max_iter}")
    log_metric(phase="5", code="bb72", metric=f"mean_iters_q{q}", value=round(r_q["mean_iters"], 3), unit="iterations", command=command,
               notes=f"p={P_HEAD} shots={r_q['shots']}; non-converged shots count as T={max_iter}; cycles = 2 x iterations")
    log_metric(phase="5", code="bb72", metric=f"nonconv_q{q}", value=round(100*r_q["nonconv_rate"], 3), unit="%", command=command,
               notes=f"p={P_HEAD} nonconv={r_q['nonconv']} shots={r_q['shots']} T={max_iter}")


if __name__ == "__main__" :
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-iter", type=int, default=MAX_ITER)
    parser.add_argument("--study", choices=["iters"])
    parser.add_argument("--smoke", action="store_true")  # one point, prints only
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--log", action="store_true")
    parser.add_argument("--q", type=int)  # chosen width, for --log
    args = parser.parse_args()

    if args.smoke :
        H, L = bb_code()
        print_point(rows=point(H=H, L=L, p=0.03, max_iter=args.max_iter, rng=np.random.default_rng(seed=[SEED, 0, 3]),
                               seed="smoke", max_shots=2000))
    elif args.study == "iters" :
        rows = read_csv(path=ITERS_CSV_PATH) if args.plot_only else iters_study()
        if not args.plot_only :
            write_csv(rows=rows, path=ITERS_CSV_PATH)
        plot_iters(rows=rows)
        for q in ITERS_QS :
            print(f"q={q}: smallest T within {ITERS_TOL}% of T={ITERS[0]} at p={ITERS_PS}: {smallest_T(rows=rows, q=q)}")
        print(f"wrote {ITERS_CSV_PATH}, {ITERS_PNG_PATH}")
    else :
        rows = read_csv(path=CSV_PATH) if args.plot_only else sweep(max_iter=args.max_iter)
        if not args.plot_only :
            write_csv(rows=rows, path=CSV_PATH)
        plot_pl(rows=rows)
        plot_gap(rows=rows)
        if args.log :
            assert args.q in QS, "--log needs --q, one of the swept widths"
            log_headline(rows=rows, q=args.q, max_iter=args.max_iter)
        print(f"wrote {CSV_PATH}, {PNG_PATH}, {GAP_PNG_PATH}")
