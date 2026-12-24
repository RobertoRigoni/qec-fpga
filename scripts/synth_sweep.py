import argparse
import csv
import math
import os
import shutil
import subprocess
import matplotlib.pyplot as plt

from scripts.gen_tanner_pkg import write_code_pkg, code_H
from scripts.plotting import setup, ramp, INK, INK2
from scripts.metrics import log_metric, commit_hash

PART = "xc7a100tcsg324-1"
T0 = 4.0  # ns, first run of every Fmax search
STEP = 0.1  # ns, period resolution
MAX_RUNS = 8
THREADS = 2  # Vivado general.maxThreads, kept low for the 6 GB WSL cap
SCALING_Q = [3, 4, 5, 6, 8]
SCALING_N = [5, 11, 21, 41]
GALLAGER_SEED = 2026  # same default as gen_tanner_pkg --code gallager
HEADLINE = "rep_n21_q5"
BB_MAX_ITER = 16  # T_max from Part D
TCL = os.path.abspath("scripts/synth.tcl")
BLOCKS = [os.path.abspath(f"rtl/{f}.vhd") for f in ["bp_pkg", "sat_unit", "min_finder", "cn_unit", "vn_unit"]]
TOPS = [os.path.abspath(f"rtl/{f}.vhd") for f in ["decoder_top", "decoder_wrap"]]
BUILD = "build/synth"
RUNS_CSV = "results/synth_runs.csv"
SUMMARY_CSV = "results/synth_summary.csv"
PNG_PATH = "results/synth_scaling.png"


# --- Configs ---
def config(code: str, n: int, q: int, max_iter: int = None) :
    return {"config": f"{code}_n{n}_q{q}", "code": code, "n": n, "q": q, "max_iter": max_iter or 2*n}

CONFIG_SETS = {
    "headline": [config(code="rep", n=21, q=5)],
    "scaling": [config(code="rep", n=21, q=q) for q in SCALING_Q] + [config(code="rep", n=n, q=5) for n in SCALING_N],
    "preview": [config(code="gallager", n=72, q=q) for q in [4, 5]],
    "bb": [config(code="bb", n=72, q=q, max_iter=BB_MAX_ITER) for q in [4, 5]],
}
# The config of a set that goes in metrics.csv, with its phase and code; the others are context only
LOG_SETS = {"headline": (HEADLINE, "3", "rep_n21"), "bb": ("bb_n72_q4", "5", "bb72")}

def parity_check(cfg: dict) :
    return code_H(code=cfg["code"], n=cfg["n"], seed=GALLAGER_SEED)


# --- Report parsing ---
def num(x: str) :
    try :
        return int(x)
    except ValueError :
        try :
            return float(x)
        except ValueError :
            return x

# The |-separated table lines of a Vivado report, as lists of stripped cells
def table_rows(path: str) :
    with open(path) as f :
        return [[c.strip() for c in line.strip().strip("|").split("|")] for line in f if line.startswith("|")]

def parse_summary(path: str) :
    with open(path) as f :
        return {k: num(v) for k, v in (line.rstrip("\n").split("=", 1) for line in f if "=" in line)}

def parse_util(path: str) :
    util = {}
    for cells in table_rows(path) :
        site = cells[0].rstrip("*").strip()
        for key, name in [("lut", "Slice LUTs"), ("ff", "Slice Registers"), ("bram", "Block RAM Tile"), ("dsp", "DSPs")] :
            if site == name and key not in util :
                util[key] = num(cells[1])
                util[key + "_avail"] = num(cells[4])
    assert len(util) == 8, f"{path}: missing utilization rows, got {util}"

    return util

# Decoder-only numbers: the u_dec row, without the wrapper's input registers
def parse_hier(path: str) :
    rows = table_rows(path)
    header = [r for r in rows if r[0] == "Instance"]
    dec = [r for r in rows if r[0] == "u_dec"]
    assert len(header) == 1 and len(dec) == 1, f"{path}: no Instance header or u_dec row"
    d = dict(zip(header[0], dec[0]))

    return {"dec_lut": num(d["Total LUTs"]), "dec_ff": num(d["FFs"]),
            "dec_bram": num(d["RAMB36"]) + num(d["RAMB18"]) / 2, "dec_dsp": num(d["DSP Blocks"])}


# --- One Vivado run ---
def run_dir(cfg: dict, part: str, period: float) :
    return os.path.abspath(os.path.join(BUILD, part, cfg["config"], f"{period:.1f}"))

def vivado_run(cfg: dict, part: str, period: float, vivado: str, threads: int) :
    out_dir = run_dir(cfg=cfg, part=part, period=period)
    cfg_dir = os.path.dirname(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    summary = os.path.join(out_dir, "summary.txt")
    if os.path.exists(summary) :
        os.remove(summary)

    srcs = BLOCKS + [os.path.join(cfg_dir, "code_pkg.vhd")] + TOPS
    cmd = [vivado, "-mode", "batch", "-nojournal", "-log", "vivado.log", "-source", TCL,
           "-tclargs", part, f"{period:.1f}", str(cfg["q"]), str(cfg["max_iter"]), str(threads), out_dir] + srcs
    with open(os.path.join(out_dir, "stdout.txt"), "w") as f :
        proc = subprocess.run(cmd, cwd=out_dir, stdout=f, stderr=subprocess.STDOUT)
    assert proc.returncode == 0 and os.path.exists(summary), f"Vivado failed, see {out_dir}/vivado.log"

    s = parse_summary(summary)
    met = s["wns_ns"] >= 0 and s["whs_ns"] >= 0 and s["wpws_ns"] >= 0
    row = {**cfg, "part": part, "period_ns": period, "met": int(met)}
    row.update({k: v for k, v in s.items() if k not in row})
    row.update(parse_util(os.path.join(out_dir, "utilization.rpt")))
    row.update(parse_hier(os.path.join(out_dir, "utilization_hier.rpt")))
    print(f"{cfg['config']:18s} T={period:.1f} ns  WNS={s['wns_ns']:+.3f} WHS={s['whs_ns']:+.3f} WPWS={s['wpws_ns']:+.3f}  " +
          f"{'met   ' if met else 'FAILED'}  dec LUT={row['dec_lut']} FF={row['dec_ff']}  levels={s['crit_levels']}  " +
          f"({s['runtime_s']} s)", flush=True)

    return row


# --- Fmax search ---
# Estimate from one run at T0, then search until a period meets timing and the next tighter one doesn't.
# Fmax comes from that confirmed run, not the estimate: placement is heuristic, so slack isn't exactly monotone in T
def ceil_step(T: float) :
    return math.ceil(round(T * 10, 6)) / 10

def bracket(runs: dict) :
    for T in sorted(runs) :
        tighter = round(T - STEP, 1)
        if runs[T]["met"] and tighter in runs and not runs[tighter]["met"] :
            return T
    return None

# Keeps post_route.dcp only for the confirmed run and its failing neighbour, the two worth opening in the GUI
def keep_useful_checkpoints(cfg: dict, part: str, periods: list, T_clk_met: float) :
    keep = {T_clk_met, round(T_clk_met - STEP, 1)}
    for T in periods :
        dcp = os.path.join(run_dir(cfg=cfg, part=part, period=T), "post_route.dcp")
        if T not in keep and os.path.exists(dcp) :
            os.remove(dcp)

def fmax_search(cfg: dict, part: str, vivado: str, threads: int, keep_all: bool) :
    runs = {}
    def at(T: float) :
        T = round(T, 1)
        if T not in runs :
            runs[T] = vivado_run(cfg=cfg, part=part, period=T, vivado=vivado, threads=threads)
        return runs[T]

    r = at(T0)
    T = ceil_step(T0 - r["wns_ns"])
    while len(runs) < MAX_RUNS and bracket(runs) is None :
        r = at(T)
        # a fail re-estimates from its own slack (the critical path can lengthen as T relaxes), a pass steps down
        T = round(T - STEP, 1) if r["met"] else max(round(T + STEP, 1), ceil_step(T - r["wns_ns"]))

    T_clk_met = bracket(runs)
    bracketed = T_clk_met is not None
    if not bracketed :
        met = [T for T in runs if runs[T]["met"]]
        if not met :
            print(f"{cfg['config']}: no run met timing in {MAX_RUNS} runs, no summary row", flush=True)
            return [runs[T] for T in sorted(runs)], None
        T_clk_met = min(met)
    best = runs[T_clk_met]
    if not keep_all :
        keep_useful_checkpoints(cfg=cfg, part=part, periods=list(runs), T_clk_met=T_clk_met)

    summary = {"config": cfg["config"], "code": cfg["code"], "n": cfg["n"], "q": cfg["q"], "part": part,
               "period_ns": T_clk_met, "fmax_mhz": round(1000 / T_clk_met, 1), "t_iter_ns": round(2 * T_clk_met, 1),
               "bracketed": int(bracketed), "runs": len(runs),
               "dec_lut": best["dec_lut"], "dec_lut_pct": round(100 * best["dec_lut"] / best["lut_avail"], 2),
               "dec_ff": best["dec_ff"], "dec_ff_pct": round(100 * best["dec_ff"] / best["ff_avail"], 2),
               "dec_bram": best["dec_bram"], "dec_dsp": best["dec_dsp"],
               "crit_levels": best["crit_levels"], "crit_logic_ns": best["crit_logic_ns"], "crit_net_ns": best["crit_net_ns"],
               "crit_start": best["crit_start"], "crit_end": best["crit_end"]}

    return [runs[T] for T in sorted(runs)], summary


# --- CSVs ---
def read_csv(path: str) :
    with open(path) as f :
        return [{k: num(v) for k, v in row.items()} for row in csv.DictReader(f)]

# Replaces the rows of the same (part, config, commit) and keeps the rest, so a partial rerun doesn't wipe the others
# and a rerun at a new commit sits next to the old rows instead of replacing them
def write_merged(path: str, rows: list) :
    new = {(r["part"], r["config"], r["commit"]) for r in rows}
    old = [r for r in read_csv(path) if (r["part"], r["config"], r["commit"]) not in new] if os.path.exists(path) else []
    with open(path, "w", newline="") as f :
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(old + rows)

# New rows are always written last, so the last row of each (part, config) is the newest commit's
def latest(rows: list) :
    return list({(r["part"], r["config"]): r for r in rows}.values())


# --- Plot ---
def plot(rows: list, part: str) :
    rows = [r for r in rows if r["part"] == part and r["code"] == "rep"]
    by_q = sorted([r for r in rows if r["n"] == 21], key=lambda r: r["q"])
    by_n = sorted([r for r in rows if r["q"] == 5], key=lambda r: r["n"])
    if len(by_q) < 2 or len(by_n) < 2 :
        print("not enough scaling configs to plot, skipped")
        return

    setup()
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex="col")
    lut_color, ff_color = ramp(2)
    for col, (pts, x, label) in enumerate([(by_q, "q", "message width q (bits), n = 21"), (by_n, "n", "code length n, q = 5")]) :
        xs = [r[x] for r in pts]
        ax = axes[0, col]
        ax.plot(xs, [r["dec_lut"] for r in pts], color=lut_color, marker="o", label="LUTs")
        ax.plot(xs, [r["dec_ff"] for r in pts], color=ff_color, marker="s", label="FFs")
        ax.set_ylim(bottom=0)
        ax = axes[1, col]
        ax.plot(xs, [r["fmax_mhz"] for r in pts], color=INK, marker="o")
        ax.set_ylim(bottom=0)
        ax.set_xticks(xs)
        ax.set_xlabel(label)
    axes[0, 0].set_ylabel("decoder resources")
    axes[1, 0].set_ylabel("Fmax (MHz)")
    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.text(0.01, 0.005, "decoder_top only (u_dec), out-of-context post-route, default directives, 0.1 ns period steps",
             fontsize=8, color=INK2)
    fig.suptitle(f"Repetition-code min-sum decoder on {part}", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(PNG_PATH, dpi=150)
    print(f"wrote {PNG_PATH}")


if __name__ == "__main__" :
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", default=PART)
    parser.add_argument("--configs", nargs="+", choices=list(CONFIG_SETS) + ["all"], default=["headline"])
    parser.add_argument("--period", type=float)  # one run at this period, no search, nothing written to results/
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--log", action="store_true")
    parser.add_argument("--skip-done", action="store_true")  # skip configs already in the summary CSV for this part and commit
    parser.add_argument("--threads", type=int, default=THREADS)
    parser.add_argument("--checkpoints", choices=["keep2", "all"], default="keep2")  # keep2: T_clk_met and its failing neighbour
    args = parser.parse_args()
    assert 1 <= args.threads <= 8, "Vivado general.maxThreads must be 1..8"

    sets = list(CONFIG_SETS) if "all" in args.configs else args.configs
    cfgs = list({c["config"]: c for s in sets for c in CONFIG_SETS[s]}.values())
    # read before the sweep writes anything; results/ is its own output, so it doesn't make the code dirty
    commit = commit_hash(ignore=["results"])
    if args.skip_done and os.path.exists(SUMMARY_CSV) :
        done = {r["config"] for r in read_csv(SUMMARY_CSV) if r["part"] == args.part and r["commit"] == commit}
        cfgs = [c for c in cfgs if c["config"] not in done]

    if not args.plot_only :
        vivado = os.environ.get("VIVADO") or shutil.which("vivado")
        assert vivado, "vivado not found: source ~/Xilinx/2025.2/Vivado/settings64.sh first, or set $VIVADO"
        all_runs, summaries = [], []
        for cfg in cfgs :
            cfg_dir = os.path.join(BUILD, args.part, cfg["config"])
            write_code_pkg(H=parity_check(cfg), path=os.path.join(cfg_dir, "code_pkg.vhd"), name=f"{cfg['code']} n={cfg['n']}")
            if args.period is not None :
                vivado_run(cfg=cfg, part=args.part, period=args.period, vivado=vivado, threads=args.threads)
                continue
            runs, summary = fmax_search(cfg=cfg, part=args.part, vivado=vivado, threads=args.threads,
                                        keep_all=args.checkpoints == "all")
            all_runs += [{**r, "commit": commit} for r in runs]
            write_merged(path=RUNS_CSV, rows=all_runs)
            if summary is None :
                continue
            summaries.append({**summary, "commit": commit})
            write_merged(path=SUMMARY_CSV, rows=summaries)
            print(f"{cfg['config']}: Fmax = {summary['fmax_mhz']} MHz (T = {summary['period_ns']} ns" +
                  f"{'' if summary['bracketed'] else ', NOT bracketed'}), t_iter = {summary['t_iter_ns']} ns, " +
                  f"LUT {summary['dec_lut']} ({summary['dec_lut_pct']}%), FF {summary['dec_ff']} ({summary['dec_ff_pct']}%)", flush=True)

    if args.period is None and os.path.exists(SUMMARY_CSV) :
        plot(rows=latest(read_csv(SUMMARY_CSV)), part=args.part)

    if args.log :
        cfg_by_name = {c["config"]: c for cs in CONFIG_SETS.values() for c in cs}
        for s in [s for s in sets if s in LOG_SETS] :
            name, phase, code = LOG_SETS[s]
            r = [r for r in latest(read_csv(SUMMARY_CSV)) if r["config"] == name and r["part"] == args.part]
            assert r, f"no {name} row for {args.part} in {SUMMARY_CSV}"
            r = r[0]
            notes = (f"q={r['q']}, MAX_ITER={cfg_by_name[name]['max_iter']}, {args.part}, OOC post-route, decoder_top only, " +
                     f"T_clk_met={r['period_ns']} ns in 0.1 ns steps, RTL at {r['commit']}")
            command = f"python -m scripts.synth_sweep --part {args.part} --configs {s}"
            for metric, value, unit in [("fmax", r["fmax_mhz"], "MHz"), ("t_iter", r["t_iter_ns"], "ns"),
                                        ("lut", r["dec_lut"], "LUT"), ("lut_pct", r["dec_lut_pct"], "%"),
                                        ("ff", r["dec_ff"], "FF"), ("ff_pct", r["dec_ff_pct"], "%"),
                                        ("bram", r["dec_bram"], "tile"), ("dsp", r["dec_dsp"], "DSP")] :
                log_metric(phase=phase, code=code, metric=metric, value=value, unit=unit, command=command, notes=notes)
            print(f"logged {name} to results/metrics.csv")
