import argparse
import numpy as np
import stim

from model.bp_fixed import decode_fixed_batch
from model.sim import run_point, stim_sampler
from scripts.bb_sweep import bb_code, to_rows, write_csv, read_csv, PS, EXACT_Q, P_KEY, SEED
from scripts.metrics import log_metric

Q = 4  # the RTL's width i.e. number of bits used to encode BP messages; (move across on min-sum BP tanner graph edges)
MAX_ITER = 16
SHOTS = 1_000_000  # per p
BATCH = 10_000
CSV_PATH = "results/bb_stim.csv"
ITERS_CSV_PATH = "results/bb_stim_iters.csv"
COMMAND = "python -m scripts.bb_stim"


# --- Run ---
# unit_qQ vs exact min-sum on the same Stim shots; also the q = Q iteration histogram
def point(H: np.ndarray, L: np.ndarray, p: float, seed: int, shots: int) :
    name = f"unit_q{Q}"
    decoders = {"exact": lambda S: decode_fixed_batch(H=H, S=S, lam_q=1, q=EXACT_Q, max_iter=MAX_ITER),
                name: lambda S: decode_fixed_batch(H=H, S=S, lam_q=1, q=Q, max_iter=MAX_ITER)}
    info = {"exact": {"q": EXACT_Q, "lam_q": 1, "max_iter": MAX_ITER}, name: {"q": Q, "lam_q": 1, "max_iter": MAX_ITER}}

    sample = stim_sampler(H=H, L=L, p=p, seed=seed)
    weights = 1 << np.arange(H.shape[0], dtype=np.int64)
    packed = []  # syndromes as integers, to count the distinct ones

    def sample_and_keep(batch: int) :
        S, LE = sample(batch)
        packed.append(S @ weights)
        return S, LE

    n_shots, stats = run_point(H=H, L=L, p=p, decoders={}, batch_decoders=decoders, rng=None, batch=min(BATCH, shots),
                               target_fails=shots + 1, max_shots=shots, sampler=sample_and_keep)
    rows = to_rows(shots=n_shots, stats=stats, ref="exact", info=info, p=p, seed=str(seed))
    distinct = len(np.unique(np.concatenate(packed)))
    for r in rows :
        r["distinct_syndromes"] = distinct
        r["sampler"] = f"stim {stim.__version__}"

    st = stats[name]
    assert set(st["iter_hist"]) <= set(range(1, MAX_ITER + 1)), "iteration count out of range"
    hist = {"p": p, "decoder": name, "q": Q, "max_iter": MAX_ITER, "shots": n_shots,
            **{f"it_{k}": st["iter_hist"].get(k, 0) for k in range(1, MAX_ITER + 1)}, "nonconv": st["nonconv"], "seed": seed}

    return rows, hist

def run() :
    H, L = bb_code()
    rows, hists = [], []
    for i, p in enumerate(PS) :
        pts, hist = point(H=H, L=L, p=p, seed=SEED*100 + i, shots=SHOTS)
        rows += pts
        hists.append(hist)
        print_point(rows=pts)
        # written after every p, so a crash keeps the finished points
        write_csv(rows=rows, path=CSV_PATH)
        write_csv(rows=hists, path=ITERS_CSV_PATH)

    return rows

def print_point(rows: list) :
    ref, r = rows
    print(f"p={ref['p']:.3f} shots={ref['shots']} distinct={ref['distinct_syndromes']}  exact: P_L={ref['P_L']:.3e} ({ref['fails']} fails)  "
          f"{r['decoder']}: P_L={r['P_L']:.3e} disagree={r['disagree_vs_ref']} gap={r['gap_pct']:+.2f}±{1.96*r['gap_pct_se']:.2f}%", flush=True)


# --- Key metrics ---
def key_metrics(rows: list) :
    assert all(r["max_iter"] == MAX_ITER for r in rows), "bb_stim.csv was run at a different T"
    mine = [r for r in rows if r["decoder"] == f"unit_q{Q}"]
    shots_all = sum(r["shots"] for r in mine)
    per_p = "; ".join(f"p={r['p']:g} {r['disagree_vs_ref']}/{r['shots']} (distinct {r['distinct_syndromes']})" for r in mine)
    gaps = "; ".join(f"p={r['p']:g} {r['gap_pct']:+.3f}±{1.96*r['gap_pct_se']:.3f}%" for r in mine)
    r = next(r for r in mine if r["p"] == P_KEY)

    return [{"metric": f"stim_disagree_q{Q}", "value": sum(r["disagree_vs_ref"] for r in mine), "unit": "shots",
             "notes": f"decisions differing from exact min-sum (q={EXACT_Q}) over {shots_all} Stim shots, "
                      f"lam_q=1, T={MAX_ITER}, code-capacity Z errors; {per_p}; {mine[0]['sampler']}"},
            {"metric": f"stim_precision_gap_q{Q}", "value": round(r["gap_pct"], 3), "unit": "%",
             "notes": f"p={P_KEY} shots={r['shots']} se={r['gap_pct_se']:.3f}% vs exact min-sum, paired, T={MAX_ITER}"},
            {"metric": f"stim_P_L_q{Q}", "value": f"{r['P_L']:.3e}", "unit": "",
             "notes": f"p={P_KEY} fails={r['fails']} shots={r['shots']} 95% CI [{r['ci_lo']:.3e}, {r['ci_hi']:.3e}] T={MAX_ITER}"},
            # largest |gap| over every p, so a claim across the whole range is logged too
            {"metric": f"stim_precision_gap_q{Q}_all_p", "value": round(max(abs(r["gap_pct"]) for r in mine), 3), "unit": "%",
             "notes": f"max |gap| vs exact min-sum over {shots_all} Stim shots, paired, lam_q=1, T={MAX_ITER}, "
                      f"code-capacity Z errors; {gaps} (95%); {mine[0]['sampler']}"}]

# only: metric names to log (None = all), so one new row can be added without repeating the others
def log_key_metrics(rows: list, only: list = None) :
    metrics = key_metrics(rows=rows)
    assert only is None or set(only) <= {m["metric"] for m in metrics}, "unknown metric name"
    for m in metrics :
        if only is None or m["metric"] in only :
            log_metric(phase="5", code="bb72", command=COMMAND, **m)


if __name__ == "__main__" :
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")  # one point, prints only
    parser.add_argument("--log", action="store_true")  # log from the existing CSV, no rerun
    parser.add_argument("--metric", action="append")  # with --log: only these metrics (repeatable)
    args = parser.parse_args()

    if args.smoke :
        H, L = bb_code()
        rows, _ = point(H=H, L=L, p=0.03, seed=SEED*100 + 3, shots=20_000)
        print_point(rows=rows)
    elif args.log :
        log_key_metrics(rows=read_csv(path=CSV_PATH), only=args.metric)
    else :
        run()
        print(f"wrote {CSV_PATH}, {ITERS_CSV_PATH}")
