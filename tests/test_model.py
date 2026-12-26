import itertools
import os
import numpy as np
import pytest

from ldpc.mod2 import rank
from model.codes import build_H, build_L_rep, pl_majority, build_H_gallager, BB72, build_H_bb, build_L_css, min_logical_weight
from model.bp_float import decode
from model.bp_fixed import sat, choose_delta, quantize_prior, decode_fixed, decode_fixed_batch
from model.sim import sample_errors, run_point, ldpc_decoder, osd_decoder, wilson, paired_gap, stim_sampler

P = 0.05
BATCH_CHECK_SHOTS = int(os.environ.get("BATCH_CHECK_SHOTS", 100))  # BB samples per batch-vs-golden point
EXACT_Q = 40  # never saturates: |msg| < 2^(T+1) * lam_q for d_v = 3, T = 32


# --- Helpers ---
def all_errors(n: int) :
    return np.array(list(itertools.product([0, 1], repeat=n)), dtype=int)

# ML decode of a repetition code: of the two errors that fit the syndrome, pick the lighter one
def majority(e: np.ndarray) :
    n = len(e)
    return 1 - e if np.sum(e) > n // 2 else e.copy()


# --- Exhaustive agreement ---
@pytest.mark.parametrize("n", [5, 7, 9])
def test_float_matches_majority(n: int) :
    H = build_H(n)
    for e in all_errors(n) :
        s = (H @ e) % 2
        e_hat, converged, _, _ = decode(H=H, s=s, p=P, max_iter=2*n)
        assert converged, f"no convergence for e={e}"
        assert np.array_equal(e_hat, majority(e)), f"e={e}: got {e_hat}, majority {majority(e)}"

@pytest.mark.parametrize("n", [5, 7, 9])
def test_ldpc_matches_float(n: int) :
    H = build_H(n)
    decode_ldpc = ldpc_decoder(H=H, p=P, max_iter=2*n)
    for e in all_errors(n) :
        s = (H @ e) % 2
        e_float, conv_float, _, _ = decode(H=H, s=s, p=P, max_iter=2*n)
        e_ldpc, conv_ldpc, _, _ = decode_ldpc(s)
        assert conv_float == conv_ldpc, f"e={e}: convergence differs"
        assert np.array_equal(e_float, e_ldpc), f"e={e}: float {e_float}, ldpc {e_ldpc}"

# With lam_q = 1 and q = 16 nothing saturates, so the integer decoder must make the same decisions as float
@pytest.mark.parametrize("n", [5, 7, 9])
def test_fixed_matches_float_without_saturation(n: int) :
    H = build_H(n)
    q = 16
    lam_q = quantize_prior(p=P, q=q, delta=np.log((1-P)/P))
    assert lam_q == 1
    for e in all_errors(n) :
        s = (H @ e) % 2
        e_float, conv_float, it_float, _ = decode(H=H, s=s, p=P, max_iter=2*n)
        e_fixed, conv_fixed, it_fixed, _ = decode_fixed(H=H, s=s, lam_q=lam_q, q=q, max_iter=2*n)
        assert conv_float == conv_fixed and it_float == it_fixed, f"e={e}: convergence/iterations differ"
        assert np.array_equal(e_float, e_fixed), f"e={e}: float {e_float}, fixed {e_fixed}"


# --- Units ---
def test_sat() :
    assert sat(x=100, M=7) == 7
    assert sat(x=-100, M=7) == -7
    assert sat(x=-3, M=7) == -3

def test_quantize_prior() :
    assert quantize_prior(p=0.01, q=4, delta=1.25) == 4  # example numbers: ln(99)/1.25 = 3.68
    for q in range(3, 9) :
        assert quantize_prior(p=0.01, q=q, delta=choose_delta(p=0.01, q=q)) == 2**(q-2)
    assert quantize_prior(p=1e-9, q=4, delta=0.1) == 7  # saturates, never wraps

def test_logical_and_analytic() :
    L = build_L_rep(5)
    assert (L @ np.ones(5, dtype=int)) % 2 == 1  # detects the all-ones logical flip, Lr = 1
    assert pl_majority(n=3, p=0.1) == pytest.approx(3*0.1**2*0.9 + 0.1**3)

def test_statistics() :
    lo, hi = wilson(k=100, N=10_000)
    assert lo < 0.01 < hi
    diff, se = paired_gap(only_this=30, only_ref=10, N=10_000)
    assert diff == pytest.approx(0.002) and se > 0

# The BB-sized stand-in: 36x72, every column weight 3, every row weight 6, 216 edges
def test_gallager_weights() :
    H = build_H_gallager(n=72, dv=3, dc=6, rng=np.random.default_rng(seed=2026))
    assert H.shape == (36, 72)
    assert np.all(H.sum(axis=0) == 3) and np.all(H.sum(axis=1) == 6)
    assert H.sum() == 216 and set(np.unique(H)) == {0, 1}


# --- BB code ---
# [[72,12,6]]: weight-6 checks, weight-3 columns, k = 12 logicals independent of the stabilizers
def test_bb_code() :
    H_X, H_Z = build_H_bb(**BB72)
    for H in [H_X, H_Z] :
        assert H.shape == (36, 72) and H.sum() == 216
        assert np.all(H.sum(axis=0) == 3) and np.all(H.sum(axis=1) == 6)
    assert not ((H_X @ H_Z.T) % 2).any()
    assert rank(H_X) == 30 and rank(H_Z) == 30
    L = build_L_css(H_X=H_X, H_Z=H_Z)
    assert L.shape == (12, 72) and not ((L @ H_Z.T) % 2).any()
    assert rank(L) == 12 and rank(np.vstack([H_X, L])) == 42

# Exact distance on both sides (roles swapped for X errors): nothing nontrivial below weight 6
def test_bb_distance() :
    H_X, H_Z = build_H_bb(**BB72)
    assert min_logical_weight(H=H_X, L=build_L_css(H_X=H_X, H_Z=H_Z), max_w=6) == 6
    assert min_logical_weight(H=H_Z, L=build_L_css(H_X=H_Z, H_Z=H_X), max_w=6) == 6

# d = 6 means t = 2: every error of weight <= 2 must decode (min-sum with uniform priors doesn't depend on p)
def test_bb_weight2_corrected() :
    H_X, H_Z = build_H_bb(**BB72)
    L = build_L_css(H_X=H_X, H_Z=H_Z)
    decoders = {"osd": osd_decoder(H=H_X, p=P, max_iter=32), "min-sum": ldpc_decoder(H=H_X, p=P, max_iter=32)}
    errors = [()] + list(itertools.combinations(range(72), 1)) + list(itertools.combinations(range(72), 2))
    assert len(errors) == 2629
    for cols in errors :
        e = np.zeros(72, dtype=int)
        e[list(cols)] = 1
        s = (H_X @ e) % 2
        for name, dec in decoders.items() :
            e_hat, converged, _, _ = dec(s)
            assert converged, f"{name}: no convergence for error on {cols}"
            assert not ((L @ (e + e_hat)) % 2).any(), f"{name}: logical flip for error on {cols}"


# --- Batch decoder ---
# Same four outputs as the golden model, shot by shot (rep7: every syndrome, irregular VN degrees)
@pytest.mark.parametrize("code, p", [("bb", 0.03), ("bb", 0.08), ("rep7", None)])
@pytest.mark.parametrize("q, lam_q", [(3, 1), (5, 1), (8, 1), (4, 4), (5, 8)])
def test_batch_matches_decode_fixed(code: str, p: float, q: int, lam_q: int) :
    if code == "bb" :
        H = build_H_bb(**BB72)[0]
        S = (sample_errors(n=72, p=p, shots=BATCH_CHECK_SHOTS, rng=np.random.default_rng(seed=q)) @ H.T) % 2
    else :
        H = build_H(7)
        S = np.unique((all_errors(7) @ H.T) % 2, axis=0)
    E_hat, conv, iters, post = decode_fixed_batch(H=H, S=S, lam_q=lam_q, q=q, max_iter=32)
    for i, s in enumerate(S) :
        e_hat, converged, iter_num, posteriors = decode_fixed(H=H, s=s, lam_q=lam_q, q=q, max_iter=32)
        assert np.array_equal(E_hat[i], e_hat) and conv[i] == converged and iters[i] == iter_num, f"shot {i}: decisions differ"
        assert np.array_equal(post[i], posteriors), f"shot {i}: posteriors differ"

# Without saturation the prior is only a scale, so lam_q = 1 at EXACT_Q is exact min-sum
def test_exact_minsum_scale_invariance() :
    H = build_H_bb(**BB72)[0]
    S = (sample_errors(n=72, p=0.05, shots=2000, rng=np.random.default_rng(seed=1)) @ H.T) % 2
    E1, c1, i1, p1 = decode_fixed_batch(H=H, S=S, lam_q=1, q=EXACT_Q, max_iter=32)
    E2, c2, i2, p2 = decode_fixed_batch(H=H, S=S, lam_q=2, q=EXACT_Q, max_iter=32)
    assert np.array_equal(E1, E2) and np.array_equal(c1, c2) and np.array_equal(i1, i2)
    assert np.array_equal(p2, 2 * p1)

# run_point's batch path counts exactly like its scalar path on the same shots
def test_run_point_batch_path() :
    H, H_Z = build_H_bb(**BB72)
    _, stats = run_point(H=H, L=build_L_css(H_X=H, H_Z=H_Z), p=0.01, rng=np.random.default_rng(seed=3), batch=1000, max_shots=2000,
                         decoders={"scalar": lambda s: decode_fixed(H=H, s=s, lam_q=1, q=5, max_iter=32)},
                         batch_decoders={"batch": lambda S: decode_fixed_batch(H=H, S=S, lam_q=1, q=5, max_iter=32)})
    assert stats["batch"]["fails"] == stats["scalar"]["fails"] and stats["batch"]["iters"] == stats["scalar"]["iters"]
    assert stats["batch"]["disagree"] == 0 and stats["batch"]["only_this"] == 0 and stats["batch"]["only_ref"] == 0

def test_run_point_nonconv() :
    H, H_Z = build_H_bb(**BB72)
    dec = lambda S: decode_fixed_batch(H=H, S=S, lam_q=1, q=5, max_iter=1)  # T = 1: many shots stop unconverged
    shots, stats = run_point(H=H, L=build_L_css(H_X=H, H_Z=H_Z), p=0.08, decoders={}, batch_decoders={"T1": dec},
                             rng=np.random.default_rng(seed=5), batch=500, max_shots=500)
    E = sample_errors(n=H.shape[1], p=0.08, shots=500, rng=np.random.default_rng(seed=5))
    _, converged, _, _ = dec((E @ H.T) % 2)
    assert stats["T1"]["nonconv"] == int(np.sum(~converged)) > 0
    assert stats["T1"]["fails"] >= stats["T1"]["nonconv"]

def test_bb_sweep_smoke() :
    from scripts.bb_sweep import bb_code, point, QS
    H, L = bb_code()
    rows = point(H=H, L=L, p=0.03, max_iter=32, rng=np.random.default_rng(seed=7), seed="test", max_shots=2000)
    by_name = {r["decoder"]: r for r in rows}
    assert list(by_name) == ["exact"] + [f"unit_q{q}" for q in QS]
    for col in ["shots", "fails", "P_L", "gap_pct", "gap_pct_se", "disagree_vs_ref", "nonconv", "mean_iters"] :
        assert col in rows[0], f"missing column {col}"
    assert by_name["exact"]["fails"] > 0 and by_name["exact"]["gap_pct"] == 0
    assert by_name["unit_q4"]["disagree_vs_ref"] == 0 and by_name["unit_q5"]["disagree_vs_ref"] == 0


# --- Stim sampling ---
# Z_ERROR(1) on one qubit fires exactly that qubit's checks and logicals
def test_stim_wiring() :
    H, H_Z = build_H_bb(**BB72)
    L = build_L_css(H_X=H, H_Z=H_Z)
    n = H.shape[1]
    for v in range(n) :
        S, LE = stim_sampler(H=H, L=L, p=np.eye(n)[v], seed=0)(1)
        assert np.array_equal(S[0], H[:, v]) and np.array_equal(LE[0], L[:, v]), f"qubit {v} miswired"
    S, LE = stim_sampler(H=H, L=L, p=0.0, seed=0)(100)
    assert not S.any() and not LE.any(), "p = 0 must give all zeros"

# A parity over w qubits fires when an odd number flip: (1 - (1-2p)^w) / 2
def test_stim_rates() :
    H, H_Z = build_H_bb(**BB72)
    L = build_L_css(H_X=H, H_Z=H_Z)
    p, shots = 0.05, 200_000
    S, LE = stim_sampler(H=H, L=L, p=p, seed=1)(shots)
    for rows, hits in [(H, S), (L, LE)] :
        rate = (1 - (1 - 2*p)**rows.sum(axis=1)) / 2
        sigma = np.sqrt(rate*(1 - rate)/shots)
        assert np.all(np.abs(hits.mean(axis=0) - rate) < 5*sigma)

# A sampler fed by sample_errors reproduces the default path, and iter_hist adds up
def test_run_point_stim_sampler() :
    H, H_Z = build_H_bb(**BB72)
    L = build_L_css(H_X=H, H_Z=H_Z)
    dec = {"q4": lambda S: decode_fixed_batch(H=H, S=S, lam_q=1, q=4, max_iter=16)}
    rng = np.random.default_rng(seed=11)

    def sample(batch: int) :
        E = sample_errors(n=H.shape[1], p=0.03, shots=batch, rng=rng)
        return (E @ H.T) % 2, (E @ L.T) % 2

    runs = [run_point(H=H, L=L, p=0.03, decoders={}, batch_decoders=dec, rng=np.random.default_rng(seed=11),
                      batch=500, max_shots=1000, sampler=s) for s in [None, sample]]
    assert runs[0] == runs[1]
    shots, stats = runs[0]
    st = stats["q4"]
    assert sum(st["iter_hist"].values()) + st["nonconv"] == shots
    assert sum(k*c for k, c in st["iter_hist"].items()) + 16*st["nonconv"] == st["iters"]
