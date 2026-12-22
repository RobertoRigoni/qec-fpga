import itertools
import numpy as np
import pytest

from model.codes import build_H, build_L_rep, pl_majority, build_H_gallager
from model.bp_float import decode
from model.bp_fixed import sat, choose_delta, quantize_prior, decode_fixed
from model.sim import ldpc_decoder, wilson, paired_gap

P = 0.05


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
