import numpy as np
import math

# --- Quantization ---
# Saturation -> stops q-bit integer wraparound
def sat(x: int, M: int) :
    return max(-M, min(M, x))

# Scale so the prior lands in middle of [-M, M] range, ex. 4 out of 7 at q=4
def choose_delta(p: float, q: int) :
    assert p > 0 and p < 0.5, "p must be in (0, 0.5) for a positive prior LLR"
    lam = np.log((1-p)/p)

    return lam / 2**(q-2)

# Uses above functions to convert lambda LLR to signed integers
def quantize_prior(p: float, q: int, delta: float) :
    assert p > 0 and p < 1, "p is not a valid probability for an LLR"
    assert q >= 2, "need at least 2 bits for a signed message"
    M = 2**(q-1) - 1
    lam = np.log((1-p)/p)

    return sat(int(round(lam/delta)), M)


# --- Node updates ---
# One check node: min1/min2/idx on magnitudes, sign = s_c xor all input signs xor own sign
# Same math as used for check-node update in bp_float.py's decode(), but put in its own function for organization purposes
def cn_update(vals: np.ndarray, s_c: int) :
    b = (vals < 0).astype(int)  # sign bits, 0 counts as positive
    S = s_c ^ (np.sum(b) % 2)
    mags = np.abs(vals)
    idx = np.argmin(mags)  # first on a tie, output is the same either way
    min1 = mags[idx]
    min2 = np.min(np.delete(mags, idx))
    outs = np.zeros(len(vals), dtype=int)
    for i in range(len(vals)) :
        mag = min2 if i == idx else min1
        outs[i] = -mag if S ^ b[i] else mag

    return outs

# One variable node: total = prior + all incoming, each output = sat(total - own incoming)
# Same math as used for variable-node update in bp_float.py's decode(), but put in its own function for organization purposes
def vn_update(lam_q: int, ins: np.ndarray, M: int) :
    total = lam_q + int(np.sum(ins))
    outs = np.array([sat(total - int(x), M) for x in ins], dtype=int)

    return outs, total


# --- Decoder ---
# Integer-only min-sum in the form the RTL computes: min1/min2/idx at checks, total-minus-own at variables
# i.e. this is the golden model to which the RTL is compared
def decode_fixed(H: np.ndarray, s: np.ndarray, lam_q: int, q: int, max_iter: int) :
    m, n = H.shape
    s = s.ravel()
    M = 2**(q-1) - 1
    assert abs(lam_q) <= M, "prior does not fit in q bits"

    N_c = [np.flatnonzero(H[c]) for c in range(m)]  # qubits in each check (rows)
    assert all(len(vs) >= 2 for vs in N_c), "check degree must be at least 2 for min1/min2"
    d_v = int(np.max(np.sum(H, axis=0)))
    acc_bits = q + math.ceil(math.log2(d_v + 1))
    acc_max = 2**(acc_bits-1) - 1  # Variable-node accumulator range before saturating back to q bits

    m_cv = np.zeros((m, n), dtype=int)
    m_vc = np.where(H == 1, lam_q, 0).astype(int)
    posteriors = np.zeros(n, dtype=int)
    e_hat = np.zeros(n, dtype=int)
    converged = False

    iter_num = 0
    while iter_num < max_iter and not converged :
        for c in range(m) :
            vs = N_c[c]
            m_cv[c, vs] = cn_update(vals=m_vc[c, vs], s_c=s[c])

        m_vc = m_vc.T # Using the transpose makes columns into rows, so it's easier to iterate through
        for v, qubit in enumerate(m_vc) :
            cs = np.flatnonzero((H.T)[v])
            m_vc[v, cs], total = vn_update(lam_q=lam_q, ins=(m_cv.T)[v, cs], M=M)
            assert abs(total) <= acc_max, "VN accumulator overflow"
            posteriors[v] = total
            e_hat[v] = 1 if total < 0 else 0
        m_vc = m_vc.T # Transpose again to view original matrix

        converged = np.array_equal((H @ e_hat) % 2, s)
        iter_num += 1

    return e_hat, converged, iter_num, posteriors


# --- Batch decoder ---
# decode_fixed's integer rules on a whole batch of syndromes (rows of S); checked bit-exact against decode_fixed
def decode_fixed_batch(H: np.ndarray, S: np.ndarray, lam_q: int, q: int, max_iter: int) :
    m, n = H.shape
    M = 2**(q-1) - 1
    assert abs(lam_q) <= M, "prior does not fit in q bits"
    assert np.all(H.sum(axis=1) >= 2), "check degree must be at least 2 for min1/min2"
    acc_max = 2**(q + math.ceil(math.log2(int(H.sum(axis=0).max()) + 1)) - 1) - 1

    # Edges in (check, variable) order; slots[c] holds check c's edges, padded with the dummy edge E
    c_e, v_e = np.nonzero(H)
    E = len(c_e)
    d_c = int(H.sum(axis=1).max())
    slots = np.full((m, d_c), E)
    for c in range(m) :
        es = np.flatnonzero(c_e == c)
        slots[c, :len(es)] = es
    pad = slots == E
    to_var = np.zeros((E, n), dtype=np.int64)  # edge -> variable, for the VN sums
    to_var[np.arange(E), v_e] = 1

    shots = S.shape[0]
    m_vc = np.full((shots, E + 1), lam_q, dtype=np.int64)
    m_cv = np.zeros((shots, E + 1), dtype=np.int64)
    E_hat = np.zeros((shots, n), dtype=int)
    posteriors = np.zeros((shots, n), dtype=np.int64)
    converged = np.zeros(shots, dtype=bool)
    iters = np.zeros(shots, dtype=int)

    active = np.arange(shots)  # shots not yet converged
    for iter_num in range(1, max_iter + 1) :
        if len(active) == 0 :
            break

        # Check nodes: padding has magnitude M+1 and sign 0, so it never wins a min or flips a sign
        vals = m_vc[active][:, slots]
        b = (vals < 0) & ~pad
        mags = np.where(pad, M + 1, np.abs(vals))
        S_c = S[active] ^ (b.sum(axis=2) % 2)
        idx = np.argmin(mags, axis=2)  # first on a tie, like cn_update
        min1 = np.take_along_axis(mags, idx[..., None], axis=2)
        np.put_along_axis(mags, idx[..., None], M + 2, axis=2)
        min2 = mags.min(axis=2, keepdims=True)
        out = np.where(np.arange(d_c) == idx[..., None], min2, min1)
        out = np.where((S_c[..., None] ^ b) == 1, -out, out)
        cv = np.zeros((len(active), E + 1), dtype=np.int64)
        cv[:, slots] = out
        m_cv[active] = cv

        # Variable nodes: total = prior + all incoming, each output = sat(total - own)
        total = lam_q + m_cv[active, :E] @ to_var
        assert np.abs(total).max() <= acc_max, "VN accumulator overflow"
        m_vc[active, :E] = np.clip(total[:, v_e] - m_cv[active, :E], -M, M)

        e_hat = (total < 0).astype(int)
        done = ~((e_hat @ H.T) % 2 != S[active]).any(axis=1)
        E_hat[active], posteriors[active], iters[active], converged[active] = e_hat, total, iter_num, done
        active = active[~done]

    return E_hat, converged, iters, posteriors
