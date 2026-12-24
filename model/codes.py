import numpy as np
import math
import itertools
from ldpc.mod2 import nullspace, rank

# Test: should print 1's on diagonal, with another 1 to the right on each row
def build_H(n: int) :
    H = np.eye(n-1, n, dtype=int)
    for i in range(n-1) :
        H[i, i + 1] = 1
    assert all((H[i, i] == 1) and (H[i, i+1] == 1) and (H.shape == (n-1, n)) for i in range(n-1)), "Example H is not built correctly"

    return H

# Logical Z on qubit 0: For this type of H matrix, anticommutes with the logical X (all ones), so L(e + e_hat) = 1 means a logical flip
def build_L_rep(n: int) :
    L = np.zeros((1, n), dtype=int)
    L[0, 0] = 1

    return L

# Gallager (dv, dc)-regular code: band 1 has n/dc rows of dc consecutive ones, bands 2..dv are column permutations of it.
# Not the quantum code: a stand-in with the BB code's size and degrees to get an idea of how the eventual BB code
# could potentially perform compared to the repetition code example that I have been testing
def build_H_gallager(n: int, dv: int, dc: int, rng: np.random.Generator) :
    assert n % dc == 0, "n must be a multiple of dc"
    band = np.zeros((n // dc, n), dtype=int)
    for i in range(n // dc) :
        band[i, i*dc:(i+1)*dc] = 1
    H = np.vstack([band] + [band[:, rng.permutation(n)] for _ in range(dv - 1)])

    return H

# [[72,12,6]] bivariate bicycle code, Bravyi et al. 2024, Table 3: A = x^3 + y + y^2, B = y^3 + x + x^2
BB72 = {"l": 6, "m": 6, "A": [("x", 3), ("y", 1), ("y", 2)], "B": [("y", 3), ("x", 1), ("x", 2)]}

# x = S_l ⊗ I_m, y = I_l ⊗ S_m, S = cyclic shift with ones at (i, i+1 mod size); H_X = [A|B], H_Z = [B^T|A^T]
def build_H_bb(l: int, m: int, A: list, B: list) :
    x = np.kron(np.roll(np.eye(l, dtype=int), 1, axis=1), np.eye(m, dtype=int))
    y = np.kron(np.eye(l, dtype=int), np.roll(np.eye(m, dtype=int), 1, axis=1))

    def poly(terms: list) :
        P = np.zeros((l*m, l*m), dtype=int)
        for var, power in terms :
            P += np.linalg.matrix_power(x if var == "x" else y, power)
        return P % 2

    A_mat, B_mat = poly(A), poly(B)
    H_X = np.hstack([A_mat, B_mat])
    H_Z = np.hstack([B_mat.T, A_mat.T])
    assert not ((H_X @ H_Z.T) % 2).any(), "H_X and H_Z don't commute"

    return H_X, H_Z

# Logical X operators (ker H_Z mod rowspace H_X): L(e + e_hat) != 0 flags a logical flip when decoding Z errors with H_X
def build_L_css(H_X: np.ndarray, H_Z: np.ndarray) :
    k = H_X.shape[1] - rank(H_X) - rank(H_Z)
    stack = H_X.copy()
    L = []
    for v in nullspace(H_Z).toarray().astype(int) % 2 :
        candidate = np.vstack([stack, v])
        if rank(candidate) > rank(stack) :
            stack = candidate
            L.append(v)
    assert len(L) == k, f"found {len(L)} logicals, expected k = {k}"

    return np.array(L, dtype=int)

# Smallest weight <= max_w with H v = 0 and L v != 0, else None
# Meet in the middle: v = a xor b with |a|, |b| <= ceil(max_w/2) and equal syndromes
def min_logical_weight(H: np.ndarray, L: np.ndarray, max_w: int) :
    groups = {np.zeros(H.shape[0], dtype=np.uint8).tobytes(): [set()]}
    for w in range(1, (max_w + 1) // 2 + 1) :
        for cols in itertools.combinations(range(H.shape[1]), w) :
            key = (H[:, list(cols)].sum(axis=1) % 2).astype(np.uint8).tobytes()
            groups.setdefault(key, []).append(set(cols))

    best = None
    for subsets in groups.values() :
        for a, b in itertools.combinations(subsets, 2) :
            v = list(a ^ b)
            if 0 < len(v) <= max_w and (best is None or len(v) < best) and (L[:, v].sum(axis=1) % 2).any() :
                best = len(v)

    return best

# Analytic P_L of a majority-vote decoder: fails when more than half the qubits flip
def pl_majority(n: int, p: float) :
    assert n % 2 == 1, "n must be odd so majority vote has no ties"

    return sum(math.comb(n, w) * p**w * (1-p)**(n-w) for w in range((n+1)//2, n+1))
