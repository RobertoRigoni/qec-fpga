import numpy as np
import math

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

# Analytic P_L of a majority-vote decoder: fails when more than half the qubits flip
def pl_majority(n: int, p: float) :
    assert n % 2 == 1, "n must be odd so majority vote has no ties"

    return sum(math.comb(n, w) * p**w * (1-p)**(n-w) for w in range((n+1)//2, n+1))
