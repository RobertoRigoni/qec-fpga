import itertools
import os
import numpy as np


# p values of the random decoder vectors, per code
DECODER_PS = {"rep": [0.05, 0.15, 0.3], "bb": [0.01, 0.03, 0.05, 0.08]}
DECODER_SEED = 2026

# --- Generics from the runner ---
# test_rtl.py passes each generic as an environment variable too, since cocotb can't read VHDL generics
def generic(name: str) :
    return int(os.environ[name])


# --- Packed std_logic_vector helpers ---
# Element i of a packed vector sits at bits (i+1)*w-1 downto i*w
def pack(vals: list, w: int) :
    word = 0
    for i, x in enumerate(vals) :
        word |= (int(x) & (2**w - 1)) << (i*w)
    return word

def unpack_signed(word: int, k: int, w: int) :
    vals = []
    for i in range(k) :
        x = (word >> (i*w)) & (2**w - 1)
        vals.append(x - 2**w if x >= 2**(w-1) else x)
    return vals

def unpack_unsigned(word: int, k: int, w: int) :
    return [(word >> (i*w)) & (2**w - 1) for i in range(k)]


# --- Decoder vectors ---
# Every syndrome when there are few enough, else the distinct syndromes of sampled errors at each p.
def decoder_syndromes(H: np.ndarray, ps: list, shots: int) :
    from model.sim import sample_errors  # here, so the block testbenches don't pay for importing ldpc
    m, n = H.shape
    if m <= 10 :
        return [np.array(bits, dtype=int) for bits in itertools.product([0, 1], repeat=m)]
    rng = np.random.default_rng(seed=[DECODER_SEED, n])
    S = [(sample_errors(n=n, p=p, shots=shots, rng=rng) @ H.T) % 2 for p in ps]
    return list(np.unique(np.concatenate(S), axis=0))
