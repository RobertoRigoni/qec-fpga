import numpy as np
import math
from ldpc import BpDecoder, BpOsdDecoder

# --- Sampling a random error ---
def sample_errors(n: int, p: float, shots: int, rng: np.random.Generator) :
    assert p >= 0 and p <= 1, "p is not a valid probability. Enter a number between 0 and 1, inclusive."

    return (rng.random(size=(shots, n)) < p).astype(int)


# --- Reference decoder ---
# ldpc's min-sum, wrapped to return the same tuple as bp_float.py's decode()
def ldpc_decoder(H: np.ndarray, p: float, max_iter: int) :
    bpd = BpDecoder(H, error_rate=p, max_iter=max_iter, bp_method="minimum_sum",
                    ms_scaling_factor=1.0, schedule="parallel")

    def decode_ldpc(s: np.ndarray) :
        e_hat = bpd.decode(s.astype(np.uint8)).astype(int)
        return e_hat, bpd.converge, bpd.iter, bpd.log_prob_ratios

    return decode_ldpc

# BP+OSD, the accuracy ceiling: product-sum BP gives OSD the best soft info; converged means H e_hat = s
def osd_decoder(H: np.ndarray, p: float, max_iter: int) :
    bpd = BpOsdDecoder(H, error_rate=p, max_iter=max_iter, bp_method="product_sum", schedule="parallel",
                       osd_method="osd_cs", osd_order=7)

    def decode_osd(s: np.ndarray) :
        e_hat = bpd.decode(s.astype(np.uint8)).astype(int)
        return e_hat, np.array_equal((H @ e_hat) % 2, s), bpd.iter, bpd.log_prob_ratios

    return decode_osd


# --- Monte Carlo ---
# decoders: name -> function(s) returning (e_hat, converged, iter_num, posteriors); the first one is the reference.
# Every decoder sees the same sampled errors, and each distinct syndrome is decoded once (decoding is deterministic).
# batch_decoders: name -> function(S) returning the same tuple as arrays over the rows of S; they come after decoders
def run_point(H: np.ndarray, L: np.ndarray, p: float, decoders: dict, rng: np.random.Generator,
              batch: int = 10_000, target_fails: int = 200, max_shots: int = 1_000_000, batch_decoders: dict = None) :
    m, n = H.shape
    batch_decoders = batch_decoders or {}
    assert not set(decoders) & set(batch_decoders), "decoder names must be unique"
    names = list(decoders) + list(batch_decoders)
    ref = names[0]
    cache = {name: {} for name in names}
    stats = {name: {"fails": 0, "iters": 0, "nonconv": 0, "disagree": 0, "only_this": 0, "only_ref": 0} for name in names}

    shots = 0
    while shots < max_shots and stats[ref]["fails"] < target_fails :
        E = sample_errors(n=n, p=p, shots=batch, rng=rng)
        S = (E @ H.T) % 2
        S_uniq, inv = np.unique(S, axis=0, return_inverse=True)
        inv = inv.ravel()

        results = {}
        for name in names :
            if name in batch_decoders :
                E_hat_u, conv_u, iter_u, _ = batch_decoders[name](S_uniq)
            else :
                E_hat_u = np.zeros((len(S_uniq), n), dtype=int)
                conv_u = np.zeros(len(S_uniq), dtype=bool)
                iter_u = np.zeros(len(S_uniq), dtype=int)
                for i, s in enumerate(S_uniq) :
                    key = s.tobytes()
                    if key not in cache[name] :
                        e_hat, converged, iter_num, _ = decoders[name](s)
                        cache[name][key] = (e_hat, converged, iter_num)
                    E_hat_u[i], conv_u[i], iter_u[i] = cache[name][key]

            E_hat = E_hat_u[inv]
            fail = ~conv_u[inv] | (((E + E_hat) @ L.T) % 2).any(axis=1)
            results[name] = (E_hat, fail)
            stats[name]["fails"] += int(np.sum(fail))
            stats[name]["iters"] += int(np.sum(iter_u[inv]))
            stats[name]["nonconv"] += int(np.sum(~conv_u[inv]))

        E_hat_ref, fail_ref = results[ref]
        for name in names :
            E_hat, fail = results[name]
            stats[name]["disagree"] += int(np.sum((E_hat != E_hat_ref).any(axis=1)))
            stats[name]["only_this"] += int(np.sum(fail & ~fail_ref))
            stats[name]["only_ref"] += int(np.sum(~fail & fail_ref))

        shots += batch

    return shots, stats


# --- Statistics ---
def wilson(k: int, N: int, z: float = 1.96) :
    p_hat = k / N
    denom = 1 + z**2/N
    center = (p_hat + z**2/(2*N)) / denom
    half = z * math.sqrt(p_hat*(1-p_hat)/N + z**2/(4*N**2)) / denom

    return center - half, center + half

# Paired gap between a decoder and the reference: (P_this - P_ref) and its standard error,
# from the shots where exactly one of the two failed
def paired_gap(only_this: int, only_ref: int, N: int) :
    diff = (only_this - only_ref) / N
    var = ((only_this + only_ref) / N - diff**2) / N

    return diff, math.sqrt(max(var, 0))
