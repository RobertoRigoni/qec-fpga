import itertools
import numpy as np
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge

from model.codes import build_H
from model.bp_fixed import decode_fixed
from model.sim import sample_errors
from tbutil import generic, pack, unpack_signed

N = generic("N")
Q = generic("Q")
LAM = generic("LAM")
MAX_ITER = generic("MAX_ITER")
H = build_H(N)
M_CHECKS = H.shape[0]
ACC = Q + int(np.max(np.sum(H, axis=0))).bit_length()  # acc_width(Q, DV_MAX)
RANDOM_PS = [0.05, 0.15, 0.3]
RANDOM_PER_P = 700


# All syndromes when there are few enough, else syndromes of sampled errors at a few p
def syndromes() :
    if M_CHECKS <= 10 :
        return [np.array(bits, dtype=int) for bits in itertools.product([0, 1], repeat=M_CHECKS)]
    rng = np.random.default_rng(seed=[2026, N])
    S = []
    for p in RANDOM_PS :
        E = sample_errors(n=N, p=p, shots=RANDOM_PER_P, rng=rng)
        S += list((E @ H.T) % 2)
    return S

async def reset(dut) :
    dut.rst.value = 1
    dut.start.value = 0
    await ClockCycles(dut.clk, 2)
    await FallingEdge(dut.clk)
    dut.rst.value = 0

# Pulse start for one cycle, then wait for done, sampling away from the rising edge
async def run_decode(dut, s: np.ndarray) :
    dut.syndrome.value = pack(vals=s, w=1)
    dut.lam.value = LAM
    dut.start.value = 1
    await FallingEdge(dut.clk)
    dut.start.value = 0
    for _ in range(2*MAX_ITER + 4) :  # +4 leaves room for decoder_wrap's input register
        await FallingEdge(dut.clk)
        if int(dut.done.value) == 1 :
            return
    assert False, f"s={s}: done never pulsed"


@cocotb.test()
async def decoder_matches_golden(dut) :
    Clock(dut.clk, 10, unit="ns").start()
    await reset(dut)

    S = syndromes()
    for s in S :
        await run_decode(dut, s)
        e_hat, converged, iter_num, posteriors = decode_fixed(H=H, s=s, lam_q=LAM, q=Q, max_iter=MAX_ITER)

        got_e = [(dut.e_hat.value.to_unsigned() >> v) & 1 for v in range(N)]
        got_post = unpack_signed(word=dut.posteriors.value.to_unsigned(), k=N, w=ACC)
        got_iters = dut.iters.value.to_unsigned()
        assert got_e == e_hat.tolist(), f"s={s}: e_hat {got_e}, expected {e_hat.tolist()}"
        assert int(dut.converged.value) == int(converged), f"s={s}: converged {int(dut.converged.value)}, expected {converged}"
        assert got_iters == iter_num, f"s={s}: iters {got_iters}, expected {iter_num}"
        assert got_post == posteriors.tolist(), f"s={s}: posteriors {got_post}, expected {posteriors.tolist()}"
        assert dut.cycles.value.to_unsigned() == 2*iter_num, f"s={s}: cycles {dut.cycles.value.to_unsigned()}, expected {2*iter_num}"

    dut._log.info(f"n={N} q={Q} lam={LAM}: {len(S)} syndromes bit-exact with decode_fixed")
