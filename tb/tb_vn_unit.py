import itertools
import random
import numpy as np
import cocotb
from cocotb.triggers import Timer

from model.bp_fixed import vn_update
from tbutil import generic, pack, unpack_signed

DV = generic("DV")
Q = generic("Q")
M = 2**(Q-1) - 1
MAX_VECTORS = 20000


# Exhaustive over prior and inputs in [-M, M] when small enough, else random
def vectors() :
    if (2*M + 1)**(DV + 1) <= MAX_VECTORS :
        return [(v[0], list(v[1:])) for v in itertools.product(range(-M, M+1), repeat=DV+1)]
    rng = random.Random(1)
    return [(rng.randint(-M, M), [rng.randint(-M, M) for _ in range(DV)]) for _ in range(MAX_VECTORS // 4)]


@cocotb.test()
async def vn_unit_matches_golden(dut) :
    for lam, ins in vectors() :
        dut.lam.value = lam
        dut.msg_in.value = pack(vals=ins, w=Q)
        await Timer(1, unit="ns")
        outs, total = vn_update(lam_q=lam, ins=np.array(ins), M=M)
        got = unpack_signed(word=dut.msg_out.value.to_unsigned(), k=DV, w=Q)
        assert got == outs.tolist(), f"lam={lam} ins={ins}: got {got}, expected {outs.tolist()}"
        assert dut.post.value.to_signed() == total, f"lam={lam} ins={ins}: posterior {dut.post.value.to_signed()}, expected {total}"
        assert int(dut.hard.value) == (1 if total < 0 else 0), f"lam={lam} ins={ins}: wrong hard decision"
