import itertools
import random
import numpy as np
import cocotb
from cocotb.triggers import Timer

from model.bp_fixed import cn_update
from tbutil import generic, pack, unpack_signed

DC = generic("DC")
Q = generic("Q")
M = 2**(Q-1) - 1
MAX_VECTORS = 5000


# Exhaustive over [-M, M]^DC and both syndrome values when small enough, else random
def vectors() :
    if (2*M + 1)**DC * 2 <= 2*MAX_VECTORS :
        return [(list(v), s) for v in itertools.product(range(-M, M+1), repeat=DC) for s in (0, 1)]
    rng = random.Random(1)
    return [([rng.randint(-M, M) for _ in range(DC)], rng.randint(0, 1)) for _ in range(MAX_VECTORS)]


@cocotb.test()
async def cn_unit_matches_golden(dut) :
    for vals, s in vectors() :
        dut.msg_in.value = pack(vals=vals, w=Q)
        dut.synd.value = s
        await Timer(1, unit="ns")
        got = unpack_signed(word=dut.msg_out.value.to_unsigned(), k=DC, w=Q)
        expected = cn_update(vals=np.array(vals), s_c=s).tolist()
        assert got == expected, f"vals={vals} s={s}: got {got}, expected {expected}"
