import itertools
import random
import cocotb
from cocotb.triggers import Timer

from tbutil import generic, pack

N = generic("N")
W = generic("W")
MAX_VECTORS = 5000


# Reference: first index of the minimum (like np.argmin), min2 = smallest of the rest
def reference(mags: list) :
    idx = mags.index(min(mags))
    rest = mags[:idx] + mags[idx+1:]
    return mags[idx], min(rest), idx

def vectors() :
    if (2**W)**N <= MAX_VECTORS :
        return [list(v) for v in itertools.product(range(2**W), repeat=N)]
    rng = random.Random(1)
    return [[rng.randrange(2**W) for _ in range(N)] for _ in range(MAX_VECTORS)]


@cocotb.test()
async def min_finder_matches_reference(dut) :
    for mags in vectors() :
        dut.mags.value = pack(vals=mags, w=W)
        await Timer(1, unit="ns")
        got = (dut.min1.value.to_unsigned(), dut.min2.value.to_unsigned(), dut.idx.value.to_unsigned())
        assert got == reference(mags), f"mags={mags}: got {got}, expected {reference(mags)}"
