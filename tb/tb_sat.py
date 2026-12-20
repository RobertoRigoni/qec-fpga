import cocotb
from cocotb.triggers import Timer

from model.bp_fixed import sat
from tbutil import generic

IN_W = generic("IN_W")
Q = generic("Q")


# Every IN_W-bit input against the golden model's sat()
@cocotb.test()
async def sat_exhaustive(dut) :
    M = 2**(Q-1) - 1
    for x in range(-2**(IN_W-1), 2**(IN_W-1)) :
        dut.x.value = x
        await Timer(1, unit="ns")
        got = dut.y.value.to_signed()
        assert got == sat(x=x, M=M), f"x={x}: got {got}, expected {sat(x=x, M=M)}"
