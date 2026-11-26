import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge

WIDTH = 8


async def reset(dut):
    dut.rst.value = 1
    dut.en.value = 0
    await ClockCycles(dut.clk, 2)
    await FallingEdge(dut.clk)
    dut.rst.value = 0


@cocotb.test()
async def counts_and_wraps(dut):
    """Counter increments every enabled cycle and wraps at 2**WIDTH."""
    Clock(dut.clk, 10, unit="ns").start()
    await reset(dut)
    assert dut.count.value.to_unsigned() == 0, "count not zero after reset"

    dut.en.value = 1
    expected = 0
    for cycle in range(300):  # > 256, so the wrap is exercised
        await FallingEdge(dut.clk)  # sample mid-cycle, away from the rising edge
        expected = (expected + 1) % (2**WIDTH)
        got = dut.count.value.to_unsigned()
        assert got == expected, f"cycle {cycle}: got {got}, expected {expected}"


@cocotb.test()
async def holds_when_disabled(dut):
    """Counter holds its value while en is low."""
    Clock(dut.clk, 10, unit="ns").start()
    await reset(dut)

    dut.en.value = 1
    await ClockCycles(dut.clk, 5)
    await FallingEdge(dut.clk)
    dut.en.value = 0
    held = dut.count.value.to_unsigned()
    assert held == 6, f"expected 5 after 5 enabled cycles, got {held}"

    for _ in range(10):
        await FallingEdge(dut.clk)
        assert dut.count.value.to_unsigned() == held, "count changed while disabled"
