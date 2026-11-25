SIM ?= ghdl
TOPLEVEL_LANG ?= vhdl

VHDL_SOURCES += $(PWD)/counter.vhd
COCOTB_TOPLEVEL = counter
COCOTB_TEST_MODULES = test_counter

# VHDL-2008, plus dump a waveform for GTKWave
EXTRA_ARGS += --std=08
SIM_ARGS += --vcd=counter.vcd

include $(shell cocotb-config --makefiles)/Makefile.sim
