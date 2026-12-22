import os
import sys
from pathlib import Path
import pytest
from cocotb_tools.runner import get_runner

TB = Path(__file__).resolve().parent
ROOT = TB.parent
RTL = ROOT / "rtl"
sys.path[:0] = [str(ROOT), str(TB)]  # so the simulator's Python can import model/ and tbutil (the runner passes sys.path on)

from scripts.gen_tanner_pkg import write_code_pkg
from model.codes import build_H

WAVES = os.environ.get("WAVES") == "1"
BLOCKS = [RTL / "bp_pkg.vhd", RTL / "sat_unit.vhd", RTL / "min_finder.vhd", RTL / "cn_unit.vhd", RTL / "vn_unit.vhd"]


# --- Runner ---
# Builds the sources with GHDL (VHDL-2008) into their own build dir and runs one cocotb module against them.
# generics go to GHDL; generics and env both reach the cocotb module as environment variables.
def run(toplevel: str, module: str, sources: list, generics: dict, name: str, env: dict = {}) :
    build_dir = TB / "sim_build" / name
    runner = get_runner("ghdl")
    runner.build(sources=sources, hdl_toplevel=toplevel, build_args=["--std=08"],
                 build_dir=build_dir, always=True, waves=WAVES)
    runner.test(hdl_toplevel=toplevel, test_module=module, test_dir=build_dir, build_dir=build_dir,
                test_args=["--std=08"], parameters=generics,
                extra_env={k: str(v) for k, v in {**generics, **env}.items()}, waves=WAVES)


# --- Building blocks ---
@pytest.mark.parametrize("q", [3, 4, 8])
def test_sat_unit(q: int) :
    run(toplevel="sat_unit", module="tb_sat", sources=BLOCKS, generics={"IN_W": q+2, "Q": q}, name=f"sat_q{q}")

@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("w", [2, 3])
def test_min_finder(n: int, w: int) :
    run(toplevel="min_finder", module="tb_min_finder", sources=BLOCKS, generics={"N": n, "W": w}, name=f"min_n{n}_w{w}")

@pytest.mark.parametrize("dc", [2, 6])
@pytest.mark.parametrize("q", [3, 4, 8])
def test_cn_unit(dc: int, q: int) :
    run(toplevel="cn_unit", module="tb_cn_unit", sources=BLOCKS, generics={"DC": dc, "Q": q}, name=f"cn_dc{dc}_q{q}")

@pytest.mark.parametrize("dv", [1, 2, 3])
@pytest.mark.parametrize("q", [3, 4, 8])
def test_vn_unit(dv: int, q: int) :
    acc = q + dv.bit_length()  # q + ceil(log2(dv+1)), same as acc_width in bp_pkg
    run(toplevel="vn_unit", module="tb_vn_unit", sources=BLOCKS, generics={"DV": dv, "Q": q, "ACC": acc}, name=f"vn_dv{dv}_q{q}")


# --- Full decoder ---
# lam_rule "unit" is lam_q = 1 (tracks float), "mid" is lam_q = 2^(q-2) (saturates hard, exercises sat paths)
@pytest.mark.parametrize("n", [5, 11, 21])
@pytest.mark.parametrize("q", [3, 4, 6])
@pytest.mark.parametrize("lam_rule", ["unit", "mid"])
def test_decoder(n: int, q: int, lam_rule: str) :
    name = f"dec_n{n}_q{q}_{lam_rule}"
    gen_dir = TB / "sim_build" / name
    gen_dir.mkdir(parents=True, exist_ok=True)
    write_code_pkg(H=build_H(n), path=str(gen_dir / "code_pkg.vhd"), name=f"rep n={n}")

    lam_q = 1 if lam_rule == "unit" else 2**(q-2)
    sources = BLOCKS + [gen_dir / "code_pkg.vhd", RTL / "decoder_top.vhd"]
    run(toplevel="decoder_top", module="tb_decoder", sources=sources,
        generics={"Q": q, "MAX_ITER": 2*n}, name=name, env={"N": n, "LAM": lam_q})

# Synthesis wrapper (registered inputs): same ports, so the same testbench applies
@pytest.mark.parametrize("n", [5, 21])
def test_decoder_wrap(n: int) :
    name = f"wrap_n{n}_q5"
    gen_dir = TB / "sim_build" / name
    gen_dir.mkdir(parents=True, exist_ok=True)
    write_code_pkg(H=build_H(n), path=str(gen_dir / "code_pkg.vhd"), name=f"rep n={n}")

    sources = BLOCKS + [gen_dir / "code_pkg.vhd", RTL / "decoder_top.vhd", RTL / "decoder_wrap.vhd"]
    run(toplevel="decoder_wrap", module="tb_decoder", sources=sources,
        generics={"Q": 5, "MAX_ITER": 2*n}, name=name, env={"N": n, "LAM": 1})
