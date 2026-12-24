import os
import sys
from pathlib import Path
import pytest
from cocotb_tools.runner import get_runner

TB = Path(__file__).resolve().parent
ROOT = TB.parent
RTL = ROOT / "rtl"
sys.path[:0] = [str(ROOT), str(TB)]  # so the simulator's Python can import model/ and tbutil (the runner passes sys.path on)

from scripts.gen_tanner_pkg import write_code_pkg, code_H
from scripts.metrics import log_metric
from model.codes import build_H
from tbutil import decoder_syndromes, DECODER_PS

WAVES = os.environ.get("WAVES") == "1"
BB_MAX_ITER = 16  # T_max from Part D
BB_SHOTS = int(os.environ.get("DECODER_CHECK_SHOTS", 60))  # random vectors per p; raise for the long local check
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
# lam_rule "unit" is lam_q = 1 (tracks float), "mid" is lam_q = 2^(q-2) (saturates a lot to use sat paths)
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

# [[72,12,6]] BB code (H_X) at T_max = 16; RTL_LOG=1 logs the verified count after a pass
@pytest.mark.parametrize("q, lam_q", [(4, 1), (5, 1), (3, 1), (4, 4)])
def test_decoder_bb(q: int, lam_q: int) :
    name = f"dec_bb_q{q}_lam{lam_q}"
    gen_dir = TB / "sim_build" / name
    gen_dir.mkdir(parents=True, exist_ok=True)
    H = code_H(code="bb", n=72)
    write_code_pkg(H=H, path=str(gen_dir / "code_pkg.vhd"), name="bb n=72")

    sources = BLOCKS + [gen_dir / "code_pkg.vhd", RTL / "decoder_top.vhd"]
    run(toplevel="decoder_top", module="tb_decoder", sources=sources, generics={"Q": q, "MAX_ITER": BB_MAX_ITER},
        name=name, env={"N": 72, "LAM": lam_q, "CODE": "bb", "SHOTS": BB_SHOTS})

    if os.environ.get("RTL_LOG") == "1" :
        count = len(decoder_syndromes(H=H, ps=DECODER_PS["bb"], shots=BB_SHOTS))
        log_metric(phase="5", code="bb72", metric=f"rtl_bitexact_syndromes_q{q}_lam{lam_q}", value=count, unit="syndromes",
                   command=f"DECODER_CHECK_SHOTS={BB_SHOTS} RTL_LOG=1 python -m pytest tb/ -k \"decoder_bb and {q}-{lam_q}]\"",
                   notes=f"distinct syndromes, decoder_top vs decode_fixed on e_hat, converged, iters, posteriors and cycles; " +
                         f"q={q} lam_q={lam_q} T={BB_MAX_ITER}, {BB_SHOTS} errors per p at p={DECODER_PS['bb']}")

@pytest.mark.parametrize("q", [4])
def test_decoder_wrap_bb(q: int) :
    name = f"wrap_bb_q{q}"
    gen_dir = TB / "sim_build" / name
    gen_dir.mkdir(parents=True, exist_ok=True)
    write_code_pkg(H=code_H(code="bb", n=72), path=str(gen_dir / "code_pkg.vhd"), name="bb n=72")

    sources = BLOCKS + [gen_dir / "code_pkg.vhd", RTL / "decoder_top.vhd", RTL / "decoder_wrap.vhd"]
    run(toplevel="decoder_wrap", module="tb_decoder", sources=sources, generics={"Q": q, "MAX_ITER": BB_MAX_ITER},
        name=name, env={"N": 72, "LAM": 1, "CODE": "bb", "SHOTS": 15})
