# qec-fpga

Real-time FPGA decoder for quantum error correction: a fully parallel
min-sum belief-propagation decoder in VHDL, targeting an AMD Artix-7 FPGA.

## Layout
- `rtl/`      VHDL sources
- `tb/`       cocotb testbenches
- `model/`    Python models (float BP, fixed-point golden model)
- `scripts/`  generators, Vivado TCL, plotting
- `results/`  metrics.csv and plots
- `docs/`     design notes
- `examples/` smoke tests (counter)

## Setup
    python3 -m venv ~/venvs/fpga && source ~/venvs/fpga/bin/activate
    pip install -r requirements.txt
    # plus GHDL (sudo apt install ghdl)

## Run the smoke test
    cd examples/counter && make
