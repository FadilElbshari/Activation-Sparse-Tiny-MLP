![](../../workflows/gds/badge.svg) ![](../../workflows/docs/badge.svg) ![](../../workflows/test/badge.svg)

# Activation-Sparse Tiny MLP

A small programmable neural-network layer for a **GF180MCU Tiny Tapeout 1×1 tile**, with activation-zero skip gating and run-time INT4/INT8 weights.

CCEN 621/785 Open-Source ASIC Design, Khalifa University, Fall 2026 (Project 4).
Author: Fadil Elbshari

- [Datasheet: pinout, opcodes and test procedure](docs/info.md)

## What it does

The chip computes one dense layer: `N_NEUR` neurons (default 4), each with `N_IN` inputs (default 8):

```
y[n] = clip( max(0, Σ_i w[n][i] · x[i]) >> shift , 0, 127 )
```

That is a signed multiply-accumulate, then ReLU, a right-shift requantisation and a clip to 7 bits.

**Novel elements**

- **Activation-zero skip gating.** When the current input `x[i]` is 0, the MAC operand registers hold their values and the accumulators are not written, so the multipliers and adders do not switch. The result is identical to the dense computation. A counter reports how many inputs were skipped.
- **Layer-configurable INT4/INT8 weights.** In INT4 mode each byte carries two signed 4-bit weights (low nibble first, sign-extended on load).

**Controlled baseline:** the same RTL with `ZERO_SKIP=0` and `INT4_EN=0` (no gating, uniform INT8).

## Architecture

```
ui_in, uio_in ─► mlp_io ─(byte + command pulses)─► mlp_buffers ─(x[i], w[0..N-1][i])─► mlp_macbank
                   │                                    ▲                                   │
                   └─(commands)─► mlp_ctrl ─(idx i)─────┘                                   │
                                      └─(clear / step / finish)──────────────────────────────►│
uo_out, uio_out ◄─ mlp_io ◄─(busy, done, error)── mlp_ctrl ◄─(done)──────────────────────────┘
                     ▲
                     └──────────────(y[0..N-1], skip count, saturated)── mlp_macbank
```

| File | Role | Status |
|---|---|---|
| `src/mlp_macbank.v` | `N_NEUR` parallel MACs: 2-stage pipeline (operand registers → multiply + saturating accumulate), zero-skip, skip counter, ReLU/shift/clip | Done, unit-tested |
| `src/mlp_buffers.v` | Weight and feature storage, INT4 unpacking, load checks (overflow, `last` mismatch), column read by index | Done, unit-tested |
| `src/mlp_ctrl.v` | Run sequencer (clear → `N_IN` steps → finish → done), busy, sticky error flag | To do |
| `src/mlp_io.v` | Byte protocol: input sync, VALID edge detect, opcode decode, config register, read mux, `uio_oe` control, status pins | To do |
| `src/project.v` | Top level `tt_um_fadil_sparse_mlp`: instantiates the modules and sets the parameters | To do |

### Parameters

| Parameter | Default | Sweep values | Meaning |
|---|---|---|---|
| `N_NEUR` | 4 | 2 / 4 | Number of neurons |
| `N_IN` | 8 | 8 / 16 | Inputs per neuron |
| `ACCW` | 20 | 16 / 20 | Accumulator width (20 bits never overflows for up to 16 inputs) |
| `WBITS` | 8 | 4 / 8 | Stored weight width (4 = INT4-only storage) |
| `ZERO_SKIP` | 1 | 0 / 1 | Skip-gating hardware (0 = baseline) |
| `INT4_EN` | 1 | 0 / 1 | INT4 load support (0 = baseline) |

## Host interface (summary)

| Pins | Function |
|---|---|
| `ui_in[7:5]` | Opcode: NOP, CONFIG, LOAD_W, LOAD_X, RUN, READ, CLEAR, DIAG |
| `ui_in[4:3]` | Precision: `01` = INT4, `10` = INT8 |
| `ui_in[2:0]` | VALID, LAST, START |
| `uio[7:0]` | Data bus (chip drives it only in READ / DIAG) |
| `uo_out[6:0]` | READY, BUSY, DONE, ERROR, RD_VALID, SATURATED, INT4 mode |

Typical sequence: CONFIG → LOAD_W → LOAD_X → RUN → wait for DONE → READ `y[0..N-1]` and the skip count. Full details are in [docs/info.md](docs/info.md).

## Repository layout

```
src/          RTL and LibreLane config (config.json)
test/         cocotb testbenches, tb.v wrapper, Makefile
docs/info.md  datasheet
info.yaml     Tiny Tapeout project info (top module, source files, pinout)
tt/           tt-support-tools (local clone, not committed)
```

## Running the tests

Requirements: Icarus Verilog and the Python packages in `test/requirements.txt`.

```bash
cd test

# unit tests
make -B TOPLEVEL=mlp_macbank COCOTB_TEST_MODULES=test_macbank
make -B TOPLEVEL=mlp_buffers COCOTB_TEST_MODULES=test_buffers

# full chip through the Tiny Tapeout pins
make -B
```

Other configurations: set the parameter as an environment variable for both the simulator and the test, e.g.

```bash
ACCW=16 COMPILE_ARGS=-Pmlp_macbank.ACCW=16 make -B TOPLEVEL=mlp_macbank COCOTB_TEST_MODULES=test_macbank
```

Each run prints its random seed. Rerun with `RANDOM_SEED=<seed>` to reproduce it.

## Hardening locally

```bash
export PDK_ROOT=~/asic/pdk PDK=gf180mcuD LIBRELANE_TAG=3.0.14
pip install librelane==$LIBRELANE_TAG
git clone https://github.com/TinyTapeout/tt-support-tools tt

./tt/tt_tool.py --pdk $PDK --create-user-config
./tt/tt_tool.py --pdk $PDK --harden
./tt/tt_tool.py --pdk $PDK --print-warnings
./tt/tt_tool.py --pdk $PDK --print-stats
./tt/tt_tool.py --pdk $PDK --print-cell-summary
```

Docker must be running for `--harden`. Results go to `runs/wokwi/` (overwritten on every run):

| What | Where |
|---|---|
| GDS | `runs/wokwi/final/gds/` |
| Metrics | `runs/wokwi/final/metrics.csv` |
| Synthesis area and cells | `runs/wokwi/*-yosys-synthesis/reports/stat.rpt` |
| Setup/hold slack | `runs/wokwi/*-openroad-stapostpnr/<corner>/checks.rpt` |

Utilisation: `U_gross = A_logic / 55,867 µm²` (1×1 tile) and `U_core = A_logic / A_core`, where `A_logic` excludes filler, tap, endcap and decap cells. Target: `U_gross ≥ 0.60`.

## Results

| Configuration | Synth area (µm²) | Final A_logic (µm²) | U_gross | U_core | WNS setup (ns) | WNS hold (ns) | DRC / LVS |
|---|---|---|---|---|---|---|---|
| Default (4×8, ACCW 20, WBITS 8) | | | | | | | |
| Baseline (ZERO_SKIP 0, INT4_EN 0) | | | | | | | |
| N_NEUR = 2 | | | | | | | |
| N_IN = 16 | | | | | | | |
| ACCW = 16 | | | | | | | |
| WBITS = 4 | | | | | | | |

| Metric | Value |
|---|---|
| Cycles per inference | |
| Skipped products at 0 / 25 / 50 / 75 / 90 % sparsity | |
| Quantisation error, INT8 vs INT4 | |
| Toggle count, skip on vs off | |

## Resources

- [Tiny Tapeout FAQ](https://tinytapeout.com/faq/)
- [Local hardening guide](https://www.tinytapeout.com/guides/local-hardening/)
- [LibreLane documentation](https://librelane.readthedocs.io/)