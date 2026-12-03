![](../../workflows/gds/badge.svg) ![](../../workflows/docs/badge.svg) ![](../../workflows/test/badge.svg)

# Activation-Sparse Tiny MLP

A small programmable neural-network layer for a **GF180MCU Tiny Tapeout 1×1 tile**, with activation-zero skip gating and run-time INT4/INT8 weights.

CCEN 621/785 Open-Source ASIC Design, Khalifa University, Fall 2026 (Project 4).
Author: Fadil Elbshari

- [Datasheet: pinout, opcodes and test procedure](docs/info.md)

## What it does

The chip computes one dense layer: `N_NEUR` neurons (2 in the tape-out), each with `N_IN` inputs (8):

```
y[n] = clip( max(0, Σ_i w[n][i] · x[i]) >> shift , 0, 127 )
```

That is a signed multiply-accumulate, then ReLU, a right-shift requantisation and a clip to 7 bits.

**Novel elements**

- **Activation-zero skip gating.** Features are streamed in one at a time. A zero feature is not multiplied: the multiplier's input register is not loaded and the accumulators are not written, so the datapath stays still, and the feature takes 2 cycles instead of 20 (INT8) or 12 (INT4). The result is identical to the dense computation, and a counter reports the skipped features.
- **Layer-configurable INT4/INT8 arithmetic.** In INT4 mode each byte carries two 4-bit weights, and the serial multiplier needs 4 steps per product instead of 8.

**Controlled baseline:** the same RTL with `ZERO_SKIP=0` and `INT4_EN=0` (no gating, uniform INT8).

## Architecture

A first version with 4 parallel multipliers and addressed weight/feature buffers synthesised to about 121,000 µm², 2.2 times the tile. This version is designed around the GF180 area budget:

| Choice | Why |
|---|---|
| One shared **serial shift-add multiplier** for all neurons | An 8×8 array multiplier costs about 7,300 µm² per neuron; the serial one is a 9-bit adder |
| Weights in a **circular shift chain**, stored in the order they are used | No address decoder and no read multiplexer |
| **Features streamed** into the multiplier | No feature buffer |
| **Output stage worked out at read time** | No result registers; one ReLU/shift/clip circuit for all neurons |
| Only VALID synchronised in the I/O | Opcode, flags and data are read from the pins at the VALID edge |

| File | Role |
|---|---|
| `src/mlp_macbank.v` | Serial multiplier, saturating accumulators, ReLU/shift/clip at read time, skip counter |
| `src/mlp_buffers.v` | Weight shift chain, INT4 unpacking, load checks (too many bytes, LAST on the wrong byte) |
| `src/mlp_ctrl.v` | Sequencer: WAIT_X → (SKIP, or LOADW → BITS → ACC per neuron) → DONE; busy/ready/done and the sticky error flag |
| `src/mlp_io.v` | Byte protocol: VALID edge, opcode decode, config register, read pointer, `uio_oe` control, status pins |
| `src/project.v` | Top level `tt_um_fadil_sparse_mlp`: connects the modules and sets the parameters |

### Parameters

| Parameter | Tape-out | Sweep values | Meaning |
|---|---|---|---|
| `N_NEUR` | 2 | 2 / 4 | Number of neurons |
| `N_IN` | 8 | 8 / 16 | Features per inference |
| `ACCW` | 16 | 16 / 20 | Accumulator width |
| `WBITS` | 8 | 4 / 8 | Stored weight width (4 = INT4-only storage) |
| `ZERO_SKIP` | 1 | 0 / 1 | Skip-gating hardware (0 = baseline) |
| `INT4_EN` | 1 | 0 / 1 | INT4 support (0 = baseline) |

## Host interface (summary)

| Pins | Function |
|---|---|
| `ui_in[7:5]` | Opcode: NOP, CONFIG, LOAD_W, LOAD_X, RUN, READ, CLEAR, DIAG |
| `ui_in[4:3]` | Precision: `01` = INT4, `10` = INT8 |
| `ui_in[2:0]` | VALID, LAST, START |
| `uio[7:0]` | Data bus (the chip drives it only in READ / DIAG) |
| `uo_out[6:0]` | READY, BUSY, DONE, ERROR, RD_VALID, SATURATED, INT4 mode |

Typical sequence: CONFIG → LOAD_W (feature-major: W[0][0], W[1][0], W[0][1], ...) → RUN → for each feature wait for READY, then LOAD_X → wait for DONE → READ y[0], y[1] and the skip count. Full details are in [docs/info.md](docs/info.md).

## Repository layout

```
src/          RTL and LibreLane config (config.json)
test/         cocotb testbenches, tb.v wrapper, Makefile
docs/info.md  datasheet
info.yaml     Tiny Tapeout project info (top module, source files, pinout, clock)
tt/           tt-support-tools (local clone, not committed)
```

## Running the tests

Requirements: Icarus Verilog and the Python packages in `test/requirements.txt`.

```bash
cd test
make -B
make -B TOPLEVEL=mlp_macbank COCOTB_TEST_MODULES=test_macbank
make -B TOPLEVEL=mlp_buffers COCOTB_TEST_MODULES=test_buffers
make -B TOPLEVEL=mlp_ctrl COCOTB_TEST_MODULES=test_ctrl
make -B TOPLEVEL=mlp_io COCOTB_TEST_MODULES=test_io
```

The first command runs the 14 full-chip tests through the Tiny Tapeout pins; the others run the unit tests (44 tests in total). The full-chip test reads the parameters from `project.v`, so it works for every sweep configuration. Gate-level runs (`make -B GATES=yes`) use the defaults in the `class P` line of `test/test.py`. Each run prints its random seed; rerun with `RANDOM_SEED=<seed>` to repeat it.

## Hardening

GitHub Actions hardens the design on every push (gds, precheck and gate-level test). Locally:

```bash
export PDK_ROOT=~/asic/pdk PDK=gf180mcuD LIBRELANE_TAG=3.0.14
pip install librelane==$LIBRELANE_TAG
git clone https://github.com/TinyTapeout/tt-support-tools tt

./tt/tt_tool.py --pdk $PDK --create-user-config
./tt/tt_tool.py --pdk $PDK --harden
./tt/tt_tool.py --pdk $PDK --print-stats
```

`src/config.json` keeps the template settings (including the 60% target placement density) and sets `CLOCK_PERIOD` to 40 ns (25 MHz). Docker must be running for `--harden`. Results go to `runs/wokwi/` (overwritten on every run):

| What | Where |
|---|---|
| GDS | `runs/wokwi/final/gds/` |
| Metrics | `runs/wokwi/final/metrics.csv` |
| Synthesis area and cells | `runs/wokwi/*-yosys-synthesis/reports/stat.rpt` |
| Setup/hold slack per corner | `runs/wokwi/*-openroad-stapostpnr/summary.rpt` |

Utilisation: `U_gross = A_logic / 55,867 µm²` and `U_core = A_logic / A_core` (A_core = 51,967 µm²), where `A_logic` excludes filler, tap, endcap and decap cells. Target: `U_gross ≥ 0.60`.

## Results

### Physical results (LibreLane 3.0.14, gf180mcuD, 40 ns clock)

| Configuration | Synth area (µm²) | Final A_logic (µm²) | U_gross | U_core | Setup slack, typical / slow (ns) | Hold slack (ns) | DRC / LVS / antenna |
|---|---|---|---|---|---|---|---|
| Tape-out | 31,725 | 38,730 | 69.3% | 74.5% | +13.78 / −4.34 | +0.32 | 0 / 0 / 0 |
| Baseline | 30,814 | 38,247 | 68.5% | 73.6% | +13.18 / −5.45 | +0.42 | 0 / 0 / 0 |

Setup is signed off at the typical corners, as LibreLane does by default; hold is met at all nine corners. The slow corner (125 °C, 3.0 V) does not meet setup at this clock.

### Area sweep (Yosys + GF180 `gf180mcu_fd_sc_mcu7t5v0` cells, before placement)

| Configuration | Cell area (µm²) | Flip-flops | U_gross | Verdict |
|---|---|---|---|---|
| **Tape-out: 2 neurons × 8, ACCW 16, INT8 storage** | 30,709 | 223 | 55.0% | Hardened |
| Baseline (ZERO_SKIP 0, INT4_EN 0) | 28,893 | 213 | 51.7% | Hardened |
| ACCW = 20 | 32,348 | 231 | 57.9% | Feasible |
| WBITS = 4 | 24,501 | 159 | 43.9% | Fits, but below the 60% target |
| N_NEUR = 4, WBITS = 4 | 35,323 | 258 | 63.2% | Marginal |
| N_IN = 16 | 42,964 | 354 | 76.9% | Rejected: exceeds the core after placement |
| N_NEUR = 4 | 47,383 | 386 | 84.8% | Rejected |
| N_NEUR = 4, N_IN = 16, ACCW 20, WBITS 4 | 50,555 | 405 | 90.5% | Rejected |
| First version (4 × 8, parallel MACs) | 121,041 | 551 | 217% | Rejected: larger than the tile |

In the two hardened configurations the final logic area was 26% (tape-out) and 32% (baseline) larger than these estimates (timing buffers, clock tree), so the verdicts scale the other configurations by the same factors.

### Metrics (RTL simulation)

| Metric | Value |
|---|---|
| Compute cycles per inference, dense | 160 (INT8), 96 (INT4) |
| Compute cycles at 50% zero features | about 88 (INT8), about 56 (INT4) |
| Skipped products | 2 per zero feature (follows the zero fraction) |
| MAC register toggles, skip on vs off (50% zeros) | 7,344 vs 9,039 (19% fewer) |
| Mean absolute quantisation error vs float | 1.05 (INT8), 3.25 (INT4) |

## Resources

- [Tiny Tapeout FAQ](https://tinytapeout.com/faq/)
- [Local hardening guide](https://www.tinytapeout.com/guides/local-hardening/)
- [LibreLane documentation](https://librelane.readthedocs.io/)