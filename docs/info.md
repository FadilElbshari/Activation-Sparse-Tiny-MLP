<!---

This file is used to generate your project datasheet. Please fill in the information below and delete any unused
sections.

You can also include images in this folder and reference them in the markdown. Each image must be less than
512 kb in size, and the combined size of all images must be less than 1 MB.
-->

## How it works

This design is a small programmable dense neural-network layer: 2 neurons, each with 8 inputs. Each neuron computes

y[n] = clip( max(0, sum_i W[n][i] * x[i]) >> shift , 0, 127 )

that is, a signed multiply-accumulate, followed by ReLU, a right-shift requantisation and clipping to 7 bits.

**Activation-zero skipping.** Features are streamed in one byte at a time. When a feature x[i] is zero, the chip
does not multiply it: the multiplier's input register is not loaded and the accumulators are not written, so the
datapath does not switch, and the feature takes 2 cycles instead of 20 (INT8) or 12 (INT4). A counter reports how
many features were skipped. The result is identical to the dense computation.

**Precision modes.** Weights are stored as signed 8-bit values. In INT8 mode each weight byte is one weight. In INT4
mode each byte carries two signed 4-bit weights (low nibble first, sign-extended on load), and each product takes
4 multiplier steps instead of 8.

**Datapath (sized for one GF180 tile).**

- One shared serial shift-add multiplier for both neurons: one weight bit per cycle
  (a 9-bit add/subtract on a 17-bit product register).
- One saturating 16-bit accumulator per neuron.
- Weights are held in a circular shift chain in the order they are used, so no address decoder or read
  multiplexer is needed. One inference rotates the chain exactly once round.
- The output stage (ReLU, shift, clip) is worked out when a result is read.

Compute time per inference: 2 x (8 + 2) = 20 cycles per non-zero feature in INT8, 2 x (4 + 2) = 12 in INT4,
2 per skipped feature (160 / 96 cycles when no feature is zero).

**Controlled baseline.** The same RTL with `ZERO_SKIP=0` and `INT4_EN=0` gives a plain INT8 layer for comparison.

### Pin usage

| Pins | Function |
|---|---|
| `ui_in[7:5]` | Opcode |
| `ui_in[4:3]` | Precision for CONFIG: `01` = INT4, `10` = INT8 (`00`/`11` raise an error) |
| `ui_in[2]` | VALID: one command per rising edge |
| `ui_in[1]` | LAST: marks the final weight byte / final feature |
| `ui_in[0]` | START: marks the first weight byte / first result byte to read |
| `uio[7:0]` | Data bus: host writes bytes; the chip drives it only while the opcode is READ or DIAG |
| `uo_out[0]` | READY: a command (or the next feature) can be sent now |
| `uo_out[1]` | BUSY: an inference is in progress |
| `uo_out[2]` | DONE: results are ready to read |
| `uo_out[3]` | ERROR (sticky until CLEAR) |
| `uo_out[4]` | RD_VALID: the byte on `uio_out` is a valid result |
| `uo_out[5]` | SATURATED: an accumulator hit its limit |
| `uo_out[6]` | INT4 mode active |

The opcode, flags and data are read from the pins at the VALID edge, so the host keeps them steady while VALID
is high (hold VALID high for 2 cycles, then low for at least 2).

### Opcodes

| Code | Name | Action |
|---|---|---|
| `000` | NOP | No operation |
| `001` | CONFIG | `uio_in[3:0]` = output shift, `uio_in[4]` = zero-skip enable; precision from `ui_in[4:3]` |
| `010` | LOAD_W | Weight bytes, feature-major order: W[0][0], W[1][0], W[0][1], W[1][1], ... (START on the first, LAST on the last) |
| `011` | LOAD_X | One feature byte (signed INT8), only while an inference is waiting for it (READY high) |
| `100` | RUN | Start an inference (needs a complete set of weights) |
| `101` | READ | Each VALID puts the next byte on `uio_out`: y[0], y[1], then the skip count. START goes back to y[0] |
| `110` | CLEAR | Clear results and flags. If an inference is running it is stopped, and the weights must be loaded again |
| `111` | DIAG | Drives the fixed ID byte `0xA5` on `uio_out` |

ERROR is set by: RUN while busy or without a full set of weights, CONFIG or LOAD_W while busy, a feature byte when
the chip is not waiting for one, LAST on the wrong feature, a bad weight load (too many bytes, LAST on the wrong
byte), an invalid precision code, or READ before DONE. After reset the weights must be loaded again.

## How to test

1. Reset the design (`rst_n` low for a few cycles). The host does not drive `uio` while the opcode is READ or DIAG.
2. Send `CONFIG` with the shift and zero-skip enable on `uio_in`, and the precision on `ui_in[4:3]`.
3. Send the weights with `LOAD_W`, one byte per VALID pulse, in feature-major order (START on the first, LAST on
   the last): 16 bytes in INT8 mode or 8 bytes in INT4 mode.
4. Send `RUN`.
5. For each of the 8 features: wait for READY (`uo_out[0]`), then send it with `LOAD_X` (LAST on the eighth).
6. Wait for DONE (`uo_out[2]`).
7. Stop driving `uio`, select `READ` and pulse VALID three times (START on the first) to read y[0], y[1] and the
   skip count from `uio_out`. Wait 2 cycles after leaving READ before driving `uio` again.

Quick sanity check: select `DIAG` and confirm `uio_out` reads `0xA5`.

The cocotb testbench in `test/` checks every result against a Python model of the layer, for all-zero, one-hot,
dense/sparse, sign and clipping cases in both precision modes, plus busy-state and malformed commands.

## External hardware

None. The design is driven from the Tiny Tapeout demo board inputs or a microcontroller on the bidirectional bus.
