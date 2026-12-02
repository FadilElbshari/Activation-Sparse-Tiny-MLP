# SPDX-FileCopyrightText: © 2026 Fadil Elbshari
# SPDX-License-Identifier: Apache-2.0
#
# Full-chip tests for the Activation-Sparse Tiny MLP, driven only through the Tiny Tapeout pins.
# Every result is compared with a Python model of the layer.

import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, RisingEdge

GATES = os.environ.get("GATES") == "yes"     # gate-level run: no internal signals

NOP, CONFIG, LOAD_W, LOAD_X, RUN, READ, CLEAR, DIAG = range(8)
INT8, INT4 = 0b10, 0b01
READY, BUSY, DONE, ERROR, RD_VALID, SATURATED, INT4_MODE = range(7)   # uo_out bits


# ---------------------------------------------------------------- design parameters

class P:
    # Defaults = project.v. Gate-level runs use these (or environment variables) because
    # the netlist has no parameters; RTL runs read them from project.v.
    N_NEUR, N_IN, ACCW, WBITS, ZERO_SKIP, INT4_EN = 2, 8, 16, 8, 1, 1


def read_params(dut):
    for name in ("N_NEUR", "N_IN", "ACCW", "WBITS", "ZERO_SKIP", "INT4_EN"):
        if GATES:
            value = int(os.environ.get(name, getattr(P, name)))
        else:
            value = int(getattr(dut.user_project, name).value)
        setattr(P, name, value)


def int4_modes():
    """Which weight precisions this configuration accepts."""
    if P.WBITS == 4:
        return [1]
    return [0, 1] if P.INT4_EN else [0]


# ---------------------------------------------------------------- Python model of the layer

def model(W, xs, shift, zs):
    lo, hi = -(1 << (P.ACCW - 1)), (1 << (P.ACCW - 1)) - 1
    acc = [0] * P.N_NEUR
    skips, sat = 0, False
    for i, x in enumerate(xs):
        if P.ZERO_SKIP and zs and x == 0:
            skips += 1
            continue
        for n in range(P.N_NEUR):
            s = acc[n] + W[n][i] * x
            if s > hi or s < lo:
                sat = True
                s = max(lo, min(hi, s))
            acc[n] = s
    ys = [min(127, max(0, a) >> shift) for a in acc]
    return ys, skips, sat


def compute_cycles(xs, int4, zs):
    """Cycles the chip spends computing (READY low) in one inference."""
    nbits = 4 if int4 else 8
    total = 0
    for x in xs:
        if P.ZERO_SKIP and zs and x == 0:
            total += P.N_NEUR
        else:
            total += P.N_NEUR * (nbits + 2)
    return total


def rand_weights(int4):
    lo, hi = (-8, 7) if int4 else (-128, 127)
    return [[random.randint(lo, hi) for _ in range(P.N_IN)] for _ in range(P.N_NEUR)]


def rand_inputs(p_zero):
    return [0 if random.random() < p_zero else random.randint(-128, 127) for _ in range(P.N_IN)]


# ---------------------------------------------------------------- host: drives the pins

class Host:
    def __init__(self, dut):
        self.dut = dut
        self.driving = True      # host drives uio_in

    async def monitor(self):
        """Fails the test if the chip and the host ever drive uio at the same time."""
        while True:
            await RisingEdge(self.dut.clk)
            if self.driving:
                assert int(self.dut.uio_oe.value) == 0, "bus contention on uio"

    def status(self, bit):
        return (int(self.dut.uo_out.value) >> bit) & 1

    def pins(self, op, valid=0, start=0, last=0, prec=INT8):
        self.dut.ui_in.value = (op << 5) | (prec << 3) | (valid << 2) | (last << 1) | start

    async def set_op(self, op):
        """Change the opcode with a safe bus turnaround."""
        if op in (READ, DIAG) and self.driving:
            self.driving = False                      # host releases the bus first
            self.dut.uio_in.value = 0
            await FallingEdge(self.dut.clk)
        if op not in (READ, DIAG) and not self.driving:
            self.pins(op)
            await ClockCycles(self.dut.clk, 2)        # wait for the chip to release the bus
            await FallingEdge(self.dut.clk)
            self.driving = True
        self.pins(op)

    async def cmd(self, op, data=0, start=0, last=0, prec=INT8):
        """One command: VALID high for 2 cycles, then low for 2."""
        await self.set_op(op)
        if self.driving:
            self.dut.uio_in.value = data
        self.pins(op, 1, start, last, prec)
        await ClockCycles(self.dut.clk, 2)
        await FallingEdge(self.dut.clk)
        self.pins(op, 0, start, last, prec)
        await ClockCycles(self.dut.clk, 2)
        await FallingEdge(self.dut.clk)

    async def wait_for(self, bit, value=1, limit=500):
        for _ in range(limit):
            if self.status(bit) == value:
                return
            await FallingEdge(self.dut.clk)
        assert False, f"status bit {bit} never became {value}"

    async def config(self, int4, zs, shift):
        await self.cmd(CONFIG, (zs << 4) | shift, prec=INT4 if int4 else INT8)

    async def load_weights(self, W, int4):
        flat = [W[n][i] for i in range(P.N_IN) for n in range(P.N_NEUR)]     # feature-major
        if int4:
            data = [(flat[k] & 0xF) | ((flat[k + 1] & 0xF) << 4) for k in range(0, len(flat), 2)]
        else:
            data = [v & 0xFF for v in flat]
        for k, b in enumerate(data):
            await self.cmd(LOAD_W, b, start=(k == 0), last=(k == len(data) - 1))

    async def run(self, xs):
        """RUN, then stream the features (waiting for READY before each), then wait for DONE."""
        await self.cmd(RUN)
        for k, v in enumerate(xs):
            await self.wait_for(READY)
            await self.cmd(LOAD_X, v & 0xFF, start=(k == 0), last=(k == len(xs) - 1))
        await self.wait_for(DONE)

    async def read_results(self):
        out = []
        for k in range(P.N_NEUR + 1):
            await self.cmd(READ, start=(k == 0))
            assert self.status(RD_VALID) == 1
            out.append(int(self.dut.uio_out.value))
        await self.set_op(NOP)
        return out[:P.N_NEUR], out[P.N_NEUR]


async def setup(dut):
    read_params(dut)
    cocotb.start_soon(Clock(dut.clk, 20, unit="ns").start())
    dut.ena.value = 1
    dut.ui_in.value = 0
    dut.uio_in.value = 0
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 10)
    dut.rst_n.value = 1
    await FallingEdge(dut.clk)
    host = Host(dut)
    cocotb.start_soon(host.monitor())
    return host


async def inference(host, W, xs, int4, zs, shift, load_w=True):
    """Full inference through the pins; checks y, skip count, SATURATED and ERROR."""
    await host.config(int4, zs, shift)
    if load_w:
        await host.load_weights(W, int4)
    await host.run(xs)
    ys, skips = await host.read_results()
    exp_y, exp_skips, exp_sat = model(W, xs, shift, zs)
    assert ys == exp_y, f"y={ys} expected {exp_y} (x={xs}, shift={shift}, zs={zs}, int4={int4})"
    assert skips == exp_skips, f"skip count {skips}, expected {exp_skips}"
    assert host.status(SATURATED) == exp_sat
    assert host.status(ERROR) == 0
    return ys


# ---------------------------------------------------------------- tests

@cocotb.test()
async def test_reset_and_idle(dut):
    host = await setup(dut)
    assert int(dut.uo_out.value) == (1 << READY), "after reset only READY is set"
    assert int(dut.uio_oe.value) == 0, "after reset the chip must not drive uio"
    await host.cmd(DIAG)
    assert int(dut.uio_oe.value) == 0xFF and int(dut.uio_out.value) == 0xA5, "DIAG must read 0xA5"
    await host.cmd(NOP)
    assert int(dut.uio_oe.value) == 0
    await host.cmd(READ, start=1)
    assert host.status(ERROR) == 1, "READ before any result must set ERROR"
    await host.cmd(CLEAR)
    await host.cmd(RUN)
    assert host.status(ERROR) == 1 and host.status(BUSY) == 0, "RUN without weights must set ERROR"
    await host.cmd(CLEAR)
    assert int(dut.uo_out.value) == (1 << READY)


@cocotb.test()
async def test_all_zero_input(dut):
    host = await setup(dut)
    for int4 in int4_modes():
        W = rand_weights(int4)
        for zs in (0, 1):
            await inference(host, W, [0] * P.N_IN, int4, zs, 0, load_w=(zs == 0))


@cocotb.test()
async def test_one_hot_input(dut):
    host = await setup(dut)
    for int4 in int4_modes():
        W = rand_weights(int4)
        for i in range(P.N_IN):
            xs = [0] * P.N_IN
            xs[i] = random.choice([1, 50, 127, -1, -128])
            await inference(host, W, xs, int4, 1, 0, load_w=(i == 0))


@cocotb.test()
async def test_dense_sparse_mix(dut):
    host = await setup(dut)
    for p_zero in (0.0, 0.25, 0.5, 0.75, 0.9):
        for _ in range(5):
            int4 = random.choice(int4_modes())
            await inference(host, rand_weights(int4), rand_inputs(p_zero), int4,
                            random.randint(0, 1), random.randint(0, 10))


@cocotb.test()
async def test_coefficient_sign(dut):
    host = await setup(dut)
    for int4 in int4_modes():
        lo, hi = (-8, 7) if int4 else (-128, 127)
        for wv in (lo, hi, -1, 1):
            for xv in (-128, 127, -1):
                neg = max(lo, min(hi, -wv))                # -(-128) does not fit, so use the nearest value
                W = [[wv if (n + i) % 2 == 0 else neg for i in range(P.N_IN)] for n in range(P.N_NEUR)]
                await inference(host, W, [xv] * P.N_IN, int4, 1, 4)


@cocotb.test()
async def test_clipping_threshold(dut):
    host = await setup(dut)
    int4 = int4_modes()[0]
    W = [[1] * P.N_IN for _ in range(P.N_NEUR)]
    for target in (125, 126, 127, 128, 129, 300):           # sum of x = target, shift 0
        xs = [0] * P.N_IN
        rest = target
        for i in range(P.N_IN):
            xs[i] = min(rest, 127)
            rest -= xs[i]
        await inference(host, W, xs, int4, 1, 0, load_w=(target == 125))
    lo = -8 if int4 else -128
    big = [[lo] * P.N_IN for _ in range(P.N_NEUR)]
    for shift in range(0, 16, 3):                           # largest sums (saturating) with every shift
        await inference(host, big, [-128] * P.N_IN, int4, 1, shift, load_w=(shift == 0))


@cocotb.test()
async def test_busy_state_requests(dut):
    host = await setup(dut)
    int4 = int4_modes()[0]
    W, xs = rand_weights(int4), rand_inputs(0.0)
    xs[0] = 100                                             # first feature is computed, so the chip is busy
    await host.config(int4, 1, 6)
    await host.load_weights(W, int4)
    for op in (LOAD_W, CONFIG, RUN, READ, LOAD_X):
        await host.cmd(RUN)
        await host.cmd(LOAD_X, xs[0] & 0xFF, start=1)       # chip is now computing (READY low)
        assert host.status(BUSY) == 1 and host.status(READY) == 0
        await host.cmd(op, 0x77)                            # a command it must refuse
        assert host.status(ERROR) == 1, f"opcode {op} while busy must set ERROR"
        for k in range(1, P.N_IN):                          # finish the inference normally
            await host.wait_for(READY)
            await host.cmd(LOAD_X, xs[k] & 0xFF, last=(k == P.N_IN - 1))
        await host.wait_for(DONE)
        ys, _ = await host.read_results()
        assert ys == model(W, xs, 6, 1)[0], "the refused command must not change the result"
        await host.cmd(CLEAR)
        assert host.status(ERROR) == 0
    await host.cmd(RUN)                                     # CLEAR stops a run and is not an error ...
    await host.cmd(LOAD_X, 5, start=1)
    await host.cmd(CLEAR)
    await host.wait_for(READY)
    assert int(dut.uo_out.value) & ((1 << BUSY) | (1 << DONE) | (1 << ERROR)) == 0
    await host.cmd(RUN)                                     # ... but the weights must be loaded again
    assert host.status(ERROR) == 1 and host.status(BUSY) == 0
    await host.cmd(CLEAR)
    await inference(host, W, xs, int4, 1, 6)


@cocotb.test()
async def test_malformed_commands(dut):
    host = await setup(dut)
    int4 = int4_modes()[0]
    W = rand_weights(int4)
    await host.config(int4, 1, 4)
    await host.load_weights(W, int4)
    bad = [
        ("bad precision 00", [(CONFIG, 0, 0, 0, 0b00)]),
        ("bad precision 11", [(CONFIG, 0, 0, 0, 0b11)]),
        ("feature without RUN", [(LOAD_X, 1, 1, 0, INT8)]),
        ("LAST on the first weight", [(LOAD_W, 1, 1, 1, INT4 if int4 else INT8)]),
        ("LAST on the first feature", [(RUN, 0, 0, 0, INT8), (LOAD_X, 1, 1, 1, INT8)]),
    ]
    if not P.INT4_EN:
        bad.append(("INT4 when INT4_EN=0", [(CONFIG, 0, 0, 0, INT4)]))
    if P.WBITS == 4:
        bad.append(("INT8 weight with 4-bit storage", [(CONFIG, 0, 0, 0, INT8), (LOAD_W, 1, 1, 0, INT8)]))
    for name, cmds in bad:
        for op, data, start, last, prec in cmds:
            await host.cmd(op, data, start, last, prec)
        assert host.status(ERROR) == 1, f"{name} must set ERROR"
        await host.cmd(CLEAR)
        await host.wait_for(READY)
        assert host.status(ERROR) == 0
    await host.load_weights(W, int4)                        # one byte too many after a full set
    await host.cmd(LOAD_W, 0x11, prec=INT4 if int4 else INT8)
    assert host.status(ERROR) == 1, "one weight byte too many must set ERROR"
    await host.cmd(CLEAR)
    await inference(host, rand_weights(int4), rand_inputs(0.5), int4, 1, 5)   # still works


@cocotb.test()
async def test_reset_mid_run(dut):
    host = await setup(dut)
    int4 = int4_modes()[0]
    await host.config(int4, 1, 3)
    await host.load_weights(rand_weights(int4), int4)
    await host.cmd(RUN)
    host.pins(LOAD_X, valid=1)
    dut.uio_in.value = 77
    await ClockCycles(dut.clk, 5)
    dut.rst_n.value = 0
    host.pins(NOP)
    await ClockCycles(dut.clk, 3)
    dut.rst_n.value = 1
    await ClockCycles(dut.clk, 2)
    await FallingEdge(dut.clk)
    assert int(dut.uo_out.value) == (1 << READY) and int(dut.uio_oe.value) == 0
    await inference(host, rand_weights(int4), rand_inputs(0.5), int4, 1, 5)


@cocotb.test()
async def test_random_regression(dut):
    host = await setup(dut)
    for _ in range(40):
        int4 = random.choice(int4_modes())
        await inference(host, rand_weights(int4), rand_inputs(random.choice([0, 0.25, 0.5, 0.75, 0.9])),
                        int4, random.randint(0, 1), random.randint(0, 15))


# ---------------------------------------------------------------- metrics for the report

@cocotb.test()
async def test_metric_cycles_and_skips(dut):
    """Compute cycles per inference and skipped products at each sparsity level, INT8 and INT4."""
    host = await setup(dut)
    for int4 in int4_modes():
        W = rand_weights(int4)
        await host.config(int4, 1, 6)
        await host.load_weights(W, int4)
        for p_zero in (0.0, 0.25, 0.5, 0.75, 0.9):
            cyc, skipped = [], []
            for _ in range(10):
                xs = rand_inputs(p_zero)
                cyc.append(compute_cycles(xs, int4, 1))
                await host.run(xs)
                ys, skips = await host.read_results()
                assert ys == model(W, xs, 6, 1)[0]
                skipped.append(skips * P.N_NEUR)
            total = P.N_IN * P.N_NEUR
            dense = compute_cycles([1] * P.N_IN, int4, 1)
            dut._log.info(f"METRIC {'INT4' if int4 else 'INT8'} sparsity {p_zero:.2f}: "
                          f"{sum(cyc) / len(cyc):.1f} compute cycles per inference (dense {dense}), "
                          f"skipped products {sum(skipped) / len(skipped):.1f} of {total}")


@cocotb.test(skip=GATES)
async def test_metric_check_cycle_count(dut):
    """The compute-cycle formula used for the metric matches the hardware (READY low count)."""
    host = await setup(dut)
    int4 = int4_modes()[0]
    W = rand_weights(int4)
    await host.config(int4, 1, 6)
    await host.load_weights(W, int4)
    for p_zero in (0.0, 0.5, 0.9):
        xs = rand_inputs(p_zero)
        await host.cmd(RUN)
        low = 0
        for k, v in enumerate(xs):
            await host.wait_for(READY)
            host.pins(LOAD_X, 1, int(k == 0), int(k == P.N_IN - 1))
            dut.uio_in.value = v & 0xFF
            for c in range(2 * P.N_NEUR * 12 + 8):
                await FallingEdge(dut.clk)
                if c == 1:
                    host.pins(LOAD_X, 0, int(k == 0), int(k == P.N_IN - 1))
                low += 1 - host.status(READY)
                if c > 3 and host.status(READY):
                    break
        await host.wait_for(DONE)
        assert low == compute_cycles(xs, int4, 1), f"READY was low {low} cycles, formula says {compute_cycles(xs, int4, 1)}"
        await host.read_results()


@cocotb.test(skip=GATES)
async def test_metric_switching(dut):
    """Switching proxy: bit toggles per clock in the MAC registers and the weight chain, skip on vs off."""
    host = await setup(dut)
    up = dut.user_project
    mac_regs = [up.macbank.x_r, up.macbank.A, up.macbank.Q] + [up.macbank.acc[n] for n in range(P.N_NEUR)]
    chain = [up.buffers.chain[k] for k in range(P.N_NEUR * P.N_IN)]
    count = {"on": False, "mac": 0, "chain": 0}

    def snap(regs):
        return [int(r.value) for r in regs]

    async def sampler():                                   # compares every clock cycle with the last
        prev_m, prev_c = snap(mac_regs), snap(chain)
        while True:
            await FallingEdge(dut.clk)
            now_m, now_c = snap(mac_regs), snap(chain)
            if count["on"]:
                count["mac"] += sum(bin(a ^ b).count("1") for a, b in zip(prev_m, now_m))
                count["chain"] += sum(bin(a ^ b).count("1") for a, b in zip(prev_c, now_c))
            prev_m, prev_c = now_m, now_c

    cocotb.start_soon(sampler())
    int4 = int4_modes()[0]
    W = rand_weights(int4)
    sets = [rand_inputs(0.5) for _ in range(10)]
    await host.config(int4, 1, 6)
    await host.load_weights(W, int4)
    for zs in (0, 1):
        await host.config(int4, zs, 6)
        count.update(mac=0, chain=0, on=True)
        for xs in sets:
            await host.run(xs)
            await host.read_results()
        count["on"] = False
        dut._log.info(f"METRIC switching, zero-skip {'on ' if zs else 'off'} at 50% zeros, {len(sets)} inferences: "
                      f"MAC register toggles {count['mac']}, weight-chain toggles {count['chain']}")


@cocotb.test()
async def test_metric_quantisation_error(dut):
    """Same real-valued layer in INT8 and INT4 on the chip, compared with a float reference."""
    host = await setup(dut)
    modes = int4_modes()
    shift = {0: 9, 1: 5}                                   # keep most outputs below the clip
    scale = {0: 127, 1: 7}
    err = {m: [] for m in modes}
    for _ in range(12):
        Wf = [[random.uniform(-1, 1) for _ in range(P.N_IN)] for _ in range(P.N_NEUR)]
        xs = rand_inputs(0.5)
        ref = [max(0.0, sum(Wf[n][i] * xs[i] for i in range(P.N_IN))) for n in range(P.N_NEUR)]
        for m in modes:
            Wq = [[round(w * scale[m]) for w in row] for row in Wf]
            ys = await inference(host, Wq, xs, m, 1, shift[m])
            deq = [y * (1 << shift[m]) / scale[m] for y in ys]
            err[m] += [abs(d - r) for d, r in zip(deq, ref)]
    for m in modes:
        dut._log.info(f"METRIC quantisation error {'INT4' if m else 'INT8'}: "
                      f"mean |y - float| = {sum(err[m]) / len(err[m]):.2f} (float units)")
