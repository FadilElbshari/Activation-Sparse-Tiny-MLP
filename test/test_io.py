import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, RisingEdge

N_NEUR = int(os.environ.get("N_NEUR", 4))
N_IN = int(os.environ.get("N_IN", 8))
INT4_EN = int(os.environ.get("INT4_EN", 1))

NOP, CONFIG, LOAD_W, LOAD_X, RUN, READ, CLEAR, DIAG = range(8)
INT8, INT4 = 0b10, 0b01
PULSES = ("load_w", "load_x", "run", "clear", "write_cmd", "read_cmd", "err")


class Host:
    """Drives the pins like the real host and records every pulse mlp_io produces."""

    def __init__(self, dut):
        self.dut = dut
        self.driving = True          # host drives uio_in
        self.op = NOP
        self.events = []             # (pulse name, data, start, last)

    async def monitor(self):
        while True:
            await RisingEdge(self.dut.clk)
            if self.driving:
                assert int(self.dut.uio_oe.value) == 0, "bus contention: chip drives uio while the host does"
            for p in PULSES:
                if getattr(self.dut, p).value == 1:
                    self.events.append((p, int(self.dut.data.value), int(self.dut.start.value),
                                        int(self.dut.last.value)))

    def pins(self, op, valid=0, start=0, last=0, prec=INT8):
        self.dut.ui_in.value = (op << 5) | (prec << 3) | (valid << 2) | (last << 1) | start

    async def set_op(self, op):
        """Change opcode with a safe bus turnaround."""
        if op in (READ, DIAG) and self.driving:
            self.driving = False                     # release the bus first
            self.dut.uio_in.value = 0
            await FallingEdge(self.dut.clk)
        if op not in (READ, DIAG) and not self.driving:
            self.pins(op)
            self.op = op
            await ClockCycles(self.dut.clk, 2)       # let the chip release the bus
            await FallingEdge(self.dut.clk)
            self.driving = True
        self.pins(op)
        self.op = op

    async def send(self, op, data=0, start=0, last=0, prec=INT8, high=2):
        """One command: VALID high for `high` cycles, then low for 2."""
        await self.set_op(op)
        if self.driving:
            self.dut.uio_in.value = data
        self.pins(op, 1, start, last, prec)
        await ClockCycles(self.dut.clk, high)
        await FallingEdge(self.dut.clk)
        self.pins(op, 0, start, last, prec)
        await ClockCycles(self.dut.clk, 2)
        await FallingEdge(self.dut.clk)

    def take(self):
        ev, self.events = self.events, []
        return ev


async def setup(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.ui_in.value = 0
    dut.uio_in.value = 0
    for s in ("busy", "done", "error", "saturated", "y", "skip_cnt"):
        getattr(dut, s).value = 0
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 3)
    dut.rst_n.value = 1
    await FallingEdge(dut.clk)
    host = Host(dut)
    cocotb.start_soon(host.monitor())
    return host


def names(events):
    return [e[0] for e in events]


@cocotb.test()
async def test_reset_and_status_pins(dut):
    await setup(dut)
    assert int(dut.uio_oe.value) == 0
    assert int(dut.uo_out.value) == 0b0000_0001            # only READY
    assert dut.zero_skip_en.value == 1 and dut.int4_mode.value == 0 and int(dut.shift.value) == 0
    for busy in (0, 1):
        for done in (0, 1):
            for error in (0, 1):
                for sat in (0, 1):
                    dut.busy.value, dut.done.value, dut.error.value, dut.saturated.value = busy, done, error, sat
                    await FallingEdge(dut.clk)
                    exp = (sat << 5) | (error << 3) | (done << 2) | (busy << 1) | (1 - busy)
                    assert int(dut.uo_out.value) == exp


@cocotb.test()
async def test_one_pulse_per_valid(dut):
    host = await setup(dut)
    for k in range(20):
        byte, start, last, high = random.randint(0, 255), random.randint(0, 1), random.randint(0, 1), random.randint(1, 6)
        await host.send(LOAD_W, byte, start, last, high=high)
        assert host.take() == [("load_w", byte, start, last), ("write_cmd", byte, start, last)], \
            f"VALID high for {high} cycles must give exactly one load_w"


@cocotb.test()
async def test_each_opcode(dut):
    host = await setup(dut)
    expected = {NOP: [], LOAD_X: ["load_x", "write_cmd"], RUN: ["run"], CLEAR: ["clear"],
                DIAG: [], CONFIG: ["write_cmd"]}
    for op, exp in expected.items():
        await host.send(op, 0x10)
        assert sorted(names(host.take())) == sorted(exp), f"opcode {op}"


@cocotb.test()
async def test_config(dut):
    host = await setup(dut)
    await host.send(CONFIG, 0b0_0101, prec=INT8)             # shift 5, zero-skip off, INT8
    assert (int(dut.shift.value), dut.zero_skip_en.value, dut.int4_mode.value) == (5, 0, 0)
    host.take()
    await host.send(CONFIG, 0b1_1100, prec=INT4)             # shift 12, zero-skip on, INT4
    if INT4_EN:
        assert (int(dut.shift.value), dut.zero_skip_en.value, dut.int4_mode.value) == (12, 1, 1)
        assert "err" not in names(host.take())
    else:
        assert "err" in names(host.take()), "INT4 must be rejected when INT4_EN=0"
        assert (int(dut.shift.value), dut.int4_mode.value) == (5, 0)
    before = (int(dut.shift.value), int(dut.zero_skip_en.value), int(dut.int4_mode.value))
    for bad in (0b00, 0b11):
        await host.send(CONFIG, 0b0_0011, prec=bad)
        assert "err" in names(host.take()), f"precision code {bad:02b} must give err"
        assert (int(dut.shift.value), int(dut.zero_skip_en.value), int(dut.int4_mode.value)) == before


@cocotb.test()
async def test_busy_blocks_writes(dut):
    host = await setup(dut)
    dut.busy.value = 1
    await host.send(LOAD_W, 0x33)
    await host.send(LOAD_X, 0x44)
    await host.send(CONFIG, 0b0_1111)
    assert sorted(names(host.take())) == ["write_cmd"] * 3, "no loads while busy, but mlp_ctrl must hear about them"
    assert int(dut.shift.value) == 0, "CONFIG must be ignored while busy"


@cocotb.test()
async def test_read_sequence(dut):
    host = await setup(dut)
    ys = [random.randint(0, 127) for _ in range(N_NEUR)]
    dut.y.value = sum(v << (8 * n) for n, v in enumerate(ys))
    dut.skip_cnt.value = 3
    dut.done.value = 1
    expected = ys + [3, 0]                                   # y[0..N-1], skip count, then 0
    for k, exp in enumerate(expected):
        await host.send(READ, start=(k == 0))
        assert int(dut.uio_oe.value) == 0xFF
        assert int(dut.uio_out.value) == exp, f"read byte {k}: got {int(dut.uio_out.value)}, expected {exp}"
        assert int(dut.uo_out.value) >> 4 & 1 == 1, "RD_VALID must be set"
    assert names(host.take()) == ["read_cmd"] * len(expected)
    await host.send(READ, start=1)                           # START goes back to byte 0
    assert int(dut.uio_out.value) == ys[0]
    await host.send(NOP)
    assert int(dut.uio_oe.value) == 0 and int(dut.uo_out.value) >> 4 & 1 == 0
    dut.done.value = 0
    await host.send(READ, start=1)
    assert int(dut.uo_out.value) >> 4 & 1 == 0, "RD_VALID must stay low before done"


@cocotb.test()
async def test_clear_resets_read_pointer(dut):
    host = await setup(dut)
    ys = [random.randint(0, 127) for _ in range(N_NEUR)]
    dut.y.value = sum(v << (8 * n) for n, v in enumerate(ys))
    dut.done.value = 1
    await host.send(READ, start=1)
    await host.send(READ)
    await host.send(CLEAR)
    await host.send(READ)                                    # no START: still byte 0 after CLEAR
    assert int(dut.uio_out.value) == ys[0]


@cocotb.test()
async def test_diag_and_turnaround(dut):
    host = await setup(dut)
    for _ in range(3):
        await host.set_op(DIAG)
        await ClockCycles(dut.clk, 2)
        assert int(dut.uio_oe.value) == 0xFF and int(dut.uio_out.value) == 0xA5
        await host.send(LOAD_X, 0x5A)                        # set_op waits for the turnaround
        assert int(dut.uio_oe.value) == 0
    assert "load_x" in names(host.take())


@cocotb.test()
async def test_reset_mid_command(dut):
    host = await setup(dut)
    host.pins(LOAD_W, valid=1)
    await ClockCycles(dut.clk, 1)
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 2)
    host.pins(NOP)
    dut.rst_n.value = 1
    await ClockCycles(dut.clk, 3)
    await FallingEdge(dut.clk)
    host.take()
    assert int(dut.uio_oe.value) == 0 and int(dut.uo_out.value) == 1
    await host.send(RUN)
    assert names(host.take()) == ["run"]