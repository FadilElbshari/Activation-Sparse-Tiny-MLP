import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, RisingEdge, Timer

N_NEUR = int(os.environ.get("N_NEUR", 2))
N_IN = int(os.environ.get("N_IN", 8))
INT4_EN = int(os.environ.get("INT4_EN", 1))

NOP, CONFIG, LOAD_W, LOAD_X, RUN, READ, CLEAR, DIAG = range(8)
INT8, INT4 = 0b10, 0b01
PULSES = ("load_w", "load_x", "run", "clear", "write_cmd", "read_cmd", "err")


class Host:
    """Drives the pins like the real host, plays the other modules, and records every pulse."""

    def __init__(self, dut):
        self.dut = dut
        self.driving = True          # host drives uio_in
        self.events = []             # (pulse, data, start, last)
        self.ys = [0] * N_NEUR       # results the "macbank" returns

    async def monitor(self):
        while True:
            await FallingEdge(self.dut.clk)
            await Timer(1, unit="ns")
            if self.driving:
                assert int(self.dut.uio_oe.value) == 0, "bus contention: chip drives uio while the host does"
            for p in PULSES:
                if getattr(self.dut, p).value == 1:
                    self.events.append((p, int(self.dut.data.value), int(self.dut.start.value),
                                        int(self.dut.last.value)))
            self.dut.y_byte.value = self.ys[int(self.dut.rd_sel.value)]

    def pins(self, op, valid=0, start=0, last=0, prec=INT8):
        self.dut.ui_in.value = (op << 5) | (prec << 3) | (valid << 2) | (last << 1) | start

    async def set_op(self, op):
        """Change opcode with a safe bus turnaround."""
        if op in (READ, DIAG) and self.driving:
            self.driving = False
            self.dut.uio_in.value = 0
            await FallingEdge(self.dut.clk)
        if op not in (READ, DIAG) and not self.driving:
            self.pins(op)
            await ClockCycles(self.dut.clk, 2)
            await FallingEdge(self.dut.clk)
            self.driving = True
        self.pins(op)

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
    for s in ("busy", "done", "error", "saturated", "y_byte", "skip_cnt"):
        getattr(dut, s).value = 0
    dut.ready.value = 1
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 3)
    dut.rst_n.value = 1
    await FallingEdge(dut.clk)
    host = Host(dut)
    cocotb.start_soon(host.monitor())
    return host


def names(events):
    return sorted(e[0] for e in events)


def uo(dut, bit):
    return (int(dut.uo_out.value) >> bit) & 1


@cocotb.test()
async def test_reset_and_status_pins(dut):
    await setup(dut)
    assert int(dut.uio_oe.value) == 0
    assert int(dut.uo_out.value) == 0b0000_0001            # READY only
    assert (dut.zero_skip_en.value, dut.int4_mode.value, int(dut.shift.value)) == (1, 0, 0)
    for _ in range(40):
        v = {s: random.randint(0, 1) for s in ("busy", "ready", "done", "error", "saturated")}
        for s, x in v.items():
            getattr(dut, s).value = x
        await Timer(1, unit="ns")
        exp = (v["saturated"] << 5) | (v["error"] << 3) | (v["done"] << 2) | (v["busy"] << 1) | v["ready"]
        assert int(dut.uo_out.value) == exp
        await FallingEdge(dut.clk)


@cocotb.test()
async def test_one_pulse_per_valid(dut):
    host = await setup(dut)
    for _ in range(20):
        byte, start, last, high = random.randint(0, 255), random.randint(0, 1), random.randint(0, 1), random.randint(2, 6)
        await host.send(LOAD_W, byte, start, last, high=high)
        assert host.take() == [("load_w", byte, start, last), ("write_cmd", byte, start, last)], \
            f"VALID high for {high} cycles must give exactly one load_w"


@cocotb.test()
async def test_each_opcode(dut):
    host = await setup(dut)
    expected = {NOP: [], LOAD_X: ["load_x"], RUN: ["run"], CLEAR: ["clear"], DIAG: [],
                CONFIG: ["write_cmd"], LOAD_W: ["load_w", "write_cmd"], READ: ["read_cmd"]}
    for op, exp in expected.items():
        await host.send(op, 0x10)
        assert names(host.take()) == sorted(exp), f"opcode {op}"


@cocotb.test()
async def test_config(dut):
    host = await setup(dut)
    await host.send(CONFIG, 0b0_0101, prec=INT8)           # shift 5, zero-skip off, INT8
    assert (int(dut.shift.value), dut.zero_skip_en.value, dut.int4_mode.value) == (5, 0, 0)
    host.take()
    await host.send(CONFIG, 0b1_1100, prec=INT4)           # shift 12, zero-skip on, INT4
    if INT4_EN:
        assert (int(dut.shift.value), dut.zero_skip_en.value, dut.int4_mode.value) == (12, 1, 1)
        assert "err" not in names(host.take())
        assert (int(dut.uo_out.value) >> 6) & 1 == 1, "INT4 status pin"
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
    await host.send(CONFIG, 0b0_1111)
    assert names(host.take()) == ["write_cmd", "write_cmd"], "no weight load while busy, but mlp_ctrl must hear about it"
    assert int(dut.shift.value) == 0, "CONFIG must be ignored while busy"
    await host.send(LOAD_X, 0x44)
    assert names(host.take()) == ["load_x"], "features pass through: mlp_ctrl decides"


@cocotb.test()
async def test_read_sequence(dut):
    host = await setup(dut)
    host.ys = [random.randint(0, 127) for _ in range(N_NEUR)]
    dut.skip_cnt.value = 3
    dut.done.value = 1
    expected = host.ys + [3, 0]                            # y[0..N-1], skip count, then 0
    for k, exp in enumerate(expected):
        await host.send(READ, start=(k == 0))
        assert int(dut.uio_oe.value) == 0xFF
        assert int(dut.uio_out.value) == exp, f"read byte {k}: got {int(dut.uio_out.value)}, expected {exp}"
        assert uo(dut, 4) == 1, "RD_VALID must be set"
    assert names(host.take()) == ["read_cmd"] * len(expected)
    await host.send(READ, start=1)                         # START goes back to byte 0
    assert int(dut.uio_out.value) == host.ys[0]
    await host.send(NOP)
    assert int(dut.uio_oe.value) == 0 and uo(dut, 4) == 0
    dut.done.value = 0
    await host.send(READ, start=1)
    assert uo(dut, 4) == 0, "RD_VALID must stay low before done"


@cocotb.test()
async def test_first_read_after_clear_or_run(dut):
    """After CLEAR or RUN the next READ starts at y[0] even without START."""
    host = await setup(dut)
    host.ys = [random.randint(1, 127) for _ in range(N_NEUR)]
    dut.done.value = 1
    for cmd in (CLEAR, RUN):
        await host.send(READ, start=1)
        await host.send(READ)
        await host.send(cmd)
        await host.send(READ)
        assert int(dut.uio_out.value) == host.ys[0], f"first READ after opcode {cmd} must give y[0]"


@cocotb.test()
async def test_diag_and_turnaround(dut):
    host = await setup(dut)
    for _ in range(3):
        await host.set_op(DIAG)
        await ClockCycles(dut.clk, 2)
        await Timer(1, unit="ns")
        assert int(dut.uio_oe.value) == 0xFF and int(dut.uio_out.value) == 0xA5
        await host.send(LOAD_X, 0x5A)                      # set_op waits for the turnaround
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