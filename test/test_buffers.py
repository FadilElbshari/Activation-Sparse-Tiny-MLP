import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, Timer

N_NEUR = int(os.environ.get("N_NEUR", 4))
N_IN = int(os.environ.get("N_IN", 8))
INT4_EN = int(os.environ.get("INT4_EN", 1))
WBITS = int(os.environ.get("WBITS", 8))
N_W = N_NEUR * N_IN


def s4(v):
    return v - 16 if v & 0x8 else v


def s8(v):
    return v - 256 if v & 0x80 else v


class Model:
    """Python copy of what mlp_buffers should do."""

    def __init__(self):
        self.w = [0] * N_W
        self.x = [0] * N_IN
        self.wp = 0
        self.xp = 0

    def load_w(self, byte, start, last, int4):
        use4 = INT4_EN and int4
        base = 0 if start else self.wp
        nxt = base + (2 if use4 else 1)
        if (WBITS == 4 and not use4) or nxt > N_W or (last and nxt != N_W):
            return True                      # bad byte: ignored
        if use4:
            self.w[base] = s4(byte & 0xF)
            self.w[base + 1] = s4(byte >> 4)
        else:
            self.w[base] = s8(byte)
        self.wp = nxt
        return False

    def load_x(self, byte, start, last):
        base = 0 if start else self.xp
        nxt = base + 1
        if nxt > N_IN or (last and nxt != N_IN):
            return True
        self.x[base] = s8(byte)
        self.xp = nxt
        return False


async def reset(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    for s in ("data", "load_w", "load_x", "start", "last", "int4_mode", "idx"):
        getattr(dut, s).value = 0
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 3)
    dut.rst_n.value = 1
    await FallingEdge(dut.clk)
    return Model()


async def send(dut, m, kind, byte, start=0, last=0, int4=0):
    """Send one byte (one clock cycle) and check err against the model."""
    dut.data.value = byte
    dut.start.value = start
    dut.last.value = last
    dut.int4_mode.value = int4
    if kind == "w":
        dut.load_w.value = 1
        exp_err = m.load_w(byte, start, last, int4)
    else:
        dut.load_x.value = 1
        exp_err = m.load_x(byte, start, last)
    await FallingEdge(dut.clk)
    dut.load_w.value = 0
    dut.load_x.value = 0
    assert int(dut.err.value) == exp_err, \
        f"err={int(dut.err.value)} expected {int(exp_err)} ({kind} byte {byte:#04x} start={start} last={last} int4={int4})"


async def check_all(dut, m):
    """Read every column and compare with the model."""
    for i in range(N_IN):
        dut.idx.value = i
        await Timer(1, unit="ns")
        assert s8(int(dut.x_out.value)) == m.x[i], f"x[{i}]={s8(int(dut.x_out.value))} expected {m.x[i]}"
        col = int(dut.w_col.value)
        for n in range(N_NEUR):
            got = s8((col >> (8 * n)) & 0xFF)
            assert got == m.w[n * N_IN + i], f"w[{n}][{i}]={got} expected {m.w[n * N_IN + i]}"
    await FallingEdge(dut.clk)


async def load_all_w(dut, m, int4):
    nbytes = N_W // 2 if int4 else N_W
    for b in range(nbytes):
        await send(dut, m, "w", random.randint(0, 255), start=(b == 0), last=(b == nbytes - 1), int4=int4)


async def load_all_x(dut, m):
    for b in range(N_IN):
        await send(dut, m, "x", random.randint(0, 255), start=(b == 0), last=(b == N_IN - 1))


@cocotb.test()
async def test_reset_values(dut):
    m = await reset(dut)
    await check_all(dut, m)


@cocotb.test()
async def test_int8_load(dut):
    m = await reset(dut)
    await load_all_w(dut, m, int4=0)     # with WBITS=4 every byte must give err
    await load_all_x(dut, m)
    await check_all(dut, m)


@cocotb.test(skip=(INT4_EN == 0))
async def test_int4_load(dut):
    m = await reset(dut)
    await send(dut, m, "w", 0x87, start=1, int4=1)    # low nibble 7 -> w[0]=+7, high nibble 8 -> w[1]=-8
    dut.idx.value = 0
    await Timer(1, unit="ns")
    assert s8(int(dut.w_col.value) & 0xFF) == 7
    dut.idx.value = 1
    await Timer(1, unit="ns")
    assert s8(int(dut.w_col.value) & 0xFF) == -8
    await FallingEdge(dut.clk)
    await load_all_w(dut, m, int4=1)
    await check_all(dut, m)


@cocotb.test()
async def test_overflow_and_last(dut):
    m = await reset(dut)
    int4 = 1 if WBITS == 4 else 0
    await load_all_w(dut, m, int4)
    await send(dut, m, "w", 0x55, int4=int4)          # one byte too many
    await load_all_x(dut, m)
    await send(dut, m, "x", 0x55)                     # one feature too many
    await send(dut, m, "w", 0x11, start=1, int4=int4)
    await send(dut, m, "w", 0x22, last=1, int4=int4)  # last far too early
    await send(dut, m, "x", 0x33, start=1)
    await send(dut, m, "x", 0x44, last=1)             # last far too early
    await check_all(dut, m)


@cocotb.test()
async def test_start_restarts(dut):
    m = await reset(dut)
    int4 = 1 if WBITS == 4 else 0
    for b in (0x10, 0x20, 0x30):
        await send(dut, m, "w", b, start=(b == 0x10), int4=int4)
    await send(dut, m, "w", 0x7F, start=1, int4=int4)   # back to position 0
    await check_all(dut, m)


@cocotb.test()
async def test_random_ops(dut):
    m = await reset(dut)
    for k in range(600):
        kind = random.choice("wx")
        await send(dut, m, kind, random.randint(0, 255),
                   start=int(random.random() < 0.15),
                   last=int(random.random() < 0.1),
                   int4=random.randint(0, 1))
        if k % 50 == 0:
            await check_all(dut, m)
    await check_all(dut, m)


@cocotb.test()
async def test_reset_clears(dut):
    m = await reset(dut)
    await load_all_x(dut, m)
    await load_all_w(dut, m, int4=1 if WBITS == 4 else 0)
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 2)
    dut.rst_n.value = 1
    await FallingEdge(dut.clk)
    m = Model()
    await check_all(dut, m)
    await send(dut, m, "x", 0x12)       # no start: must still go to position 0 after reset
    await check_all(dut, m)