import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, Timer

N_NEUR = int(os.environ.get("N_NEUR", 2))
N_IN = int(os.environ.get("N_IN", 8))
INT4_EN = int(os.environ.get("INT4_EN", 1))
WBITS = int(os.environ.get("WBITS", 8))
N_W = N_NEUR * N_IN
INT4_ONLY = WBITS == 4


def s4(v):
    return v - 16 if v & 0x8 else v


def s8(v):
    return v - 256 if v & 0x80 else v


class Model:
    """Python copy of what mlp_buffers should hold."""

    def __init__(self):
        self.chain = [None] * N_W      # None = never loaded
        self.count = 0

    def load(self, byte, start, last, int4):
        use4 = INT4_EN and int4
        base = 0 if start else self.count
        nxt = base + (2 if use4 else 1)
        if (WBITS == 4 and not use4) or nxt > N_W or (last and nxt != N_W):
            return True
        new = [s4(byte & 0xF), s4(byte >> 4)] if use4 else [s8(byte)]
        for v in new:
            self.chain = self.chain[1:] + [v]
        self.count = nxt
        return False


async def reset(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    for s in ("data", "load_w", "start", "last", "int4_mode", "rotate", "invalidate"):
        getattr(dut, s).value = 0
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 3)
    dut.rst_n.value = 1
    await FallingEdge(dut.clk)
    return Model()


async def send_checked(dut, m, byte, start=0, last=0, int4=0):
    """One weight byte (a 1-cycle load_w pulse), then one idle cycle. Checks err against the model."""
    dut.data.value = byte
    dut.start.value = start
    dut.last.value = last
    dut.int4_mode.value = int4
    dut.load_w.value = 1
    exp_err = m.load(byte, start, last, int4)
    await Timer(1, unit="ns")
    assert int(dut.err.value) == exp_err, f"err={int(dut.err.value)} expected {int(exp_err)} (byte {byte:#04x})"
    await FallingEdge(dut.clk)
    dut.load_w.value = 0
    await FallingEdge(dut.clk)                    # an INT4 byte uses this cycle for its high nibble


async def load_set(dut, m, W_flat, int4):
    """Load a complete set of weights (feature-major list) with START and LAST."""
    if int4:
        data = [(W_flat[k] & 0xF) | ((W_flat[k + 1] & 0xF) << 4) for k in range(0, N_W, 2)]
    else:
        data = [v & 0xFF for v in W_flat]
    for k, b in enumerate(data):
        await send_checked(dut, m, b, start=(k == 0), last=(k == len(data) - 1), int4=int4)


async def read_by_rotating(dut):
    """Rotate the chain once all the way round, reading the head each time."""
    got = []
    dut.rotate.value = 1
    for _ in range(N_W):
        got.append(s8(int(dut.w_head.value)))
        await FallingEdge(dut.clk)
    dut.rotate.value = 0
    return got


def rand_set(int4):
    lo, hi = (-8, 7) if int4 else (-128, 127)
    return [random.randint(lo, hi) for _ in range(N_W)]


@cocotb.test()
async def test_full_flag_after_reset(dut):
    await reset(dut)
    assert dut.full.value == 0


@cocotb.test()
async def test_load_and_rotate(dut):
    """A loaded set comes out in load order, and is back in place after a full rotation."""
    m = await reset(dut)
    modes = [1] if INT4_ONLY else ([0, 1] if INT4_EN else [0])
    for int4 in modes:
        W = rand_set(int4)
        await load_set(dut, m, W, int4)
        assert dut.full.value == 1
        assert await read_by_rotating(dut) == W
        assert await read_by_rotating(dut) == W, "a full rotation must bring the chain back"


@cocotb.test(skip=(INT4_EN == 0))
async def test_int4_nibble_order(dut):
    m = await reset(dut)
    W = [7, -8] + [0] * (N_W - 2)                 # first byte 0x87: low nibble +7, high nibble -8
    await load_set(dut, m, W, 1)
    got = await read_by_rotating(dut)
    assert got[:2] == [7, -8]


@cocotb.test()
async def test_bad_bytes(dut):
    """Too many bytes, LAST on the wrong byte, INT8 into a 4-bit store: err, byte ignored."""
    m = await reset(dut)
    int4 = 1 if INT4_ONLY else 0
    W = rand_set(int4)
    await load_set(dut, m, W, int4)
    await send_checked(dut, m, 0x55, int4=int4)                   # one byte too many
    await send_checked(dut, m, 0x11, start=1, last=1, int4=int4)  # LAST on the first byte
    if INT4_ONLY:
        await send_checked(dut, m, 0x22, start=1, int4=0)        # INT8 byte into a 4-bit store
    assert await read_by_rotating(dut) == m.chain


@cocotb.test()
async def test_restart_and_invalidate(dut):
    m = await reset(dut)
    int4 = 1 if INT4_ONLY else 0
    await send_checked(dut, m, 0x12, start=1, int4=int4)          # half-finished set
    await send_checked(dut, m, 0x34, int4=int4)
    assert dut.full.value == 0
    W = rand_set(int4)
    await load_set(dut, m, W, int4)                               # START begins again
    assert dut.full.value == 1 and await read_by_rotating(dut) == W
    dut.invalidate.value = 1
    await FallingEdge(dut.clk)
    dut.invalidate.value = 0
    assert dut.full.value == 0, "invalidate must clear full"


@cocotb.test()
async def test_random_loads(dut):
    m = await reset(dut)
    for k in range(400):
        int4 = 1 if INT4_ONLY and random.random() < 0.8 else random.randint(0, 1)
        await send_checked(dut, m, random.randint(0, 255), start=int(random.random() < 0.1),
                           last=int(random.random() < 0.08), int4=int4)
        assert int(dut.full.value) == (m.count == N_W)
        if m.count == N_W and random.random() < 0.3:
            assert await read_by_rotating(dut) == m.chain
