import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge

N_NEUR = int(os.environ.get("N_NEUR", 4))
N_IN = int(os.environ.get("N_IN", 8))
ACCW = int(os.environ.get("ACCW", 20))
ZERO_SKIP = int(os.environ.get("ZERO_SKIP", 1))


def golden(xs, W, shift, zs):
    lo, hi = -(1 << (ACCW - 1)), (1 << (ACCW - 1)) - 1
    acc = [0] * N_NEUR
    skips, sat = 0, False
    for i, x in enumerate(xs):
        if ZERO_SKIP and zs and x == 0:
            skips += 1
            continue
        for n in range(N_NEUR):
            s = acc[n] + W[n][i] * x
            if s > hi or s < lo:
                sat = True
                s = max(lo, min(hi, s))
            acc[n] = s
    y = [min(127, max(0, a) >> shift) for a in acc]
    return y, skips, sat


def pack_col(W, i):
    v = 0
    for n in range(N_NEUR):
        v |= (W[n][i] & 0xFF) << (8 * n)
    return v


async def reset(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    for s in ("clear", "step", "finish", "zero_skip_en", "shift", "x", "w_col"):
        getattr(dut, s).value = 0
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 3)
    dut.rst_n.value = 1
    await FallingEdge(dut.clk)


async def infer(dut, xs, W, shift, zs, gaps=False):
    dut.zero_skip_en.value = zs
    dut.shift.value = shift
    dut.clear.value = 1
    await FallingEdge(dut.clk)
    dut.clear.value = 0
    for i, x in enumerate(xs):
        dut.step.value = 1
        dut.x.value = x & 0xFF
        dut.w_col.value = pack_col(W, i)
        await FallingEdge(dut.clk)
        if gaps and random.random() < 0.3:          # idle cycles between steps
            dut.step.value = 0
            await FallingEdge(dut.clk)
    dut.step.value = 0
    dut.finish.value = 1
    await FallingEdge(dut.clk)
    dut.finish.value = 0
    for _ in range(5):
        if dut.done.value == 1:
            break
        await FallingEdge(dut.clk)
    assert dut.done.value == 1, "done never pulsed"

    yv = int(dut.y.value)
    y = [(yv >> (8 * n)) & 0xFF for n in range(N_NEUR)]
    exp_y, exp_skip, exp_sat = golden(xs, W, shift, zs)
    assert y == exp_y, f"y={y} expected {exp_y} (x={xs}, shift={shift}, zs={zs})"
    assert int(dut.skip_cnt.value) == exp_skip, f"skip_cnt={int(dut.skip_cnt.value)} expected {exp_skip}"
    assert int(dut.saturated.value) == exp_sat, f"saturated={int(dut.saturated.value)} expected {exp_sat}"
    await FallingEdge(dut.clk)
    assert dut.done.value == 0, "done must be a 1-cycle pulse"
    return y


def rand_w():
    return [[random.randint(-128, 127) for _ in range(N_IN)] for _ in range(N_NEUR)]


@cocotb.test()
async def test_all_zero(dut):
    await reset(dut)
    for zs in (0, 1):
        await infer(dut, [0] * N_IN, rand_w(), 0, zs)


@cocotb.test()
async def test_one_hot(dut):
    await reset(dut)
    for i in range(N_IN):
        xs = [0] * N_IN
        xs[i] = random.choice([1, 5, 100, 127, -1, -128])
        await infer(dut, xs, rand_w(), random.randint(0, 6), 1)


@cocotb.test()
async def test_extremes_and_saturation(dut):
    await reset(dut)
    W = [[-128] * N_IN for _ in range(N_NEUR)]
    await infer(dut, [-128] * N_IN, W, 0, 1)    # large positive: clipped to 127, saturates if ACCW small
    await infer(dut, [127] * N_IN, W, 0, 1)     # large negative: ReLU gives 0
    W = [[127] * N_IN for _ in range(N_NEUR)]
    await infer(dut, [127] * N_IN, W, 15, 1)    # max shift


@cocotb.test()
async def test_skip_matches_dense(dut):
    await reset(dut)
    for _ in range(50):
        xs = [0 if random.random() < 0.5 else random.randint(-128, 127) for _ in range(N_IN)]
        W, shift = rand_w(), random.randint(0, 12)
        y_skip = await infer(dut, xs, W, shift, 1)
        y_dense = await infer(dut, xs, W, shift, 0)
        assert y_skip == y_dense, "skipping changed the result"


@cocotb.test()
async def test_random(dut):
    await reset(dut)
    for _ in range(300):
        p0 = random.choice([0.0, 0.25, 0.5, 0.75, 0.9])
        xs = [0 if random.random() < p0 else random.randint(-128, 127) for _ in range(N_IN)]
        await infer(dut, xs, rand_w(), random.randint(0, 15), random.randint(0, 1), gaps=True)


@cocotb.test()
async def test_reset_mid_inference(dut):
    await reset(dut)
    dut.step.value = 1
    dut.x.value = 50
    dut.w_col.value = pack_col(rand_w(), 0)
    await ClockCycles(dut.clk, 3)
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 2)
    assert int(dut.y.value) == 0 and int(dut.skip_cnt.value) == 0 and dut.saturated.value == 0
    dut.rst_n.value = 1
    dut.step.value = 0
    await FallingEdge(dut.clk)
    await infer(dut, [random.randint(-128, 127) for _ in range(N_IN)], rand_w(), 4, 1)