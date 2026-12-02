import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, Timer

N_NEUR = int(os.environ.get("N_NEUR", 2))
N_IN = int(os.environ.get("N_IN", 8))
ACCW = int(os.environ.get("ACCW", 16))
CONTROLS = ("clear", "take_x", "prod_start", "bit_step", "bit_last", "acc_add", "skip_inc",
            "n_sel", "int4_mode", "x_in", "w_in", "shift", "rd_sel")


def sat(v):
    lo, hi = -(1 << (ACCW - 1)), (1 << (ACCW - 1)) - 1
    return max(lo, min(hi, v)), (v < lo or v > hi)


def to_signed(v, bits):
    return v - (1 << bits) if v & (1 << (bits - 1)) else v


async def reset(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    for s in CONTROLS:
        getattr(dut, s).value = 0
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 3)
    dut.rst_n.value = 1
    await FallingEdge(dut.clk)


async def pulse(dut, name, cycles=1):
    getattr(dut, name).value = 1
    for _ in range(cycles):
        await FallingEdge(dut.clk)
    getattr(dut, name).value = 0


async def mac(dut, x, w, n, int4):
    """One product, exactly as mlp_ctrl sequences it: take_x, LOADW, BITS, ACC."""
    dut.int4_mode.value = int4
    dut.n_sel.value = n
    dut.x_in.value = x & 0xFF
    await pulse(dut, "take_x")
    dut.w_in.value = w & 0xFF
    await pulse(dut, "prod_start")
    nbits = 4 if int4 else 8
    dut.bit_step.value = 1
    for k in range(nbits):
        dut.bit_last.value = int(k == nbits - 1)
        await FallingEdge(dut.clk)
    dut.bit_step.value = 0
    dut.bit_last.value = 0
    await pulse(dut, "acc_add")


def acc_value(dut, n):
    return to_signed(int(dut.acc[n].value), ACCW)


async def y_value(dut, n):
    dut.rd_sel.value = n
    await Timer(1, unit="ns")
    return int(dut.y_byte.value)


@cocotb.test()
async def test_multiplier_corners_and_random(dut):
    """x*w for all corner pairs and 3000 random pairs, INT8 and INT4."""
    await reset(dut)
    corners8 = [-128, -127, -64, -1, 0, 1, 2, 63, 127]
    corners4 = [-8, -7, -1, 0, 1, 7]
    pairs = [(x, w, 0) for x in corners8 for w in corners8] + [(x, w, 1) for x in corners8 for w in corners4]
    pairs += [(random.randint(-128, 127), random.randint(-128, 127), 0) for _ in range(1500)]
    pairs += [(random.randint(-128, 127), random.randint(-8, 7), 1) for _ in range(1500)]
    for x, w, int4 in pairs:
        await pulse(dut, "clear")
        await mac(dut, x, w, 0, int4)
        exp, _ = sat(x * w)
        assert acc_value(dut, 0) == exp, f"{x} * {w} (int4={int4}): got {acc_value(dut, 0)}, expected {exp}"


@cocotb.test()
async def test_int4_exhaustive(dut):
    """Every 8-bit x times every 4-bit w."""
    await reset(dut)
    for x in range(-128, 128):
        for w in range(-8, 8):
            await pulse(dut, "clear")
            await mac(dut, x, w, 0, 1)
            assert acc_value(dut, 0) == x * w, f"INT4 {x} * {w}"


@cocotb.test()
async def test_accumulate_saturate_and_output(dut):
    """Full dot products per neuron, with saturation, then ReLU -> shift -> clip."""
    await reset(dut)
    for trial in range(60):
        int4 = random.randint(0, 1)
        lo, hi = (-8, 7) if int4 else (-128, 127)
        big = trial % 4 == 0                                   # push towards saturation
        W = [[(lo if random.random() < 0.5 else hi) if big else random.randint(lo, hi) for _ in range(N_IN)]
             for _ in range(N_NEUR)]
        xs = [random.choice([-128, 127]) if big else random.randint(-128, 127) for _ in range(N_IN)]
        shift = random.randint(0, 15)
        dut.shift.value = shift
        await pulse(dut, "clear")
        acc, any_sat = [0] * N_NEUR, False
        for i in range(N_IN):
            for n in range(N_NEUR):
                await mac(dut, xs[i], W[n][i], n, int4)
                acc[n], s = sat(acc[n] + W[n][i] * xs[i])
                any_sat = any_sat or s
        for n in range(N_NEUR):
            assert acc_value(dut, n) == acc[n], f"acc[{n}]={acc_value(dut, n)} expected {acc[n]}"
            exp_y = min(127, max(0, acc[n]) >> shift)
            assert await y_value(dut, n) == exp_y, f"y[{n}] expected {exp_y}"
        assert int(dut.saturated.value) == any_sat
        await FallingEdge(dut.clk)


@cocotb.test()
async def test_skip_count_and_hold(dut):
    """skip_inc counts; a skipped feature leaves x_r, A and Q unchanged."""
    await reset(dut)
    await pulse(dut, "clear")
    await mac(dut, 37, -5, 0, 0)
    before = (int(dut.x_r.value), int(dut.A.value), int(dut.Q.value))
    dut.x_in.value = 0
    for k in range(N_IN):
        await pulse(dut, "skip_inc")
    assert int(dut.skip_cnt.value) == N_IN
    assert (int(dut.x_r.value), int(dut.A.value), int(dut.Q.value)) == before, "MAC registers must hold"
    await pulse(dut, "clear")
    assert int(dut.skip_cnt.value) == 0 and dut.saturated.value == 0
    for n in range(N_NEUR):
        assert acc_value(dut, n) == 0


@cocotb.test()
async def test_reset_mid_product(dut):
    await reset(dut)
    dut.x_in.value = 99
    await pulse(dut, "take_x")
    dut.w_in.value = 0x55
    await pulse(dut, "prod_start")
    dut.bit_step.value = 1
    await ClockCycles(dut.clk, 3)
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 2)
    dut.bit_step.value = 0
    dut.rst_n.value = 1
    await FallingEdge(dut.clk)
    for n in range(N_NEUR):
        assert acc_value(dut, n) == 0 and await y_value(dut, n) == 0
    await mac(dut, -100, 100, 0, 0)
    assert acc_value(dut, 0) == sat(-10000)[0]
