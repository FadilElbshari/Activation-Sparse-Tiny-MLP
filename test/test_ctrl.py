import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, Timer

N_NEUR = int(os.environ.get("N_NEUR", 2))
N_IN = int(os.environ.get("N_IN", 8))
ZERO_SKIP = int(os.environ.get("ZERO_SKIP", 1))

PULSE_INPUTS = ("run", "clear", "write_cmd", "load_x", "read_cmd", "ext_err", "last", "x_zero")
OUTPUTS = ("rotate", "invalidate", "mac_clear", "take_x", "prod_start", "bit_step", "bit_last",
           "acc_add", "skip_inc", "n", "busy", "ready", "done", "error")


async def reset(dut, zse=1, int4=0, w_full=1):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    for s in PULSE_INPUTS:
        getattr(dut, s).value = 0
    dut.zero_skip_en.value = zse
    dut.int4_mode.value = int4
    dut.w_full.value = w_full
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 3)
    dut.rst_n.value = 1
    await FallingEdge(dut.clk)


async def cycle(dut, **ins):
    """One clock cycle: set the pulse inputs, record every output, then go to the next cycle."""
    for s in PULSE_INPUTS:
        getattr(dut, s).value = ins.get(s, 0)
    await Timer(1, unit="ns")
    snap = {s: int(getattr(dut, s).value) for s in OUTPUTS}
    await FallingEdge(dut.clk)
    for s in PULSE_INPUTS:
        getattr(dut, s).value = 0
    return snap


async def feature(dut, x_zero, last=0):
    """Send one feature and record the cycles until the controller is ready again."""
    trace = [await cycle(dut, load_x=1, x_zero=x_zero, last=last)]
    for _ in range(N_NEUR * 12 + 4):
        snap = await cycle(dut)
        trace.append(snap)
        if snap["ready"]:
            return trace
    assert False, "controller never became ready again"


def check_feature(trace, x_zero, zse, int4):
    """The control pulses for one feature must be exactly what the MAC needs."""
    skip = ZERO_SKIP and zse and x_zero
    first, work, end = trace[0], trace[1:-1], trace[-1]
    assert first["take_x"] == (not skip) and first["skip_inc"] == skip
    assert all(s["ready"] == 0 and s["busy"] == 1 for s in work), "READY must be low while computing"
    if skip:
        assert len(work) == N_NEUR, f"a skipped feature takes {N_NEUR} cycles, took {len(work)}"
        assert all(s["rotate"] and not (s["prod_start"] or s["bit_step"] or s["acc_add"]) for s in work)
        assert [s["n"] for s in work] == list(range(N_NEUR))
    else:
        nbits = 4 if int4 else 8
        expected = []
        for n in range(N_NEUR):
            expected.append(dict(prod_start=1, rotate=1, bit_step=0, bit_last=0, acc_add=0, n=n))
            for k in range(nbits):
                expected.append(dict(prod_start=0, rotate=0, bit_step=1, bit_last=int(k == nbits - 1), acc_add=0, n=n))
            expected.append(dict(prod_start=0, rotate=0, bit_step=0, bit_last=0, acc_add=1, n=n))
        got = [{k: s[k] for k in expected[0]} for s in work]
        assert got == expected, "wrong LOADW/BITS/ACC sequence"
    assert end["ready"] == 1
    return len(work)


async def inference(dut, zeros, zse=1, int4=0):
    """RUN, then all features; checks every feature and the total number of rotations."""
    snap = await cycle(dut, run=1)
    assert snap["mac_clear"] == 1, "an accepted RUN must clear the MAC"
    rotations = 0
    for i, z in enumerate(zeros):
        trace = await feature(dut, z, last=int(i == N_IN - 1))
        check_feature(trace, z, zse, int4)
        rotations += sum(s["rotate"] for s in trace)
    assert rotations == N_NEUR * N_IN, "one inference must rotate the weight chain exactly once round"
    snap = await cycle(dut)
    assert snap["done"] == 1 and snap["busy"] == 0 and snap["ready"] == 1


@cocotb.test()
async def test_reset_state(dut):
    await reset(dut)
    s = await cycle(dut)
    assert (s["busy"], s["ready"], s["done"], s["error"]) == (0, 1, 0, 0)


@cocotb.test()
async def test_inference_int8_and_int4(dut):
    for int4 in (0, 1):
        await reset(dut, int4=int4)
        for _ in range(4):
            await inference(dut, [random.random() < 0.4 for _ in range(N_IN)], int4=int4)
        assert (await cycle(dut))["error"] == 0


@cocotb.test()
async def test_skip_disabled(dut):
    """With zero-skip off, zero features are computed like any other."""
    await reset(dut, zse=0)
    await inference(dut, [1] * N_IN, zse=0)


@cocotb.test()
async def test_all_zero_and_all_dense(dut):
    await reset(dut)
    await inference(dut, [1] * N_IN)
    await inference(dut, [0] * N_IN)


@cocotb.test()
async def test_run_without_weights(dut):
    await reset(dut, w_full=0)
    s = await cycle(dut, run=1)
    assert s["mac_clear"] == 0
    s = await cycle(dut)
    assert s["error"] == 1 and s["busy"] == 0


@cocotb.test()
async def test_illegal_commands(dut):
    await reset(dut)
    cases = [
        ("feature while idle", dict(load_x=1)),
        ("read before done", dict(read_cmd=1)),
        ("error from another module", dict(ext_err=1)),
    ]
    for name, ins in cases:
        await cycle(dut, **ins)
        assert (await cycle(dut))["error"] == 1, name
        await cycle(dut, clear=1)
        assert (await cycle(dut))["error"] == 0

    busy_cases = [("RUN while busy", dict(run=1)), ("write while busy", dict(write_cmd=1)),
                  ("feature while computing", dict(load_x=1)), ("READ while busy", dict(read_cmd=1))]
    for name, ins in busy_cases:
        await cycle(dut, run=1)
        await cycle(dut, load_x=1, x_zero=0)              # start computing feature 0
        s = await cycle(dut, **ins)
        assert s["ready"] == 0
        s = await cycle(dut)
        assert s["error"] == 1, name
        while not s["ready"]:
            s = await cycle(dut)
        for i in range(1, N_IN):                           # the run still finishes normally
            trace = await feature(dut, 0, last=int(i == N_IN - 1))
            check_feature(trace, 0, 1, 0)
        assert (await cycle(dut))["done"] == 1
        await cycle(dut, clear=1)


@cocotb.test()
async def test_last_on_wrong_feature(dut):
    await reset(dut)
    await cycle(dut, run=1)
    await feature(dut, 0, last=1)
    assert (await cycle(dut))["error"] == 1


@cocotb.test()
async def test_clear_stops_run(dut):
    await reset(dut)
    await cycle(dut, run=1)
    await cycle(dut, load_x=1)
    await cycle(dut)
    s = await cycle(dut, clear=1)
    assert s["invalidate"] == 1 and s["mac_clear"] == 1, "CLEAR during a run must drop the weights and clear the MAC"
    s = await cycle(dut)
    assert (s["busy"], s["ready"], s["done"], s["error"]) == (0, 1, 0, 0)
    s = await cycle(dut, clear=1)
    assert s["invalidate"] == 0, "CLEAR while idle keeps the weights"
    await inference(dut, [0, 1] * (N_IN // 2))


@cocotb.test()
async def test_clear_beats_run(dut):
    await reset(dut)
    await cycle(dut, run=1, clear=1)
    assert (await cycle(dut))["busy"] == 0


@cocotb.test()
async def test_reset_mid_run(dut):
    await reset(dut)
    await cycle(dut, run=1)
    await cycle(dut, load_x=1)
    await cycle(dut)
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 2)
    dut.rst_n.value = 1
    await FallingEdge(dut.clk)
    s = await cycle(dut)
    assert (s["busy"], s["ready"], s["done"], s["error"]) == (0, 1, 0, 0)
    await inference(dut, [1] * N_IN)