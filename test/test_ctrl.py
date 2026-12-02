import os

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, Timer

N_IN = int(os.environ.get("N_IN", 8))
INPUTS = ("run", "clear", "write_cmd", "read_cmd", "ext_err", "mac_done")


async def reset(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    for s in INPUTS:
        getattr(dut, s).value = 0
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 3)
    dut.rst_n.value = 1
    await FallingEdge(dut.clk)
    assert (dut.busy.value, dut.done.value, dut.error.value) == (0, 0, 0)


async def pulse(dut, name):
    """Hold one input high for exactly one clock cycle."""
    getattr(dut, name).value = 1
    await FallingEdge(dut.clk)
    getattr(dut, name).value = 0


async def run_inference(dut, done_delay=2):
    """Send RUN, act like the macbank (done comes done_delay cycles after finish), return the trace."""
    await pulse(dut, "run")
    trace = []
    finish_seen_at = None
    for cyc in range(4 * N_IN + 20):
        t = dict(mac_clear=int(dut.mac_clear.value), step=int(dut.step.value),
                 finish=int(dut.finish.value), idx=int(dut.idx.value), busy=int(dut.busy.value))
        trace.append(t)
        if t["finish"]:
            finish_seen_at = cyc
        if finish_seen_at is not None and cyc == finish_seen_at + done_delay:
            await pulse(dut, "mac_done")
            break
        await FallingEdge(dut.clk)
    assert finish_seen_at is not None, "finish never came"
    return trace


def check_trace(trace):
    clears = [i for i, t in enumerate(trace) if t["mac_clear"]]
    steps = [i for i, t in enumerate(trace) if t["step"]]
    finishes = [i for i, t in enumerate(trace) if t["finish"]]
    assert len(clears) == 1, f"expected 1 mac_clear cycle, got {len(clears)}"
    assert len(steps) == N_IN, f"expected {N_IN} steps, got {len(steps)}"
    assert len(finishes) == 1, f"expected 1 finish cycle, got {len(finishes)}"
    assert steps == list(range(steps[0], steps[0] + N_IN)), "steps are not in consecutive cycles"
    assert clears[0] < steps[0], "mac_clear must come before the first step"
    assert [trace[i]["idx"] for i in steps] == list(range(N_IN)), "idx must go 0..N_IN-1 during the steps"
    assert finishes[0] == steps[-1] + 1, "finish must come right after the last step"
    assert all(t["busy"] for t in trace), "busy must stay high for the whole run"


@cocotb.test()
async def test_run_sequence(dut):
    await reset(dut)
    trace = await run_inference(dut)
    check_trace(trace)
    assert (dut.busy.value, dut.done.value, dut.error.value) == (0, 1, 0)
    dut._log.info(f"RUN to done: {len(trace) + 1} cycles for N_IN={N_IN}")


@cocotb.test()
async def test_back_to_back_runs(dut):
    await reset(dut)
    for k in range(3):
        trace = await run_inference(dut, done_delay=1 + k)
        check_trace(trace)
        assert dut.done.value == 1 and dut.error.value == 0
        await pulse(dut, "read_cmd")                 # reading after done is fine
        assert dut.error.value == 0
    await pulse(dut, "run")
    assert dut.done.value == 0, "done must drop when a new run starts"


@cocotb.test()
async def test_read_before_done(dut):
    await reset(dut)
    await pulse(dut, "read_cmd")
    assert dut.error.value == 1
    await pulse(dut, "clear")
    assert dut.error.value == 0


@cocotb.test()
async def test_commands_while_busy(dut):
    await reset(dut)
    for cmd in ("write_cmd", "run", "read_cmd"):
        await pulse(dut, "run")
        await ClockCycles(dut.clk, 3)
        await FallingEdge(dut.clk)
        assert dut.busy.value == 1
        await pulse(dut, cmd)
        assert dut.error.value == 1, f"{cmd} while busy must set error"
        assert dut.busy.value == 1, f"{cmd} while busy must not stop the run"
        await pulse(dut, "clear")
        assert (dut.busy.value, dut.done.value, dut.error.value) == (0, 0, 0)


@cocotb.test()
async def test_error_is_sticky(dut):
    await reset(dut)
    await pulse(dut, "ext_err")
    assert dut.error.value == 1
    trace = await run_inference(dut)             # a full run does not clear it
    check_trace(trace)
    assert dut.error.value == 1 and dut.done.value == 1
    await pulse(dut, "clear")
    assert dut.error.value == 0


@cocotb.test()
async def test_clear_aborts_run(dut):
    await reset(dut)
    await pulse(dut, "run")
    await ClockCycles(dut.clk, 4)
    await FallingEdge(dut.clk)
    assert dut.step.value == 1
    dut.clear.value = 1
    await Timer(1, unit="ns")
    assert dut.mac_clear.value == 1, "CLEAR must also clear the macbank"
    await FallingEdge(dut.clk)
    dut.clear.value = 0
    assert (dut.busy.value, dut.done.value, dut.error.value) == (0, 0, 0)
    trace = await run_inference(dut)             # a fresh run still works
    check_trace(trace)


@cocotb.test()
async def test_clear_beats_run(dut):
    await reset(dut)
    dut.run.value = 1
    dut.clear.value = 1
    await FallingEdge(dut.clk)
    dut.run.value = 0
    dut.clear.value = 0
    await ClockCycles(dut.clk, 2)
    await FallingEdge(dut.clk)
    assert dut.busy.value == 0


@cocotb.test()
async def test_stray_mac_done(dut):
    await reset(dut)
    await pulse(dut, "mac_done")                 # mac_done while idle must be ignored
    assert dut.done.value == 0 and dut.busy.value == 0


@cocotb.test()
async def test_reset_mid_run(dut):
    await reset(dut)
    await pulse(dut, "run")
    await ClockCycles(dut.clk, 3)
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 2)
    dut.rst_n.value = 1
    await FallingEdge(dut.clk)
    assert (dut.busy.value, dut.done.value, dut.error.value, dut.step.value) == (0, 0, 0, 0)
    check_trace(await run_inference(dut))