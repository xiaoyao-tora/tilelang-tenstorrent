"""Host replay of C++ TRISC calls on logical 32x32 tiles, with ordered input FIFOs."""

import os
from pathlib import Path
import shlex
import subprocess

import numpy as np
import torch


def trace_kernel(cpp, tmp_path):
    """Replace device headers only. The generated kernel body runs on the host."""
    executable = tmp_path / "trisc"
    header = Path(__file__).with_name("streaming_trace.h")
    source = "".join(line for line in cpp.splitlines(keepends=True) if not line.startswith("#include "))
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    subprocess.run(
        [*compiler, "-std=c++17", "-include", str(header), "-x", "c++", "-", "-o", str(executable)],
        input=source,
        text=True,
        check=True,
        timeout=60,
    )
    result = subprocess.run([str(executable)], stdout=subprocess.PIPE, text=True, check=True, timeout=10)
    return [(name, tuple(map(int, args))) for name, *args in (line.split() for line in result.stdout.splitlines())]


def _tiles(panel):
    rows, cols = panel.shape
    return panel.reshape(rows // 32, 32, cols // 32, 32).transpose(0, 2, 1, 3).reshape(-1, 32, 32)


def _bf16(value):
    return torch.from_numpy(value).bfloat16().float().numpy()


def replay(events, plan, formats, lhs, rhs, memory):
    """Consume actual tile offsets, packer state and physical CB assignments.

    Input panels arrive in order. The host models logical tile arithmetic and
    storage precision, without estimating device timing or multiplier fidelity.
    """
    ids = dict(plan.physical_cbs)
    a, b, out = ids[plan.lhs], ids[plan.rhs], ids[plan.output]
    partial = plan.partial_cb if plan.private_partial else out
    inputs = {a: np.split(lhs, plan.stages, axis=1), b: np.split(rhs, plan.stages, axis=0)}
    live, reserved, published = {}, set(), set()
    dst = np.empty((4 if plan.fp32 else 8, 32, 32), dtype=np.float32)
    state = "idle"
    accumulate = None
    starts = 0
    for name, args in events:
        if name == "startup":
            assert args == (a, b, partial)
            starts += 1
        elif name == "accumulate":
            (accumulate,) = args
            assert accumulate in (0, 1)
        elif name == "reserve":
            cb, n = args
            assert cb in (partial, out) and n == plan.slots and cb not in reserved | published
            reserved.add(cb)
            # Leave old contents intact to detect accidental first-stage addition.
            memory.setdefault(cb, np.full((n, 32, 32), np.nan, dtype=np.float32))
        elif name == "push":
            cb, n = args
            assert len(memory[cb]) == n
            reserved.remove(cb)
            published.add(cb)
        elif name == "wait":
            cb, n = args
            assert cb not in live
            if cb in inputs:
                live[cb] = _tiles(inputs[cb].pop(0))
            else:
                published.remove(cb)
                live[cb] = memory[cb]
            assert len(live[cb]) == n
        elif name == "pop":
            cb, n = args
            assert len(live.pop(cb)) == n
        elif name == "acquire":
            assert state == "idle"
            state = "math"
            dst.fill(0)
        elif name == "matmul":
            left, right, i, j, slot, transpose, width, height, stride = args
            assert state == "math" and not transpose
            for row in range(height):
                for col in range(width):
                    dst[slot + row * width + col] += live[left][i + row * stride] @ live[right][j + col]
        elif name == "copy":
            cb, offset, slot = args
            assert state == "math"
            dst[slot] = live[cb][offset]
        elif name == "narrow":
            (slot,) = args
            assert state == "math"
            dst[slot] = _bf16(dst[slot])
        elif name == "commit":
            assert state == "math"
            state = "committed"
        elif name == "ready":
            assert state == "committed"
            state = "pack"
        elif name == "pack":
            slot, cb, offset = args
            assert state == "pack" and cb in reserved and accumulate is not None
            value = dst[slot] + memory[cb][offset] if accumulate else dst[slot]
            memory[cb][offset] = _bf16(value) if formats[cb] == "bfloat16" else value
        elif name == "release":
            assert state == "pack"
            state = "idle"
        else:
            raise AssertionError(f"Unexpected call {name}")
    assert starts == 1 and state == "idle" and accumulate == 0
    assert not live and not reserved and published == {out} and not any(inputs.values())
    return memory[out].reshape(plan.m, plan.n, 32, 32).transpose(0, 2, 1, 3).reshape(lhs.shape[0], rhs.shape[1])
