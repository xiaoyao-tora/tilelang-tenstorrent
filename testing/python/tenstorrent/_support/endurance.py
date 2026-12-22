"""Repeated launches with a durable count of completed and checked results."""

import json
import math
import time

import torch

from testing.python.tenstorrent._support.collective_cases import COLLECTIVE_CASES, collective_tensors, make_collective
from testing.python.tenstorrent._support.loop_cases import loop_case


ENDURANCE_CASES = ("gather-grid", "sum-grid", "shared-2")
TIMEOUT_SECONDS = 300


def _case(name):
    if name == "shared-2":
        program, (source,), (expected,) = loop_case(name)
        return program, source, expected, 1
    options = COLLECTIVE_CASES[name]
    source, expected = collective_tensors(**options)
    # Every member contributes the offset in a 2x2 sum. Gather and shared
    # state preserve the offset once per element.
    return make_collective(**options), source, expected, 4 if name == "sum-grid" else 1


def _frame(tensor, step, factor):
    # Both column groups change every step. The pair repeats after 10403
    # launches, beyond the supported run length. All FP32 sums stay exact.
    offsets = torch.tensor([step % 101, step % 103], dtype=tensor.dtype)
    return tensor + factor * offsets.repeat(tensor.shape[-1] // 2)


def run_endurance(name, rounds, arch, path, prepare):
    """Compile once and keep the last verified launch visible across a native timeout."""
    started = time.monotonic()
    progress = dict(case=name, arch=arch, rounds=rounds, last_completed=0, timeout_seconds=TIMEOUT_SECONDS, status="running")

    def checkpoint():
        progress["elapsed_seconds"] = time.monotonic() - started
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(progress, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)

    checkpoint()
    try:
        if not 1 <= rounds <= 10000:
            raise ValueError("TILELANG_TT_ENDURANCE_ROUNDS must be between 1 and 10000")
        program, source, expected, factor = _case(name)
        progress.update(
            input_shape=list(source.shape),
            output_shape=list(expected.shape),
            dtype=str(source.dtype),
            seed=None if name == "shared-2" else 19,
        )
        checkpoint()
        launch = prepare(program, torch.full_like(expected, float("nan")))
        for step in range(rounds):
            reference = _frame(expected, step, factor)
            actual = launch(_frame(source, step, 1))
            error = (actual - reference).abs().max().item()
            progress["max_abs_err"] = error if math.isfinite(error) else None
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            progress["last_completed"] = step + 1
            checkpoint()
    except Exception as exc:
        progress.update(status="failed", error=type(exc).__name__)
        raise
    else:
        progress["status"] = "passed"
    finally:
        checkpoint()
