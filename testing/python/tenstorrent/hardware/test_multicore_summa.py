from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest


# (core columns, core rows, block M, block N, block K, K stages)
_CASES = {
    "smoke": (2, 2, 32, 32, 32, 2),
    "single-core": (1, 1, 32, 32, 32, 3),
    "row-only": (4, 1, 32, 64, 32, 5),
    "column-only": (1, 4, 64, 32, 32, 5),
    "one-stage": (3, 2, 32, 32, 32, 1),
    "wide": (5, 2, 32, 64, 64, 3),
    "tall": (2, 5, 64, 32, 64, 3),
    "128-square": (2, 2, 64, 64, 64, 2),
    "128-wide-grid": (4, 2, 64, 32, 64, 2),
    "128-tall-grid": (2, 4, 32, 64, 64, 2),
    "256-square": (4, 4, 64, 64, 64, 4),
    "long-k": (3, 3, 32, 64, 64, 16),
    "large-grid": (8, 8, 64, 64, 32, 8),
}


@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("schedule", ["endpoint", "row_col"])
@pytest.mark.timeout(360)
def test_experimental_multicore_summa(tt_arch, schedule, case, request):
    if os.environ.get("TILELANG_TT_RUN_EXPERIMENTAL_SUMMA") != "1":
        pytest.skip("set TILELANG_TT_RUN_EXPERIMENTAL_SUMMA=1 to run the experimental SUMMA test")
    completed = subprocess.run(
        [sys.executable, __file__, "--run", tt_arch, schedule, case],
        check=False,
        capture_output=True,
        text=True,
        timeout=330,
        env=os.environ.copy(),
    )
    for line in completed.stdout.splitlines():
        if line.startswith("TT_SUMMA_RESULT "):
            request.node.user_properties.append(("summa", json.loads(line.removeprefix("TT_SUMMA_RESULT "))))
    assert completed.returncode == 0, f"SUMMA subprocess failed\nstdout:\n{completed.stdout[-8000:]}\nstderr:\n{completed.stderr[-8000:]}"


def _run(arch: str, schedule: str = "endpoint", case: str = "smoke") -> None:
    import torch
    import ttnn

    from examples.tenstorrent.summa import make_summa
    from testing.python.tenstorrent.hardware.report import observe
    from testing.python.tenstorrent.hardware.utils import (
        assert_close,
        compile_kernel,
        from_device,
        open_device,
        to_device,
    )

    width, height, bm, bn, bk, stages = _CASES[case]
    m, n, k = height * bm, width * bn, stages * bk
    program = make_summa(
        dm_schedule=schedule,
        core_m=height,
        core_n=width,
        k_stages=stages,
        block_m=bm,
        block_n=bn,
        block_k=bk,
        input_dtype="bfloat16",
        accum_dtype="bfloat16",
        output_dtype="bfloat16",
    )
    torch.manual_seed(29)
    lhs_host = (torch.rand((m, k), dtype=torch.float32) - 0.5).to(torch.bfloat16)
    rhs_host = (torch.rand((k, n), dtype=torch.float32) - 0.5).to(torch.bfloat16)
    measurements = []
    with observe(measurements), open_device(ttnn) as device:
        lhs = to_device(ttnn, lhs_host, device)
        rhs = to_device(ttnn, rhs_host, device)
        kernel = compile_kernel(program, arch)
        result = kernel(lhs, rhs)
        expected = (lhs_host.float() @ rhs_host.float()).to(torch.bfloat16)
        try:
            actual = from_device(ttnn, result)
            assert_close(actual, expected, "bfloat16", reduction=True, seed=29)
            # Each core owns one output block. Check it separately so a wrong
            # panel on one edge core cannot be hidden by whole-matrix correlation.
            for row in range(0, m, bm):
                for col in range(0, n, bn):
                    block = (slice(row, row + bm), slice(col, col + bn))
                    ref = expected[block].float()
                    relative_error = (actual[block].float() - ref).norm() / ref.norm()
                    assert relative_error < 0.04, (row, col, relative_error.item())
        finally:
            print("TT_SUMMA_RESULT " + json.dumps(measurements, allow_nan=False), flush=True)


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4, 5) or sys.argv[1] != "--run":
        raise SystemExit("usage: test_multicore_summa.py --run <arch> [endpoint|row_col] [case]")
    _run(*sys.argv[2:])
