"""Run concurrent submissions against one compiled PipeNet kernel."""

from concurrent.futures import ThreadPoolExecutor
import threading

import pytest
import torch

from testing.python.tenstorrent._support.collective_cases import collective_tensors, make_collective
from testing.python.tenstorrent.hardware.report import check_close
from testing.python.tenstorrent.hardware.utils import compile_kernel, from_device, to_device


@pytest.mark.timeout(120)
def test_concurrent_pipe_launches_preserve_each_output(ttnn_module, tt_device, tt_arch):
    options = dict(kind="all_reduce", group="grid", rounds=2, nx=2, ny=1)
    kernel = compile_kernel(make_collective(**options), tt_arch)
    inputs, reference = collective_tensors(**options)
    jobs = []
    for step in range(8):
        source = to_device(ttnn_module, inputs + step, tt_device)
        output = to_device(ttnn_module, torch.full_like(reference, float("nan")), tt_device)
        jobs.append((source, output))
    ttnn_module.synchronize_device(tt_device)
    with pytest.raises(TypeError, match="device-resident"):
        kernel(None, jobs[0][1])

    start = threading.Barrier(4, timeout=15)

    def launch(worker):
        start.wait()
        for source, output in jobs[worker::4]:
            assert kernel(source, output) is output

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(launch, range(4)))
    ttnn_module.synchronize_device(tt_device)
    for step, (_, output) in enumerate(jobs):
        # Both ranks contribute the per-invocation offset to the sum.
        check_close(from_device(ttnn_module, output), reference + 2 * step, rtol=0, atol=0, seed=19)
