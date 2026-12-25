"""Exercise the repeated-launch oracle without requiring a device."""

from types import SimpleNamespace

import pytest
import torch

from testing.python.tenstorrent.e2e.gemm_variation import runner


@pytest.mark.parametrize("second_rows", [0, 16, 32])
def test_second_launch_must_overwrite_the_same_allocation(monkeypatch, second_rows):
    outputs = []

    def kernel(a, b, out):
        rows = second_rows if outputs else out.shape[0]
        outputs.append(out)
        out[:rows].copy_((a.float() @ b.float())[:rows])

    monkeypatch.setattr(runner, "compile_kernel", lambda program, arch: kernel)
    ttnn = SimpleNamespace(
        bfloat16=torch.bfloat16,
        float32=torch.float32,
        TILE_LAYOUT=object(),
        DRAM_MEMORY_CONFIG=object(),
        from_torch=lambda tensor, **kwargs: tensor.clone(),
        to_torch=lambda tensor: tensor,
        copy_host_to_device_tensor=lambda host, out: out.copy_(host),
    )
    a = torch.eye(32, dtype=torch.bfloat16)
    b = 2 * a
    if second_rows == 32:
        actual = runner.run_twice(ttnn, object(), "wormhole_b0", None, a, b)
        torch.testing.assert_close(actual, b.float())
    else:
        with pytest.raises(AssertionError, match="second launch"):
            runner.run_twice(ttnn, object(), "wormhole_b0", None, a, b)
    assert len(outputs) == 2 and outputs[0] is outputs[1]
