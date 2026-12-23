"""Check the SUMMA repeated-launch oracle without a device."""

import pytest
import torch


@pytest.fixture(scope="module")
def suite(pytestconfig):
    # A host-only run does not collect hardware/conftest.py or its markers.
    pytestconfig.addinivalue_line("markers", "timeout(seconds): optional device test timeout")
    from testing.python.tenstorrent.hardware import test_summa_dst

    return test_summa_dst


@pytest.mark.parametrize("missing", [None, "all", "tile"])
def test_dst_second_launch_must_write_every_tile(monkeypatch, suite, missing):
    launches = 0

    def kernel(a, b, output):
        nonlocal launches
        launches += 1
        if launches == 1 or missing is None:
            output.copy_(a.float() @ b.float())
        elif missing == "tile":
            output[:, :32].copy_(a.float() @ b[:, :32].float())
        return output

    monkeypatch.setattr(suite, "compile_kernel", lambda *_: kernel)
    monkeypatch.setattr(suite, "to_device", lambda _ttnn, value, _device: value.clone())
    monkeypatch.setattr(suite, "from_device", lambda _ttnn, value: value.clone())
    # A zero-filled output would mask a partial write of the left tile alone.
    a = torch.eye(32, dtype=torch.bfloat16)
    b = torch.zeros((32, 64), dtype=torch.bfloat16)
    b[:, :32] = 1
    args = (None, "wormhole_b0", None, (2, 1, 32, 32, 32, 1), "mixed", "row_col", a, b)
    if missing is None:
        assert torch.equal(suite._run(*args), b.float())
    else:
        with pytest.raises(AssertionError, match="launch 2.*unwritten"):
            suite._run(*args)
    assert launches == 2
