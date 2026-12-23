"""Numerical regressions for Wormhole B0. Performance measurements run separately."""

import pytest
import torch

from testing.python.tenstorrent._support import wormhole_programs as wh
from testing.python.tenstorrent.hardware.report import check_close
from testing.python.tenstorrent.hardware.utils import compile_kernel, from_device, to_device
from testing.python.tenstorrent.hardware.wormhole_launches import epilogue_launches, gemm_launch, transpose_launches


pytestmark = pytest.mark.timeout(120)


@pytest.fixture(scope="module", autouse=True)
def _wormhole(tt_arch, tt_device):
    if tt_arch != "wormhole_b0":
        pytest.skip("Wormhole B0 regression")
    tt_device.enable_program_cache()


def test_whole_block_transpose_fp32(ttnn_module, tt_device, tt_arch):
    # Two subblocks of three tiles. Reinitializing UNPACK in the second
    # iteration used to corrupt the last two tiles of the first subblock.
    x = torch.arange(64 * 96, dtype=torch.float32).reshape(64, 96)
    kernel = compile_kernel(wh.transpose_fp32(64, 96, block_cols=96), tt_arch)
    output = kernel(to_device(ttnn_module, x, tt_device))
    check_close(from_device(ttnn_module, output), x.T, rtol=0, atol=0)


@pytest.mark.parametrize("rows, cols", wh.TRANSPOSE_SIZES)
def test_transpose_and_copy_fp32(ttnn_module, tt_device, rows, cols):
    for launch in transpose_launches(ttnn_module, tt_device, rows, cols):
        launch.check(ttnn_module)


@pytest.mark.parametrize("m, n, k", wh.GEMM_SIZES)
@pytest.mark.parametrize("fp32", [False, True], ids=["bf16", "fp32"])
def test_gemm_numeric(ttnn_module, tt_device, m, n, k, fp32):
    launch = gemm_launch(ttnn_module, tt_device, m, n, k, fp32=fp32)
    actual = launch.check(ttnn_module)
    if not fp32:
        samples = torch.stack((actual.flatten().float(), launch.expected.flatten().float()))
        assert torch.corrcoef(samples)[0, 1] > 0.999


@pytest.mark.parametrize("cores, m, n, k", wh.FRAGMENT_CASES)
def test_gemm_fp32_fragment(ttnn_module, tt_device, cores, m, n, k):
    launch = gemm_launch(ttnn_module, tt_device, m, n, k, fp32=True, fragment=True, cores=cores)
    launch.check(ttnn_module)


@pytest.mark.parametrize("m, n, k", wh.GEMM_SIZES)
@pytest.mark.parametrize("column_bias", [False, True], ids=["matrix-bias", "column-bias"])
def test_gemm_epilogue(ttnn_module, tt_device, m, n, k, column_bias):
    for launch in epilogue_launches(ttnn_module, tt_device, m, n, k, column_bias):
        launch.check(ttnn_module)
