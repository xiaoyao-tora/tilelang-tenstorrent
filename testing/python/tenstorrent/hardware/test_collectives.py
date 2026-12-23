"""Run independent multi-core collective programs on TTNN."""

import pytest
import torch

from testing.python.tenstorrent._support.collective_cases import COLLECTIVE_CASES, collective_tensors, make_collective
from testing.python.tenstorrent.hardware.report import check_close
from testing.python.tenstorrent.hardware.utils import compile_kernel, from_device, to_device


@pytest.mark.timeout(120)
@pytest.mark.parametrize("case", COLLECTIVE_CASES)
def test_collective_results_on_every_core(ttnn_module, tt_device, tt_arch, case):
    options = COLLECTIVE_CASES[case]
    inputs, expected = collective_tensors(**options)
    kernel = compile_kernel(make_collective(**options), tt_arch)
    source = to_device(ttnn_module, inputs, tt_device)
    output = to_device(ttnn_module, torch.full_like(expected, float("nan")), tt_device)
    result = kernel(source, output)
    assert result is output
    ttnn_module.synchronize_device(tt_device)
    check_close(from_device(ttnn_module, output), expected, rtol=0, atol=0, seed=19)


@pytest.mark.timeout(120)
@pytest.mark.parametrize("kind", ["all_gather", "all_reduce"])
@pytest.mark.parametrize("tile", [(16, 32), (32, 16), (8, 32)])
def test_subtile_collective(ttnn_module, tt_device, tt_arch, kind, tile):
    options = dict(kind=kind, group="grid", rounds=2, ny=1, dtype="bfloat16", panel=(tile[0], 2 * tile[1]))
    inputs, expected = collective_tensors(**options)
    program = make_collective(**options).with_attr("tt.physical_tile_shape", list(tile))
    kernel = compile_kernel(program, tt_arch)
    source = ttnn_module.from_torch(inputs, layout=ttnn_module.TILE_LAYOUT, tile=ttnn_module.Tile(tile), device=tt_device)
    result = kernel(source)
    ttnn_module.synchronize_device(tt_device)
    check_close(from_device(ttnn_module, result), expected, rtol=0, atol=0, seed=19)
