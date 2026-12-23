"""Tensor type and slice contracts, for initial TTL."""

import pytest

from tilelang.tenstorrent import device_ir as D
from tilelang.tenstorrent.ttl_codegen.layout import plan_tensor_layout, plan_tensor_slice
from tilelang.tenstorrent.ttl_codegen.types import TTLTypeConverter


def _tensor(shape=(2, 8, 1024, 64), grid=(2, 8, 32, 2)):
    return D.TensorDescriptor(0, shape, "bfloat16", (), (32, 32), grid, "dram", "interleaved", None, "input", 0, None)


def test_flash_attention_tensor_grid_is_distinct_from_distribution_grid():
    plan = plan_tensor_layout(_tensor(), D.CoreCoord(8, 4))
    assert plan.logical_shape == (2, 8, 1024, 64)
    assert plan.tile_grid == (2, 8, 32, 2)
    assert plan.distribution_grid == (4, 8)
    assert plan.tile_shape == (32, 32)


def test_nonzero_batch_head_survive_rank_reducing_slice():
    plan = plan_tensor_layout(_tensor(), D.CoreCoord(8, 4))
    indices = plan_tensor_slice(plan.logical_shape, plan.tile_shape, (1, 7, 96, 0), (1, 1, 32, 64), (1, 2))
    assert indices == (1, 7, 3, 0)
    # TT-Lang linearizes the full tensor coordinates, not just the panel axes.
    linear = 0
    for index, extent in zip(indices, plan.tile_grid):
        linear = linear * extent + index
    assert linear == 966


@pytest.mark.parametrize(
    "offsets,extents,block,error,match",
    [
        ((0, 0, 0, 0), (2, 1, 32, 64), (1, 2), ValueError, "leading singleton"),
        ((1, 7, 97, 0), (1, 1, 32, 64), (1, 2), NotImplementedError, "tile-aligned"),
        ((1, 8, 0, 0), (1, 1, 32, 64), (1, 2), ValueError, "outside"),
        ((1, 7, 0, 0), (1, 1, 32, 64), (2, 1), ValueError, "DFB block"),
    ],
)
def test_slice_mapping_rejects_invalid_regions(offsets, extents, block, error, match):
    plan = plan_tensor_layout(_tensor(), D.CoreCoord(8, 4))
    with pytest.raises(error, match=match):
        plan_tensor_slice(plan.logical_shape, plan.tile_shape, offsets, extents, block)


def test_stale_tensor_grid_cannot_reach_type_builder():
    with pytest.raises(ValueError, match="tile-grid"):
        plan_tensor_layout(_tensor(grid=(1, 8, 32, 2)), D.CoreCoord(8, 4))


def test_summa_panel_mapping_preserves_storage_axes():
    plan = plan_tensor_layout(_tensor(shape=(512, 512), grid=(16, 16)), D.CoreCoord(8, 8))
    assert plan_tensor_slice(plan.logical_shape, plan.tile_shape, (128, 96), (64, 32), (2, 1)) == (4, 3)
    assert plan_tensor_slice(plan.logical_shape, plan.tile_shape, (96, 128), (32, 64), (1, 2)) == (3, 4)


def test_batch_axis_of_three_dimensional_dfb_is_not_tiled():
    assert plan_tensor_slice((2, 32, 64), (32, 32), (0, 0, 0), (2, 32, 64), (2, 1, 2)) == (0, 0, 0)


def test_real_ttl_rank_reducing_slice_verifies_when_compiler_is_available():
    from tilelang.tenstorrent.ttl_codegen.bindings import load_bindings

    try:
        bindings = load_bindings()
    except ImportError as error:
        pytest.skip(str(error))
    with bindings.ir.Context() as ctx, bindings.ir.Location.unknown():
        module = bindings.ir.Module.create()
        tensor_type = TTLTypeConverter(bindings, ctx).tensor_type(_tensor(), D.CoreCoord(8, 4))
        assert "grid = [4, 8]" in str(tensor_type.encoding)
        with bindings.ir.InsertionPoint(module.body):
            func = bindings.func.FuncOp("slice", ([tensor_type], []))
            with bindings.ir.InsertionPoint(func.add_entry_block()):
                indices = [bindings.arith.ConstantOp(bindings.ir.IndexType.get(), i).result for i in (1, 7, 3, 0)]
                view_type = bindings.ir.RankedTensorType.get([1, 2], tensor_type.element_type, tensor_type.encoding)
                bindings.ttl.tensor_slice(view_type, func.arguments[0], indices)
                bindings.func.ReturnOp([])
        module.operation.verify()
        bindings.ir.Module.parse(str(module), ctx).operation.verify()
