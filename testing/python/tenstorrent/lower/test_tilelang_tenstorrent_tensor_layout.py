"""Tensor bank distribution is separate from DFB and fragment geometry."""

import pytest
from tilelang import tvm
from tvm import ir, tirx
from tilelang.tenstorrent import device_ir as D
from tilelang.tenstorrent import language as T
from tilelang.tenstorrent import lower_tenstorrent_ir, transform


def _metadata(kind, **kwargs):
    scope = {"tensor": "global", "logical_dfb_candidate": "shared", "compute_fragment": "local.fragment"}[kind]
    buffer = tirx.decl_buffer((64, 128), "float32", name=kind, scope=scope)
    return D.TTBufferMetadata(kind, buffer, kind, global_arg_index=0 if kind == "tensor" else None, **kwargs)


def _module(*entries):
    func = tirx.PrimFunc([], tirx.Evaluate(0)).with_attr("tt.buffer_metadata_table", entries)
    return tvm.IRModule({"main": func})


def test_layout_distinguishes_tensor_distribution_and_local_geometry():
    entries = [_metadata(kind) for kind in ("tensor", "logical_dfb_candidate", "compute_fragment")]
    mod = _module(*entries)
    before = ir.save_json(mod)
    result = transform.InferTenstorrentTensorLayout()(mod)
    table = result["main"].attrs["tt.buffer_metadata_table"]
    assert [str(item.memory_layout) for item in table] == ["interleaved", "", ""]
    assert [str(item.layout_origin) for item in table] == ["inferred", "unset", "unset"]
    for entry, item in zip(entries, table):
        assert item.buffer.same_as(entry.buffer)
        assert [int(v) for v in item.tile_shape] == [32, 32]
        assert [int(v) for v in item.tile_grid_shape] == [2, 4]
    assert int(table[1].dfb_block_count) == 1
    assert table[2].dfb_block_count is None and table[2].tensor_backing is None
    assert result["main"].body.same_as(mod["main"].body)
    assert ir.save_json(mod) == before
    ir.assert_structural_equal(transform.InferTenstorrentTensorLayout()(result), result)
    ir.assert_structural_equal(transform.InferTenstorrentTensorLayout()(mod), result)
    ir.assert_structural_equal(ir.load_json(ir.save_json(result)), result)


def test_explicit_tensor_interleaving_preserves_origin_and_span():
    span = ir.Span(ir.SourceName("layout.py"), 10, 10, 1, 8)
    entry = _metadata("tensor", memory_layout="interleaved", layout_origin="explicit", source_span=span)
    result = transform.InferTenstorrentTensorLayout()(_module(entry))
    item = result["main"].attrs["tt.buffer_metadata_table"][0]
    assert str(item.memory_layout) == "interleaved"
    assert str(item.layout_origin) == "explicit"
    assert item.source_span.same_as(span)


@pytest.mark.parametrize("memory_layout", ["single_bank", "height_sharded", "width_sharded", "block_sharded"])
def test_unsupported_tensor_distribution_is_not_silently_overwritten(memory_layout):
    entry = _metadata("tensor", memory_layout=memory_layout, layout_origin="explicit")
    # An earlier valid entry must not be committed when a later one fails.
    mod = _module(_metadata("tensor"), entry)
    before = ir.save_json(mod)
    with pytest.raises(NotImplementedError, match=memory_layout):
        transform.InferTenstorrentTensorLayout()(mod)
    assert ir.save_json(mod) == before


@pytest.mark.parametrize("kind", ["logical_dfb_candidate", "compute_fragment"])
@pytest.mark.parametrize("memory_layout", ["interleaved", "width_sharded"])
def test_local_resources_reject_tensor_bank_distribution(kind, memory_layout):
    mod = _module(_metadata("tensor"), _metadata(kind, memory_layout=memory_layout, layout_origin="explicit"))
    before = ir.save_json(mod)
    with pytest.raises(ValueError, match="cannot carry Tensor bank-distribution metadata"):
        transform.InferTenstorrentTensorLayout()(mod)
    assert ir.save_json(mod) == before


@pytest.mark.parametrize("kind", ["tensor", "logical_dfb_candidate", "compute_fragment"])
def test_missing_layout_with_explicit_origin_is_malformed(kind):
    mod = _module(_metadata(kind, layout_origin="explicit"))
    with pytest.raises(ValueError, match="origin|bank-distribution"):
        transform.InferTenstorrentTensorLayout()(mod)


@pytest.mark.parametrize("kind", ["tensor", "logical_dfb_candidate", "compute_fragment"])
def test_sharding_contract_is_not_ignored(kind):
    shard = D.ShardSpec(D.CoreDomain((0, 0), (2, 1)), (64, 64), "row_major")
    mod = _module(_metadata("tensor"), _metadata(kind, shard_spec=shard))
    before = ir.save_json(mod)
    error = NotImplementedError if kind == "tensor" else ValueError
    with pytest.raises(error, match="sharded layout|bank-distribution"):
        transform.InferTenstorrentTensorLayout()(mod)
    assert ir.save_json(mod) == before


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
def test_tensor_dfb_fragment_layouts_compose_through_device_verification(arch):
    @T.prim_func
    def main(A: T.Tensor((64, 128), "float32"), C: T.Tensor((64, 128), "float32")):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((64, 128), "float32")
            f = T.alloc_fragment((64, 128), "float32")
            c = T.alloc_shared((64, 128), "float32")
            T.copy(A, a)
            for i, j in T.Tiles(f):
                f[i, j] = a[i, j] + T.float32(1)
            T.copy(f, c)
            T.copy(c, C)

    mod = tvm.IRModule({"main": main})
    before = ir.save_json(mod)
    result = lower_tenstorrent_ir(mod, tvm.target.Target({"kind": "tenstorrent", "arch": arch}))
    assert str(result.attrs["tt.ir_stage"]) == "device"
    assert len(result.functions) == 3
    assert all(str(t.memory_layout) == "interleaved" for t in result.attrs["tt.tensor_table"])
    assert len(result.attrs["tt.dfb_storage_groups"]) > 0
    assert len(result.attrs["tt.compute_value_families"]) > 0
    transform.VerifyTenstorrentDeviceIR()(result)
    assert ir.save_json(mod) == before


def _shaped_metadata(kind, shape, **kwargs):
    scope = {"tensor": "global", "logical_dfb_candidate": "shared", "compute_fragment": "local.fragment"}[kind]
    buffer = tirx.decl_buffer(shape, "float32", name="geometry", scope=scope)
    return D.TTBufferMetadata("geometry", buffer, kind, **kwargs)


@pytest.mark.parametrize(
    "kind,shape,expected",
    [
        ("tensor", (2, 8, 1024, 64), (2, 8, 32, 2)),
        ("logical_dfb_candidate", (3, 64, 128), (3, 2, 4)),
        ("compute_fragment", (32, 1), (1, 1)),
        ("compute_fragment", (1, 128), (1, 4)),
        ("tensor", (2**63 - 1, 32, 32), (2**63 - 1, 1, 1)),
    ],
)
def test_geometry_preserves_batch_axes_and_singleton_logical_domain(kind, shape, expected):
    shape = [tirx.IntImm("int64", value) for value in shape]
    entry = _shaped_metadata(kind, shape)
    result = transform.InferTenstorrentTensorLayout()(_module(entry))
    inferred = result["main"].attrs["tt.buffer_metadata_table"][0]
    assert tuple(int(x) for x in inferred.tile_grid_shape) == expected
    assert inferred.buffer.same_as(entry.buffer)
    assert tuple(int(x) for x in inferred.buffer.shape) == tuple(int(x) for x in shape)
    ir.assert_structural_equal(transform.InferTenstorrentTensorLayout()(result), result)


@pytest.mark.parametrize("kind", ["tensor", "logical_dfb_candidate"])
def test_singleton_coverage_does_not_enable_general_storage_padding(kind):
    with pytest.raises(NotImplementedError, match="padding/mask"):
        transform.InferTenstorrentTensorLayout()(_module(_shaped_metadata(kind, (32, 1))))


@pytest.mark.parametrize("grid", [(1, 4), (2,), (2, 0)])
def test_existing_tile_grid_conflict_is_not_overwritten(grid):
    entry = _metadata("tensor", tile_grid_shape=grid)
    mod = _module(_metadata("logical_dfb_candidate"), entry)
    before = ir.save_json(mod)
    with pytest.raises(ValueError, match="tile-grid"):
        transform.InferTenstorrentTensorLayout()(mod)
    assert ir.save_json(mod) == before


def test_missing_metadata_table_has_actionable_error():
    mod = tvm.IRModule({"main": tirx.PrimFunc([], tirx.Evaluate(0))})
    with pytest.raises(ValueError, match="requires tt.buffer_metadata_table"):
        transform.InferTenstorrentTensorLayout()(mod)


@pytest.mark.parametrize("capacity", [0, -1])
def test_layout_rejects_nonpositive_dfb_capacity(capacity):
    with pytest.raises(ValueError, match="capacity must be positive"):
        transform.InferTenstorrentTensorLayout()(_module(_metadata("logical_dfb_candidate", dfb_block_count=capacity)))


def test_tensor_cannot_carry_dfb_capacity():
    with pytest.raises(ValueError, match="cannot carry DFB capacity"):
        transform.InferTenstorrentTensorLayout()(_module(_metadata("tensor", dfb_block_count=2)))


def test_compact_stride_overflow_is_diagnosed_without_wrapping():
    shape = [tirx.IntImm("int64", x) for x in (32, 2**62, 32)]
    buffer = tirx.decl_buffer(shape, "float32", strides=[tirx.IntImm("int64", x) for x in (0, 32, 1)])
    entry = D.TTBufferMetadata("overflow", buffer, "tensor")
    with pytest.raises(NotImplementedError, match="compact stride overflows"):
        transform.InferTenstorrentTensorLayout()(_module(entry))


def test_geometry_error_identifies_source_span():
    entry = _metadata("tensor", tile_grid_shape=(1, 4), source_span=ir.Span(ir.SourceName("geometry.py"), 7, 7, 1, 8))
    with pytest.raises(ValueError, match="geometry.py:7"):
        transform.InferTenstorrentTensorLayout()(_module(entry))
