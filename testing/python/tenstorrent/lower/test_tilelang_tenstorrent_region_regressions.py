"""Regression coverage for region normalization and its metadata contracts."""

import pytest

from tilelang import tvm
from tilelang.tenstorrent import language as T
from tilelang.tenstorrent import device_ir as D
from tilelang.tenstorrent import transform
from tvm import ir, tirx


def _module(body, buffers=()):
    x = tirx.Var("core_x", "int32")
    body = tirx.For(x, 0, 1, tirx.ForKind.SERIAL, body, annotations={"tt.logical_core_axis": "x"})
    return tvm.IRModule({"main": tirx.PrimFunc([b.data for b in buffers], body, buffer_map={b.data: b for b in buffers})})


def _copy(source, destination, minimum=0, extent=32):
    src = tirx.BufferRegion(source, [ir.Range.from_min_extent(minimum, extent), ir.Range.from_min_extent(0, 32)])
    dst = tirx.BufferRegion(destination, [ir.Range.from_min_extent(0, extent), ir.Range.from_min_extent(0, 32)])
    return tirx.Evaluate(T.copy(src, dst))


@pytest.mark.parametrize("block_allocation", [False, True])
def test_region_buffer_rewrite_updates_metadata_and_layout(block_allocation):
    pitch = tirx.Var("pitch", "int32")
    a = tirx.decl_buffer((32, 32), "float32", name="A")
    b = tirx.decl_buffer((32, 32), "float32", name="B", scope="shared", strides=[pitch, 1])
    copy = _copy(a, b)
    if block_allocation:
        allocation = tirx.SBlockRealize([], True, tirx.SBlock([], [], [], "allocation", copy, alloc_buffers=[b]))
    else:
        allocation = tirx.SeqStmt([tirx.AllocBuffer(b), copy])
    mod = transform.NormalizeTenstorrentBufferMetadata()(_module(tirx.SeqStmt([tirx.Bind(pitch, 32), allocation]), [a]))
    region = tirx.BufferRegion(b, [ir.Range.from_min_extent(0, 32)] * 2)
    topology = D.NormalizedTopologyDescriptor(0, "transfer", region, region, [0, 0], [1, 0], [2, 1], 0, "collective", True, [])
    func = mod["main"].with_attr("tt.normalized_topology", [topology])
    mod = tvm.IRModule({"main": func})
    before = ir.save_json(mod)
    result = transform.NormalizeTenstorrentRegions()(mod)
    definitions = []

    def collect_definitions(node):
        if isinstance(node, tirx.SBlock):
            definitions.extend(node.alloc_buffers)
        elif isinstance(node, tirx.AllocBuffer):
            definitions.append(node.buffer)

    tirx.stmt_functor.post_order_visit(result["main"].body, collect_definitions)
    metadata = result["main"].attrs["tt.buffer_metadata_table"][1]
    assert metadata.buffer.same_as(definitions[0])
    assert int(metadata.buffer.strides[0]) == 32
    topology = result["main"].attrs["tt.normalized_topology"][0]
    assert topology.source_region.buffer.same_as(definitions[0])
    assert topology.destination_region.buffer.same_as(definitions[0])
    ir.assert_structural_equal(transform.NormalizeTenstorrentRegions()(result), result)
    transform.InferTenstorrentTensorLayout()(result)
    assert ir.save_json(mod) == before


def test_full_transfer_uses_rewritten_strides_on_both_endpoints():
    @T.prim_func
    def main(A: T.Tensor((32, 32), "float32"), C: T.Tensor((32, 32), "float32")):
        with T.Kernel(2, 1, threads=1) as (x, _y):
            pitch = T.bind(T.int32(32))
            with T.sblock("allocs"):
                a = T.sblock_alloc_buffer((32, 32), "float32", scope="shared", strides=(pitch, 1))
                b = T.sblock_alloc_buffer((32, 32), "float32", scope="shared", strides=(pitch, 1))
                if x == 0:
                    T.copy(A, a)
                T.comm.transfer(src=a, dst=b, src_core=(0, 0), dst_cores=(1, 0))
                if x == 1:
                    T.copy(b, C)

    mod = tvm.IRModule({"main": main})
    for compiler_pass in (
        transform.NormalizeTenstorrentLaunch(),
        transform.NormalizeTenstorrentBufferMetadata(),
        transform.NormalizeTenstorrentTopology(),
        transform.NormalizeTenstorrentRegions(),
    ):
        mod = compiler_pass(mod)
    transfers = []

    def collect(node):
        if isinstance(node, tirx.Call) and node.op.name == "tl.tt.transfer":
            transfers.append(node)

    tirx.stmt_functor.post_order_visit(mod["main"].body, collect)
    (transfer,) = transfers
    (topology,) = mod["main"].attrs["tt.normalized_topology"]
    metadata = {entry.buffer.data: entry.buffer for entry in mod["main"].attrs["tt.buffer_metadata_table"]}
    for index, region in enumerate((topology.source_region, topology.destination_region)):
        buffer = transfer.args[index].args[0].buffer
        assert buffer.same_as(region.buffer)
        assert buffer.same_as(metadata[buffer.data])
        assert int(buffer.strides[0]) == 32
    transform.VerifyTTStructuredDataflow()(mod)


@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize("dynamic", [False, True])
def test_loop_bounds_use_constant_aliases(pipeline, dynamic):
    start, count, alias, step = [tirx.Var(n, "int32") for n in ("start", "count", "alias", "step")]
    k = tirx.Var("k", "int32")
    a = tirx.decl_buffer((96, 32), "float32", name="A")
    b = tirx.decl_buffer((32, 32), "float32", name="B", scope="shared")
    loop = tirx.For(k, start, alias, tirx.ForKind.SERIAL, _copy(a, b, k * 32), step=step, annotations={"num_stages": 2} if pipeline else {})
    statements = [tirx.AllocBuffer(b), tirx.Bind(start, 1), tirx.Bind(step, 1)]
    if not dynamic:
        statements.append(tirx.Bind(count, 2))
    statements.extend([tirx.Bind(alias, count), loop])
    mod = _module(tirx.SeqStmt(statements), [a])
    before = ir.save_json(mod)
    if dynamic:
        with pytest.raises(NotImplementedError, match="dynamic"):
            transform.NormalizeTenstorrentRegions()(mod)
    else:
        result = transform.NormalizeTenstorrentRegions()(mod)
        loops = []
        tirx.stmt_functor.post_order_visit(
            result["main"].body, lambda n: loops.append(n) if isinstance(n, tirx.For) and n.loop_var.same_as(k) else None
        )
        assert int(loops[0].min) == 1 and int(loops[0].extent) == 2 and int(loops[0].step) == 1
    assert ir.save_json(mod) == before


@pytest.mark.parametrize("minimum,extent", [(1, 32), (0, 16), (32, 32)])
@pytest.mark.parametrize("store", [False, True])
def test_tensor_slice_requires_tile_alignment(minimum, extent, store):
    @T.prim_func
    def main(A: T.Tensor((2, 64, 64), "float32")):
        with T.Kernel(1, 1, threads=1):
            tile = T.alloc_shared((extent, 32), "float32")
            if store:
                T.copy(tile, A[1:2, minimum : minimum + extent, 0:32])
            else:
                T.copy(A[1:2, minimum : minimum + extent, 0:32], tile)

    mod = tvm.IRModule({"main": main})
    before = ir.save_json(mod)
    if minimum % 32 or extent % 32:
        with pytest.raises(NotImplementedError, match="tile-aligned"):
            transform.NormalizeTenstorrentRegions()(mod)
    else:
        transform.NormalizeTenstorrentRegions()(mod)
    assert ir.save_json(mod) == before


def test_int64_region_end_overflow_is_rejected_without_mutation():
    maximum = (1 << 63) - 1
    a = tirx.decl_buffer((tirx.IntImm("int64", maximum), 32), "float32", name="A")
    b = tirx.decl_buffer((32, 32), "float32", name="B", scope="shared")
    mod = _module(tirx.SeqStmt([tirx.AllocBuffer(b), _copy(a, b, tirx.IntImm("int64", maximum - 16))]), [a])
    before = ir.save_json(mod)
    with pytest.raises(ValueError, match="out of bounds"):
        transform.NormalizeTenstorrentRegions()(mod)
    assert ir.save_json(mod) == before


@pytest.mark.parametrize("offset", [0, 1])
def test_symbolic_core_and_serial_slices_prove_alignment(offset):
    @T.prim_func
    def main(A: T.Tensor((2, 128, 64), "float32")):
        with T.Kernel(2, 1, threads=1) as (x, y):
            tile = T.alloc_shared((32, 32), "float32")
            for stage in T.serial(2):
                T.copy(A[x : x + 1, stage * 32 + offset : stage * 32 + offset + 32, 0:32], tile)

    mod = transform.NormalizeTenstorrentLaunch()(tvm.IRModule({"main": main}))
    if offset:
        with pytest.raises(NotImplementedError, match="tile-aligned"):
            transform.NormalizeTenstorrentRegions()(mod)
    else:
        transform.NormalizeTenstorrentRegions()(mod)


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
def test_unaligned_tensor_slice_is_checked_before_compute_legalization(arch):
    from tilelang.tenstorrent import lower_tenstorrent_ir

    @T.prim_func
    def main(A: T.Tensor((64, 64), "float16")):
        with T.Kernel(1, 1, threads=1):
            tile = T.alloc_shared((32, 32), "float16", annotations={"tt.tile_shape": (32, 32), "tt.dfb_block_count": 2})
            T.copy(A[1:33, 0:32], tile)
            for i, j in T.Tiles(tile):
                tile[i, j] = tile[i, j] + T.float16(1)

    with pytest.raises(NotImplementedError, match="tile-aligned"):
        lower_tenstorrent_ir(tvm.IRModule({"main": main}), tvm.target.Target({"kind": "tenstorrent", "arch": arch}))
