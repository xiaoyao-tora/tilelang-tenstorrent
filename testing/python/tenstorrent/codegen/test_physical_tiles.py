"""Physical tiles are independent of the logical Tensor and DFB shapes."""

from pathlib import Path

import numpy as np
import pytest

from testing.python.tenstorrent._support.numeric import compile_numeric, physical_program, physical_transpose
from tilelang.tenstorrent import language as T
from tilelang.tenstorrent.capabilities import lower_capability

pytestmark = pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])


@pytest.mark.parametrize("start", [0, 32])
def test_vector_copy_uses_one_page_index(arch, start):
    @T.prim_func
    def main(A: T.Tensor((64 + start,), "bfloat16"), C: T.Tensor((64,), "bfloat16")):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((64,), "bfloat16")
            T.copy(A[start : start + 64], a)
            T.copy(a, C)

    artifact, adapter = compile_numeric(main, arch)
    assert [arg.shape for arg in adapter.tensor_abi] == [(64 + start,), (64,)]
    with artifact.context:
        # A single-reader native copy goes directly from the reader CB to
        # the writer. Both tensor slices must still use a single page index.
        for slot, expected in (("_ncrisc", start // 32), ("_brisc", 0)):
            function = next(f for f in artifact.body.operations if f.sym_name.value.endswith(slot))
            (view,) = [op for op in function.body.blocks[0].operations if op.operation.name == "ttl.tensor_slice"]
            assert len(view.operands) == 2
            assert int(view.operands[1].owner.attributes["value"]) == expected


@pytest.mark.parametrize("tile", [(16, 32), (32, 16), (16, 16), (8, 32), (4, 32), (2, 32), (1, 32)])
def test_elementwise(arch, tile):
    assert lower_capability("elementwise", arch=arch, tile_shape=tile).device_lower
    artifact, adapter = compile_numeric(physical_program(tile), arch)
    assert all(abi.tile_shape == tile for abi in adapter.tensor_abi)
    assert f"2x2x!ttcore.tile<{tile[0]}x{tile[1]}" in str(artifact)


@pytest.mark.parametrize("tile", [(32, 32), (8, 32), (16, 16)])
@pytest.mark.parametrize("dtype", ["int32", "uint32", "uint16"])
def test_repeated_integer_operand(arch, tile, dtype):
    # The verifier may specialize scalar addresses but must not rewrite
    # x + x into an unsupported integer tile literal times x.
    artifact, adapter = compile_numeric(physical_program(tile, dtype), arch)
    assert "ttl.add " in str(artifact) and "ttl.mul " not in str(artifact)
    assert all(abi.tile_shape == tile and abi.dtype == dtype for abi in adapter.tensor_abi)


@pytest.mark.parametrize(
    "tile,dtype,fmt",
    [((4, 16), "uint8", ""), ((8, 16), "float32", ""), ((32, 32), "bfloat16", "bfp_bf8"), ((32, 32), "bfloat16", "bfp_bf4")],
)
def test_transfer(arch, tile, dtype, fmt):
    artifact, adapter = compile_numeric(physical_program(tile, dtype, copy=True, fmt=fmt), arch)
    assert all(abi.tile_shape == tile for abi in adapter.tensor_abi)
    assert "ttl.store " not in str(artifact)


def test_overlapping_dram_windows_require_aligned_pages(arch):
    @T.prim_func
    def main(A: T.Tensor((2, 48), "uint8"), C: T.Tensor((4, 32), "uint8")):
        T.annotate_tile_shape((1, 16))
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((2, 32), "uint8")
            for k in T.serial(2):
                T.copy(A[:, k * 16 : k * 16 + 32], a)
                T.copy(a, C[k * 2 : k * 2 + 2, :])

    # DRAM page 1 lands at CB offsets 16 and 0 in consecutive iterations.
    with pytest.raises(NotImplementedError, match="DRAM read.*16-byte"):
        compile_numeric(main, arch)


@pytest.mark.parametrize(
    "tile,dtype,fmt,page",
    [
        ((2, 16), "uint8", "", 32),
        ((1, 16), "bfloat16", "", 32),
        ((8, 32), "bfloat16", "bfp_bf8", 272),
        ((4, 16), "bfloat16", "bfp_bf4", 48),
        ((16, 32), "bfloat16", "bfp_bf8", 544),
        ((16, 32), "bfloat16", "bfp_bf4", 288),
    ],
)
def test_dram_read_stride(arch, tile, dtype, fmt, page):
    alignment = 32 if arch == "wormhole_b0" else 64
    program = physical_program(tile, dtype, copy=True, fmt=fmt)
    if page % alignment:
        with pytest.raises(NotImplementedError, match=f"DRAM read.*{page}-byte.*{alignment} bytes"):
            compile_numeric(program, arch)
    else:
        _, adapter = compile_numeric(program, arch)
        assert adapter.tensor_abi[0].tile_shape == tile


@pytest.mark.parametrize(
    "tile,dtype,fmt,tile_bytes",
    [
        ((1, 16), "uint8", "", 16),
        ((8, 16), "float32", "", 512),
        ((8, 32), "bfloat16", "bfp_bf8", 272),
        ((4, 16), "bfloat16", "bfp_bf4", 48),
    ],
)
def test_physical_payload(arch, tile, dtype, fmt, tile_bytes):
    from tilelang.tenstorrent import transform
    from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip

    mod = lower_and_roundtrip(physical_program(tile, dtype, copy=True, fmt=fmt), arch=arch, symbol="main").restored_tirx
    (group,) = mod.attrs["tt.dfb_storage_groups"]
    assert tuple(map(int, group.block_shape_in_tiles)) == (2, 2)
    payload = int(group.block_count) * 4 * tile_bytes
    transform.VerifyTenstorrentDeviceIR()(mod.with_attr("tt.l1_capacity_bytes", payload))
    with pytest.raises(ValueError, match="L1 logical payload lower bound.*exceeds"):
        transform.VerifyTenstorrentDeviceIR()(mod.with_attr("tt.l1_capacity_bytes", payload - 1))


@pytest.mark.parametrize(
    "tile,kwargs,diagnostic",
    [
        ((2, 16), {}, "physical tile shape is unsupported"),
        ((8, 32), {"fmt": "bfp_bf8"}, "direct Tensor load|BFP compute requires"),
    ],
)
def test_reject_movement_only_compute(arch, tile, kwargs, diagnostic):
    from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip

    with pytest.raises((ValueError, NotImplementedError), match=diagnostic):
        lower_and_roundtrip(physical_program(tile, **kwargs), arch=arch, symbol="main")


def test_kernel_geometry_must_agree(arch):
    from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip

    program = physical_program((16, 32))
    with pytest.raises(NotImplementedError, match="must match the kernel physical tile"):
        lower_and_roundtrip(program.with_attr("tt.physical_tile_shape", [32, 16]), arch=arch, symbol="main")
    with pytest.raises(NotImplementedError, match="Unsupported Tenstorrent physical tile shape"):
        lower_and_roundtrip(program.with_attr("tt.physical_tile_shape", [5, 32]), arch=arch, symbol="main")


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_square_subtile_transpose(arch, dtype):
    from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip
    from testing.python.tenstorrent._support.reference import interpret

    tile = (16, 16)
    assert lower_capability("transpose", arch=arch, tile_shape=tile, input_dtype=dtype).device_lower
    program = physical_transpose(tile, dtype)
    device = lower_and_roundtrip(program, symbol="main", arch=arch).device
    data = np.arange(32 * 48, dtype="float32").reshape(32, 48) % 127
    arrays, _ = interpret(device, [data, np.zeros_like(data.T)])
    np.testing.assert_array_equal(arrays[-1], data.T)
    artifact, adapter = compile_numeric(program, arch)
    assert all(abi.tile_shape == tile for abi in adapter.tensor_abi)
    (transpose,) = [line for line in str(artifact).splitlines() if "ttl.transpose " in line]
    assert "tensor<2x3x!ttcore.tile<16x16," in transpose and "-> tensor<3x2x!ttcore.tile<16x16," in transpose
    assert any("transpose_wh_tile(" in Path(path).read_text() for path, kind in adapter.compiled_kernel.kernel_paths if kind == "compute")


@pytest.mark.parametrize(
    "tile,dtype",
    [((8, 32), "bfloat16"), ((8, 16), "bfloat16")] + [((16, 16), dtype) for dtype in ("int32", "uint32", "uint16", "uint8")],
)
def test_unsupported_subtile_transpose_is_rejected(arch, tile, dtype):
    from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip

    assert not lower_capability("transpose", arch=arch, tile_shape=tile, input_dtype=dtype).device_lower
    with pytest.raises(NotImplementedError, match="physical tile shape is unsupported for transpose"):
        lower_and_roundtrip(physical_transpose(tile, dtype, (64, 96)), symbol="main", arch=arch)


def _per_buffer_program(export_tile=(8, 32)):
    shape = (32, 64)

    @T.prim_func
    def main(
        A: T.Tensor(shape, "bfloat16"), B: T.Tensor(shape, "bfloat16"), C: T.Tensor(shape, "bfloat16"), D: T.Tensor(shape, "bfloat16")
    ):
        T.annotate_tile_shape({A: (8, 32), C: export_tile})
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared(shape, "bfloat16", annotations={"tt.tile_shape": (8, 32)})
            b = T.alloc_shared(shape, "bfloat16")
            c = T.alloc_shared(shape, "bfloat16", annotations={"tt.tile_shape": (8, 32)})
            T.copy(A, a)
            T.copy(B, b)
            for i, j in T.Tiles(c):
                c[i, j] = a[i, j] + a[i, j]
            T.copy(c, C)
            T.copy(b, D)

    return main


def test_per_buffer_tiles(arch):
    artifact, adapter = compile_numeric(_per_buffer_program(), arch)
    assert [arg.tile_shape for arg in adapter.tensor_abi] == [(8, 32), (32, 32)] * 2
    assert "tensor<4x2x" in str(artifact)
    assert "tensor<1x2x" in str(artifact)


def test_reject_transfer_between_different_tiles(arch):
    from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip

    with pytest.raises((ValueError, NotImplementedError), match="tile shape"):
        lower_and_roundtrip(_per_buffer_program((32, 32)), arch=arch, symbol="main")


def test_reject_invalid_per_buffer_metadata(arch):
    from tvm import tirx
    from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip

    program = _per_buffer_program()
    with pytest.raises(ValueError, match="uniform and per-buffer"):
        lower_and_roundtrip(program.with_attr("tt.physical_tile_shape", [32, 32]), arch=arch, symbol="main")
    unknown = tirx.Var("missing", "handle")
    with pytest.raises(ValueError, match="non-parameter"):
        lower_and_roundtrip(program.with_attr("tt.tensor_tile_shapes", {unknown: [8, 32]}), arch=arch, symbol="main")


@pytest.mark.parametrize(
    "tile,dtype,fmt",
    [((1, 16), "uint8", ""), ((1, 16), "bfloat16", ""), ((8, 32), "bfloat16", "bfp_bf8"), ((4, 16), "bfloat16", "bfp_bf4")],
)
def test_l1_compact_pages(arch, tile, dtype, fmt):
    program = physical_program(tile, dtype, fmt=fmt, copy=True, memory="l1")
    artifact, adapter = compile_numeric(program, arch)
    assert all(arg.memory_space == "l1" for arg in adapter.tensor_abi)
    assert "buffer = l1" in str(artifact)
    assert "ttl.typecast" not in str(artifact)


def test_l1_overlapping_windows(arch):
    from testing.python.tenstorrent._support.subtile import overlapping_windows

    artifact, adapter = compile_numeric(overlapping_windows(), arch)
    assert [arg.memory_space for arg in adapter.tensor_abi] == ["l1", "dram"]
    assert "buffer = l1" in str(artifact) and "buffer = dram" in str(artifact)


def test_reject_unaligned_l1_pages(arch):
    program = physical_program((1, 16), fmt="bfp_bf4", copy=True, memory="l1")
    with pytest.raises(NotImplementedError, match="L1 .*24-byte.*16 bytes"):
        compile_numeric(program, arch)


@pytest.mark.parametrize("tile", [(16, 32), (32, 16)])
@pytest.mark.parametrize("swap", [True, False])
@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_rectangular_transpose(arch, tile, swap, dtype, tmp_path):
    from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip
    from testing.python.tenstorrent._support.reference import interpret
    from testing.python.tenstorrent._support.repack import pages, replay_repack

    out = tile[::-1] if swap else tile
    shape = (tile[0] * 3, tile[1] * 5) if swap else (64, 96)
    assert lower_capability("transpose", arch=arch, tile_shape=tile, output_tile_shape=out, input_dtype=dtype).device_lower
    program = physical_transpose(tile, dtype, shape, output_tile=out if swap else None)
    artifact, adapter = compile_numeric(program, arch)
    assert [arg.tile_shape for arg in adapter.tensor_abi] == [tile, out]
    assert "ttl.transpose " not in str(artifact)
    assert len(adapter.compiled_kernel.cb_configs) == 2  # input and output only
    x = np.arange(np.prod(shape), dtype="uint16" if dtype == "bfloat16" else "uint32").reshape(shape)
    replay_repack(adapter, tmp_path, [(pages(x, tile), pages(x.T, out))])
    device = lower_and_roundtrip(program, arch=arch, symbol="main").restored_tirx
    data = (x % 127).astype("float32")
    actual, _ = interpret(device, [data, np.full(shape[::-1], np.nan, "float32")])
    np.testing.assert_array_equal(actual[-1], data.T)


def test_reject_incompatible_transpose_geometry(arch):
    from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip

    assert not lower_capability("transpose", arch=arch, tile_shape=(16, 32), output_tile_shape=(16, 16)).device_lower
    program = physical_transpose((16, 32), "float32", (64, 96), output_tile=(16, 16))
    with pytest.raises(NotImplementedError, match="matching or swapped"):
        lower_and_roundtrip(program, arch=arch, symbol="main")


@pytest.mark.parametrize("pipelined", [False, True])
def test_repack_loop(arch, tmp_path, pipelined):
    from testing.python.tenstorrent._support.repack import pages, panel_transpose, replay_repack

    main = panel_transpose(pipelined)

    _, adapter = compile_numeric(main, arch)
    x = np.arange(128 * 64, dtype="uint32").reshape(128, 64)
    tile = (16, 32)
    replay_repack(adapter, tmp_path, [(pages(panel, tile), pages(panel.T, tile)) for panel in np.split(x, 4)])


def test_guarded_repack(arch, tmp_path):
    from testing.python.tenstorrent._support.repack import guarded_transpose, pages, replay_repack

    main = guarded_transpose()

    artifact, adapter = compile_numeric(main, arch)
    assert "scf.if" in str(artifact)
    tile = (16, 32)
    x = np.arange(64 * 64, dtype="uint32").reshape(64, 64)
    for core, panel in enumerate(np.split(x, 2)):
        replay_repack(adapter, tmp_path, [(pages(panel, tile), pages(panel.T, tile))], core_x=core)


def test_transpose_shares_source(arch):
    from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip
    from testing.python.tenstorrent._support.reference import interpret

    @T.prim_func
    def main(A: T.Tensor((32, 64), "float32"), B: T.Tensor((32, 64), "float32"), C: T.Tensor((64, 32), "float32")):
        T.annotate_tile_shape((16, 32))
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((32, 64), "float32")
            c = T.alloc_shared((64, 32), "float32")
            T.copy(A, a)
            T.transpose(a, c)
            T.copy(a, B)
            T.copy(c, C)

    compile_numeric(main, arch)
    device = lower_and_roundtrip(main, arch=arch, symbol="main").restored_tirx
    x = np.arange(32 * 64, dtype="float32").reshape(32, 64)
    result, _ = interpret(device, [x, np.zeros_like(x), np.zeros_like(x.T)])
    np.testing.assert_array_equal(result[1], x)
    np.testing.assert_array_equal(result[2], x.T)


def test_repack_drops_unused_transpose(arch):
    @T.prim_func
    def main(A: T.Tensor((32, 64), "float32"), C: T.Tensor((32, 64), "float32")):
        T.annotate_tile_shape((16, 32))
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((32, 64), "float32")
            b = T.alloc_shared((64, 32), "float32")
            T.copy(A, a)
            T.transpose(a, b)
            T.copy(a, C)

    artifact, _ = compile_numeric(main, arch)
    assert "ttl.raw_element_read" not in str(artifact)


def test_repack_loop_carried_result(arch):
    from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip
    from testing.python.tenstorrent._support.reference import interpret
    from testing.python.tenstorrent._support.repack import loop_carried_transpose

    main = loop_carried_transpose()

    artifact, _ = compile_numeric(main, arch)
    assert str(artifact).count("ttl.raw_element_read") == 2
    device = lower_and_roundtrip(main, arch=arch, symbol="main").restored_tirx
    x = np.arange(32 * 64, dtype="float32").reshape(32, 64)
    result, _ = interpret(device, [x, np.zeros_like(x)])
    np.testing.assert_array_equal(result[1], 8 * x)
