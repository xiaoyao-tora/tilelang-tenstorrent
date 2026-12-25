"""Numerical primitives shared by compiler and device tests."""

from tilelang.tenstorrent import language as T


def unary_program(dtype, operation):
    op = getattr(T, operation)

    @T.prim_func
    def main(A: T.Tensor((32, 32), dtype), C: T.Tensor((32, 32), dtype)):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((32, 32), dtype)
            c = T.alloc_shared((32, 32), dtype)
            T.copy(A, a)
            for i, j in T.Tiles(c):
                c[i, j] = op(a[i, j])
            T.copy(c, C)

    return main


def compare_program(dtype, operation):
    op = getattr(T, operation)

    @T.prim_func
    def main(A: T.Tensor((32, 32), dtype), B: T.Tensor((32, 32), dtype), C: T.Tensor((32, 32), dtype)):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((32, 32), dtype)
            b = T.alloc_shared((32, 32), dtype)
            c = T.alloc_shared((32, 32), dtype)
            T.copy(A, a)
            T.copy(B, b)
            for i, j in T.Tiles(c):
                c[i, j] = op(a[i, j], b[i, j])
            T.copy(c, C)

    return main


def unpack_program(fmt):
    @T.prim_func
    def main(A: T.Tensor((64, 64), "bfloat16"), C: T.Tensor((64, 64), "float32")):
        T.annotate_storage_format({A: fmt})
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((64, 64), "bfloat16", annotations={"tt.storage_format": fmt})
            c = T.alloc_shared((64, 64), "float32")
            T.copy(A, a)
            for i, j in T.Tiles(c):
                c[i, j] = T.cast(a[i, j], "float32")
            T.copy(c, C)

    return main


def physical_transpose(tile, dtype, shape=(32, 48), *, output_tile=None):
    output = shape[::-1]
    target = output_tile or tile

    @T.prim_func
    def main(A: T.Tensor(shape, dtype), C: T.Tensor(output, dtype)):
        if output_tile is None:
            T.annotate_tile_shape(tile)
        else:
            T.annotate_tile_shape({A: tile, C: target})
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared(shape, dtype, annotations={"tt.tile_shape": tile})
            c = T.alloc_shared(output, dtype, annotations={"tt.tile_shape": target})
            T.copy(A, a)
            T.transpose(a, c)
            T.copy(c, C)

    return main


def physical_program(tile, dtype="bfloat16", *, copy=False, fmt="", shape=None, memory=None):
    shape = shape or (tile[0] * 2, tile[1] * 2)

    @T.prim_func
    def main(A: T.Tensor(shape, dtype), C: T.Tensor(shape, dtype)):
        T.annotate_tile_shape(tile)
        if memory:
            T.annotate_memory_space({A: memory, C: memory})
        if fmt:
            T.annotate_storage_format({A: fmt, C: fmt})
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared(shape, dtype, annotations={"tt.tile_shape": tile, "tt.storage_format": fmt})
            T.copy(A, a)
            if copy:
                T.copy(a, C)
            else:
                c = T.alloc_shared(shape, dtype)
                for i, j in T.Tiles(c):
                    c[i, j] = a[i, j] + a[i, j]
                T.copy(c, C)

    return main


def mixed_gemm_program(size=64, output_dtype="bfloat16", transpose=False):
    metadata = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": 2}

    @T.prim_func
    def main(A: T.Tensor((size, size), "bfloat16"), B: T.Tensor((size, size), "bfloat16"), C: T.Tensor((size, size), output_dtype)):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            b = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            accumulator = T.alloc_fragment((size, size), "float32")
            output = T.alloc_shared((size, size), output_dtype, annotations=metadata)
            T.copy(A, a)
            T.copy(B, b)
            T.clear(accumulator)
            T.gemm(a, b, accumulator, transpose_B=transpose)
            T.copy(accumulator, output)
            T.copy(output, C)

    return main


def serial_gemm(output_dtype, stages=3, *, m=32, n=64, panel=32, storage="bfloat16", accum="float32", transpose_rhs=False):
    rhs_shape = (n, panel * stages) if transpose_rhs else (panel * stages, n)
    rhs_panel = (n, panel) if transpose_rhs else (panel, n)

    @T.prim_func
    def main(A: T.Tensor((m, panel * stages), storage), B: T.Tensor(rhs_shape, storage), C: T.Tensor((m, n), output_dtype)):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((m, panel), storage)
            b = T.alloc_shared(rhs_panel, storage)
            acc = T.alloc_fragment((m, n), accum)
            T.clear(acc)
            for k in T.serial(stages):
                T.copy(A[:, k * panel : k * panel + panel], a)
                if transpose_rhs:
                    T.copy(B[:, k * panel : k * panel + panel], b)
                else:
                    T.copy(B[k * panel : k * panel + panel, :], b)
                T.gemm(a, b, acc, clear_accum=False, transpose_B=transpose_rhs)
            T.copy(acc, C)

    return main


def compile_numeric(program, arch):
    import pytest

    from tilelang.tenstorrent.ttl_codegen.module import emit_ttl
    from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip
    from testing.python.tenstorrent.hardware.utils import compile_kernel

    result = lower_and_roundtrip(program, symbol="main", arch=arch)
    pytest.importorskip("ttl")
    pytest.importorskip("ttnn")
    artifact = emit_ttl(result.restored_tirx)
    assert artifact.operation.verify()
    adapter = compile_kernel(program, arch).adapter
    assert adapter.compiled_kernel.kernel_paths
    return artifact, adapter


def streaming_inputs(storage="bfloat16", accum="float32"):
    """Every output tile has a distinct phase and depends on all three stages."""
    import torch

    dtype = getattr(torch, storage)
    lhs = torch.zeros((96, 96), dtype=dtype)
    rhs = torch.ones_like(lhs)
    large = 4096 if accum == "float32" else 64
    lhs[:, 0], lhs[:, 32], lhs[:, 64] = large, 1 + torch.arange(96) % 3, -large
    rhs[32, :] = 1 + torch.arange(96) % 3
    return lhs, rhs


def cancellation_inputs():
    """The second panel adds 1 to 256. A BF16 spill would discard it."""
    import torch

    lhs = torch.zeros((32, 96), dtype=torch.bfloat16)
    lhs[:, ::32] = torch.tensor([256.0, 1.0, -256.0], dtype=torch.bfloat16)
    rhs = torch.ones((96, 64), dtype=torch.bfloat16)
    return lhs, rhs
