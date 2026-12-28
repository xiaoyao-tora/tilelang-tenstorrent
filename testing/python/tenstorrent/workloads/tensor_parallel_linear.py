"""Tensor-parallel linear workloads using all-reduce or all-gather."""

from typing import Literal

from tilelang.tenstorrent import language as T


_TILE = 32


def _validate(
    mode: str,
    core_count: int,
    block_m: int,
    block_n: int,
    block_k: int,
    input_dtype: str,
    accum_dtype: str,
    output_dtype: str,
) -> None:
    if mode not in ("all_reduce", "all_gather"):
        raise ValueError("mode must be 'all_reduce' or 'all_gather'")
    for name, value in (
        ("core_count", core_count),
        ("block_m", block_m),
        ("block_n", block_n),
        ("block_k", block_k),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    for name, value in (
        ("block_m", block_m),
        ("block_n", block_n),
        ("block_k", block_k),
    ):
        if value % _TILE:
            raise ValueError(f"{name} must be divisible by {_TILE}")
    if (input_dtype, accum_dtype, output_dtype) != (
        "float32",
        "float32",
        "float32",
    ):
        raise ValueError("the current collective workload requires FP32 inputs, partials, and outputs")


def make_tensor_parallel_linear(
    mode: Literal["all_reduce", "all_gather"] = "all_reduce",
    *,
    core_count: int = 2,
    block_m: int = 32,
    block_n: int = 32,
    block_k: int = 32,
    input_dtype: str = "float32",
    accum_dtype: str = "float32",
    output_dtype: str = "float32",
    full_k_gather: bool = False,
):
    """Return a row-parallel or column-parallel linear PrimFunc.

    ``all_reduce`` sums K-sharded partial products. ``all_gather`` concatenates
    independently computed output-column shards into every Core's result.
    Set full_k_gather to use the same two full-K products as all_reduce.
    The two ranges reduce loss of small weights during dot-product alignment.
    This costs another GEMM and does not promise IEEE FP32 matrix arithmetic.
    Leading Tensor axes hold the per-Core input shards and replicated outputs.
    """
    _validate(
        mode,
        core_count,
        block_m,
        block_n,
        block_k,
        input_dtype,
        accum_dtype,
        output_dtype,
    )
    annotations = {"tt.tile_shape": (_TILE, _TILE), "tt.dfb_block_count": 2}
    group = T.comm.CoreRange((0, 0), (core_count, 1))

    @T.macro
    def local_product(a, b, out):
        # Partition finite weights by column. Separate terms more than eight
        # binary orders below the peak before alignment in the matrix engine.
        # The masks are complementary even for an all-zero column.
        magnitude = T.alloc_shared((block_k, block_n), "float32", annotations=annotations)
        peak = T.alloc_fragment((1, block_n), "float32")
        mask = T.alloc_shared((block_k, block_n), "float32", annotations=annotations)
        large = T.alloc_shared((block_k, block_n), input_dtype, annotations=annotations)
        small = T.alloc_shared((block_k, block_n), input_dtype, annotations=annotations)
        high_product = T.alloc_fragment((block_m, block_n), accum_dtype)
        low_product = T.alloc_fragment((block_m, block_n), accum_dtype)
        for row, col in T.Tiles(magnitude):
            magnitude[row, col] = T.abs(b[row, col])
        T.reduce_max(magnitude, peak, dim=0, clear=True)
        for row, col in T.Tiles(mask):
            mask[row, col] = T.gt(magnitude[row, col], peak[0, col] * T.float32(1.0 / 256.0))
        for row, col in T.Tiles(large):
            large[row, col] = b[row, col] * mask[row, col]
        for row, col in T.Tiles(small):
            small[row, col] = b[row, col] * (T.float32(1.0) - mask[row, col])
        T.gemm(a, large, high_product, clear_accum=True)
        T.gemm(a, small, low_product, clear_accum=True)
        for row, col in T.Tiles(out):
            out[row, col] = high_product[row, col] + low_product[row, col]

    if mode == "all_reduce":

        @T.prim_func
        def tensor_parallel_all_reduce(
            A: T.Tensor((core_count, block_m, block_k), input_dtype),
            B: T.Tensor((core_count, block_k, block_n), input_dtype),
            Output: T.Tensor((core_count, block_m, block_n), output_dtype),
        ):
            with T.Kernel(core_count, 1, threads=1) as (core_x, _core_y):
                a_shared = T.alloc_shared((block_m, block_k), input_dtype, annotations=annotations)
                b_shared = T.alloc_shared((block_k, block_n), input_dtype, annotations=annotations)
                partial_shared = T.alloc_shared((block_m, block_n), accum_dtype, annotations=annotations)
                reduced_shared = T.alloc_shared((block_m, block_n), accum_dtype, annotations=annotations)
                output_shared = T.alloc_shared((block_m, block_n), output_dtype, annotations=annotations)

                T.copy(A[core_x, 0:block_m, 0:block_k], a_shared)
                T.copy(B[core_x, 0:block_k, 0:block_n], b_shared)
                local_product(a_shared, b_shared, partial_shared)
                T.comm.all_reduce(
                    src=partial_shared,
                    dst=reduced_shared,
                    group=group,
                    op="sum",
                )
                for row, col in T.Tiles(output_shared):
                    output_shared[row, col] = reduced_shared[row, col] + T.float32(0.0)
                T.copy(
                    output_shared,
                    Output[core_x, 0:block_m, 0:block_n],
                )

        return tensor_parallel_all_reduce

    gathered_n = core_count * block_n

    @T.prim_func
    def tensor_parallel_all_gather(
        A: T.Tensor((core_count, block_m, block_k), input_dtype),
        B: T.Tensor((core_count, block_k, block_n), input_dtype),
        Output: T.Tensor((core_count, block_m, gathered_n), output_dtype),
    ):
        with T.Kernel(core_count, 1, threads=1) as (core_x, _core_y):
            a_shared = T.alloc_shared((block_m, block_k), input_dtype, annotations=annotations)
            b_shared = T.alloc_shared((block_k, block_n), input_dtype, annotations=annotations)
            local_shared = T.alloc_shared((block_m, block_n), accum_dtype, annotations=annotations)
            gathered_shared = T.alloc_shared((block_m, gathered_n), accum_dtype, annotations=annotations)
            output_shared = T.alloc_shared((block_m, gathered_n), output_dtype, annotations=annotations)

            T.copy(A[core_x, 0:block_m, 0:block_k], a_shared)
            T.copy(B[core_x, 0:block_k, 0:block_n], b_shared)
            if full_k_gather:
                local_product(a_shared, b_shared, local_shared)
            else:
                T.gemm(a_shared, b_shared, local_shared, clear_accum=True)
            T.comm.all_gather(
                src=local_shared,
                dst=gathered_shared,
                group=group,
                axis=1,
            )
            for row, col in T.Tiles(output_shared):
                output_shared[row, col] = gathered_shared[row, col] + T.float32(0.0)
            T.copy(
                output_shared,
                Output[core_x, 0:block_m, 0:gathered_n],
            )

    return tensor_parallel_all_gather
