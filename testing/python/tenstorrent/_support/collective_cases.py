"""Collective programs and independent, rank-distinct whole-tensor references."""

import torch

from tilelang.tenstorrent import language as T


COLLECTIVE_CASES = {
    "gather-pair": dict(kind="all_gather", group="grid", rounds=1, ny=1, axis=0, dtype="bfloat16"),
    "gather-tall": dict(kind="all_gather", group="grid", rounds=1, ny=1, axis=0, panel=(96, 64)),
    "gather-wide": dict(kind="all_gather", group="grid", rounds=1, ny=1, axis=1, panel=(128, 128), dtype="bfloat16"),
    "gather-grid": dict(kind="all_gather", group="grid", rounds=2),
    "gather-rows": dict(kind="all_gather", group="row", rounds=2, axis=0),
    "gather-columns": dict(kind="all_gather", group="column", rounds=1, dtype="bfloat16"),
    "sum-pair": dict(kind="all_reduce", group="grid", rounds=1, ny=1, dtype="bfloat16"),
    "sum-grid": dict(kind="all_reduce", group="grid", rounds=2),
    "max-pair": dict(kind="all_reduce", group="grid", rounds=2, ny=1, op="max"),
    "max-grid": dict(kind="all_reduce", group="grid", rounds=1, op="max", dtype="bfloat16"),
    "min-pair": dict(kind="all_reduce", group="grid", rounds=1, ny=1, op="min", dtype="bfloat16"),
    "min-grid": dict(kind="all_reduce", group="grid", rounds=2, op="min"),
    "sum-rows": dict(kind="all_reduce", group="row", rounds=2),
    "sum-columns": dict(kind="all_reduce", group="column", rounds=2),
}


def make_collective(kind, group, rounds, *, nx=2, ny=2, axis=1, op="sum", dtype="float32", panel=(32, 32)):
    rows, columns = panel
    count = nx * ny
    size = {"row": nx, "column": ny, "grid": count}[group]
    height = rows * size if kind == "all_gather" and axis == 0 else rows
    width = columns * size if kind == "all_gather" and axis == 1 else columns

    def group_at(x, y):
        if group == "row":
            return T.comm.CoreRange((0, y), (nx, y + 1))
        if group == "column":
            return T.comm.CoreRange((x, 0), (x + 1, ny))
        return T.comm.CoreRange((0, 0), (nx, ny))

    @T.prim_func
    def main(A: T.Tensor((rows * count * rounds, columns), dtype), C: T.Tensor((height * count * rounds, width), dtype)):
        with T.Kernel(nx, ny, threads=1) as (x, y):
            src = T.alloc_shared((rows, columns), dtype)
            dst = T.alloc_shared((height, width), dtype)
            for i in T.serial(rounds):
                index = i * count + y * nx + x
                T.copy(A[index * rows : (index + 1) * rows, :], src)
                if kind == "all_gather":
                    T.comm.all_gather(src=src, dst=dst, group=group_at(x, y), axis=axis)
                else:
                    T.comm.all_reduce(src=src, dst=dst, group=group_at(x, y), op=op)
                T.copy(dst, C[index * height : (index + 1) * height, :])

    return main


def collective_tensors(kind, group, rounds, *, nx=2, ny=2, axis=1, op="sum", dtype="float32", panel=(32, 32)):
    # Each rank and round has different data. Keep every partial sum exact in
    # BF16 and vary the winning rank of a min/max across elements of the tile.
    rows, columns = panel
    count = nx * ny
    generator = torch.Generator().manual_seed(19)
    panels = torch.randint(-24, 24, (rounds, count, rows, columns), generator=generator)
    panels = panels.to(getattr(torch, dtype))
    ranks = torch.arange(count).reshape(ny, nx)
    groups = {"row": ranks, "column": ranks.T, "grid": ranks.reshape(1, -1)}[group]
    results = [None] * count
    for members in groups.tolist():
        tiles = panels[:, members]
        if kind == "all_gather":
            result = torch.cat(tiles.unbind(1), dim=axis + 1)
        else:
            result = {"sum": torch.sum, "max": torch.amax, "min": torch.amin}[op](tiles, dim=1)
        for member in members:
            results[member] = result
    return panels.reshape(-1, columns), torch.stack(results, dim=1).flatten(0, 2)
