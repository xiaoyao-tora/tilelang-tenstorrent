"""Device descriptor to TTL type conversion."""

from __future__ import annotations


from .layout import plan_tensor_layout, tile_dtype


def validate_transfer_alignment(tensor, arch: str, *, read: bool) -> None:
    """Check the compact CB stride against TT-Metal's NoC alignment."""
    # Tensor pages are individually aligned, but TT-Lang steps through the
    # CB by payload size. Both chips require 16 bytes for L1 and DRAM writes.
    space = str(tensor.memory_space)
    alignment = {"wormhole_b0": 32, "blackhole": 64}[arch] if read and space == "dram" else 16
    height, width = map(int, tensor.tile_shape)
    elements = height * width
    fmt = str(tensor.storage_format)
    if fmt:
        # Match PhysicalCapacityBytes and ttcore::TileType::getSizeBytes.
        exponent_bytes = ((elements // 16 + 15) // 16) * 16
        page_bytes = exponent_bytes + {"bfp_bf8": elements, "bfp_bf4": elements // 2}[fmt]
    else:
        page_bytes = elements * tensor.dtype.bits // 8
    if page_bytes % alignment:
        direction = "read" if read else "write"
        raise NotImplementedError(
            f"{arch} {space.upper()} {direction} of Tensor {tensor.global_arg_index} with {height}x{width} {fmt or tensor.dtype} "
            f"uses a {page_bytes}-byte CB page. Compact transfers require a page stride divisible by {alignment} bytes"
        )


class TTLTypeConverter:
    def __init__(self, bindings, context, *, expand_vectors=False) -> None:
        self.bindings = bindings
        self.context = context
        self.expand_vectors = expand_vectors

    @staticmethod
    def static_shape(values, name: str) -> list[int]:
        try:
            result = [int(value) for value in values]
        except (TypeError, ValueError) as error:
            raise NotImplementedError(f"TTL codegen requires static {name}") from error
        if any(value <= 0 for value in result):
            raise ValueError(f"TTL codegen requires positive {name}, got {result}")
        return result

    def physical_shape(self, values, name):
        # A rank-one TTNN tensor stores elements along the first tile row.
        # Compute requires that row to be explicit throughout the CB path.
        shape = self.static_shape(values, name)
        return [1, *shape] if self.expand_vectors and len(shape) == 1 else shape

    def tile_type(self, dtype, tile_shape):
        height, width = self.static_shape(tile_shape, "tile shape")
        return self.bindings.ttcore.ir.TileType.get(
            self.context,
            height,
            width,
            int(tile_dtype(self.bindings, dtype)),
        )

    def storage_tile_type(self, descriptor):
        storage_format = str(descriptor.storage_format)
        if not storage_format:
            dtype = descriptor.element_dtype if hasattr(descriptor, "element_dtype") else descriptor.dtype
            return self.tile_type(dtype, descriptor.tile_shape)
        formats = {
            "bfp_bf8": self.bindings.ttcore.DataType.BFP_BFloat8,
            "bfp_bf4": self.bindings.ttcore.DataType.BFP_BFloat4,
        }
        if storage_format not in formats:
            raise ValueError(f"Unknown Tenstorrent storage_format {storage_format!r}")
        height, width = self.static_shape(descriptor.tile_shape, "tile shape")
        return self.bindings.ttcore.ir.TileType.get(self.context, height, width, int(formats[storage_format]))

    def logical_block_type(self, descriptor):
        return self.bindings.ir.RankedTensorType.get(
            self.physical_shape(descriptor.block_shape_in_tiles, "DFB block shape"),
            self.tile_type(descriptor.element_dtype, descriptor.tile_shape),
        )

    def block_type(self, descriptor):
        return self.bindings.ir.RankedTensorType.get(
            self.physical_shape(descriptor.block_shape_in_tiles, "DFB block shape"),
            self.storage_tile_type(descriptor),
        )

    def circular_buffer_type(self, descriptor):
        return self.bindings.ttl.CircularBufferType.get(
            self.context,
            self.physical_shape(descriptor.block_shape_in_tiles, "DFB block shape"),
            self.storage_tile_type(descriptor),
            int(descriptor.block_count),
        )

    def tensor_type(self, descriptor, launch_grid):
        memory_space = str(descriptor.memory_space)
        buffer_types = {
            "dram": self.bindings.ttl.BufferType.DRAM,
            "l1": self.bindings.ttl.BufferType.L1,
        }
        if memory_space not in buffer_types:
            raise NotImplementedError(f"TTL Tensor memory space {memory_space!r} is not supported")
        memory_layout = str(descriptor.memory_layout)
        layouts = {
            "interleaved": self.bindings.ttl.TensorMemoryLayout.Interleaved,
            "height_sharded": self.bindings.ttl.TensorMemoryLayout.HeightSharded,
            "width_sharded": self.bindings.ttl.TensorMemoryLayout.WidthSharded,
            "block_sharded": self.bindings.ttl.TensorMemoryLayout.BlockSharded,
        }
        if memory_layout not in layouts:
            raise NotImplementedError(f"TTL Tensor memory layout {memory_layout!r} is not supported")
        tile_type = self.storage_tile_type(descriptor)
        logical_shape = self.physical_shape(descriptor.shape, "Tensor shape")
        if descriptor.shard_spec is None and memory_space == "dram" and memory_layout == "interleaved" and len(descriptor.shape) >= 2:
            grid = list(plan_tensor_layout(descriptor, launch_grid).distribution_grid)
        elif descriptor.shard_spec is None:
            grid = [1, 1]
        else:
            domain = descriptor.shard_spec.core_domain
            grid = [
                int(domain.end.x) - int(domain.begin.x),
                int(domain.end.y) - int(domain.begin.y),
            ]
        layout = self.bindings.ttl.ir.LayoutAttr.get(
            self.context,
            logical_shape,
            tile_type,
            int(buffer_types[memory_space]),
            grid,
            int(layouts[memory_layout]),
        )
        return self.bindings.ir.RankedTensorType.get(
            self.physical_shape(descriptor.tile_grid_shape, "Tensor tile-grid shape"),
            tile_type,
            layout,
        )

    def value_type(self, descriptor):
        logical_shape = self.static_shape(descriptor.logical_shape, "compute-value logical shape")
        tile_shape = self.static_shape(descriptor.compute_tile_shape, "compute-value tile shape")
        if len(logical_shape) != len(tile_shape):
            raise ValueError("compute-value logical and tile shapes have different ranks")
        block_shape = []
        for logical, tile in zip(logical_shape, tile_shape):
            block_shape.append((logical + tile - 1) // tile)
        return self.bindings.ir.RankedTensorType.get(
            block_shape,
            self.tile_type(descriptor.dtype, tile_shape[-2:]),
        )


__all__ = ["TTLTypeConverter"]
