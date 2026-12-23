"""Layout contracts exercised by the first SUMMA and FlashAttention kernels."""

import pytest

from tilelang import tvm
from tilelang.tenstorrent import device_ir as D, lower_tenstorrent_ir, transform
from tvm import ir, tirx

from examples.tenstorrent.flash_attn import make_flash_attention
from examples.tenstorrent.summa import make_summa


@tvm.instrument.pass_instrument
class LayoutSnapshot:
    def __init__(self):
        self.buffers = {}

    def run_after_pass(self, mod, info):
        if info.name.endswith("InferTenstorrentTensorLayout"):
            for func in mod.functions.values():
                self.buffers.update({str(m.buffer.name): m for m in func.attrs["tt.buffer_metadata_table"]})


def _lower(program, arch):
    snapshot = LayoutSnapshot()
    with tvm.transform.PassContext(instruments=[snapshot]):
        mod = lower_tenstorrent_ir(tvm.IRModule({"main": program}), tvm.target.Target({"kind": "tenstorrent", "arch": arch}))
    assert snapshot.buffers
    assert str(mod.attrs["tt.ir_stage"]) == "device"
    transform.VerifyTenstorrentDeviceIR()(mod)
    ir.assert_structural_equal(mod, ir.load_json(ir.save_json(mod)))
    for metadata in snapshot.buffers.values():
        assert str(metadata.memory_layout) == ("interleaved" if metadata.kind == "tensor" else "")
    return mod, snapshot.buffers


def _shape(values):
    return tuple(int(x) for x in values)


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
def test_summa_nonsquare_panels_and_internal_storage(arch):
    mod, buffers = _lower(make_summa(core_m=2, core_n=3, k_stages=2, block_m=64, block_n=32, block_k=32), arch)
    assert _shape(buffers["a_panel"].tile_grid_shape) == (2, 1)
    assert _shape(buffers["b_panel"].tile_grid_shape) == (1, 1)
    assert _shape(buffers["c_local"].tile_grid_shape) == (2, 1)
    assert buffers["c_local"].dfb_block_count is None
    assert int(buffers["a_panel"].dfb_block_count) == 2
    groups = mod.attrs["tt.dfb_storage_groups"]
    assert len(groups) > 2  # transport and accumulator materialization also exist
    assert all(str(g.element_dtype) == "bfloat16" for g in groups)
    assert all(_shape(g.tile_shape) == (32, 32) for g in groups)
    assert str(buffers["c_local"].buffer.dtype) == "float32"
    assert any(
        str(g.producer_slot) == "trisc" and str(g.consumer_slot) == "ncrisc" and _shape(g.block_shape_in_tiles) == (2, 1) for g in groups
    )


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
@pytest.mark.parametrize("causal,core_q,fp32", [(False, 2, False), (True, 2, False), (False, 1, False), (False, 2, True)])
def test_attention_batch_reduction_and_precision_layouts(arch, causal, core_q, fp32):
    kwargs = dict(input_dtype="float32", output_dtype="float32") if fp32 else {}
    mod, buffers = _lower(
        make_flash_attention(batch=2, heads=2, seq_q=64, seq_kv=64, core_q=core_q, core_bh=2, causal=causal, **kwargs), arch
    )
    assert _shape(buffers["Q"].tile_grid_shape) == (2, 2, 2, 2)
    assert _shape(buffers["k_compute_shared"].tile_grid_shape) == (1, 2)  # transpose_B does not change storage geometry
    row = buffers["row_fragment"]
    assert _shape(row.buffer.shape) == (32, 1)
    assert _shape(row.tile_grid_shape) == (1, 1)
    assert row.dfb_block_count is None
    assert _shape(buffers["row_sum_shared"].buffer.shape) == (32, 32)
    assert _shape(buffers["row_sum_shared"].tile_grid_shape) == (1, 1)
    if causal:
        assert _shape(buffers["Mask"].buffer.shape) == (64, 64)
        assert str(buffers["Mask"].buffer.dtype) == "float32"
    families = mod.attrs["tt.compute_value_families"]
    assert any(_shape(f.prototype.logical_shape) == (32, 1) for f in families)
    assert all(str(f.prototype.dtype) == "float32" for f in families)
    dtypes = {str(g.element_dtype) for g in mod.attrs["tt.dfb_storage_groups"]}
    assert dtypes == ({"float32"} if fp32 else {"bfloat16", "float32"})


@pytest.mark.parametrize("field,value,message", [("compute_tile_shape", (16, 32), "tile shape"), ("logical_shape", (32, 32), "descriptor")])
def test_device_verifier_rechecks_fragment_geometry(field, value, message):
    mod, _ = _lower(make_flash_attention(batch=1, heads=1, seq_q=32, seq_kv=32, core_q=1, core_bh=1), "wormhole_b0")
    families = list(mod.attrs["tt.compute_value_families"])
    index = next(i for i, f in enumerate(families) if _shape(f.prototype.logical_shape) == (32, 1))
    family = families[index]
    old = family.prototype
    fields = {
        name: getattr(old, name)
        for name in (
            "value_id",
            "buffer",
            "version",
            "previous_value_id",
            "accumulator_id",
            "source_span",
            "value_kind",
            "logical_shape",
            "compute_tile_shape",
            "dtype",
            "owner_slot",
            "core_domain",
            "materialization_refs",
        )
    }
    fields[field] = [tirx.IntImm("int32", x) for x in value]
    corrupted = ir.make_node("tl.tenstorrent.ComputeValueDescriptor", **fields)
    families[index] = D.DeviceIRDescriptorFamily(corrupted, family.positions, family.fields, family.source_parts)
    bad = mod.with_attr("tt.compute_value_families", families)
    before = ir.save_json(bad)
    with pytest.raises(ValueError, match=message):
        transform.VerifyTenstorrentDeviceIR()(bad)
    assert ir.save_json(bad) == before
