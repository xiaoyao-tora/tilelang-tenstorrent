"""Separate data movement, storage conversion and arithmetic precision."""

import pytest
from tilelang.tenstorrent.capabilities import lower_capability
from tilelang.tenstorrent.ttl_codegen.module import emit_ttl
from testing.python.tenstorrent._support.device_ir_roundtrip import lower_and_roundtrip
from testing.python.tenstorrent._support.numeric import unpack_program
from testing.python.tenstorrent.dtype.test_tilelang_tenstorrent_integer_support import binary_program, storage_program
from testing.python.tenstorrent.hardware.utils import compile_kernel
from testing.python.tenstorrent.lower.test_tilelang_tenstorrent_phase4_compute import gemm_program

pytestmark = pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])


def _compile(program, arch):
    result = lower_and_roundtrip(program, symbol="main", arch=arch)
    pytest.importorskip("ttl")
    pytest.importorskip("ttnn")
    artifact = emit_ttl(result.restored_tirx)
    assert artifact.operation.verify()
    adapter = compile_kernel(program, arch).adapter
    assert adapter.compiled_kernel.kernel_paths
    return artifact, adapter


def test_uint8_transfer_only(arch):
    assert lower_capability("copy", arch=arch, input_dtype="uint8").device_lower
    assert not lower_capability("elementwise", arch=arch, input_dtype="uint8").device_lower
    with pytest.raises(NotImplementedError, match="pure data movement"):
        lower_and_roundtrip(binary_program("uint8", "add"), symbol="main", arch=arch)
    artifact, adapter = _compile(storage_program("uint8"), arch)
    import ttnn

    assert all(adapter._dtype(a.dtype) == ttnn.uint8 for a in adapter.tensor_abi)
    assert "ttl.add " not in str(artifact) and "ttl.store " not in str(artifact)


@pytest.mark.parametrize("fmt", ["bfp_bf8", "bfp_bf4"])
def test_unpack_to_fp32(arch, fmt):
    artifact, _ = _compile(unpack_program(fmt), arch)
    (line,) = [line for line in str(artifact).splitlines() if "ttl.typecast " in line]
    assert fmt in line and "f32" in line and "bf16" not in line


@pytest.mark.parametrize("clear", [False, True])
def test_shared_mixed_product(arch, clear):
    artifact, _ = _compile(gemm_program(clear=clear, input_dtype="bfloat16", output_dtype="float32"), arch)
    with artifact.context:
        compute = next(f for f in artifact.body.operations if f.sym_name.value == "main_trisc")
        ops = list(compute.body.blocks[0].operations)
        (product,) = [op for op in ops if op.operation.name == "ttl.matmul"]
        assert all("f32" in str(x.type) for x in (*product.operands, product.result))
        assert sum(op.operation.name == "ttl.typecast" for op in ops) == 2
        assert sum(op.operation.name == "ttl.add" for op in ops) == int(not clear)
