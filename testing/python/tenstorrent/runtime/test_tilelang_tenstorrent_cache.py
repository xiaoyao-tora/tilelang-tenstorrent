"""In-process TTNN compilation identity and temporary C++ artifact checks."""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import pytest

import tilelang
from tilelang import tvm
from tilelang.jit.adapter.ttnn.kernel_cache import TTNNKernelCache
from tilelang.tenstorrent import lower_tenstorrent_ir, ttlang_adapter
from tilelang.tenstorrent.ttl_codegen import artifact
from testing.python.tenstorrent.hardware.kernels import make_add


def _metadata():
    target = tvm.target.Target({"kind": "tenstorrent", "arch": "wormhole_b0"})
    device = lower_tenstorrent_ir(tvm.IRModule({"add": make_add("float32")}), target)
    return artifact.build_module_metadata(device)


def test_program_hash_covers_contract_and_options(monkeypatch):
    builds = {"tt-lang": "1", "ttnn": "1", "ttl.build_info": {"tt_metal": "v1"}, "libtt_metal.so": "runtime"}
    monkeypatch.setattr(ttlang_adapter, "compiler_builds", lambda builds=builds: builds)
    metadata = _metadata()

    def key(options=None, **changes):
        return ttlang_adapter.stable_program_hash(SimpleNamespace(metadata=replace(metadata, **changes)), compiler_options=options)

    original = key()
    assert original == key()
    assert key({"a": 1, "b": False}) == key({"b": False, "a": 1})
    for field, value in (
        ("target_arch", "blackhole"),
        ("launch_grid", (2, 2)),
        ("tensor_abi", (replace(metadata.tensor_abi[0], memory_space="l1"), *metadata.tensor_abi[1:])),
        ("precision_policy", (("add", "bits16_required", "forbidden"),)),
        ("build_digest", "changed"),
        ("contract_digest", "changed"),
        ("dependency_revisions", (("tt-lang", "other"),)),
    ):
        assert key(**{field: value}) != original
    for field, value in builds.items():
        with monkeypatch.context() as patch:
            patch.setitem(builds, field, str(value) + "-other")
            assert key() != original


@pytest.mark.parametrize("source", ["pipeline.py", "layout.py"])
def test_codegen_build_includes_emitter(monkeypatch, source):
    original = artifact._codegen_build_digest()
    read = Path.read_bytes
    emitter = Path(artifact.__file__).resolve().with_name(source)
    monkeypatch.setattr(Path, "read_bytes", lambda path: read(path) + (b"# changed" if path == emitter else b""))
    assert artifact._codegen_build_digest() != original


@pytest.fixture
def compiler_cache(monkeypatch, tmp_path):
    if find_spec("ttl") is None or find_spec("ttnn") is None:
        pytest.skip("requires TT-Lang and TTNN")
    from ttl import ttl_api

    monkeypatch.setenv("TTLANG_COMPILE_ONLY", "1")
    monkeypatch.delenv("TILELANG_DISABLE_CACHE", raising=False)
    cache = TTNNKernelCache()
    monkeypatch.setattr(cache, "_memory_cache", {})
    assert tilelang.env.is_cache_enabled()
    writes = []

    def write(name, source):
        path = tmp_path / f"{len(writes)}-{name}.cpp"
        path.write_text(source)
        writes.append(path)
        return str(path)

    monkeypatch.setattr(ttl_api, "_write_kernel_to_tmp", write)
    return cache, writes


def _compile(arch="wormhole_b0", dtype="float32", flags=None):
    return tilelang.compile(
        make_add(dtype), target={"kind": "tenstorrent", "arch": arch}, target_host="c", execution_backend="ttnn", compile_flags=flags
    )


def test_public_cache_reuses_and_invalidates(compiler_cache, monkeypatch):
    from ttl import CompilerOptions

    cache, writes = compiler_cache
    first = _compile()
    assert _compile() is first
    assert len(writes) == 3 and len(cache._memory_cache) == 1
    variants = [
        _compile("blackhole"),
        _compile(dtype="bfloat16"),
        _compile(flags=["--no-ttl-reduce-full-fp32"]),
        _compile(flags=["--ttl-specialize-cores"]),
    ]
    for name in ("tt-lang", "ttnn", "libtt_metal.so", "ttl.build_info"):
        with monkeypatch.context() as patch:
            builds = {**ttlang_adapter.compiler_builds(), name: "changed"}
            patch.setattr(ttlang_adapter, "compiler_builds", lambda builds=builds: builds)
            variants.append(_compile())
            assert _compile() is variants[-1]
    assert len(cache._memory_cache) == len(variants) + 1
    assert len({k.adapter.compiled_kernel.program_hash for k in [first, *variants]}) == len(variants) + 1
    assert _compile() is first
    assert not Path(first._tilelang_cache_path).exists()
    options = CompilerOptions()
    program = first.adapter.device_artifact
    key = first.adapter.compiled_kernel.program_hash
    assert ttlang_adapter.stable_program_hash(program, compiler_options=CompilerOptions.from_string("--ttl-maximize-dst")) == key
    for changes in (dict(l1_budget=65536), dict(pipe_batch_tiles=2), dict(strict_f32_acc=True), dict(specialize_cores=True)):
        assert ttlang_adapter.stable_program_hash(program, compiler_options=replace(options, **changes)) != key


@pytest.mark.parametrize("damage", ["delete", "replace", "empty"])
def test_changed_external_kernel_requires_recompilation(compiler_cache, damage):
    cache, writes = compiler_cache
    first = _compile()
    original = writes[0].read_bytes()
    if damage == "delete":
        writes[0].unlink()
    else:
        writes[0].write_bytes(b"" if damage == "empty" else b"x" * len(original))
    with pytest.raises(ttlang_adapter.KernelSourceError):
        first.adapter.get_kernel_source()
    second = _compile()
    assert first is not second
    assert second.adapter.compiled_kernel.program_hash == first.adapter.compiled_kernel.program_hash
    assert writes[3].read_bytes() == original
    assert _compile() is second
    assert len(writes) == 6 and len(cache._memory_cache) == 1


def test_clear_cache_releases_compiled_objects_only(compiler_cache, monkeypatch):
    import weakref

    cache, _ = compiler_cache
    monkeypatch.setattr(cache, "_clear_disk_cache", lambda: pytest.fail("TTNN must leave other backends' disk caches alone"))
    for _ in range(3):
        kernel = _compile()
        assert _compile() is kernel
        package = weakref.ref(kernel.adapter.compiled_kernel)
        another = weakref.ref(_compile(dtype="bfloat16"))
        assert len(cache._memory_cache) == 2
        del kernel
        cache.clear_cache()
        assert not cache._memory_cache
        assert package() is None and another() is None


def _check_nanobind_shutdown(script, *, cwd, env=None):
    import subprocess
    import sys

    child = subprocess.run(
        [sys.executable, "-c", script],
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=120,
    )
    assert child.returncode == 0, child.stdout
    assert "nanobind: leaked" not in child.stdout, child.stdout
    return child.stdout


def test_standalone_ttnn_import_releases_nanobind_objects(tmp_path):
    """Isolate TTNN shutdown from TileLang's compilation cache and import order."""
    if find_spec("ttnn") is None:
        pytest.skip("requires TTNN")
    _check_nanobind_shutdown("import ttnn", cwd=tmp_path)


def test_default_cache_releases_nanobind_objects_before_exit(tmp_path):
    import os

    if find_spec("ttl") is None or find_spec("ttnn") is None:
        pytest.skip("requires TT-Lang and TTNN")
    script = """
from testing.python.tenstorrent.runtime.test_tilelang_tenstorrent_cache import _compile, TTNNKernelCache
def fill():
    for dtype in ('float32', 'bfloat16'):
        assert _compile(dtype=dtype) is _compile(dtype=dtype)
fill()
assert len(TTNNKernelCache()._memory_cache) == 2
print("cache populated")
"""
    env = dict(os.environ, TTLANG_COMPILE_ONLY="1", TILELANG_DISABLE_CACHE="0", TILELANG_CACHE_DIR=str(tmp_path))
    output = _check_nanobind_shutdown(script, cwd=Path(__file__).resolve().parents[4], env=env)
    assert "cache populated" in output, output


def test_math_fidelity_forwarding_and_cache(compiler_cache, monkeypatch):
    from ttl import ttl_api

    calls = []
    original = ttl_api._compile_ttnn_kernel

    def record(*args, **kwargs):
        calls.append(kwargs.get("math_fidelity"))
        return original(*args, **kwargs)

    monkeypatch.setattr(ttl_api, "_compile_ttnn_kernel", record)
    levels = ["LoFi", "HiFi2", "HiFi3", "HiFi4"]
    kernels = [_compile(flags=[f"--tt-math-fidelity={level}"]).adapter.compiled_kernel for level in levels]
    assert _compile(flags=["--tt-math-fidelity=LoFi"]).adapter.compiled_kernel is kernels[0]
    assert len({kernel.program_hash for kernel in kernels}) == len(levels)
    assert calls == levels
    with pytest.raises(ValueError, match="math_fidelity"):
        _compile(flags=["--tt-math-fidelity=HiFi1"])
    with pytest.raises(ValueError, match="only once"):
        _compile(flags=["--tt-math-fidelity=LoFi", "--tt-math-fidelity=HiFi2"])


def test_fpu_broadcast_mul_cache_and_flags(compiler_cache):
    flag = "--tt-fpu-broadcast-mul"
    base = _compile(flags=["--tt-math-fidelity=HiFi4"])
    flags = [flag, "--tt-math-fidelity=HiFi4"]
    fast = _compile(flags=flags)
    assert _compile(flags=flags) is fast
    assert base.adapter.compiled_kernel.program_hash != fast.adapter.compiled_kernel.program_hash
    for invalid in [[flag, flag], [flag + "=false"]]:
        with pytest.raises(ValueError, match="tt-fpu-broadcast-mul"):
            _compile(flags=invalid)
