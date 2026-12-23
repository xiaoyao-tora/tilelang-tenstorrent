"""Exercise the pinned TT-Lang resource manager with delayed fake device completion."""

from concurrent.futures import Future
import importlib.util
from types import SimpleNamespace
import threading
import weakref

import pytest

from tilelang.jit.adapter.ttnn import adapter as implementation
from tilelang.tenstorrent.ttl_codegen.bindings import load_bindings
from testing.python.tenstorrent.runtime.test_tilelang_tenstorrent_ttnn_adapter import _Device, _Tensor, _artifact, _fake_ttnn


def _parallel(count, job):
    """Bound lock regressions, including a lock left held on an exception path."""
    start = threading.Barrier(count, timeout=10)
    futures = [Future() for _ in range(count)]

    def run(index):
        try:
            start.wait()
            futures[index].set_result(job(index))
        except BaseException as exc:
            futures[index].set_exception(exc)

    for index in range(count):
        threading.Thread(target=run, args=(index,), daemon=True).start()
    return [future.result(timeout=20) for future in futures]


def test_failed_pipeline_releases_lock_but_consumes_mutable_module():
    artifact = _artifact()
    entered, resume = threading.Event(), threading.Event()

    def pipeline(index):
        if index == 0:
            with pytest.raises(ValueError, match="partial mutation"), artifact.exclusive_mutation() as module:
                module.changed = True
                entered.set()
                assert resume.wait(timeout=5)
                raise ValueError("partial mutation")
        else:
            assert entered.wait(timeout=5)
            try:
                with pytest.raises(RuntimeError, match="concurrent"), artifact.exclusive_mutation():
                    pytest.fail("second pipeline obtained the same module")
            finally:
                resume.set()

    _parallel(2, pipeline)
    assert artifact.mlir_module.changed
    with pytest.raises(RuntimeError, match="already been consumed"), artifact.exclusive_mutation():
        pytest.fail("a partially mutated TTL module must not be retried")
    with _artifact().exclusive_mutation():
        pass


class _Resource:
    def buffer_address(self):
        return id(self)


class _Queue(_Device):
    """Only weak references to the scratch and semaphore owners survive dispatch."""

    def __init__(self, identifier=0):
        super().__init__(identifier)
        self.pending = None
        self.allocated = []
        self.submitted = 0
        self.completed = 0
        self.retired = []
        self.fail = set()
        self.barrier = None

    def compute_with_storage_grid_size(self):
        return SimpleNamespace(x=8, y=8)

    def allocate(self):
        resource = _Resource()
        self.allocated.append(weakref.ref(resource))
        return resource

    def enqueue(self, inputs, output):
        assert self.pending is None, "overlapping use of shared scratch"
        self.submitted += 1
        self.pending = (tuple(self.allocated), sum(t.value for t in inputs), output)
        self.allocated.clear()
        if self.barrier is not None:
            self.barrier.wait(timeout=5)
        if "dispatch" in self.fail:
            raise RuntimeError("dispatch failed")

    def synchronize(self):
        if "sync" in self.fail:
            raise RuntimeError("sync failed")
        # A descriptor failure occurs after allocation but before enqueue.
        self.allocated.clear()
        if self.pending is not None:
            owners, value, output = self.pending
            assert all(ref() is not None for ref in owners)
            self.retired.append(owners)
            output.value = value
            self.completed += 1
            self.pending = None


@pytest.fixture
def runtime(monkeypatch):
    if importlib.util.find_spec("ttl") is None:
        pytest.skip("requires pinned TT-Lang")
    load_bindings()
    from ttl import kernel_runner as runner, ttl_api

    # Keep CompiledTTNNKernel, run_kernel_on_device, its actual resource
    # cache, finalizers and error recovery. Replace just the device bindings.
    ttnn = _fake_ttnn()
    ttnn.corerange_to_cores = lambda *_args, **_kwargs: [SimpleNamespace(x=0, y=0)]
    ttnn.ProgramDescriptor = SimpleNamespace
    ttnn.SemaphoreDescriptor = lambda sem_id, **kw: SimpleNamespace(id=sem_id)
    ttnn.synchronize_device = _Queue.synchronize

    def generic_op(tensors, _program):
        user = [t for t in tensors if isinstance(t, _Tensor)]
        user[-1].device().enqueue(user[:-1], user[-1])

    def semaphores(*, device, count, **_kwargs):
        owners = [device.allocate() for _ in range(count)]
        return owners, [owner.buffer_address() for owner in owners]

    def descriptors(*, tensors, **_kwargs):
        if "descriptor" in tensors[0].device().fail:
            raise RuntimeError("descriptor failed")
        return []

    ttnn.generic_op = generic_op
    monkeypatch.setattr(ttl_api, "is_ttnn_tensor", lambda t: isinstance(t, _Tensor))
    monkeypatch.setattr(runner, "ttnn", ttnn)
    monkeypatch.setattr(runner, "build_tensor_accessor_args", lambda tensors: [])
    monkeypatch.setattr(runner, "build_kernel_descriptors", descriptors)
    monkeypatch.setattr(runner, "build_cb_descriptors", lambda **kwargs: [])
    monkeypatch.setattr(runner, "build_pipe_global_semaphores", semaphores)
    monkeypatch.setattr(
        runner,
        "build_pipe_computed_address_dfb_tensors",
        lambda *, device, pipe_computed_address_dfb_indices, **kw: {i: device.allocate() for i in pipe_computed_address_dfb_indices},
    )
    monkeypatch.setattr(
        runner, "build_pipe_sram_scratch_tensors", lambda *, device, scratch_bytes, **kw: [device.allocate()] if scratch_bytes else []
    )
    monkeypatch.setattr(runner, "_RETAINED_RUNTIME_RESOURCE_CACHES", [])

    def package(*, external=None, counters=1, scratch=64):
        return ttl_api.CompiledTTNNKernel(
            kernel_paths=[],
            kernel_configs=[],
            kernel_arg_specs=[],
            num_tensors=3,
            core_ranges=SimpleNamespace(bounding_box=lambda: SimpleNamespace(grid_size=lambda: SimpleNamespace(x=1, y=1))),
            kernel_tensor_indices=[],
            pipe_sram_scratch_bytes=scratch,
            num_pipe_global_semaphores=counters,
            runtime_resource_cache=external,
        )

    def adapter(kernel):
        monkeypatch.setattr(implementation, "importlib", SimpleNamespace(import_module=lambda name: ttnn))
        monkeypatch.setattr(implementation, "compile_ttl_module", lambda *args, **kwargs: kernel)
        return implementation.TTNNKernelAdapter([object()] * 3, None, object(), _artifact())

    def tensor(device, value, shape=(32, 32)):
        result = _Tensor(shape, ttnn.float32, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
        result.value = value
        return result

    return SimpleNamespace(adapter=adapter, package=package, tensor=tensor, runner=runner, ttnn=ttnn)


@pytest.mark.parametrize("counters", [0, 1])
def test_shared_package_serializes_adapters_until_device_completion(runtime, counters):
    kernel = runtime.package(counters=counters)
    adapters = [runtime.adapter(kernel), runtime.adapter(kernel)]
    device = _Queue()

    def worker(index):
        for step in range(8):
            tag = index * 10 + step
            inputs = runtime.tensor(device, tag), runtime.tensor(device, 3 * tag + 1)
            output = runtime.tensor(device, -1)
            result = adapters[index % 2](*inputs, output)
            assert result is output and output.value == 4 * tag + 1

    _parallel(6, worker)
    assert device.submitted == device.completed == 48
    assert all(len(owners) == counters + 1 for owners in device.retired)
    assert all(ref() is None for owners in device.retired for ref in owners)
    cache = kernel._runtime_resource_cache
    assert cache.device is cache.pipe_resources is None
    assert not cache.owned_l1_buffer_addresses


def test_unrelated_packages_can_dispatch_independently(runtime):
    barrier = threading.Barrier(2, timeout=5)
    adapters = [runtime.adapter(runtime.package()) for _ in range(2)]

    def worker(index):
        device = _Queue(index)
        device.barrier = barrier
        return adapters[index](runtime.tensor(device, index), runtime.tensor(device, 17)).value

    assert _parallel(2, worker) == [17, 18]


@pytest.mark.parametrize("failure", ["arguments", "descriptor", "dispatch", "sync", "dispatch+sync", "descriptor+sync"])
def test_resource_failure_releases_lock_and_protects_pending_work(runtime, failure):
    kernel = runtime.package(counters=0)
    adapter = runtime.adapter(kernel)
    cache = kernel._runtime_resource_cache
    device = _Queue()
    inputs = runtime.tensor(device, 17), runtime.tensor(device, 23)
    device.fail = set(failure.split("+"))
    if failure == "arguments":
        with pytest.raises(TypeError, match="device-resident"):
            adapter(None, inputs[1])
    else:
        with pytest.raises(RuntimeError, match=failure.split("+")[0] + " failed"):
            adapter(*inputs)
    if failure == "dispatch+sync":
        # The pinned runtime isolates failed dispatches with unknown completion.
        (retained,) = runtime.runner._RETAINED_RUNTIME_RESOURCE_CACHES
        assert retained.pipe_resources is not None
        device.fail.clear()
        runtime.runner.release_cached_runtime_resources(retained)
    elif "sync" in device.fail:
        assert cache.pipe_resources is not None
        with pytest.raises(RuntimeError, match="sync failed"):
            adapter(*inputs)
        assert device.submitted == int(failure == "sync")
    else:
        assert cache.pipe_resources is None
    device.fail.clear()
    assert _parallel(1, lambda _: adapter(*inputs).value) == [40]
    assert cache.device is cache.pipe_resources is None
    assert device.pending is None


def test_borrowed_runtime_cache_is_released_by_its_owner(runtime):
    external = runtime.runner.KernelRuntimeResourceCache()
    adapter = runtime.adapter(runtime.package(external=external))
    device = _Queue()
    output = adapter(runtime.tensor(device, 3), runtime.tensor(device, 5))
    assert external.pipe_resources is not None and device.pending is not None
    runtime.runner.release_cached_runtime_resources(external)
    assert output.value == 8


def test_no_hidden_resources_keeps_asynchronous_dispatch(runtime):
    adapter = runtime.adapter(runtime.package(counters=0, scratch=0))
    device = _Queue()
    output = adapter(runtime.tensor(device, 3), runtime.tensor(device, 11))
    assert device.submitted == 1 and device.completed == 0
    device.synchronize()
    assert output.value == 14


@pytest.mark.parametrize("arch", ["wormhole_b0", "blackhole"])
def test_cached_public_jit_concurrent_pipe_calls(runtime, monkeypatch, arch):
    if importlib.util.find_spec("ttnn") is None:
        pytest.skip("requires TTNN for public JIT")
    from tilelang import env
    from tilelang.cache import _dispatch_map
    from testing.python.tenstorrent._support.collective_cases import make_collective
    from testing.python.tenstorrent.hardware.utils import compile_kernel

    monkeypatch.setenv("TTLANG_COMPILE_ONLY", "1")
    monkeypatch.setattr(env, "is_cache_enabled", lambda: True)
    monkeypatch.setattr(_dispatch_map["ttnn"], "_memory_cache", {})
    program = make_collective("all_reduce", "grid", 1, nx=2, ny=1)
    kernels = [compile_kernel(program, arch) for _ in range(2)]
    assert kernels[0] is kernels[1]
    adapter = kernels[0].adapter
    assert any(adapter.compiled_kernel.kernel_pipe_computed_address_dfb_indices)
    monkeypatch.setattr(adapter, "_ttnn", runtime.ttnn)
    device = _Queue()

    # A submission tag travels through the actual compiled package to the
    # fake device. This checks ownership across hits, not AllReduce numerics.
    def launch(index):
        source = runtime.tensor(device, 100 + index, shape=(64, 32))
        return kernels[index % 2](source).value

    assert _parallel(8, launch) == list(range(100, 108))
    assert device.submitted == device.completed == 8
    assert all(owners for owners in device.retired)
    assert all(ref() is None for owners in device.retired for ref in owners)


def test_nested_launch_cannot_retire_an_active_owner(runtime):
    kernel = runtime.package()
    outer, inner = runtime.adapter(kernel), runtime.adapter(kernel)
    device = _Queue()
    tensors = runtime.tensor(device, 1), runtime.tensor(device, 3)
    submit = runtime.ttnn.generic_op

    def callback(*args):
        runtime.ttnn.generic_op = submit
        submit(*args)
        with pytest.raises(RuntimeError, match="recursively dispatch"):
            inner(*tensors)
        assert device.pending is not None

    runtime.ttnn.generic_op = callback
    assert outer(*tensors).value == inner(*tensors).value == 4
    assert device.submitted == device.completed == 2


def test_packaging_failure_consumes_only_the_mutated_module(monkeypatch):
    if importlib.util.find_spec("ttl") is None or importlib.util.find_spec("ttnn") is None:
        pytest.skip("requires pinned TT-Lang and TTNN")
    from tilelang import tvm
    from tilelang.tenstorrent import codegen, lower_tenstorrent_ir, ttlang_adapter
    from testing.python.tenstorrent.hardware.kernels import make_add
    from ttl import ttl_api

    monkeypatch.setenv("TTLANG_COMPILE_ONLY", "1")
    target = tvm.target.Target({"kind": "tenstorrent", "arch": "wormhole_b0"})
    device = lower_tenstorrent_ir(tvm.IRModule({"add": make_add("float32")}), target)
    artifact = codegen.build_ttl_without_compile(device, target)

    def fail(*args, **kwargs):
        raise RuntimeError("packaging failed")

    # Fail after the real TT-Lang pipeline has rewritten the initial TTL.
    with monkeypatch.context() as patch:
        patch.setattr(ttl_api, "_compile_ttnn_kernel", fail)
        with pytest.raises(RuntimeError, match="packaging failed"):
            ttlang_adapter.compile_ttl_module(artifact)
    with pytest.raises(RuntimeError, match="already been consumed"):
        ttlang_adapter.compile_ttl_module(artifact)
    fresh = codegen.build_ttl_without_compile(device, target)
    assert isinstance(ttlang_adapter.compile_ttl_module(fresh), ttl_api.CompiledTTNNKernel)
