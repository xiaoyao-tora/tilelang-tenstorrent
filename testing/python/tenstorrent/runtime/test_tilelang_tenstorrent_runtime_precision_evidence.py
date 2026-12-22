"""A hard DST contract requires an observable result after lowering."""

import pytest

from tilelang.tenstorrent import ttlang_adapter
from testing.python.tenstorrent.runtime.test_tilelang_tenstorrent_ttlang_adapter import _Module, _compiler_options, _fake_ttl_api


def _compile(api, policies):
    return ttlang_adapter._compile_prebuilt_module(
        api,
        _Module(),
        tensor_abi=(),
        grid=(2, 1),
        target_arch="blackhole",
        compiler_options=_compiler_options(),
        bindings=object(),
        precision_policy=policies,
    )


@pytest.mark.parametrize(
    "width,mode",
    [("bits16_required", "allowed"), ("bits32_required", "allowed"), ("unconstrained", "forbidden")],
)
def test_missing_compute_cannot_satisfy_a_hard_policy(width, mode):
    api, _, _, calls = _fake_ttl_api()
    api.get_ttkernel_names = lambda _: [("reader", "noc"), ("writer", "noc")]
    with pytest.raises(RuntimeError, match="no compute kernel.*main_trisc"):
        _compile(api, (("main_trisc", width, mode),))
    assert not calls


@pytest.mark.parametrize("policies", [(), (("main_trisc", "unconstrained", "allowed"),)])
def test_transport_only_program_needs_no_compute_evidence(policies):
    api, _, _, calls = _fake_ttl_api()
    api.get_ttkernel_names = lambda _: [("reader", "noc"), ("writer", "noc")]
    assert _compile(api, policies) == "compiled"
    assert len(calls) == 1


def test_every_specialized_compute_kernel_must_meet_the_width():
    api, _, _, calls = _fake_ttl_api()
    api.get_ttkernel_names = lambda _: [("compute_0", "compute"), ("reader", "noc"), ("compute_1", "compute")]
    api._get_kernel_bool_attr = lambda module, name, attr: name == "compute_0"
    with pytest.raises(RuntimeError, match="compute_1.*bits32_required"):
        _compile(api, (("main_trisc", "bits32_required", "allowed"),))
    assert not calls
