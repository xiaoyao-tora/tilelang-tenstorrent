from __future__ import annotations

import glob
import importlib.util
import os
from pathlib import Path

import pytest

from testing.python.tenstorrent.hardware.report import DeviceReport, observe, target_arch


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _hardware_available() -> bool:
    return bool(
        os.environ.get("TT_METAL_SIMULATOR")
        or os.environ.get("TTLANG_HAS_DEVICE") == "1"
        or glob.glob("/dev/tenstorrent/*")
        or glob.glob("/dev/tenstorrent[0-9]*")
    )


_DEPENDENCIES_AVAILABLE = _module_available("ttl") and _module_available("ttnn")
_HARDWARE_AVAILABLE = _hardware_available()
_TEST_DIR = Path(__file__).resolve().parent
_HARDWARE_TEST_DIRS = (_TEST_DIR / "hardware", _TEST_DIR / "e_to_e", _TEST_DIR / "e2e")
collect_ignore = ["e_to_e/log"]


def pytest_configure(config):
    if path := os.environ.get("TILELANG_TT_HARDWARE_REPORT"):
        if hasattr(config, "workerinput"):
            raise pytest.UsageError("Run hardware acceptance reports without pytest-xdist workers")
        config.pluginmanager.register(DeviceReport(path), "tt-device-report")
    config.addinivalue_line(
        "markers",
        "tenstorrent_hardware: executes a TileLang kernel on a Tenstorrent device",
    )
    config.addinivalue_line(
        "markers",
        "timeout(seconds): bounds a hardware test when pytest-timeout is installed",
    )


def pytest_collection_modifyitems(items):
    reason = None
    if not _DEPENDENCIES_AVAILABLE:
        reason = "requires the pinned TT-Lang and TTNN packages"
    elif not _HARDWARE_AVAILABLE:
        reason = "requires a Tenstorrent device or TT_METAL_SIMULATOR"
    skip = pytest.mark.skip(reason=reason) if reason else None
    for item in items:
        path = Path(item.path).resolve()
        if not any(path.is_relative_to(directory) for directory in _HARDWARE_TEST_DIRS):
            continue
        item.add_marker(pytest.mark.tenstorrent_hardware)
        if skip is not None:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def ttnn_module(request):
    if os.environ.get("TTLANG_COMPILE_ONLY"):
        pytest.fail("hardware tests require TTLANG_COMPILE_ONLY to be unset")
    try:
        import ttnn
    except Exception as error:
        pytest.fail(f"failed to import TTNN in a hardware environment: {error}")
    arch = _detected_arch(ttnn)
    if report := request.config.pluginmanager.getplugin("tt-device-report"):
        from tilelang.tenstorrent.ttlang_adapter import compiler_builds

        report.data.update(arch=arch, builds=compiler_builds())
    return ttnn


def _detected_arch(ttnn):
    simulator = bool(os.environ.get("TT_METAL_SIMULATOR"))
    override = os.environ.get("TILELANG_TT_ARCH")
    return target_arch(None if simulator and override else ttnn.get_arch_name(), override, simulator)


@pytest.fixture(scope="session")
def tt_arch(ttnn_module):
    return _detected_arch(ttnn_module)


@pytest.fixture(autouse=True)
def _observe_hardware(request):
    if not request.config.pluginmanager.hasplugin("tt-device-report"):
        yield
        return
    observations = []
    request.node.user_properties.append(("measurements", observations))
    with observe(observations):
        yield


@pytest.fixture(scope="session")
def tt_device(ttnn_module, tt_arch, request):
    from testing.python.tenstorrent.hardware.utils import open_device

    with open_device(ttnn_module) as device:
        if not os.environ.get("TT_METAL_SIMULATOR"):
            target_arch(device.arch(), tt_arch)
        if report := request.config.pluginmanager.getplugin("tt-device-report"):
            report.data["device_ids"] = list(map(int, device.get_device_ids()))
        yield device
