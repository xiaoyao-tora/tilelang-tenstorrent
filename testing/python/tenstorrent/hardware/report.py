"""Optional hardware acceptance records, including unfinished and skipped tests."""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
import json
import math
import os
from pathlib import Path
import subprocess

import torch


_observations = ContextVar("tt_hardware_observations", default=None)


@contextmanager
def observe(measurements):
    token = _observations.set(measurements)
    try:
        yield
    finally:
        _observations.reset(token)


def record_kernel(kernel):
    observations = _observations.get()
    if observations is None:
        return
    adapter = kernel.adapter
    metadata = adapter.device_artifact.metadata
    observations.append(
        {
            "program_hash": str(adapter.compiled_kernel.program_hash),
            "target": metadata.target_arch,
            "grid": metadata.launch_grid,
            "precision": metadata.precision_policy,
            "tensors": [{"shape": t.shape, "dtype": t.dtype, "storage": t.storage_format, "effect": t.effect} for t in metadata.tensor_abi],
        }
    )


def check_close(actual, expected, *, seed=None, **kwargs):
    measurements = _observations.get()
    if measurements is not None:
        entry = dict(shape=list(actual.shape), dtype=str(actual.dtype), seed=seed, rtol=kwargs.get("rtol"), atol=kwargs.get("atol"))
        if actual.shape == expected.shape and actual.numel():
            error = (actual.float() - expected.float()).abs().max().item()
            entry["max_abs_err"] = error if math.isfinite(error) else None
        measurements.append(entry)
    torch.testing.assert_close(actual, expected, **kwargs)


def target_arch(device_name, override=None, simulator=False):
    def normalize(value):
        value = str(value).lower()
        if "blackhole" in value:
            return "blackhole"
        if "wormhole" in value:
            return "wormhole_b0"
        raise ValueError(f"unsupported Tenstorrent architecture {value!r}")

    if override and simulator:
        return normalize(override)
    actual = normalize(device_name)
    if override and actual != normalize(override):
        raise ValueError(f"Requested {override} but detected {actual}")
    return actual


def checkout_revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


class DeviceReport:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cases = {}
        self.data = dict(
            revision=checkout_revision(),
            arch=None,
            simulator=bool(os.getenv("TT_METAL_SIMULATOR")),
            requested_arch=os.getenv("TILELANG_TT_ARCH"),
            device_id=os.getenv("TT_DEVICE_ID", "0"),
            cases=self.cases,
        )

    def _save(self):
        self.data["counts"] = dict(Counter(item["status"] for item in self.cases.values()))
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(self.path)

    def pytest_collection_finish(self, session):
        for item in session.items:
            if item.get_closest_marker("tenstorrent_hardware"):
                timeout = item.get_closest_marker("timeout")
                self.cases[item.nodeid] = dict(status="not_run", timeout_seconds=timeout.args[0] if timeout else None, duration_seconds=0)
        self._save()

    def pytest_runtest_logstart(self, nodeid, location):
        if nodeid in self.cases:
            self.cases[nodeid]["status"] = "running"
            self._save()

    def pytest_runtest_logreport(self, report):
        case = self.cases.get(report.nodeid)
        if case is None:
            return
        case["duration_seconds"] += report.duration
        case["properties"] = dict(report.user_properties)
        if report.failed:
            case.update(status="failed", phase=report.when, detail=report.longreprtext[-3000:])
        elif report.skipped and case["status"] != "failed":
            case.update(status="skipped", detail=report.longreprtext[-1000:])
        elif report.when == "call" and report.passed:
            case["call_passed"] = True
        elif report.when == "teardown" and case["status"] == "running" and case.get("call_passed"):
            case["status"] = "passed"
        self._save()

    def pytest_sessionfinish(self, session, exitstatus):
        self.data["exit_code"] = int(exitstatus)
        self._save()
