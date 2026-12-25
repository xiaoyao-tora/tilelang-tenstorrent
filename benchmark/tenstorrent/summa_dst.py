"""Profile alternating SUMMA implementations on Wormhole B0.

Run each case in a fresh process from the checkout with PYTHONPATH=.
and TT-Lang 4ca4b89d plus TTNN installed. For example

    python benchmark/tenstorrent/summa_dst.py --case 256-square --output build/256-square
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import statistics
import sys
from unittest.mock import patch


# Grid (x,y), block (M,N,K) in elements and K stages. One output block per core.
CASES = {
    "smoke": (2, 2, 32, 32, 32, 2),
    "one-stage": (3, 2, 32, 32, 32, 1),
    "wide": (5, 2, 32, 64, 64, 3),
    "tall": (2, 5, 64, 32, 64, 3),
    "128-square": (2, 2, 64, 64, 64, 2),
    "128-wide-grid": (4, 2, 64, 32, 64, 2),
    "128-tall-grid": (2, 4, 32, 64, 64, 2),
    "256-square": (4, 4, 64, 64, 64, 4),
    "long-k": (3, 3, 32, 64, 64, 16),
    "large-grid": (8, 8, 64, 64, 32, 8),
    "256-long-k": (4, 4, 64, 64, 64, 16),
    "512-long-k": (8, 8, 64, 64, 64, 16),
}
RISC = ("BRISC", "NCRISC", "TRISC_0", "TRISC_1", "TRISC_2")


def balanced_kernel(test_path, folder, shape, config):
    """Keep upstream compute and both data movement bodies verbatim."""

    gx, gy, bm, bn, bk, stages = config
    m, n, k = shape
    source = test_path.read_text()
    assert hashlib.sha256(source.encode()).hexdigest() == "2eee25ed8db7107ae77f3f9a04a455dd5241965fad31e5d01aed4f4ef25f081e"
    head = source[: source.index("def make_mcast_kernel(")]
    body = source[source.index("def make_balanced_kernel(") : source.index("def make_balanced_relu_kernel(")]
    for axis, size in zip("MNK", (bm, bn, bk)):
        head = head.replace(f"BLOCK_{axis} = 8", f"BLOCK_{axis} = {size // 32}")
        body = body.replace(f"{axis}_DIM // BLOCK_SIZE", f"{axis}_DIM // (BLOCK_{axis} * TILE)")
    body = body.replace(
        '@ttl.operation(grid="full")', f'@ttl.operation(grid=({gx}, {gy}), fp32_dest_acc_en=False, options="--no-ttl-matmul-full-fp32")'
    )
    assert 'grid="full"' not in body and " // BLOCK_SIZE" not in body
    path = folder / "balanced_matmul.py"
    path.write_text(head + body)
    sys.path.insert(0, str(test_path.resolve().parents[2]))
    spec = importlib.util.spec_from_file_location("balanced_matmul_configured", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.make_balanced_kernel(m, k, n)


def kernel_info(kernel, folder, name):
    info = {
        "grid": str(kernel.core_ranges),
        "cb_count": len(kernel.cb_configs),
        "cbs": str(kernel.cb_configs),
        "semaphores": kernel.num_pipe_sync_semaphores,
        "global_semaphores": kernel.num_pipe_global_semaphores,
        "scratch_bytes": kernel.pipe_sram_scratch_bytes,
    }
    for (path, kind), cfg in zip(kernel.kernel_paths, kernel.kernel_configs, strict=True):
        if kind == "compute":
            info["compute"] = {
                "fp32_dest_acc_en": bool(cfg.fp32_dest_acc_en),
                "math_fidelity": str(cfg.math_fidelity),
                "dst_full_sync_en": bool(cfg.dst_full_sync_en),
            }
            slot = "trisc"
        else:
            slot = "ncrisc" if type(cfg).__name__ == "ReaderConfigDescriptor" else "brisc"
        shutil.copyfile(path, folder / f"{name}_{slot}.cpp")
    print("CONFIG", name, info["grid"], info["compute"], "CB", info["cb_count"], "semaphores", info["semaphores"], flush=True)
    return info


def profile(folder, launches, cores):
    logs = list(folder.rglob("profile_log_device.csv"))
    assert len(logs) == 1, logs
    with logs[0].open() as f:
        header = next(f).strip()
        groups = {}
        for row in csv.DictReader(f, skipinitialspace=True):
            if row["zone name"] not in {"BRISC-KERNEL", "NCRISC-KERNEL", "TRISC-KERNEL"}:
                continue
            if row["type"] not in {"ZONE_START", "ZONE_END"}:
                continue
            rid = int(row["run host ID"])
            core = (int(row["core_x"]), int(row["core_y"]))
            key = (*core, row["RISC processor type"])
            event = groups.setdefault(rid, {}).setdefault(key, {})
            assert row["type"] not in event, (key, rid)
            event[row["type"]] = int(row["time[cycles since reset]"])
    ids = sorted(groups)
    print("PROFILE", header, len(ids), ids[:5], len(groups[ids[0]]) if ids else None, flush=True)
    assert len(ids) == len(launches), (ids, len(launches))
    common_cores = None
    data = []
    for rid, launch in zip(ids, launches, strict=True):
        g = groups[rid]
        coords = set(key[:2] for key in g)
        if common_cores is None:
            common_cores = coords
        assert coords == common_cores and len(coords) == cores, (rid, coords)
        assert set(g) == {(*coord, risc) for coord in coords for risc in RISC}, (rid, list(g)[:10])
        assert all(v["ZONE_START"] < v["ZONE_END"] for v in g.values())
        start = min(v["ZONE_START"] for v in g.values())
        end = max(v["ZONE_END"] for v in g.values())
        measures = {risc: max(v["ZONE_END"] - v["ZONE_START"] for key, v in g.items() if key[2] == risc) for risc in RISC}
        data.append(dict(launch, run_host_id=rid, cycles=end - start, **measures))
    with (folder / "cycles.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    times = {}
    for name in dict.fromkeys(d["name"] for d in data):
        samples = [d for d in data if d["name"] == name and d["timed"]]
        vals = [d["cycles"] for d in samples]
        q = statistics.quantiles(vals, n=4, method="inclusive")
        times[name] = dict(
            n=len(vals),
            median=statistics.median(vals),
            min=min(vals),
            max=max(vals),
            q1=q[0],
            q3=q[2],
            **{key: statistics.median(d[key] for d in samples) for key in RISC},
        )
    return times, header


def run(args):
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    os.environ["TT_METAL_DEVICE_PROFILER"] = "1"
    os.environ["TT_METAL_PROFILER_DIR"] = str(folder)
    os.environ["TILELANG_CACHE_DIR"] = str(folder / "cache")
    for flag in (
        "TTLANG_COMPILE_ONLY",
        "TT_METAL_DEVICE_PROFILER_NOC_EVENTS",
        "TTLANG_AUTO_PROFILE",
        "TTLANG_PERF_DUMP",
        "TT_METAL_PROFILE_PERF_COUNTERS",
    ):
        assert not os.environ.get(flag), flag
    import torch
    import ttnn
    import ttl
    from ttl import ttl_api
    from tilelang.tenstorrent.ttl_codegen import artifact
    from examples.tenstorrent.summa import make_summa
    from testing.python.tenstorrent.hardware.utils import compile_kernel, open_device, to_device, from_device

    cfg = CASES[args.case]
    gx, gy, bm, bn, bk, stages = cfg
    m, n, k = gy * bm, gx * bn, bk * stages
    print("SETUP", args.case, (m, n, k), cfg, ttl.build_info(), flush=True)
    fp32 = args.precision != "bf16"
    dtype = torch.float32 if args.precision == "fp32" else torch.bfloat16
    variants = {"endpoint_dst": ("endpoint", "dst"), "row_col_dst": ("row_col", "dst")}
    if not fp32:
        variants.update(endpoint_cb=("endpoint", "default"), row_col_cb=("row_col", "default"))
    torch.manual_seed(29)
    a, b = [(torch.rand(shape) - 0.5).to(dtype) for shape in ((m, k), (k, n))]
    ref = a.float() @ b.float()
    launches = []
    metadata = {}
    functions = {}
    with open_device(ttnn) as device:
        assert "wormhole" in str(device.arch()).lower()
        inputs = [to_device(ttnn, t, device) for t in (a, b)]
        for name, (schedule, strategy) in variants.items():
            program = make_summa(
                core_m=gy,
                core_n=gx,
                k_stages=stages,
                block_m=bm,
                block_n=bn,
                block_k=bk,
                input_dtype="float32" if dtype == torch.float32 else "bfloat16",
                accum_dtype="float32" if fp32 else "bfloat16",
                dm_schedule=schedule,
                gemm_accumulation=strategy,
            )
            functions[name] = program
        if not fp32:
            functions["balanced"] = balanced_kernel(args.test_path, folder, (m, n, k), cfg)
        names = tuple(functions)
        outputs = {name: to_device(ttnn, torch.zeros_like(ref, dtype=dtype), device) for name in names}
        original = ttl_api._compile_ttnn_kernel

        def observe(*params, **kwargs):
            obj = original(*params, **kwargs)
            metadata[current] = kernel_info(obj, folder, current)
            return obj

        def invoke(name, timed):
            functions[name](*inputs, outputs[name])
            ttnn.synchronize_device(device)
            launches.append(dict(name=name, timed=int(timed)))

        with patch.object(ttl_api, "_compile_ttnn_kernel", observe):
            for current in names:
                if current.endswith("_cb"):
                    # Default BF16 now selects the resident path for these cases.
                    # Keep the historical generic state-CB baseline benchmark-only.
                    with patch.object(artifact, "analyze_dst_gemm", return_value=None):
                        functions[current] = compile_kernel(functions[current], "wormhole_b0")
                    assert "copy_tile(" in (folder / f"{current}_trisc.cpp").read_text()
                elif current != "balanced":
                    functions[current] = compile_kernel(functions[current], "wormhole_b0")
                invoke(current, False)
        for name in reversed(names):
            invoke(name, False)
        assert set(metadata) == set(names)
        for info in metadata.values():
            assert info["compute"] == metadata[names[0]]["compute"]
            assert info["compute"]["fp32_dest_acc_en"] == fp32
            assert info["grid"] == metadata[names[0]]["grid"]
        (folder / "config.json").write_text(json.dumps(metadata, indent=2))
        warm = {name: from_device(ttnn, out).float().clone() for name, out in outputs.items()}
        # Rotate the starting implementation and reverse the order on alternate passes.
        for rnd in range(20):
            start = (rnd // 2) % len(names)
            order = names[start:] + names[:start]
            for name in order if rnd % 2 == 0 else order[::-1]:
                invoke(name, True)
        metrics = {}
        for name, out in outputs.items():
            y = from_device(ttnn, out).float()
            pcc = torch.corrcoef(torch.stack((ref.flatten(), y.flatten())).double())[0, 1].item()

            def norms(t):
                return t.reshape(gy, bm, gx, bn).norm(dim=(1, 3))

            errors = norms(y - ref) / norms(ref)
            metrics[name] = dict(
                pcc=pcc,
                relative_l2=errors.tolist(),
                worst_relative_block_error=errors.max().item(),
                max_abs_error=(y - ref).abs().max().item(),
                repeat_equal=torch.equal(warm[name], y),
            )
    times, header = profile(folder, launches, gx * gy)
    result = dict(
        case=args.case,
        shape=[m, n, k],
        grid=[gx, gy],
        block=[bm, bn, bk],
        stages=stages,
        precision=args.precision,
        versions=ttl.build_info(),
        header=header,
        timing=times,
        errors=metrics,
    )
    (folder / "result.json").write_text(json.dumps(result, indent=2))
    print("RESULT", args.case, {name: t["median"] for name, t in times.items()}, flush=True)
    assert all(met["pcc"] > 0.999 and met["worst_relative_block_error"] < 0.04 and met["repeat_equal"] for met in metrics.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-path", type=Path, default=Path("3rdparty/tt-lang/test/python/pipe/test_mcast_matmul.py"))
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--precision", choices=("bf16", "mixed", "fp32"), default="bf16")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
