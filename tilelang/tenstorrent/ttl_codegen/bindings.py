"""Lazy, revision-checked access to the optional TT-Lang compiler bindings."""

from dataclasses import dataclass
import importlib

from ..contracts import TTLANG_REFERENCE_COMMIT

# API inspected against the production frontend, ODS definitions and C++ bindings.
TTLANG_REVISION = TTLANG_REFERENCE_COMMIT


@dataclass(frozen=True)
class Bindings:
    ir: object
    ttl: object
    ttcore: object
    ttkernel: object
    func: object
    arith: object
    scf: object
    tensor: object


def load_bindings() -> Bindings:
    try:
        package = importlib.import_module("ttl")
        modules = [
            importlib.import_module(name)
            for name in (
                "ttl.ir",
                "ttl.dialects.ttl",
                "ttl.dialects.ttcore",
                "ttl.dialects.ttkernel",
                "ttl.dialects.func",
                "ttl.dialects.arith",
                "ttl.dialects.scf",
                "ttl.dialects.tensor",
            )
        ]
    except (ImportError, OSError) as error:
        raise ImportError(
            "Tenstorrent TTL codegen requires the TT-Lang compiler Python bindings "
            f"built from revision {TTLANG_REVISION}. Install the compiler wheel or "
            "activate its build environment; the simulator-only package is insufficient. "
            f"Original import error: {error}"
        ) from error
    revision = package.build_info().get("ttlang", "unknown")
    if revision != TTLANG_REVISION:
        raise RuntimeError(
            f"TT-Lang compiler revision mismatch: expected {TTLANG_REVISION}, got {revision!r}. "
            "Rebuild the pinned compiler; do not bypass the revision check for an unverified API."
        )
    return Bindings(*modules)


def ensure_tensor_dialect(bindings, context):
    """Load the tensor operations needed for a partial CB store."""
    if context.is_registered_operation("tensor.extract_slice"):
        return
    # The pinned wheel omits tensor from ensure_dialects_registered and has
    # no separate registration entry point. Ask its loop pass to register its
    # dependent dialects on an empty module, leaving the emitted module intact.
    from ttl.passmanager import PassManager

    manager = PassManager.parse("builtin.module(func.func(ttl-lower-to-loops))", context=context)
    manager.run(bindings.ir.Module.create().operation)
    if not context.is_registered_operation("tensor.extract_slice"):
        raise NotImplementedError("the TT-Lang bindings cannot register tensor.extract_slice")
