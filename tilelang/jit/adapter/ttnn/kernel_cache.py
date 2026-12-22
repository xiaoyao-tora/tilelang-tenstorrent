"""TTNN cache policy for in-memory TT-Lang executable artifacts."""

from __future__ import annotations

from hashlib import sha256
import json

from tilelang.cache.kernel_cache import KernelCache
from tilelang.tenstorrent import ttlang_adapter
from tilelang.tenstorrent.ttl_codegen import artifact


class TTNNKernelCache(KernelCache):
    """Reuse compiled TTNN kernels in process without serializing live objects."""

    def _generate_key(self, *args, **kwargs):
        # Reuse the complete frontend program, target, pass configuration and
        # flags. Lower runs only on misses. Its verified Device contract is
        # included in the downstream program hash.
        payload = {
            "frontend": super()._generate_key(*args, **kwargs),
            "codegen": artifact._codegen_build_digest(),
            "builds": ttlang_adapter.compiler_builds(),
        }
        return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def cached(self, *args, **kwargs):
        kernel = super().cached(*args, **kwargs)
        try:
            ttlang_adapter.verify_kernel_sources(kernel.adapter.compiled_kernel)
        except ttlang_adapter.KernelSourceError:
            # Another caller may have already replaced the damaged entry.
            key = getattr(kernel, "_tilelang_cache_key", None)
            if key is None:
                raise
            with self._lock:
                if self._memory_cache.get(key) is kernel:
                    del self._memory_cache[key]
            kernel = super().cached(*args, **kwargs)
            ttlang_adapter.verify_kernel_sources(kernel.adapter.compiled_kernel)
        return kernel

    def _load_kernel_from_disk(self, *_args, **_kwargs):
        return None

    def _save_kernel_to_disk(self, *_args, **_kwargs):
        return None


__all__ = ["TTNNKernelCache"]
