"""NVLINK-aware backend for multi-GPU topology support.

Placeholder — detects NVLINK topology and uses NCCL all_gather for
cross-GPU KV cache migration when multiple GPUs are available with
NVLINK interconnect.

Interface is identical to CUDABackend; falls back to per-GPU cupy
memcpy when only a single GPU is present.

Usage:
    from kv_monitor.nvlink_backend import NvlinkBackend
    be = NvlinkBackend()
"""

from __future__ import annotations, print_function


class NvlinkBackend:
    """Multi-GPU NVLINK-aware backend (stub — CUDABackend is used in practice)."""

    def __init__(self, block_bytes: int = 131072) -> None:
        self.block_bytes = block_bytes
        self._num_gpus = 1
        self._has_nvlink = False
        try:
            import torch
            self._num_gpus = torch.cuda.device_count()
            if self._num_gpus > 1:
                # NVLINK detection requires nvidia-smi topo -m parsing
                self._has_nvlink = False  # placeholder
        except Exception:
            pass

    @property
    def name(self) -> str:
        return f"nvlink({self._num_gpus}gpu)" if self._has_nvlink else "cuda"

    def memcpy_dtoh(self, src_ptr, dst_ptr, size):
        from .allocator import CUDABackend
        CUDABackend().memcpy_dtoh(src_ptr, dst_ptr, size)

    def memcpy_htod(self, dst_ptr, src_ptr, size):
        from .allocator import CUDABackend
        CUDABackend().memcpy_htod(dst_ptr, src_ptr, size)

    def host_alloc(self, size: int) -> int:
        from .allocator import CUDABackend
        return CUDABackend().host_alloc(size)

    def host_free(self, ptr: int) -> None:
        from .allocator import CUDABackend
        CUDABackend().host_free(ptr)

    def sync(self) -> None:
        from .allocator import CUDABackend
        CUDABackend().sync()

    def mem_get_info(self) -> tuple[int, int]:
        from .allocator import CUDABackend
        return CUDABackend().mem_get_info()
