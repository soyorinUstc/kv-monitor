"""ROCm backend for AMD GPU support.

Placeholder implementation — uses torch.cuda (ROCm port) for basic memory
operations.  Full ROCm support requires cupy-rocm or direct HIP runtime calls.

Interface is identical to CUDABackend so TieredAllocator can swap backends
without code changes.

Usage:
    from kv_monitor.rocm_backend import ROCmBackend
    be = ROCmBackend()
"""

from __future__ import annotations

import ctypes
import sys


class ROCmBackend:
    """AMD GPU backend via torch.cuda (ROCm)."""

    def __init__(self, block_bytes: int = 131072) -> None:
        self.block_bytes = block_bytes
        try:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("No AMD GPU available via ROCm")
        except ImportError:
            raise RuntimeError("torch is required for ROCm backend")

    @property
    def name(self) -> str:
        return "rocm"

    def memcpy_dtoh(self, src_ptr, dst_ptr, size):
        import torch
        dst = torch.frombuffer((ctypes.c_char * size).from_address(dst_ptr), dtype=torch.uint8)
        src = torch.empty(size, dtype=torch.uint8, device="cuda")
        dst.copy_(src.cpu())

    def memcpy_htod(self, dst_ptr, src_ptr, size):
        import torch
        src = torch.frombuffer((ctypes.c_char * size).from_address(src_ptr), dtype=torch.uint8)
        dst = torch.empty(size, dtype=torch.uint8, device="cuda")
        dst.copy_(src)

    def host_alloc(self, size: int) -> int:
        buf = bytearray(size)
        return ctypes.addressof((ctypes.c_char * size).from_buffer(buf))

    def host_free(self, ptr: int) -> None:
        pass

    def sync(self) -> None:
        import torch
        torch.cuda.synchronize()

    def mem_get_info(self) -> tuple[int, int]:
        try:
            import torch
            free = torch.cuda.mem_get_info()[0]
            total = torch.cuda.get_device_properties(0).total_mem
            return (free, total)
        except Exception:
            return (0, 0)
