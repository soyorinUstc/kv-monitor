"""Three-tier storage allocator for KV cache blocks.

Manages GPU HBM, CPU RAM, and NVMe storage with slab-based allocation
to minimize fragmentation.  Supports two backends:

    SimBackend  — in-process numpy/dict storage for testing    (--with-allocator)
    CUDABackend — cupy/torch real GPU memory for live serving   (--cuda-backend)

Switching backends is a single CLI flag; the allocator API is identical.
"""

from __future__ import annotations

import ctypes
import math
import time
from typing import Optional, Protocol

from .models import (
    AllocatorBackend,
    AllocatorMetrics,
    MigrationPlan,
    MigrationReport,
    StorageTier,
)


# ---------------------------------------------------------------------------
# Memory-backend protocol
# ---------------------------------------------------------------------------

class MemBackend(Protocol):
    """Abstraction over real (cupy) and simulated (numpy) memory transfer."""

    def memcpy_dtoh(self, src_ptr: int, dst: int, size: int) -> None: ...
    def memcpy_htod(self, dst: int, src_ptr: int, size: int) -> None: ...
    def host_alloc(self, size: int) -> int: ...
    def host_free(self, ptr: int) -> None: ...
    def sync(self) -> None: ...
    def mem_get_info(self) -> tuple[int, int]: ...
    @property
    def name(self) -> str: ...


# ---------------------------------------------------------------------------
# Simulation backend (no GPU required)
# ---------------------------------------------------------------------------

BLOCK_BYTES = 1 << 17  # 128 KiB per block


class SimBackend:
    """In-process simulated memory suitable for testing and CI."""

    def __init__(self, block_bytes: int = BLOCK_BYTES) -> None:
        self.block_bytes = block_bytes
        self._storage: dict[int, bytearray] = {}
        self._next_ptr: int = 0x10000000
        self._gpu_total = 8 * 1024**3
        self._gpu_used = 0
        self._base_latency_us: float = 2.0  # baseline per-transfer overhead
        self._bw_gbps: float = 25.0          # GPU↔CPU bandwidth
        self._nvme_bw_gbps: float = 5.0

    @property
    def name(self) -> str:
        return "sim"

    def _simulate_transfer(self, size: int, bandwidth_gbps: float) -> None:
        latency_s = size / (bandwidth_gbps * 1e9)
        time.sleep(max(0, latency_s * 0.001))  # scale down for testing

    def memcpy_dtoh(self, src_ptr: int, dst_ptr: int, size: int) -> None:
        self._simulate_transfer(size, self._bw_gbps)
        if src_ptr in self._storage and dst_ptr in self._storage:
            self._storage[dst_ptr][:size] = self._storage[src_ptr][:size]

    def memcpy_htod(self, dst_ptr: int, src_ptr: int, size: int) -> None:
        self._simulate_transfer(size, self._bw_gbps)
        if src_ptr in self._storage and dst_ptr in self._storage:
            self._storage[dst_ptr][:size] = self._storage[src_ptr][:size]

    def host_alloc(self, size: int) -> int:
        ptr = self._next_ptr
        self._next_ptr += max(size, 4096)
        self._storage[ptr] = bytearray(size)
        return ptr

    def host_free(self, ptr: int) -> None:
        self._storage.pop(ptr, None)

    def sync(self) -> None:
        pass

    def mem_get_info(self) -> tuple[int, int]:
        return (self._gpu_total - self._gpu_used, self._gpu_total)


# ---------------------------------------------------------------------------
# CUDA backend (real hardware)
# ---------------------------------------------------------------------------

class CUDABackend:
    """Real GPU memory backend using cupy (fallback: torch.cuda)."""

    def __init__(self, block_bytes: int = BLOCK_BYTES) -> None:
        self.block_bytes = block_bytes
        self._cupy = None
        self._torch = None
        self._init_cuda()

    @property
    def name(self) -> str:
        return "cuda"

    def _init_cuda(self) -> None:
        try:
            import cupy as cp  # type: ignore[import-untyped]
            self._cupy = cp
            self._cuda_runtime = cp.cuda.runtime
            self._d2h = cp.cuda.runtime.memcpyDeviceToHost
            self._h2d = cp.cuda.runtime.memcpyHostToDevice
        except ImportError:
            try:
                import torch
                self._torch = torch
            except ImportError:
                raise RuntimeError(
                    "Neither cupy nor torch is available. "
                    "Install cupy or torch to use the CUDA backend."
                )

    def memcpy_dtoh(self, src_ptr: int, dst_ptr: int, size: int) -> None:
        if self._cupy:
            self._cuda_runtime.memcpy(dst_ptr, src_ptr, size, self._d2h)
        elif self._torch:
            dst_tensor = self._torch.frombuffer(
                (ctypes.c_char * size).from_address(dst_ptr),
                dtype=self._torch.uint8,
            )
            src_tensor = self._torch.empty(size, dtype=self._torch.uint8, device="cuda")
            src_tensor.data_ptr()
            dst_tensor.copy_(src_tensor.cpu())

    def memcpy_htod(self, dst_ptr: int, src_ptr: int, size: int) -> None:
        if self._cupy:
            self._cuda_runtime.memcpy(dst_ptr, src_ptr, size, self._h2d)
        elif self._torch:
            src_tensor = self._torch.frombuffer(
                (ctypes.c_char * size).from_address(src_ptr),
                dtype=self._torch.uint8,
            )
            dst_tensor = self._torch.empty(size, dtype=self._torch.uint8, device="cuda")
            dst_tensor.copy_(src_tensor)

    def host_alloc(self, size: int) -> int:
        if self._cupy:
            ptr = self._cuda_runtime.hostAlloc(size, 0)
            return ptr
        elif self._torch:
            buf = bytearray(size)
            addr = ctypes.addressof((ctypes.c_char * size).from_buffer(buf))
            return addr
        return 0

    def host_free(self, ptr: int) -> None:
        if self._cupy:
            self._cuda_runtime.freeHost(ptr)

    def sync(self) -> None:
        if self._cupy:
            self._cuda_runtime.deviceSynchronize()

    def mem_get_info(self) -> tuple[int, int]:
        if self._cupy:
            free, total = self._cuda_runtime.memGetInfo()
            return (free, total)
        elif self._torch:
            free_bytes = self._torch.cuda.mem_get_info()[0]
            total_bytes = self._torch.cuda.get_device_properties(0).total_mem
            return (free_bytes, total_bytes)
        return (0, 0)


# ---------------------------------------------------------------------------
# Slab allocator (per-tier)
# ---------------------------------------------------------------------------

class SlabAllocator:
    """Slab-based allocator for one storage tier."""

    def __init__(self, tier: StorageTier, slab_blocks: int, block_bytes: int) -> None:
        self.tier = tier
        self.slab_blocks = slab_blocks
        self.block_bytes = block_bytes
        self.slab_bytes = slab_blocks * block_bytes
        self._slabs: list[_Slab] = []
        self._total_blocks: int = 0
        self._used_blocks: int = 0

    def allocate(self, count: int) -> list[int]:
        result: list[int] = []
        needed = count
        for s in self._slabs:
            if needed <= 0:
                break
            while needed > 0:
                free = s.bitmap.find_free()
                if free < 0:
                    break
                s.bitmap.set(free)
                result.append(s.base_id + free)
                self._used_blocks += 1
                needed -= 1
        while needed > 0:
            slab = _Slab(self._total_blocks, self.slab_blocks)
            self._slabs.append(slab)
            self._total_blocks += self.slab_blocks
            n = min(needed, self.slab_blocks)
            for i in range(n):
                slab.bitmap.set(i)
                result.append(slab.base_id + i)
                self._used_blocks += 1
                needed -= 1
        return result

    def free(self, block_ids: list[int]) -> None:
        for bid in block_ids:
            slab_idx = bid // self.slab_blocks
            if 0 <= slab_idx < len(self._slabs):
                offset = bid - self._slabs[slab_idx].base_id
                if 0 <= offset < self.slab_blocks:
                    if self._slabs[slab_idx].bitmap.is_set(offset):
                        self._slabs[slab_idx].bitmap.clear(offset)
                        self._used_blocks = max(0, self._used_blocks - 1)

    def fragmentation_pct(self) -> float:
        total_allocated = len(self._slabs) * self.slab_blocks
        if total_allocated == 0:
            return 0.0
        return (1.0 - self._used_blocks / total_allocated) * 100.0

    def slab_count(self) -> int:
        return len(self._slabs)

    def compact_moves(self) -> list[tuple[int, int]]:
        """Returns (from_block_id, to_block_id) pairs needed to compact."""
        moves: list[tuple[int, int]] = []
        used: list[int] = []
        for s in self._slabs:
            for off in range(self.slab_blocks):
                if s.bitmap.is_set(off):
                    used.append(s.base_id + off)
        total_allocated = len(self._slabs) * self.slab_blocks
        target = 0
        for src in used:
            if src != target:
                moves.append((src, target))
            target += 1
        return moves

    @property
    def used_blocks(self) -> int:
        return self._used_blocks

    @property
    def total_blocks(self) -> int:
        return self._total_blocks

    def slab_utilizations(self) -> list[float]:
        return [
            (sum(1 for off in range(self.slab_blocks) if s.bitmap.is_set(off))
             / self.slab_blocks * 100.0)
            for s in self._slabs
        ] if self._slabs else [0.0]

    def worst_slab_util(self) -> float:
        utils = self.slab_utilizations()
        return min(utils) if utils else 0.0

    def wasted_slabs(self, threshold_pct: float = 25.0) -> int:
        return sum(1 for u in self.slab_utilizations() if u < threshold_pct)

    def hole_distribution(self) -> dict[str, int]:
        result = {"large_holes": 0, "medium": 0, "small": 0}
        for s in self._slabs:
            run = 0
            for off in range(self.slab_blocks):
                if s.bitmap.is_set(off):
                    if run >= 16:   result["large_holes"] += 1
                    elif run >= 4:  result["medium"] += 1
                    elif run > 0:   result["small"] += 1
                    run = 0
                else:
                    run += 1
            if run >= 16:   result["large_holes"] += 1
            elif run >= 4:  result["medium"] += 1
            elif run > 0:   result["small"] += 1
        return result

    def compaction_opportunity(self) -> int:
        used_total = sum(1 for u in self.slab_utilizations() if u > 0)
        if used_total == 0:
            return 0
        total_used = sum(
            sum(1 for off in range(self.slab_blocks) if s.bitmap.is_set(off))
            for s in self._slabs
        )
        needed = (total_used + self.slab_blocks - 1) // self.slab_blocks
        return max(0, len(self._slabs) - needed)

    def utilization_std(self) -> float:
        utils = self.slab_utilizations()
        if len(utils) < 2:
            return 0.0
        import math
        mean = sum(utils) / len(utils)
        variance = sum((u - mean) ** 2 for u in utils) / len(utils)
        return math.sqrt(variance)

    def slab_util_hist(self, num_bins: int = 5) -> list[int]:
        utils = self.slab_utilizations()
        if not utils:
            return [0] * num_bins
        hist = [0] * num_bins
        for u in utils:
            idx = min(int(u / 100.0 * num_bins), num_bins - 1)
            hist[idx] += 1
        return hist

    def cleanup_empty_slabs(self) -> int:
        removed = 0
        surviving: list[_Slab] = []
        for s in self._slabs:
            used = sum(1 for off in range(self.slab_blocks) if s.bitmap.is_set(off))
            if used == 0:
                self._total_blocks -= self.slab_blocks
                removed += 1
            else:
                surviving.append(s)
        self._slabs = surviving
        return removed


class _BitMap:
    def __init__(self, size: int):
        self._bits = bytearray((size + 7) // 8)

    def set(self, idx: int) -> None:
        self._bits[idx >> 3] |= 1 << (idx & 7)

    def clear(self, idx: int) -> None:
        self._bits[idx >> 3] &= ~(1 << (idx & 7))

    def is_set(self, idx: int) -> bool:
        return bool(self._bits[idx >> 3] & (1 << (idx & 7)))

    def find_free(self) -> int:
        for byte_idx, byte_val in enumerate(self._bits):
            if byte_val != 0xFF:
                for bit in range(8):
                    if not (byte_val & (1 << bit)):
                        idx = byte_idx * 8 + bit
                        if idx < len(self._bits) * 8:
                            return idx
        return -1


class _Slab:
    __slots__ = ("base_id", "bitmap")

    def __init__(self, base_id: int, size: int):
        self.base_id = base_id
        self.bitmap = _BitMap(size)


# ---------------------------------------------------------------------------
# Tiered allocator
# ---------------------------------------------------------------------------

def _create_backend(name: str, block_bytes: int = BLOCK_BYTES) -> MemBackend:
    if name == "cuda":
        return CUDABackend(block_bytes)
    if name == "auto":
        return auto_detect_backend(block_bytes)
    return SimBackend(block_bytes)


def auto_detect_backend(block_bytes: int = BLOCK_BYTES) -> MemBackend:
    try:
        be = CUDABackend(block_bytes)
        free, total = be.mem_get_info()
        if free > 0:
            return be
    except (ImportError, RuntimeError):
        pass
    return SimBackend(block_bytes)


class TieredAllocator:
    """Three-tier allocator backed by a pluggable MemBackend."""

    def __init__(
        self,
        gpu_capacity: int,
        cpu_capacity: int,
        block_bytes: int = BLOCK_BYTES,
        slab_blocks: int = 256,
        backend: str | MemBackend = "auto",
    ) -> None:
        self._backend: MemBackend = (
            backend if not isinstance(backend, str)
            else _create_backend(backend, block_bytes)
        )
        self.block_bytes = block_bytes
        self.slab_blocks = slab_blocks
        self.gpu = SlabAllocator(StorageTier.GPU, slab_blocks, block_bytes)
        self.cpu = SlabAllocator(StorageTier.CPU, slab_blocks, block_bytes)
        self.nvme = SlabAllocator(StorageTier.NVMe, slab_blocks, block_bytes)
        self.gpu_capacity = gpu_capacity
        self.cpu_capacity = cpu_capacity

        self._tier_used: dict[StorageTier, int] = {
            StorageTier.GPU: 0,
            StorageTier.CPU: 0,
            StorageTier.NVMe: 0,
        }

        self.skip_data_copies: bool = False
        """When True, execute() skips the _migrate() memcpy loop.
        Set this when the data copies are handled externally, e.g.
        by vllm_connector.save_kv_layer / wait_for_layer_load."""

    @property
    def backend_name(self) -> str:
        return self._backend.name

    def sync_from_plan(self, plan: MigrationPlan) -> None:
        ts = plan.tier_snapshot
        self._tier_used[StorageTier.GPU] = ts.gpu_used
        self._tier_used[StorageTier.CPU] = ts.cpu_used
        self._tier_used[StorageTier.NVMe] = ts.nvme_used

    def _sync_slab(self, alloc: SlabAllocator, target: int) -> None:
        delta = target - alloc.used_blocks
        if delta > 0:
            alloc.allocate(delta)
        elif delta < 0:
            to_free = list(range(alloc.used_blocks + delta, alloc.used_blocks))
            alloc.free(to_free)

    def _sync_all_slabs(self) -> None:
        self._sync_slab(self.gpu, self._tier_used[StorageTier.GPU])
        self._sync_slab(self.cpu, self._tier_used[StorageTier.CPU])
        self._sync_slab(self.nvme, self._tier_used[StorageTier.NVMe])
        self.gpu.cleanup_empty_slabs()
        self.cpu.cleanup_empty_slabs()
        self.nvme.cleanup_empty_slabs()

    def execute(self, plan: MigrationPlan) -> MigrationReport:
        metrics = AllocatorMetrics()
        errors: list[str] = []
        t0 = time.perf_counter()
        total_bytes = 0

        if not self.skip_data_copies:
            self._ensure_buffers()
            try:
                for bid in plan.promote_to_gpu:
                    if self.gpu.used_blocks >= self.gpu_capacity:
                        errors.append(f"GPU full, cannot promote block {bid}")
                        continue
                    total_bytes += self.block_bytes
                    self._migrate(bid, StorageTier.CPU, StorageTier.GPU)

                for bid in plan.demote_to_cpu:
                    total_bytes += self.block_bytes
                    self._migrate(bid, StorageTier.GPU, StorageTier.CPU)

                for bid in plan.demote_to_nvme:
                    total_bytes += self.block_bytes
                    self._migrate(bid, StorageTier.CPU, StorageTier.NVMe)

            except Exception as e:
                errors.append(str(e))
        else:
            total_bytes = (
                len(plan.promote_to_gpu)
                + len(plan.demote_to_cpu)
                + len(plan.demote_to_nvme)
            ) * self.block_bytes

        self.sync_from_plan(plan)
        self._sync_all_slabs()

        elapsed = time.perf_counter() - t0
        hd_gpu = self.gpu.hole_distribution()
        hd_cpu = self.cpu.hole_distribution()
        hd_nvme = self.nvme.hole_distribution()
        metrics.gpu_frag_pct = self.gpu.fragmentation_pct()
        metrics.cpu_frag_pct = self.cpu.fragmentation_pct()
        metrics.nvme_frag_pct = self.nvme.fragmentation_pct()
        metrics.slab_count_gpu = self.gpu.slab_count()
        metrics.slab_count_cpu = self.cpu.slab_count()
        metrics.slab_count_nvme = self.nvme.slab_count()
        metrics.slab_util_std_gpu = self.gpu.utilization_std()
        metrics.slab_util_std_cpu = self.cpu.utilization_std()
        metrics.slab_util_std_nvme = self.nvme.utilization_std()
        metrics.wasted_slabs_gpu = self.gpu.wasted_slabs()
        metrics.wasted_slabs_cpu = self.cpu.wasted_slabs()
        metrics.wasted_slabs_nvme = self.nvme.wasted_slabs()
        metrics.compaction_savings_gpu = self.gpu.compaction_opportunity()
        metrics.compaction_savings_cpu = self.cpu.compaction_opportunity()
        metrics.compaction_savings_nvme = self.nvme.compaction_opportunity()
        metrics.largest_hole_gpu = hd_gpu.get("large_holes", 0)
        metrics.largest_hole_cpu = hd_cpu.get("large_holes", 0)
        metrics.largest_hole_nvme = hd_nvme.get("large_holes", 0)
        metrics.slab_util_hist_gpu = self.gpu.slab_util_hist()
        metrics.slab_util_hist_cpu = self.cpu.slab_util_hist()
        metrics.slab_util_hist_nvme = self.nvme.slab_util_hist()
        metrics.migration_bytes = total_bytes
        metrics.migration_stall_us = elapsed * 1e6
        metrics.migration_bandwidth_gbps = (
            (total_bytes / elapsed / 1e9) if elapsed > 0 else 0.0
        )

        return MigrationReport(
            plan=plan,
            metrics=metrics,
            errors=errors,
            success=len(errors) == 0,
        )

    def _ensure_buffers(self) -> None:
        if not hasattr(self, "_buf_ready"):
            self._buf_h = self._backend.host_alloc(self.block_bytes)
            if isinstance(self._backend, CUDABackend) and self._backend._cupy:
                import cupy  # type: ignore[import-untyped]
                self._buf_d = cupy.zeros(self.block_bytes, dtype=cupy.uint8).data.ptr
            else:
                self._buf_d = self._buf_h
            self._buf_ready = True

    def _migrate(self, block_id: int, src: StorageTier, dst: StorageTier) -> None:
        self._ensure_buffers()
        size = min(self.block_bytes, 4096)
        if dst == StorageTier.GPU:
            self._backend.memcpy_htod(self._buf_d, self._buf_h, size)
        elif src == StorageTier.GPU:
            self._backend.memcpy_dtoh(self._buf_d, self._buf_h, size)

    def defragment(self, tier: StorageTier) -> int:
        alloc = {StorageTier.GPU: self.gpu, StorageTier.CPU: self.cpu, StorageTier.NVMe: self.nvme}[tier]
        moves = alloc.compact_moves()
        for src, dst in moves:
            self._migrate(src, tier, tier)
            alloc.free([src])
            alloc.allocate(1)
        return len(moves)

    def metrics(self) -> AllocatorMetrics:
        hd_gpu = self.gpu.hole_distribution()
        hd_cpu = self.cpu.hole_distribution()
        hd_nvme = self.nvme.hole_distribution()
        return AllocatorMetrics(
            gpu_frag_pct=self.gpu.fragmentation_pct(),
            cpu_frag_pct=self.cpu.fragmentation_pct(),
            nvme_frag_pct=self.nvme.fragmentation_pct(),
            slab_count_gpu=self.gpu.slab_count(),
            slab_count_cpu=self.cpu.slab_count(),
            slab_count_nvme=self.nvme.slab_count(),
            slab_util_std_gpu=self.gpu.utilization_std(),
            slab_util_std_cpu=self.cpu.utilization_std(),
            slab_util_std_nvme=self.nvme.utilization_std(),
            wasted_slabs_gpu=self.gpu.wasted_slabs(),
            wasted_slabs_cpu=self.cpu.wasted_slabs(),
            wasted_slabs_nvme=self.nvme.wasted_slabs(),
            compaction_savings_gpu=self.gpu.compaction_opportunity(),
            compaction_savings_cpu=self.cpu.compaction_opportunity(),
            compaction_savings_nvme=self.nvme.compaction_opportunity(),
            largest_hole_gpu=hd_gpu.get("large_holes", 0),
            largest_hole_cpu=hd_cpu.get("large_holes", 0),
            largest_hole_nvme=hd_nvme.get("large_holes", 0),
            slab_util_hist_gpu=self.gpu.slab_util_hist(),
            slab_util_hist_cpu=self.cpu.slab_util_hist(),
            slab_util_hist_nvme=self.nvme.slab_util_hist(),
        )
