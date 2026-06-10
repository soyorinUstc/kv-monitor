"""Tests for storage allocator: SlabAllocator, TieredAllocator, backends."""

from __future__ import annotations

import pytest

from kv_monitor.allocator import SimBackend, SlabAllocator, TieredAllocator
from kv_monitor.migration_plan import MigrationEngine
from kv_monitor.models import (
    AllocatorMetrics,
    HeatSnapshot,
    HeatTier,
    MigrationPlan,
    StorageTier,
    TierSnapshot,
)
from kv_monitor.tier_tracker import TierTracker


def _dummy_plan(step: int = 1) -> MigrationPlan:
    return MigrationPlan(
        step=step,
        promote_to_gpu=[],
        demote_to_cpu=[],
        demote_to_nvme=[],
        tier_snapshot=TierSnapshot(gpu_capacity=512, cpu_capacity=1024),
    )


class TestSlabAllocator:
    def test_allocate_free(self):
        sa = SlabAllocator(StorageTier.CPU, slab_blocks=64, block_bytes=4096)
        ids = sa.allocate(10)
        assert len(ids) == 10
        assert sa.used_blocks == 10
        sa.free(ids[:5])
        assert sa.used_blocks == 5

    def test_multiple_slabs(self):
        sa = SlabAllocator(StorageTier.CPU, slab_blocks=4, block_bytes=16)
        ids = sa.allocate(10)
        assert len(ids) == 10
        assert sa.slab_count() == 3
        assert ids == list(range(10))

    def test_fragmentation_zero_when_full(self):
        sa = SlabAllocator(StorageTier.CPU, slab_blocks=8, block_bytes=16)
        sa.allocate(8)
        assert sa.fragmentation_pct() == 0.0

    def test_fragmentation_nonzero_when_partial(self):
        sa = SlabAllocator(StorageTier.CPU, slab_blocks=8, block_bytes=16)
        sa.allocate(4)
        assert sa.fragmentation_pct() > 0.0
        sa.free([0, 1])
        assert sa.fragmentation_pct() > 0.0

    def test_compact_produces_moves(self):
        sa = SlabAllocator(StorageTier.CPU, slab_blocks=8, block_bytes=16)
        ids = sa.allocate(8)
        sa.free([0, 1, 2])
        moves = sa.compact_moves()
        assert len(moves) > 0

    def test_free_unknown_doesnt_crash(self):
        sa = SlabAllocator(StorageTier.CPU, slab_blocks=8, block_bytes=16)
        sa.allocate(4)
        sa.free([9999])
        assert sa.used_blocks == 4


class TestSimBackend:
    def test_host_alloc_returns_address(self):
        be = SimBackend()
        ptr = be.host_alloc(1024)
        assert ptr > 0
        be.host_free(ptr)

    def test_memcpy_dtoh(self):
        be = SimBackend()
        src = be.host_alloc(64)
        dst = be.host_alloc(64)
        be.memcpy_dtoh(src, dst, 64)
        be.host_free(src)
        be.host_free(dst)

    def test_mem_get_info(self):
        be = SimBackend()
        free, total = be.mem_get_info()
        assert free > 0
        assert total > 0


class TestTieredAllocator:
    def test_execute_demote_to_cpu(self):
        ta = TieredAllocator(gpu_capacity=512, cpu_capacity=1024, backend="sim")
        plan = MigrationPlan(
            step=1,
            promote_to_gpu=[],
            demote_to_cpu=[0, 1],
            demote_to_nvme=[],
            tier_snapshot=TierSnapshot(
                gpu_capacity=512, cpu_capacity=1024,
                gpu_used=8, cpu_used=2,
            ),
        )
        report = ta.execute(plan)
        assert report.success
        assert ta.gpu.used_blocks == 8
        assert ta.cpu.used_blocks == 2

    def test_execute_promote_to_gpu(self):
        ta = TieredAllocator(gpu_capacity=512, cpu_capacity=1024, backend="sim")
        plan = MigrationPlan(
            step=1,
            promote_to_gpu=[0],
            demote_to_cpu=[],
            demote_to_nvme=[],
            tier_snapshot=TierSnapshot(
                gpu_capacity=512, cpu_capacity=1024,
                gpu_used=1, cpu_used=4,
            ),
        )
        report = ta.execute(plan)
        assert report.success
        assert ta.gpu.used_blocks == 1
        assert ta.cpu.used_blocks == 4

    def test_metrics_populated(self):
        ta = TieredAllocator(gpu_capacity=512, cpu_capacity=1024, backend="sim")
        plan = MigrationPlan(
            step=1, promote_to_gpu=[], demote_to_cpu=[], demote_to_nvme=[],
            tier_snapshot=TierSnapshot(
                gpu_capacity=512, cpu_capacity=1024,
                gpu_used=4, cpu_used=0,
            ),
        )
        ta.execute(plan)
        m = ta.metrics()
        assert isinstance(m, AllocatorMetrics)
        assert m.gpu_frag_pct >= 0

    def test_defragment(self):
        ta = TieredAllocator(gpu_capacity=512, cpu_capacity=1024, backend="sim")
        ta.cpu.allocate(8)
        ta.cpu.free([2, 4, 6])
        frag_before = ta.cpu.fragmentation_pct()
        moves = ta.defragment(StorageTier.CPU)
        frag_after = ta.cpu.fragmentation_pct()
        assert moves >= 0
        assert frag_after <= frag_before

    def test_report_stall_positive(self):
        ta = TieredAllocator(gpu_capacity=512, cpu_capacity=1024, backend="sim")
        plan = MigrationPlan(
            step=1,
            promote_to_gpu=[],
            demote_to_cpu=[0, 1],
            demote_to_nvme=[],
            tier_snapshot=TierSnapshot(
                gpu_capacity=512, cpu_capacity=1024,
                gpu_used=3, cpu_used=2,
            ),
        )
        report = ta.execute(plan)
        assert report.metrics.migration_bytes > 0
        assert report.metrics.migration_stall_us > 0
