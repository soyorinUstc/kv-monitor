"""Migration decision engine.

Consumes HeatSnapshot results and a TierTracker to produce a MigrationPlan:
which blocks should be promoted (CPU→GPU), demoted (GPU→CPU), or evicted
(CPU→NVMe).

Decision rules (per snapshot cycle):
1. HOT blocks on CPU → candidate for promotion to GPU.
2. COLD blocks on GPU → candidate for demotion to CPU (unless GPU has space).
3. COLD blocks on CPU → candidate for demotion to NVMe.
4. If GPU is full, evict lowest-heat GPU blocks to make room for promotions.
5. Hysteresis: blocks still in cooling-off period are skipped.
6. Emergency pressure: when kv_cache_pressure > emergency_threshold,
   forcibly evict the coldest GPU block regardless of tier.

Quota model:
- GPU↔CPU migrations share `max_migrations_per_cycle`.
- CPU→NVMe migrations get an independent sub-quota so slow NVMe writes
  never block GPU↔CPU traffic.
"""

from __future__ import annotations

from .models import HeatResult, HeatSnapshot, HeatTier, MigrationPlan, StorageTier
from .tier_tracker import TierTracker


class MigrationEngine:
    """Drives migration decisions from heat snapshots."""

    def __init__(
        self,
        tier_tracker: TierTracker,
        emergency_pressure: float = 0.90,
        max_migrations_per_cycle: int = 64,
        nvme_quota: int | None = None,
    ) -> None:
        self.tiers = tier_tracker
        self.emergency_pressure = emergency_pressure
        self.max_migrations = max_migrations_per_cycle
        self._nvme_quota: int = (
            nvme_quota if nvme_quota is not None
            else max(1, max_migrations_per_cycle // 2)
        )

    def plan(self, snapshot: HeatSnapshot) -> MigrationPlan:
        self.tiers.tick_cooling_off()

        active_ids = {b.block_id for b in snapshot.blocks}
        self.tiers.sync_blocks(active_ids)

        hot_cpu: list[HeatResult] = []
        cold_gpu: list[HeatResult] = []
        cold_cpu: list[HeatResult] = []

        for b in snapshot.blocks:
            bid = b.block_id
            tier = self.tiers.get_tier(bid)
            if self.tiers.is_cooling_off(bid):
                continue

            if b.tier == HeatTier.HOT and tier == StorageTier.CPU:
                hot_cpu.append(b)
            elif b.tier == HeatTier.COLD:
                if tier == StorageTier.GPU:
                    cold_gpu.append(b)
                elif tier == StorageTier.CPU:
                    cold_cpu.append(b)

        hot_cpu.sort(key=lambda b: b.heat_score, reverse=True)
        cold_gpu.sort(key=lambda b: b.heat_score)
        cold_cpu.sort(key=lambda b: b.heat_score)

        promote: list[int] = []
        demote_to_cpu: list[int] = []
        demote_to_nvme: list[int] = []

        gpu_usage = self.tiers.usage(StorageTier.GPU)
        cpu_usage = self.tiers.usage(StorageTier.CPU)

        remaining = self.max_migrations
        nvme_remaining = self._nvme_quota

        # --- Demote CPU → NVMe (independent quota, never blocks GPU↔CPU) ---
        for b in cold_cpu:
            if nvme_remaining <= 0:
                break
            if cpu_usage <= 0:
                break
            demote_to_nvme.append(b.block_id)
            self.tiers.mark_migrated(b.block_id, StorageTier.NVMe)
            cpu_usage -= 1
            nvme_remaining -= 1

        # --- Demote GPU → CPU (coldest first) -----------------------------
        for b in cold_gpu:
            if remaining <= 0:
                break
            if not self.tiers.can_accept(StorageTier.CPU):
                break
            demote_to_cpu.append(b.block_id)
            self.tiers.mark_migrated(b.block_id, StorageTier.CPU)
            gpu_usage -= 1
            cpu_usage += 1
            remaining -= 1

        # --- Promote CPU → GPU (hottest first) ----------------------------
        for b in hot_cpu:
            if remaining <= 0:
                break
            if not self.tiers.can_accept(StorageTier.GPU):
                evicted = self._emergency_evict(snapshot)
                if evicted is None:
                    break
                demote_to_cpu.append(evicted)
                self.tiers.mark_migrated(evicted, StorageTier.CPU)
                gpu_usage -= 1
                remaining -= 1
            if self.tiers.can_accept(StorageTier.GPU):
                promote.append(b.block_id)
                self.tiers.mark_migrated(b.block_id, StorageTier.GPU)
                gpu_usage += 1
                cpu_usage -= 1
                remaining -= 1

        # --- Emergency pressure: force-evict coldest GPU block ------------
        if snapshot.summary.kv_cache_pressure >= self.emergency_pressure and remaining > 0:
            gpu_blocks = [
                b for b in snapshot.blocks
                if self.tiers.get_tier(b.block_id) == StorageTier.GPU
                and not self.tiers.is_cooling_off(b.block_id)
            ]
            gpu_blocks.sort(key=lambda b: b.heat_score)
            for b in gpu_blocks:
                if remaining <= 0:
                    break
                if self.tiers.can_accept(StorageTier.CPU):
                    demote_to_cpu.append(b.block_id)
                    self.tiers.mark_migrated(b.block_id, StorageTier.CPU)
                    remaining -= 1

        ts = self.tiers.snapshot()
        ts.promote_count = len(promote)
        ts.demote_to_cpu_count = len(demote_to_cpu)
        ts.demote_to_nvme_count = len(demote_to_nvme)

        return MigrationPlan(
            step=snapshot.step,
            promote_to_gpu=promote,
            demote_to_cpu=demote_to_cpu,
            demote_to_nvme=demote_to_nvme,
            tier_snapshot=ts,
        )

    def _emergency_evict(self, snapshot: HeatSnapshot) -> int | None:
        gpu_blocks = [
            b for b in snapshot.blocks
            if self.tiers.get_tier(b.block_id) == StorageTier.GPU
            and not self.tiers.is_cooling_off(b.block_id)
        ]
        if not gpu_blocks:
            return None
        gpu_blocks.sort(key=lambda b: b.heat_score)
        return gpu_blocks[0].block_id
