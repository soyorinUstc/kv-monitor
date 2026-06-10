"""Three-tier storage state tracker.

Maintains per-block storage tier assignment (GPU / CPU / NVMe) and
per-tier capacity constraints.  Provides hysteresis to prevent migration
thrashing: a block that was just moved is frozen for `cooling_off_cycles`
snapshot intervals.
"""

from __future__ import annotations

from .models import StorageTier, TierSnapshot


class TierTracker:
    """Tracks which storage tier each block resides in."""

    def __init__(
        self,
        gpu_capacity: int = 4096,
        cpu_capacity: int = 2048,
        nvme_capacity: int | None = None,
        cooling_off_cycles: int = 3,
    ) -> None:
        self._block_tiers: dict[int, StorageTier] = {}
        self._cooling_off: dict[int, int] = {}

        self.gpu_capacity = gpu_capacity
        self.cpu_capacity = cpu_capacity
        self.nvme_capacity = nvme_capacity

        self.cooling_off_cycles = cooling_off_cycles

        self._usage: dict[StorageTier, int] = {
            StorageTier.GPU: 0,
            StorageTier.CPU: 0,
            StorageTier.NVMe: 0,
        }

    def get_tier(self, block_id: int) -> StorageTier:
        return self._block_tiers.get(block_id, StorageTier.GPU)

    def _set_tier_internal(self, block_id: int, tier: StorageTier) -> None:
        old = self.get_tier(block_id)
        if old != tier:
            self._usage[old] = max(0, self._usage[old] - 1)
            self._usage[tier] += 1
            self._block_tiers[block_id] = tier

    def mark_migrated(self, block_id: int, dest: StorageTier) -> None:
        """Move a block to *dest* and start its cooling-off period."""
        self._set_tier_internal(block_id, dest)
        self._cooling_off[block_id] = self.cooling_off_cycles

    def is_cooling_off(self, block_id: int) -> bool:
        return self._cooling_off.get(block_id, 0) > 0

    def tick_cooling_off(self) -> None:
        done: list[int] = []
        for bid in self._cooling_off:
            self._cooling_off[bid] -= 1
            if self._cooling_off[bid] <= 0:
                done.append(bid)
        for bid in done:
            del self._cooling_off[bid]

    def can_accept(self, tier: StorageTier, count: int = 1) -> bool:
        cap = {
            StorageTier.GPU: self.gpu_capacity,
            StorageTier.CPU: self.cpu_capacity,
            StorageTier.NVMe: self.nvme_capacity,
        }[tier]
        if cap is None:
            return True
        return self._usage[tier] + count <= cap

    def usage(self, tier: StorageTier) -> int:
        return self._usage[tier]

    def tier_counts(self) -> dict[StorageTier, int]:
        return dict(self._usage)

    def snapshot(self) -> TierSnapshot:
        return TierSnapshot(
            gpu_used=self._usage[StorageTier.GPU],
            gpu_capacity=self.gpu_capacity,
            cpu_used=self._usage[StorageTier.CPU],
            cpu_capacity=self.cpu_capacity,
            nvme_used=self._usage[StorageTier.NVMe],
        )

    def sync_blocks(self, active_block_ids: set[int]) -> None:
        """Ensure every tracked block has a tier entry (default GPU)."""
        for bid in active_block_ids:
            if bid not in self._block_tiers:
                self._block_tiers[bid] = StorageTier.GPU
                self._usage[StorageTier.GPU] += 1
