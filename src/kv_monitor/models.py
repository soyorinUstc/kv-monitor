"""Core data models for KV cache block and request state tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional


class RequestStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class HeatTier(Enum):
    HOT = "hot"
    WARM = "warm"
    COLD = "cold"


@dataclass(slots=True)
class BlockState:
    """Per-block state tracked by the state_tracker."""

    block_id: int
    layer_id: int = 0
    num_layers: int = 32

    ref_count: int = 0
    position_in_seq: int = 0
    sequence_length: int = 0

    is_sink: bool = False
    is_recent: bool = False

    last_access_step: int = 0
    access_count_ema: float = 0.0
    decay_lambda: float = 0.0     # 0 = use global; >0 = per-layer decay rate
    head_id: int = 0
    num_kv_heads: int = 32

    owner_request_id: str = ""
    owner_status: RequestStatus = RequestStatus.WAITING

    @property
    def layer_ratio(self) -> float:
        if self.num_layers <= 1:
            return 0.5
        return self.layer_id / (self.num_layers - 1)

    @property
    def is_active(self) -> bool:
        return self.owner_status == RequestStatus.RUNNING

    @property
    def is_allocated(self) -> bool:
        return self.ref_count > 0


@dataclass(slots=True)
class ComponentDetail:
    """Breakdown of a single heat score component."""

    label: str
    weight: float
    raw: float
    weighted: float
    detail: str = ""


@dataclass(slots=True)
class HeatResult:
    """Per-block heat score with full component breakdown."""

    block_id: int
    heat_score: float
    tier: HeatTier
    components: list[ComponentDetail]


@dataclass(slots=True)
class SnapshotSummary:
    """Aggregated statistics for a single snapshot."""

    step: int
    total_blocks: int
    hot_count: int
    warm_count: int
    cold_count: int
    avg_heat_score: float
    kv_cache_pressure: float
    theta_hot: float
    theta_warm: float


@dataclass(slots=True)
class HeatSnapshot:
    """A single step's heat score results."""

    step: int
    timestamp: float
    blocks: list[HeatResult]
    summary: SnapshotSummary
    migration_plan: Optional[MigrationPlan] = None
    allocator_metrics: Optional[AllocatorMetrics] = None

    def to_dict(self) -> dict:
        d: dict = {
            "step": self.step,
            "timestamp": self.timestamp,
            "blocks": [
                {
                    "block_id": b.block_id,
                    "heat_score": round(b.heat_score, 4),
                    "tier": b.tier.value,
                    "components": {
                        c.label: {
                            "weight": c.weight,
                            "raw": round(c.raw, 4),
                            "weighted": round(c.weighted, 4),
                            "detail": c.detail,
                        }
                        for c in b.components
                    },
                }
                for b in self.blocks
            ],
            "summary": {
                "step": self.summary.step,
                "total_blocks": self.summary.total_blocks,
                "hot_count": self.summary.hot_count,
                "warm_count": self.summary.warm_count,
                "cold_count": self.summary.cold_count,
                "avg_heat_score": round(self.summary.avg_heat_score, 4),
                "kv_cache_pressure": round(self.summary.kv_cache_pressure, 4),
                "theta_hot": round(self.summary.theta_hot, 4),
                "theta_warm": round(self.summary.theta_warm, 4),
            },
        }
        if self.migration_plan is not None:
            ts = self.migration_plan.tier_snapshot
            d["migration_plan"] = {
                "promote_count": len(self.migration_plan.promote_to_gpu),
                "demote_to_cpu_count": len(self.migration_plan.demote_to_cpu),
                "demote_to_nvme_count": len(self.migration_plan.demote_to_nvme),
                "gpu_used": ts.gpu_used,
                "cpu_used": ts.cpu_used,
                "nvme_used": ts.nvme_used,
                "gpu_capacity": ts.gpu_capacity,
                "cpu_capacity": ts.cpu_capacity,
            }
        if self.allocator_metrics is not None:
            d["allocator_metrics"] = {
                "gpu_frag_pct": self.allocator_metrics.gpu_frag_pct,
                "cpu_frag_pct": self.allocator_metrics.cpu_frag_pct,
                "nvme_frag_pct": self.allocator_metrics.nvme_frag_pct,
                "migration_stall_us": self.allocator_metrics.migration_stall_us,
                "migration_bandwidth_gbps": self.allocator_metrics.migration_bandwidth_gbps,
                "slab_count_gpu": self.allocator_metrics.slab_count_gpu,
                "slab_count_cpu": self.allocator_metrics.slab_count_cpu,
                "slab_count_nvme": self.allocator_metrics.slab_count_nvme,
                "slab_util_std_gpu": self.allocator_metrics.slab_util_std_gpu,
                "slab_util_std_cpu": self.allocator_metrics.slab_util_std_cpu,
                "slab_util_std_nvme": self.allocator_metrics.slab_util_std_nvme,
                "wasted_slabs_gpu": self.allocator_metrics.wasted_slabs_gpu,
                "wasted_slabs_cpu": self.allocator_metrics.wasted_slabs_cpu,
                "wasted_slabs_nvme": self.allocator_metrics.wasted_slabs_nvme,
                "compaction_savings_gpu": self.allocator_metrics.compaction_savings_gpu,
                "compaction_savings_cpu": self.allocator_metrics.compaction_savings_cpu,
                "compaction_savings_nvme": self.allocator_metrics.compaction_savings_nvme,
                "largest_hole_gpu": self.allocator_metrics.largest_hole_gpu,
                "largest_hole_cpu": self.allocator_metrics.largest_hole_cpu,
                "largest_hole_nvme": self.allocator_metrics.largest_hole_nvme,
                "slab_util_hist_gpu": self.allocator_metrics.slab_util_hist_gpu,
                "slab_util_hist_cpu": self.allocator_metrics.slab_util_hist_cpu,
                "slab_util_hist_nvme": self.allocator_metrics.slab_util_hist_nvme,
                "cache_hit_rate": self.allocator_metrics.cache_hit_rate,
                "avg_save_latency_us": self.allocator_metrics.avg_save_latency_us,
                "avg_load_latency_us": self.allocator_metrics.avg_load_latency_us,
                "max_save_latency_us": self.allocator_metrics.max_save_latency_us,
                "max_load_latency_us": self.allocator_metrics.max_load_latency_us,
            }
        return d


@dataclass
class SimulationsConfig:
    """Configuration for the synthetic workload simulator."""

    num_blocks: int = 2000
    num_requests: int = 16
    num_layers: int = 32
    max_steps: int = 120
    block_size: int = 16
    max_seq_len: int = 2048

    mean_request_interval: float = 3.0
    mean_request_length: float = 500.0
    prefix_hit_rate: float = 0.3
    sink_token_bonus: float = 0.5
    recent_window: int = 4

    seed: int = 42


class StorageTier(Enum):
    GPU = "gpu"
    CPU = "cpu"
    NVMe = "nvme"


@dataclass(slots=True)
class TierSnapshot:
    """Per-tier usage statistics at a point in time."""

    gpu_used: int = 0
    gpu_capacity: int = 0
    cpu_used: int = 0
    cpu_capacity: int = 0
    nvme_used: int = 0

    promote_count: int = 0
    demote_to_cpu_count: int = 0
    demote_to_nvme_count: int = 0


@dataclass(slots=True)
class MigrationPlan:
    """Migration decision output for one snapshot cycle."""

    step: int
    promote_to_gpu: list[int]      # CPU → GPU
    demote_to_cpu: list[int]       # GPU → CPU
    demote_to_nvme: list[int]      # CPU → NVMe
    tier_snapshot: TierSnapshot

    @property
    def total_migrations(self) -> int:
        return (
            len(self.promote_to_gpu)
            + len(self.demote_to_cpu)
            + len(self.demote_to_nvme)
        )


class AllocatorBackend(Enum):
    SIM = "sim"
    CUDA = "cuda"


@dataclass(slots=True)
class AllocatorMetrics:
    """Per-tier fragmentation and migration performance metrics."""

    gpu_frag_pct: float = 0.0
    cpu_frag_pct: float = 0.0
    nvme_frag_pct: float = 0.0

    migration_bytes: int = 0
    migration_stall_us: float = 0.0
    migration_bandwidth_gbps: float = 0.0

    slab_count_gpu: int = 0
    slab_count_cpu: int = 0
    slab_count_nvme: int = 0

    # advanced fragmentation metrics
    slab_util_std_gpu: float = 0.0
    slab_util_std_cpu: float = 0.0
    slab_util_std_nvme: float = 0.0
    wasted_slabs_gpu: int = 0
    wasted_slabs_cpu: int = 0
    wasted_slabs_nvme: int = 0
    compaction_savings_gpu: int = 0
    compaction_savings_cpu: int = 0
    compaction_savings_nvme: int = 0
    largest_hole_gpu: int = 0
    largest_hole_cpu: int = 0
    largest_hole_nvme: int = 0
    slab_util_hist_gpu: list[int] = field(default_factory=lambda: [])
    slab_util_hist_cpu: list[int] = field(default_factory=lambda: [])
    slab_util_hist_nvme: list[int] = field(default_factory=lambda: [])

    # core evaluation metrics
    cache_hit_rate: float = 0.0
    avg_save_latency_us: float = 0.0
    avg_load_latency_us: float = 0.0
    max_save_latency_us: float = 0.0
    max_load_latency_us: float = 0.0


@dataclass(slots=True)
class MigrationReport:
    """Result of executing a migration plan through the allocator."""

    plan: MigrationPlan
    metrics: AllocatorMetrics = field(default_factory=AllocatorMetrics)
    errors: list[str] = field(default_factory=list)
    success: bool = True
