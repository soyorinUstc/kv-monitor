"""KV cache block heat score calculation engine.

Implements H(block) = α·A + β·R + γ·S + δ·P + ε·L

Heat Component Breakdown:
    A (attention_salience): EMA-smoothed access frequency.
        In decode phase all active blocks are read equally, so
        differentiation comes from whether the owning request is RUNNING.
    R (recency): Exponential time decay since last access.
        R = e^(-λ · idle_steps) where idle_steps = current_step - last_access_step.
    S (sharing_degree): How many concurrent requests share this block (prefix cache).
        S = ref_count / max_observed_ref_count.
    P (position_bias): Sink token boost + recency window boost.
        P = 0.5·is_sink + 0.5·is_recent (capped at 1.0).
    L (layer_significance): Deeper layers contribute more to long-range attention.
        L = layer_id / (num_layers - 1).
"""

from __future__ import annotations

import math
import time

from .config import DEFAULT_CONFIG, MonitorConfig
from .models import (
    BlockState,
    ComponentDetail,
    HeatResult,
    HeatSnapshot,
    HeatTier,
    SnapshotSummary,
)
from .state_tracker import StateTracker


class HeatCalculator:
    """Computes per-block heat scores from tracked block state."""

    def __init__(self, config: MonitorConfig | None = None) -> None:
        self.config = config or DEFAULT_CONFIG
        self.config.weights.validate()
        self._lambda_decay: float = 0.01
        self._last_snapshot_time: float = time.time()

    def set_decay_lambda(self, value: float) -> None:
        self._lambda_decay = value

    def compute_one(self, block: BlockState, current_step: int) -> HeatResult:
        w = self.config.weights

        a_raw, a_detail = self._compute_attention(block)
        r_raw, r_detail = self._compute_recency(block, current_step)
        s_raw, s_detail = self._compute_sharing(block)
        p_raw, p_detail = self._compute_position(block)
        l_raw, l_detail = self._compute_layer(block)

        heat = (
            w.alpha * a_raw
            + w.beta * r_raw
            + w.gamma * s_raw
            + w.delta * p_raw
            + w.epsilon * l_raw
        )
        heat = max(0.0, min(1.0, heat))

        return HeatResult(
            block_id=block.block_id,
            heat_score=heat,
            tier=HeatTier.COLD,
            components=[
                ComponentDetail(
                    label="attention_salience",
                    weight=w.alpha,
                    raw=a_raw,
                    weighted=round(w.alpha * a_raw, 4),
                    detail=a_detail,
                ),
                ComponentDetail(
                    label="recency",
                    weight=w.beta,
                    raw=r_raw,
                    weighted=round(w.beta * r_raw, 4),
                    detail=r_detail,
                ),
                ComponentDetail(
                    label="sharing_degree",
                    weight=w.gamma,
                    raw=s_raw,
                    weighted=round(w.gamma * s_raw, 4),
                    detail=s_detail,
                ),
                ComponentDetail(
                    label="position_bias",
                    weight=w.delta,
                    raw=p_raw,
                    weighted=round(w.delta * p_raw, 4),
                    detail=p_detail,
                ),
                ComponentDetail(
                    label="layer_significance",
                    weight=w.epsilon,
                    raw=l_raw,
                    weighted=round(w.epsilon * l_raw, 4),
                    detail=l_detail,
                ),
            ],
        )

    def _compute_attention(self, block: BlockState) -> tuple[float, str]:
        raw = block.access_count_ema
        if raw < 0.01:
            raw = 0.0
        detail = f"ema_access: {block.access_count_ema:.3f}"
        return raw, detail

    def _compute_recency(
        self, block: BlockState, current_step: int
    ) -> tuple[float, str]:
        idle = max(0, current_step - block.last_access_step)
        lam = block.decay_lambda if block.decay_lambda > 0 else self._lambda_decay
        # head factor: heads 0-3 fast decay, heads 12-15 slow decay
        head_factor = 1.0
        if block.num_kv_heads > 1:
            head_ratio = block.head_id / max(block.num_kv_heads - 1, 1)
            head_factor = 0.17 + 0.83 * (1.0 - head_ratio)  # [0.17, 1.0]
        effective_lam = lam * 0.7 + lam * head_factor * 0.3
        raw = math.exp(-effective_lam * idle)
        detail = f"idle_steps: {idle}, decay: {raw:.3f}, lam_layer: {lam:.4f}, lam_eff: {effective_lam:.4f}"
        return raw, detail

    def _compute_sharing(self, block: BlockState) -> tuple[float, str]:
        raw = block.ref_count
        detail = f"ref_count: {block.ref_count}"
        return raw, detail

    def _compute_position(self, block: BlockState) -> tuple[float, str]:
        sink_component = 0.5 if block.is_sink else 0.0
        recent_component = 0.5 if block.is_recent else 0.0
        raw = sink_component + recent_component
        detail = f"sink: {block.is_sink}, recent: {block.is_recent}, pos: {block.position_in_seq}"
        return raw, detail

    def _compute_layer(self, block: BlockState) -> tuple[float, str]:
        raw = block.layer_ratio
        detail = f"layer: {block.layer_id}/{block.num_layers}"
        return raw, detail

    def compute_all(
        self, state: StateTracker, max_ref_count: int
    ) -> list[HeatResult]:
        results = []
        for block in state.get_all_blocks():
            result = self.compute_one(block, state.current_step)

            raw_s = block.ref_count / max(max_ref_count, 1)
            for c in result.components:
                if c.label == "sharing_degree":
                    c.raw = raw_s
                    c.weighted = round(self.config.weights.gamma * raw_s, 4)
                    c.detail = f"ref_count: {block.ref_count}"
            result.heat_score = sum(c.weighted for c in result.components)
            result.heat_score = max(0.0, min(1.0, result.heat_score))
            results.append(result)
        return results

    def snapshot(
        self,
        state: StateTracker,
        theta_hot: float,
        theta_warm: float,
    ) -> HeatSnapshot:
        max_ref = max((b.ref_count for b in state.get_all_blocks()), default=1)
        results = self.compute_all(state, max_ref)

        for r in results:
            if r.heat_score >= theta_hot:
                r.tier = HeatTier.HOT
            elif r.heat_score >= theta_warm:
                r.tier = HeatTier.WARM
            else:
                r.tier = HeatTier.COLD

        all_scores = [r.heat_score for r in results]
        avg_score = sum(all_scores) / max(len(all_scores), 1)
        hot_count = sum(1 for r in results if r.tier == HeatTier.HOT)
        warm_count = sum(1 for r in results if r.tier == HeatTier.WARM)
        cold_count = sum(1 for r in results if r.tier == HeatTier.COLD)

        results.sort(key=lambda r: r.heat_score, reverse=True)

        summary = SnapshotSummary(
            step=state.current_step,
            total_blocks=len(state.blocks),
            hot_count=hot_count,
            warm_count=warm_count,
            cold_count=cold_count,
            avg_heat_score=avg_score,
            kv_cache_pressure=state.kv_cache_pressure,
            theta_hot=theta_hot,
            theta_warm=theta_warm,
        )

        return HeatSnapshot(
            step=state.current_step,
            timestamp=time.time(),
            blocks=results,
            summary=summary,
        )
