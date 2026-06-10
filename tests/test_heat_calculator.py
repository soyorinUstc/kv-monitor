"""Tests for the heat calculator: formula correctness and component breakdown."""

from __future__ import annotations

import pytest

from kv_monitor.models import BlockState, RequestStatus


class TestHeatCalculator:
    """Verify H(block) = α·A + β·R + γ·S + δ·P + ε·L computation."""

    def test_all_components_present(self, calculator, state_tracker):
        state_tracker.set_request_status("r1", RequestStatus.RUNNING)
        state_tracker.allocate_block(
            block_id=0, layer_id=0, position_in_seq=0,
            sequence_length=128, owner_request_id="r1",
        )
        state_tracker.advance_step()

        result = calculator.compute_one(state_tracker.blocks[0], state_tracker.current_step)
        labels = {c.label for c in result.components}
        assert labels == {
            "attention_salience", "recency", "sharing_degree",
            "position_bias", "layer_significance",
        }

    def test_heat_bounded_zero_to_one(self, calculator, state_tracker):
        for i in range(100):
            state_tracker.set_request_status("r1", RequestStatus.RUNNING)
            state_tracker.allocate_block(
                block_id=i, layer_id=i % 8, position_in_seq=i * 16,
                sequence_length=2000, owner_request_id="r1",
            )
        state_tracker.advance_step()

        for block in state_tracker.get_all_blocks():
            result = calculator.compute_one(block, state_tracker.current_step)
            assert 0.0 <= result.heat_score <= 1.0, f"block {block.block_id}: {result.heat_score}"

    def test_sink_token_gets_position_bonus(self, calculator, state_tracker):
        state_tracker.set_request_status("r1", RequestStatus.RUNNING)
        state_tracker.allocate_block(
            block_id=0, layer_id=0, position_in_seq=0,
            sequence_length=128, owner_request_id="r1",
        )
        state_tracker.allocate_block(
            block_id=1, layer_id=0, position_in_seq=16,
            sequence_length=128, owner_request_id="r1",
        )
        state_tracker._update_recent_flags("r1")
        state_tracker.advance_step()

        sink = calculator.compute_one(state_tracker.blocks[0], state_tracker.current_step)
        mid = calculator.compute_one(state_tracker.blocks[1], state_tracker.current_step)

        sink_p = next(c for c in sink.components if c.label == "position_bias")
        mid_p = next(c for c in mid.components if c.label == "position_bias")
        assert sink_p.raw >= mid_p.raw, f"sink {sink_p.raw} should >= mid {mid_p.raw}"

    def test_sharing_increases_heat(self, calculator, state_tracker):
        state_tracker.set_request_status("r1", RequestStatus.RUNNING)
        state_tracker.set_request_status("r2", RequestStatus.RUNNING)
        state_tracker.allocate_block(
            block_id=0, layer_id=0, position_in_seq=0,
            sequence_length=128, owner_request_id="r1",
        )
        state_tracker.allocate_block(
            block_id=0, layer_id=0, position_in_seq=0,
            sequence_length=128, owner_request_id="r2", is_shared=True,
        )
        state_tracker.advance_step()

        result = calculator.compute_one(state_tracker.blocks[0], state_tracker.current_step)
        share_comp = next(c for c in result.components if c.label == "sharing_degree")
        assert share_comp.raw > 0

    def test_idle_block_cools_down(self, calculator, state_tracker):
        state_tracker.set_request_status("r1", RequestStatus.RUNNING)
        state_tracker.allocate_block(
            block_id=0, layer_id=0, position_in_seq=0,
            sequence_length=128, owner_request_id="r1",
        )
        state_tracker.advance_step()
        hot = calculator.compute_one(state_tracker.blocks[0], state_tracker.current_step)

        state_tracker.free_request("r1")
        for _ in range(50):
            state_tracker.advance_step()

        cold = calculator.compute_one(state_tracker.blocks[0], state_tracker.current_step)
        assert cold.heat_score < hot.heat_score

    def test_deeper_layer_higher_l_component(self, calculator, state_tracker):
        state_tracker.set_request_status("r1", RequestStatus.RUNNING)
        state_tracker.allocate_block(
            block_id=0, layer_id=0, position_in_seq=0,
            sequence_length=128, owner_request_id="r1",
        )
        state_tracker.allocate_block(
            block_id=1, layer_id=7, position_in_seq=0,
            sequence_length=128, owner_request_id="r1",
        )
        state_tracker.advance_step()

        shallow = calculator.compute_one(state_tracker.blocks[0], state_tracker.current_step)
        deep = calculator.compute_one(state_tracker.blocks[1], state_tracker.current_step)

        shallow_l = next(c for c in shallow.components if c.label == "layer_significance")
        deep_l = next(c for c in deep.components if c.label == "layer_significance")
        assert deep_l.raw > shallow_l.raw
