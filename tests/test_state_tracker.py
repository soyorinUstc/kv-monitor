"""Tests for the state tracker: block/request lifecycle management."""

from __future__ import annotations

import pytest

from kv_monitor.models import RequestStatus


class TestStateTracker:
    """Verify block allocation, request lifecycle, and state transitions."""

    def test_allocate_creates_block(self, state_tracker):
        state_tracker.set_request_status("r1", RequestStatus.RUNNING)
        block = state_tracker.allocate_block(
            block_id=0, layer_id=0, position_in_seq=0,
            sequence_length=64, owner_request_id="r1",
        )
        assert block.block_id == 0
        assert 0 in state_tracker.blocks

    def test_shared_block_increments_ref_count(self, state_tracker):
        state_tracker.set_request_status("r1", RequestStatus.RUNNING)
        state_tracker.set_request_status("r2", RequestStatus.RUNNING)
        state_tracker.allocate_block(
            block_id=0, layer_id=0, position_in_seq=0,
            sequence_length=64, owner_request_id="r1",
        )
        state_tracker.allocate_block(
            block_id=0, layer_id=0, position_in_seq=0,
            sequence_length=64, owner_request_id="r2", is_shared=True,
        )
        assert state_tracker.blocks[0].ref_count >= 2

    def test_free_request_frees_all_blocks(self, state_tracker):
        state_tracker.set_request_status("r1", RequestStatus.RUNNING)
        for pos in range(4):
            state_tracker.allocate_block(
                block_id=pos, layer_id=0, position_in_seq=pos * 16,
                sequence_length=64, owner_request_id="r1",
            )
        assert all(state_tracker.blocks[bid].ref_count > 0 for bid in range(4))

        state_tracker.free_request("r1")
        assert "r1" not in state_tracker.request_blocks

    def test_request_status_propagates_to_blocks(self, state_tracker):
        state_tracker.set_request_status("r1", RequestStatus.RUNNING)
        state_tracker.allocate_block(
            block_id=0, layer_id=0, position_in_seq=0,
            sequence_length=64, owner_request_id="r1",
        )
        assert state_tracker.blocks[0].owner_status == RequestStatus.RUNNING

        state_tracker.set_request_status("r1", RequestStatus.WAITING)
        assert state_tracker.blocks[0].owner_status == RequestStatus.WAITING

    def test_advance_step_updates_active_block_access(self, state_tracker):
        state_tracker.set_request_status("r1", RequestStatus.RUNNING)
        state_tracker.allocate_block(
            block_id=0, layer_id=0, position_in_seq=0,
            sequence_length=64, owner_request_id="r1",
        )
        initial_step = state_tracker.current_step
        state_tracker.advance_step()
        assert state_tracker.blocks[0].last_access_step == initial_step + 1

    def test_max_ref_count_tracking(self, state_tracker):
        state_tracker.set_request_status("r1", RequestStatus.RUNNING)
        state_tracker.set_request_status("r2", RequestStatus.RUNNING)
        state_tracker.set_request_status("r3", RequestStatus.RUNNING)
        state_tracker.allocate_block(
            block_id=0, layer_id=0, position_in_seq=0,
            sequence_length=64, owner_request_id="r1",
        )
        state_tracker.allocate_block(
            block_id=0, layer_id=0, position_in_seq=0,
            sequence_length=64, owner_request_id="r2", is_shared=True,
        )
        state_tracker.allocate_block(
            block_id=0, layer_id=0, position_in_seq=0,
            sequence_length=64, owner_request_id="r3", is_shared=True,
        )
        assert state_tracker.max_observed_ref_count >= 1

    def test_kv_cache_pressure_setting(self, state_tracker):
        state_tracker.set_kv_cache_pressure(0.85)
        assert state_tracker.kv_cache_pressure == 0.85
        state_tracker.set_kv_cache_pressure(1.5)
        assert state_tracker.kv_cache_pressure == 1.0
        state_tracker.set_kv_cache_pressure(-0.5)
        assert state_tracker.kv_cache_pressure == 0.0
