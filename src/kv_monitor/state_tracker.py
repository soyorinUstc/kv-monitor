"""Shadow state machine tracking block and request lifecycle.

Consumes events (from simulator or real ZMQ subscriber) and maintains
a mirror of the KV cache block state, request state, and access patterns.
"""

from __future__ import annotations

from .models import BlockState, RequestStatus


class StateTracker:
    """Maintains a shadow copy of KV cache block state and request state.

    All block heat-related metadata (last_access_step, ref_count, position,
    access_count_ema, etc.) is accumulated here so heat_calculator can
    compute scores without touching the real engine.
    """

    def __init__(self, num_layers: int = 32) -> None:
        self.num_layers = num_layers
        self.blocks: dict[int, BlockState] = {}
        self.requests: dict[str, RequestStatus] = {}
        self.request_blocks: dict[str, list[int]] = {}
        self.current_step: int = 0
        self.kv_cache_pressure: float = 0.0
        self.max_observed_ref_count: int = 1
        self._ema_alpha: float = 0.1
        self._sink_token_bonus: float = 0.5
        self._recent_window: int = 4

    def advance_step(self) -> None:
        self.current_step += 1
        self._mark_active_blocks_accessed()

    def _mark_active_blocks_accessed(self) -> None:
        for block in self.blocks.values():
            if block.is_active:
                block.last_access_step = self.current_step
                block.access_count_ema = (
                    self._ema_alpha * 1.0
                    + (1 - self._ema_alpha) * block.access_count_ema
                )
            else:
                block.access_count_ema *= (1 - self._ema_alpha)

    def set_sink_bonus(self, value: float) -> None:
        self._sink_token_bonus = value

    def set_recent_window(self, window: int) -> None:
        self._recent_window = window

    def allocate_block(
        self,
        block_id: int,
        layer_id: int,
        position_in_seq: int,
        sequence_length: int,
        owner_request_id: str,
        is_shared: bool = False,
        head_id: int = 0,
        num_kv_heads: int = 32,
    ) -> BlockState:
        if block_id in self.blocks:
            block = self.blocks[block_id]
            if not is_shared:
                block.ref_count += 1
            block.owner_request_id = owner_request_id
            block.owner_status = self.requests.get(
                owner_request_id, RequestStatus.WAITING
            )
            block.position_in_seq = min(block.position_in_seq, position_in_seq)
            block.is_sink = block.is_sink or (position_in_seq == 0)
            block.last_access_step = self.current_step
            block.access_count_ema = (
                self._ema_alpha * 1.0
                + (1 - self._ema_alpha) * block.access_count_ema
            )
        else:
            block = BlockState(
                block_id=block_id,
                layer_id=layer_id,
                num_layers=self.num_layers,
                ref_count=1,
                position_in_seq=position_in_seq,
                sequence_length=sequence_length,
                is_sink=(position_in_seq == 0),
                is_recent=False,
                last_access_step=self.current_step,
                access_count_ema=1.0,
                decay_lambda=0.03 - 0.025 * (layer_id / max(self.num_layers - 1, 1)),
                head_id=head_id,
                num_kv_heads=num_kv_heads,
                owner_request_id=owner_request_id,
                owner_status=self.requests.get(
                    owner_request_id, RequestStatus.WAITING
                ),
            )
            self.blocks[block_id] = block

        if is_shared:
            block.ref_count += 1

        self._update_recent_flags(owner_request_id)

        if block.ref_count > self.max_observed_ref_count:
            self.max_observed_ref_count = block.ref_count

        if owner_request_id not in self.request_blocks:
            self.request_blocks[owner_request_id] = []
        if block_id not in self.request_blocks[owner_request_id]:
            self.request_blocks[owner_request_id].append(block_id)

        return block

    def _update_recent_flags(self, request_id: str) -> None:
        if request_id not in self.request_blocks:
            return
        all_block_ids = sorted(
            self.request_blocks[request_id],
            key=lambda bid: self.blocks[bid].position_in_seq if bid in self.blocks else 0,
        )
        for block_id in self.blocks:
            block = self.blocks[block_id]
            block.is_recent = False
        recent_block_ids = all_block_ids[-self._recent_window:]
        for bid in recent_block_ids:
            if bid in self.blocks:
                self.blocks[bid].is_recent = True

    def free_block(self, block_id: int, owner_request_id: str = "") -> None:
        if block_id not in self.blocks:
            return
        block = self.blocks[block_id]
        block.ref_count = max(0, block.ref_count - 1)
        if block.ref_count == 0:
            block.owner_status = RequestStatus.FINISHED

        if (
            owner_request_id
            and owner_request_id in self.request_blocks
            and block_id in self.request_blocks[owner_request_id]
        ):
            self.request_blocks[owner_request_id].remove(block_id)

    def free_request(self, request_id: str) -> None:
        if request_id in self.requests:
            self.requests[request_id] = RequestStatus.FINISHED
        for block_id in list(self.request_blocks.get(request_id, [])):
            self.free_block(block_id, request_id)
        self.request_blocks.pop(request_id, None)

    def set_request_status(self, request_id: str, status: RequestStatus) -> None:
        self.requests[request_id] = status
        for block_id in self.request_blocks.get(request_id, []):
            if block_id in self.blocks:
                self.blocks[block_id].owner_status = status
                if status == RequestStatus.RUNNING:
                    self.blocks[block_id].last_access_step = self.current_step

    def set_kv_cache_pressure(self, pressure: float) -> None:
        self.kv_cache_pressure = max(0.0, min(1.0, pressure))

    def get_active_blocks(self) -> list[BlockState]:
        return [b for b in self.blocks.values() if b.is_active]

    def get_all_blocks(self) -> list[BlockState]:
        return list(self.blocks.values())
