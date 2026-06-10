"""ZMQ subscriber for vLLM KV cache events.

Connects to vLLM's ZmqEventPublisher PUB socket and translates
BlockStored/BlockRemoved events into state_tracker API calls.

vLLM's ZMQ wire format (multipart):
    [topic_bytes, seq_bytes (8-byte big-endian), payload (msgpack KVEventBatch)]

KVEventBatch.events contains:
    BlockStored: {block_hashes, parent_block_hash, token_ids, block_size, group_idx, ...}
    BlockRemoved: {block_hashes, group_idx}
    AllBlocksCleared: {}
"""

from __future__ import annotations

import threading
import time
from typing import Any

import msgspec


class EventBatch(msgspec.Struct, array_like=True, omit_defaults=True):
    ts: float
    events: list[dict[str, Any]]
    data_parallel_rank: int | None = None


class ZmqSubscriber:
    """Subscribes to vLLM's ZmqEventPublisher and feeds a StateTracker."""

    def __init__(
        self,
        events_address: str,
        state_tracker: object,
        num_layers: int = 32,
    ) -> None:
        self.events_address = events_address
        self.state = state_tracker
        self.num_layers = num_layers

        self._running = False
        self._thread: threading.Thread | None = None
        self._seq: int = 0

        # hash_to_block: (block_hash_hex, group_idx) → auto_increment_block_id
        self._hash_to_block: dict[tuple[str, int], int] = {}
        self._next_block_id: int = 0

        # parent_chain: block_hash_hex → parent_hash_hex (for position tracing)
        self._parent_chain: dict[str, str | None] = {}
        self._position_cache: dict[str, int] = {}

        self._sink_hashes: set[tuple[str, int]] = set()

        self._stats_lock = threading.Lock()
        self._events_received: int = 0
        self._blocks_stored: int = 0
        self._blocks_removed: int = 0

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(
            target=self._subscribe_loop,
            daemon=True,
            name="zmq-subscriber",
        )
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    @property
    def stats(self) -> dict[str, int]:
        with self._stats_lock:
            return {
                "events_received": self._events_received,
                "blocks_stored": self._blocks_stored,
                "blocks_removed": self._blocks_removed,
            }

    def _subscribe_loop(self) -> None:
        import zmq

        ctx = zmq.Context.instance()
        sub = ctx.socket(zmq.SUB)
        sub.connect(self.events_address)
        sub.setsockopt(zmq.SUBSCRIBE, b"")

        decoder = msgspec.msgpack.Decoder()

        while self._running:
            try:
                if sub.poll(200):
                    frames = sub.recv_multipart()
                    if len(frames) >= 3:
                        topic, seq_bytes, payload = frames[0], frames[1], frames[2]
                    elif len(frames) == 2:
                        seq_bytes, payload = frames[0], frames[1]
                    else:
                        continue

                    self._seq = int.from_bytes(seq_bytes, "big")
                    batch = decoder.decode(payload, type=EventBatch)
                    self._process_batch(batch)

            except zmq.error.Again:
                continue
            except Exception as e:
                time.sleep(0.5)

        sub.close(linger=0)

    def _process_batch(self, batch: EventBatch) -> None:
        with self._stats_lock:
            self._events_received += 1

        for event in batch.events:
            kind = event.get("type", "")

            if kind == "BlockStored":
                self._handle_block_stored(event)
            elif kind == "BlockRemoved":
                self._handle_block_removed(event)
            elif kind == "AllBlocksCleared":
                self._handle_all_blocks_cleared()

    def _handle_block_stored(self, event: dict) -> None:
        block_hashes: list[bytes] = event.get("block_hashes", [])
        parent_hash: bytes | None = event.get("parent_block_hash")
        block_size: int = event.get("block_size", 16)
        group_idx: int = event.get("group_idx", 0) or 0

        for i, bh in enumerate(block_hashes):
            bh_hex = bh.hex()
            key = (bh_hex, group_idx)

            if key in self._hash_to_block:
                block_id = self._hash_to_block[key]
                is_shared = True
            else:
                block_id = self._next_block_id
                self._next_block_id += 1
                self._hash_to_block[key] = block_id
                is_shared = False

            parent_hex = parent_hash.hex() if parent_hash else None
            self._parent_chain[bh_hex] = parent_hex

            if parent_hash is None:
                self._sink_hashes.add(key)
                position = 0
            else:
                position = self._resolve_position(bh_hex, block_size)

            layer_id = group_idx
            if layer_id >= self.num_layers:
                self.num_layers = max(self.num_layers, layer_id + 1)

            self.state.allocate_block(
                block_id=block_id,
                layer_id=layer_id,
                position_in_seq=position,
                sequence_length=position + block_size,
                owner_request_id="",
                is_shared=is_shared,
            )

        with self._stats_lock:
            self._blocks_stored += len(block_hashes)

    def _resolve_position(self, bh_hex: str, block_size: int) -> int:
        if bh_hex in self._position_cache:
            return self._position_cache[bh_hex]

        chain = [bh_hex]
        current = bh_hex
        depth = 0
        max_depth = 256
        while current in self._parent_chain and depth < max_depth:
            parent = self._parent_chain[current]
            if parent is None:
                break
            chain.append(parent)
            if parent in self._position_cache:
                break
            current = parent
            depth += 1

        if chain[-1] in self._position_cache:
            base_pos = self._position_cache[chain[-1]]
        else:
            base_pos = 0

        for i, c in enumerate(reversed(chain)):
            pos = base_pos + (len(chain) - 1 - i) * block_size
            self._position_cache[c] = pos

        return self._position_cache[bh_hex]

    def _handle_block_removed(self, event: dict) -> None:
        block_hashes: list[bytes] = event.get("block_hashes", [])
        group_idx: int = event.get("group_idx", 0) or 0

        for bh in block_hashes:
            bh_hex = bh.hex()
            key = (bh_hex, group_idx)

            if key in self._hash_to_block:
                block_id = self._hash_to_block[key]
                self.state.free_block(block_id)
                self._sink_hashes.discard(key)

        with self._stats_lock:
            self._blocks_removed += len(block_hashes)

    def _handle_all_blocks_cleared(self) -> None:
        self._hash_to_block.clear()
        self._parent_chain.clear()
        self._position_cache.clear()
        self._sink_hashes.clear()
        self._next_block_id = 0
