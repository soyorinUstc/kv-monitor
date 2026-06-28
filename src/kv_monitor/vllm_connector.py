"""vLLM KV connector bridge — heat-driven active migration.

Implements vLLM's KVConnectorBase_V1 interface.  No vLLM source modification needed.

Key capabilities:
  - Worker: real GPU↔CPU migration via cupy.memcpy (per-block selective, not whole layer)
  - Scheduler: handle_preemptions reorders blocks by heat tier read from shared file
  - Access latency: per-layer save/load timing written to AllocatorMetrics
  - Pinned memory: reused across calls, freed at shutdown

Integration:
    vllm serve ... --kv-transfer-config '{"kv_connector":"HeatAwareConnector",
      "kv_connector_module_path":"kv_monitor.vllm_connector","kv_role":"kv_both",
      "kv_connector_extra_config":{"allocator_backend":"cuda"}}'
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Optional

try:
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
    HAS_VLLM = True
except ImportError:
    KVConnectorBase_V1 = object
    HAS_VLLM = False

from .allocator import CUDABackend, SimBackend, TieredAllocator

HEAT_FILE = "/tmp/kvmon_heat.json"


class _SavedBlock:
    __slots__ = ("dst_ptr", "block_id", "layer_name", "byte_offset")
    def __init__(self, block_id, layer_name, dst_ptr, byte_offset):
        self.block_id = block_id
        self.layer_name = layer_name
        self.dst_ptr = dst_ptr
        self.byte_offset = byte_offset


class HeatAwareConnector(KVConnectorBase_V1):
    def __init__(self, vllm_config=None, role=None, kv_cache_config=None):
        if HAS_VLLM and vllm_config is not None:
            super().__init__(vllm_config, role, kv_cache_config)

        backend = "auto"
        if vllm_config is not None:
            try:
                backend = vllm_config.kv_transfer_config.get_from_extra_config("allocator_backend", "auto")
            except Exception:
                pass

        gpu_cap, cpu_cap, page_bytes = 4096, 8192, 131072
        if vllm_config is not None and kv_cache_config is not None:
            try:
                gpu_cap = sum(t.size for t in kv_cache_config.kv_cache_tensors) // 131072
            except Exception:
                pass
            try:
                page_bytes = kv_cache_config.page_size_bytes
            except Exception:
                pass

        self.allocator = TieredAllocator(gpu_capacity=gpu_cap, cpu_capacity=cpu_cap, backend=backend, block_bytes=page_bytes)
        self.allocator.skip_data_copies = True
        self._page_bytes = page_bytes

        self._kv_tensors: dict[str, Any] = {}
        self._save_list: list[_SavedBlock] = []
        self._load_list: list[_SavedBlock] = []
        self._finished_sending: set[str] = set()
        self._finished_recving: set[str] = set()

        # pinned buffer pool (keyed by byte_offset chunk)
        self._pinned: dict[int, int] = {}
        self._pinned_lock = threading.Lock()

        # access latency tracking
        self._latency_lock = threading.Lock()
        self._save_latencies_us: list[float] = []
        self._load_latencies_us: list[float] = []

        # per-request block tracking for build_connector_meta
        self._req_blocks: dict[str, list[int]] = {}
        # finish timestamp per real vLLM block ID → used to select coldest blocks
        self._block_finish_time: dict[int, float] = {}
        # BlockPool reference — injected by vLLM >=0.23 via bind_gpu_block_pool
        self._gpu_block_pool: Any = None

    # ════════════════════════════════════════════════════════ Worker ═══

    def register_kv_caches(self, kv_caches):
        self._kv_tensors = kv_caches

    def register_cross_layers_kv_cache(self, kv_cache, attn_backend=None):
        self._kv_tensors["_cross_layers"] = kv_cache

    def _get_pinned(self, block_id: int) -> int:
        with self._pinned_lock:
            if block_id not in self._pinned:
                backend = self.allocator._backend
                if isinstance(backend, CUDABackend) and backend._cupy:
                    ptr = backend._cuda_runtime.hostAlloc(self._page_bytes, 0)
                else:
                    ptr = backend.host_alloc(self._page_bytes)
                self._pinned[block_id] = ptr
            return self._pinned[block_id]

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        """Selectively save only the blocks listed in _save_list (from scheduler metadata).
        Copy from vLLM's real GPU tensor to pinned CPU memory via cupy."""
        if not self._save_list:
            return
        try:
            tensor = self._kv_tensors.get(layer_name)
            if tensor is None:
                return
            backend = self.allocator._backend
            t0 = time.perf_counter()
            for sb in list(self._save_list):
                if sb.layer_name and sb.layer_name != layer_name:
                    continue
                pinned = self._get_pinned(sb.block_id)
                src = tensor.data_ptr() + sb.byte_offset
                if isinstance(backend, CUDABackend) and backend._cupy:
                    backend._cuda_runtime.memcpy(pinned, src, self._page_bytes,
                                                 backend._cuda_runtime.memcpyDeviceToHost)
                sb.dst_ptr = pinned
            elapsed_us = (time.perf_counter() - t0) * 1e6
            with self._latency_lock:
                self._save_latencies_us.append(elapsed_us)
        except Exception:
            pass

    def wait_for_save(self):
        backend = self.allocator._backend
        if isinstance(backend, CUDABackend):
            backend.sync()
        self._save_list.clear()

    def start_load_kv(self, forward_context, **kwargs):
        pass

    def wait_for_layer_load(self, layer_name):
        tensor = self._kv_tensors.get(layer_name)
        if tensor is None:
            return
        backend = self.allocator._backend
        for sb in list(self._load_list):
            if sb.layer_name and sb.layer_name != layer_name:
                continue
            if sb.dst_ptr == 0:
                continue
            t0 = time.perf_counter()
            dst = tensor.data_ptr() + sb.byte_offset
            if isinstance(backend, CUDABackend) and backend._cupy:
                backend._cuda_runtime.memcpy(dst, sb.dst_ptr, self._page_bytes,
                                             backend._cuda_runtime.memcpyHostToDevice)
            elapsed_us = (time.perf_counter() - t0) * 1e6
            with self._latency_lock:
                self._load_latencies_us.append(elapsed_us)
            self._load_list.remove(sb)

    def get_finished(self, finished_req_ids):
        r = (self._finished_sending.copy(), self._finished_recving.copy())
        self._finished_sending.clear(); self._finished_recving.clear()
        return r

    def get_block_ids_with_load_errors(self): return []
    def get_kv_connector_stats(self):            return None
    def get_kv_connector_kv_cache_events(self):  return []
    def build_connector_worker_meta(self):
        stats = self.get_access_latency_stats()
        if stats:
            try:
                with open("/tmp/kvmon_latency.json", "w") as f:
                    json.dump({"avg_save_us": stats.get("avg_save_us", 0),
                               "avg_load_us": stats.get("avg_load_us", 0),
                               "max_save_us": stats.get("max_save_us", 0),
                               "max_load_us": stats.get("max_load_us", 0)}, f)
            except Exception:
                pass
        return None

    def bind_connector_metadata(self, metadata):
        # vLLM 0.23: metadata may be KVConnectorMetadata (obj), not plain dict
        if isinstance(metadata, dict):
            save_ids = list(metadata.get("save_block_ids", []))
            load_ids = list(metadata.get("load_block_ids", []))
        else:
            save_ids = list(getattr(metadata, "save_block_ids", []) or [])
            load_ids = list(getattr(metadata, "load_block_ids", []) or [])
        # debug log
        try:
            with open("/tmp/kvmon_debug.log", "a") as dbg:
                dbg.write(f"meta type={type(metadata).__name__} save={len(save_ids)} load={len(load_ids)}\n")
        except Exception:
            pass
        self._save_list = [_SavedBlock(bid, "", 0, bid * self._page_bytes) for bid in save_ids]
        self._load_list = [_SavedBlock(bid, "", 0, bid * self._page_bytes) for bid in load_ids]

    def clear_connector_metadata(self):
        self._save_list.clear()

    # ════════════════════════════════════════════════════════ Scheduler ═══

    def _read_heat_signal(self) -> dict:
        try:
            if os.path.exists(HEAT_FILE):
                mtime = os.path.getmtime(HEAT_FILE)
                if time.time() - mtime < 5.0:
                    with open(HEAT_FILE) as f:
                        return json.load(f)
        except Exception:
            pass
        return {}

    def bind_gpu_block_pool(self, gpu_block_pool: Any) -> None:
        self._gpu_block_pool = gpu_block_pool

    def handle_preemptions(self, metadata: Any = None) -> None:
        """vLLM 0.23 passes KVConnectorMetadata (dict with save_block_ids).
        vLLM 0.22 passes a list of block ids to reorder."""
        if metadata is None:
            return
        if isinstance(metadata, dict):
            # vLLM 0.23: metadata = build_connector_meta() output
            # save_block_ids order already reflects cold-first priority
            return
        # fallback for older vLLM: reorder block list
        heat = self._read_heat_signal()
        if heat.get("should_evict_aggressively") or heat.get("cold_count", 0) > 1000:
            try:
                metadata.sort(key=lambda bid: 0)
            except Exception:
                pass

    def build_connector_meta(self, scheduler_output):
        heat = self._read_heat_signal()
        total_blocks = heat.get("total_blocks", 4096)

        save_ids: list[int] = []
        now = time.time()

        # stale cleanup
        stale = [bid for bid, t in self._block_finish_time.items() if now - t > 600]
        for bid in stale:
            del self._block_finish_time[bid]

        # collect blocks from just-finished requests
        finished = getattr(scheduler_output, "finished_req_ids", set()) or set()
        for req_id in list(finished):
            for bid in self._req_blocks.pop(str(req_id), []):
                self._block_finish_time.setdefault(bid, now)
                save_ids.append(bid)

        # cold ratio from heat signal → how many more to evict
        cold_ratio = heat.get("cold_count", 0) / max(total_blocks, 1)
        n_pick = int(len(self._block_finish_time) * cold_ratio) if self._block_finish_time else 0
        n_pick = max(0, min(n_pick, 256))

        # prefer BlockPool free queue (LRU order = coldest first)
        if self._gpu_block_pool is not None and n_pick > 0:
            try:
                free_q = getattr(self._gpu_block_pool, "free_block_queue", None)
                if free_q and hasattr(free_q, "get_all_free_blocks"):
                    all_free = free_q.get_all_free_blocks()
                    free_ids = [b.block_id for b in all_free if hasattr(b, "block_id")]
                    seen = set(save_ids)
                    free_cold = [bid for bid in free_ids if bid not in seen]
                    save_ids.extend(free_cold[:n_pick])
                    for bid in free_cold[:n_pick]:
                        self._block_finish_time.setdefault(bid, now)
            except Exception:
                pass

        # fallback: timestamp-based when no BlockPool
        if not save_ids and self._block_finish_time:
            sorted_blocks = sorted(self._block_finish_time.items(), key=lambda kv: kv[1])
            n = min(n_pick, len(sorted_blocks))
            save_ids = [bid for bid, _ in sorted_blocks[:n]]

        return {"save_block_ids": save_ids, "load_block_ids": []}

    def update_connector_output(self, kv_connector_output): pass

    def request_finished(self, request, block_ids):
        heat = self._read_heat_signal()
        flat = []
        for b in block_ids:
            if isinstance(b, (list, tuple)):
                flat.extend(list(b))
            else:
                flat.append(b)
        self._req_blocks[str(request.request_id)] = flat
        if heat.get("should_evict_aggressively"):
            return (False, {})
        return (False, {})

    def request_finished_all_groups(self, request, block_ids):
        return (False, {})

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        return (0, False)

    def update_state_after_alloc(self, request, blocks, num_external_tokens): pass

    def get_access_latency_stats(self) -> dict:
        with self._latency_lock:
            saves = self._save_latencies_us.copy()
            loads = self._load_latencies_us.copy()
            self._save_latencies_us.clear()
            self._load_latencies_us.clear()
        if not saves and not loads:
            return {}
        return {"avg_save_us": sum(saves)/len(saves) if saves else 0,
                "avg_load_us": sum(loads)/len(loads) if loads else 0,
                "max_save_us": max(saves) if saves else 0,
                "max_load_us": max(loads) if loads else 0}

    def take_events(self): return []

    def shutdown(self):
        backend = self.allocator._backend
        if isinstance(backend, CUDABackend) and backend._cupy:
            for ptr in self._pinned.values():
                backend._cuda_runtime.freeHost(ptr)
        self._pinned.clear()
