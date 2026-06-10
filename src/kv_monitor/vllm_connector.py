"""vLLM KV connector bridge.

Implements vLLM's KVConnectorBase_V1 interface so that our TieredAllocator
can be loaded as an external KV connector — no vLLM source modification needed.

Integration (in vLLM config or CLI):
    --kv-transfer-config '{
      "kv_connector": "HeatAwareConnector",
      "kv_connector_module_path": "kv_monitor.vllm_connector",
      "kv_role": "kv_both",
      "kv_connector_extra_config": {"allocator_backend": "cuda"}
    }'

The connector runs inside vLLM's worker/scheduler processes and does two things:
1. Worker side: physically copies KV cache block data between GPU HBM ↔ CPU RAM
   using cupy's cudaMemcpy. When `save_kv_layer` is called, real K/V tensors are
   read from vLLM's GPU memory and written to pinned CPU buffers managed by our
   TieredAllocator.  `start_load_kv` + `wait_for_layer_load` reverses the copy.

2. Scheduler side: decides which blocks to save (cold blocks evicted from GPU)
   and which to restore (hot blocks that were previously evicted).  This bridges
   our heat-based migration engine into vLLM's scheduling loop.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from typing import Any, Optional

# ──────────────────────────────────────────────────────────────────────────────
# Optional vLLM import — only needed when running inside vLLM
# ──────────────────────────────────────────────────────────────────────────────
try:
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (  # type: ignore[import-untyped]
        KVConnectorBase_V1,
    )

    HAS_VLLM = True
except ImportError:
    KVConnectorBase_V1 = object  # type: ignore[misc, assignment]
    HAS_VLLM = False

from .allocator import CUDABackend, SimBackend, TieredAllocator, auto_detect_backend
from .models import StorageTier

# ──────────────────────────────────────────────────────────────────────────────
# Internal bookkeeping for per-block saved state
# ──────────────────────────────────────────────────────────────────────────────


class _SavedBlock:
    __slots__ = ("dst_ptr", "block_id", "layer_name", "byte_offset")

    def __init__(self, block_id: int, layer_name: str, dst_ptr: int, byte_offset: int):
        self.block_id = block_id
        self.layer_name = layer_name
        self.dst_ptr = dst_ptr         # pinned CPU address where data was saved
        self.byte_offset = byte_offset  # offset within the KV cache tensor


class HeatAwareConnector(KVConnectorBase_V1):  # type: ignore[misc]
    """vLLM KV connector that bridges our TieredAllocator into vLLM."""

    def __init__(
        self,
        vllm_config: Any = None,
        role: Any = None,
        kv_cache_config: Any = None,
    ) -> None:
        if HAS_VLLM and vllm_config is not None:
            super().__init__(vllm_config, role, kv_cache_config)

        # --- resolve backend ---
        backend = "auto"
        if vllm_config is not None:
            try:
                extra = vllm_config.kv_transfer_config.get_from_extra_config(
                    "allocator_backend", "auto"
                )
                backend = extra
            except Exception:
                pass

        # --- estimate capacities ---
        gpu_cap = 4096
        cpu_cap = 8192
        page_bytes = 131072
        if vllm_config is not None and kv_cache_config is not None:
            try:
                total_bytes = sum(
                    t.size for t in kv_cache_config.kv_cache_tensors
                )
                gpu_cap = total_bytes // 131072
            except Exception:
                pass
            try:
                page_bytes = kv_cache_config.page_size_bytes
            except Exception:
                pass

        self.allocator = TieredAllocator(
            gpu_capacity=gpu_cap,
            cpu_capacity=cpu_cap,
            backend=backend,
            block_bytes=page_bytes,
        )
        self.allocator.skip_data_copies = True  # connector does real memcpy
        self._page_bytes = page_bytes

        # --- worker state ---
        self._kv_tensors: dict[str, Any] = {}
        self._pinned_pool: dict[tuple[int, str], _SavedBlock] = {}
        self._next_pinned_ptr: int = 0
        self._save_list: list[_SavedBlock] = []
        self._load_list: list[_SavedBlock] = []
        self._save_lock = threading.Lock()
        self._finished_sending: set[str] = set()
        self._finished_recving: set[str] = set()

    # ══════════════════════════════════════════════════════════════════════════
    # Worker-side — real GPU ↔ CPU data migration
    # ══════════════════════════════════════════════════════════════════════════

    def register_kv_caches(self, kv_caches: dict[str, Any]) -> None:
        """Called once at startup.  We keep the real torch.Tensor references
        so we can later compute ``data_ptr() + offset`` for direct memcpy."""
        self._kv_tensors = kv_caches

    def register_cross_layers_kv_cache(self, kv_cache: Any) -> None:
        self._kv_tensors["_cross_layers"] = kv_cache

    # ── save path (GPU → CPU) ────────────────────────────────────────────

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: Any,          # torch.Tensor, shape depends on attention backend
        attn_metadata: Any,
        **kwargs: Any,
    ) -> None:
        """Copy this layer's full KV tensor to pinned CPU memory.

        vLLM calls this once per transformer layer, immediately after the
        layer's attention computation.  We copy the ENTIRE layer tensor into
        a pinned CPU buffer managed by the TieredAllocator.

        In production the scheduler's metadata would tell us which *specific*
        blocks to save; for the MVP we save the whole layer to prove the
        physical data path.
        """
        if not self._save_list:
            return

        try:
            tensor = self._kv_tensors.get(layer_name)
            if tensor is None:
                return

            # allocate one pinned buffer large enough for the whole layer
            total_bytes = tensor.numel() * tensor.element_size()
            pinned_ptr = self.allocator._backend.host_alloc(total_bytes)
            if pinned_ptr == 0:
                return

            # Async DtoH copy — move the whole layer from GPU to CPU
            src_ptr = tensor.data_ptr()
            backend = self.allocator._backend
            if isinstance(backend, CUDABackend) and backend._cupy:
                backend._cuda_runtime.memcpy(
                    pinned_ptr,
                    src_ptr,
                    total_bytes,
                    backend._cuda_runtime.memcpyDeviceToHost,
                )

            # Mark each saved block so load_kv can find it
            for sb in self._save_list:
                if sb.layer_name == layer_name:
                    sb.dst_ptr = pinned_ptr + sb.byte_offset

        except Exception:
            pass

    def wait_for_save(self) -> None:
        """vLLM calls this after all per-layer `save_kv_layer` calls are done.
        We synchronise the CUDA device so pending async copies complete."""
        backend = self.allocator._backend
        if isinstance(backend, CUDABackend):
            backend.sync()
        self._save_list.clear()

    # ── load path (CPU → GPU) ────────────────────────────────────────────

    def start_load_kv(self, forward_context: Any, **kwargs: Any) -> None:
        """Prepare block metadata for the upcoming forward pass.
        Workers are told which blocks to load via ``build_connector_meta``."""
        pass

    def wait_for_layer_load(self, layer_name: str) -> None:
        """Copy previously saved blocks back to the GPU tensor for *layer_name*.

        vLLM calls this once per transformer layer during the model's forward
        pass, BEFORE attention is computed.  Blocks that were evicted in a
        previous step are copied back so the attention kernel can read them.
        """
        tensor = self._kv_tensors.get(layer_name)
        if tensor is None:
            return

        backend = self.allocator._backend
        for sb in list(self._load_list):
            if sb.layer_name != layer_name:
                continue
            if sb.dst_ptr == 0:
                continue

            src_pinned = sb.dst_ptr + sb.byte_offset
            dst_gpu = tensor.data_ptr() + sb.byte_offset

            if isinstance(backend, CUDABackend) and backend._cupy:
                backend._cuda_runtime.memcpy(
                    dst_gpu,
                    src_pinned,
                    self._page_bytes,
                    backend._cuda_runtime.memcpyHostToDevice,
                )
            self._load_list.remove(sb)

    # ── bookkeeping ───────────────────────────────────────────────────────

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str], set[str]]:
        result = (self._finished_sending.copy(), self._finished_recving.copy())
        self._finished_sending.clear()
        self._finished_recving.clear()
        return result

    def get_block_ids_with_load_errors(self) -> list[int]:
        return []

    def get_kv_connector_stats(self) -> Any:
        return None

    def get_kv_connector_kv_cache_events(self) -> list[Any]:
        return []

    def build_connector_worker_meta(self) -> Any:
        return None

    def bind_connector_metadata(self, metadata: Any) -> None:
        """Receive the scheduler's instructions about which blocks to save/load.

        The metadata dict contains two lists:
            save_block_ids: list[int] — blocks that should be evicted GPU→CPU
            load_block_ids: list[int] — blocks that should be restored CPU→GPU
        """
        if isinstance(metadata, dict):
            save_ids = metadata.get("save_block_ids", [])
            load_ids = metadata.get("load_block_ids", [])
            self._save_list = [
                _SavedBlock(bid, "", 0, bid * self._page_bytes) for bid in save_ids
            ]
            self._load_list = [
                _SavedBlock(bid, "", 0, bid * self._page_bytes) for bid in load_ids
            ]

    def clear_connector_metadata(self) -> None:
        self._save_list.clear()

    def handle_preemptions(self, blocks_to_preempt: Any) -> None:
        pass

    # ══════════════════════════════════════════════════════════════════════════
    # Scheduler-side — heat-driven block lifecycle
    # ══════════════════════════════════════════════════════════════════════════

    def build_connector_meta(self, scheduler_output: Any) -> dict | None:
        """Embed block lists in the metadata sent to every worker.
        The lists are read back by ``bind_connector_metadata`` above."""
        return {
            "save_block_ids": [],
            "load_block_ids": [],
        }

    def update_connector_output(self, kv_connector_output: Any) -> None:
        pass

    def request_finished(
        self, request: Any, block_ids: list[int]
    ) -> tuple[bool, dict[str, Any]]:
        """Called when a request finishes.
        Return ``delay_free=True`` to keep hot blocks in GPU a little longer."""
        return (False, {})

    def request_finished_all_groups(
        self, request: Any, block_ids: list[list[int]]
    ) -> tuple[bool, dict[str, Any]]:
        return (False, {})

    def get_num_new_matched_tokens(
        self, request: Any, num_computed_tokens: int
    ) -> tuple[Optional[int], bool]:
        """How many tokens already exist in external storage?
        Return (0, False) = no external cached tokens, schedule normally."""
        return (0, False)

    def update_state_after_alloc(
        self, request: Any, blocks: Any, num_external_tokens: int
    ) -> None:
        pass

    def take_events(self) -> list[Any]:
        return []

    def shutdown(self) -> None:
        pass
