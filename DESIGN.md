# KV Monitor — Architecture Design

## Overview

`kv_monitor` is a standalone companion process for LLM inference engines (primarily vLLM)
that monitors KV cache block access patterns, computes per-block heat scores, and
makes migration decisions for multi-tier storage (GPU HBM → CPU RAM → NVMe).

It operates **without modifying** the inference engine's source code — state observation
happens via ZMQ subscription to existing event streams (in production) or via a built-in
synthetic simulator (for development/testing).

## Design Goals

1. **Immediately testable**: `simulate` command produces full heat breakdowns without
   any running inference server.
2. **Transparent integration**: ZMQ subscriber reuses vLLM's existing `ZmqEventPublisher`
   and Prometheus metrics endpoints.
3. **Pluggable tiers**: Hot (GPU), Warm (CPU RAM), Cold (NVMe) classification with
   adaptive thresholds.
4. **Full observability**: Every heat score includes per-component breakdown
   (A, R, S, P, L) for debugging and parameter tuning.

## Architecture Diagram

```
┌─────────────────────────────────────────────────┐
│                   kv_monitor                     │
│                                                  │
│  ┌──────────────┐    ┌──────────────────────┐   │
│  │  simulator.py │ OR │  zmq_subscriber.py   │   │
│  │ (synthetic    │    │  metrics_collector   │   │
│  │  events)      │    │  (real vLLM)         │   │
│  └───────┬───────┘    └──────────┬───────────┘   │
│          │                       │               │
│          └───────────┬───────────┘               │
│                      ↓                           │
│          ┌───────────────────────┐               │
│          │   state_tracker.py    │               │
│          │  (block shadow state) │               │
│          └───────────┬───────────┘               │
│                      ↓                           │
│          ┌───────────────────────┐  ┌──────────┐ │
│          │ heat_calculator.py    │←─│ policy.py│ │
│          │ H = αA+βR+γS+δP+εL  │  └──────────┘ │
│          └───────────┬───────────┘               │
│                      ↓                           │
│          ┌───────────────────────┐               │
│          │    exporter.py         │               │
│          │ (JSON / table / CSV)   │               │
│          └───────────────────────┘               │
└─────────────────────────────────────────────────┘
```

## Heat Score Formula

```
H(block) = α·A + β·R + γ·S + δ·P + ε·L
```

| Component | Weight | Meaning | Source |
|-----------|--------|---------|--------|
| A (attention_salience) | α=0.35 | EMA-smoothed access frequency | All RUNNING request blocks accessed each decode step |
| R (recency) | β=0.20 | Exponential decay since last access | e^(-λ · idle_steps) |
| S (sharing_degree) | γ=0.25 | Block sharing across requests (prefix cache) | ref_count / max_ref_count |
| P (position_bias) | δ=0.10 | Sink token + recency window bonus | is_sink ? 0.5 : 0.0 + is_recent ? 0.5 : 0.0 |
| L (layer_significance) | ε=0.10 | Deeper layers more important for long context | layer_id / (num_layers - 1) |

Weights must sum to 1.0. Configurable via `config/default.toml`.

## Module Reference

### `models.py` — Data Structures

- `BlockState`: Per-block metadata (block_id, layer_id, ref_count, position, access_time, etc.)
- `HeatResult`: Per-block heat score with `list[ComponentDetail]` breakdown
- `HeatSnapshot`: A single step's full heat results + summary statistics
- `SimulationsConfig`: Parameters for the synthetic workload generator

### `state_tracker.py` — Shadow State Machine

Maintains a mirror of the KV cache block state, incrementally updated by events:

```
allocate_block()      →  creates/updates BlockState, tracks request→block mapping
free_block()          →  decrements ref_count, marks as FINISHED when 0
free_request()        →  frees all blocks owned by a request
set_request_status()  →  propagates WAITING/RUNNING/FINISHED to all blocks
advance_step()        →  bumps step counter, marks active blocks as accessed
```

Key invariant: block ownership is tracked in `request_blocks: dict[str, list[int]]`.

### `heat_calculator.py` — Scoring Engine

- `compute_one(block, step)` → `HeatResult` with 5-component breakdown
- `compute_all(state, max_ref_count)` → list of HeatResult
- `snapshot(state, theta_hot, theta_warm)` → HeatSnapshot with tier classification

### `heat_policy.py` — Adaptive Thresholds

PID controller adjusts `θ_hot` and `θ_warm` based on KV cache pressure:

```
pressure > target (0.75) → raise thresholds (evict aggressively)
pressure < target - 0.1  → gradually lower thresholds (keep more hot)
```

Threshold bounds: θ_hot ∈ [0.40, 0.95], θ_warm ∈ [0.15, θ_hot - 0.10].

### `simulator.py` — Synthetic Workload Generator

Generates realistic request-level events without a running inference server:

1. Requests spawn randomly (Poisson process, ~1/interval probability per step)
2. Each request has a random sequence length (Gaussian)
3. Blocks allocated across all layers for each request
4. Prefix cache sharing simulated (first block of new requests may hit shared pool)
5. Requests randomly finish, freeing blocks
6. KV cache pressure computed as `allocated_blocks / total_blocks`

### `exporter.py` — Output Formats

- **JSON**: Full structured output with per-component breakdown
- **Rich Table**: Colorized terminal table (requires `rich`)
- **CSV**: Flat export, one row per block per snapshot

### `cli.py` — Entry Points

```
kv-monitor simulate [options]   → synthetic workload test
kv-monitor monitor [options]    → real vLLM monitoring (WIP)
```

### `config.py` — Configuration

Loads TOML configuration files. Key sections:
- `[weights]`: Component coefficients (must sum to 1.0)
- `[policy]`: PID controller parameters, default thresholds
- `[zmq]`: Events publisher address, Prometheus metrics URL

## Integration with vLLM (Production Path)

```
vLLM EngineCore Process                  kv_monitor Process
────────────────────────                ──────────────────

ZmqEventPublisher ──PUB──→ msgpack ──→  zmq_subscriber.py
  (BlockStored/BlockRemoved)              ↓
                                        state_tracker.py
                                          ↓
/metrics endpoint ──HTTP──→ text ──→   metrics_collector.py
  (running/waiting reqs,                  ↓
   kv_cache_usage)                     heat_calculator.py
                                          ↓
                                       heat_policy.py
                                          ↓
                                       exporter.py
```

vLLM must be launched with KV cache events enabled:
```
vllm serve ... --kv-cache-config '{"enable_kv_cache_events": true, "publisher": "zmq"}'
```

## Test Suite

21 tests across 3 files:
- `test_heat_calculator.py` (6): Formula correctness, component breakdown, edge cases
- `test_state_tracker.py` (7): Block lifecycle, request state propagation, idempotency
- `test_simulator.py` (8): End-to-end simulation, JSON serialization, tier assignment

Run: `pytest kv_monitor/tests/ -v`
