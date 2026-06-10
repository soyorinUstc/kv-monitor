# KV Monitor — 完整使用指南与解说

## 快速开始

### 1. 安装

```bash
# 进入 kv_monitor 目录
cd kv_monitor

# 安装为开发模式（可编辑，修改直接生效）
uv pip install -e .

# 或者从根目录安装
cd /home/asanagi/vllm_explain
uv pip install -e kv_monitor/
```

### 2. 立刻测试（无需运行 vLLM）

```bash
# 终端表格输出
python -m kv_monitor simulate --blocks 4096 --requests 8 --layers 8 --steps 40 --format table

# JSON 导出（含每 block 五个分量完整明细）
python -m kv_monitor simulate --blocks 4096 --layers 8 --steps 40 --format json --output heat.json

# CSV 导出（适合 Excel / pandas 分析）
python -m kv_monitor simulate --blocks 4096 --layers 8 --steps 40 --format csv --output heat.csv

# 自定义热度权重
python -m kv_monitor simulate --blocks 4096 --config config/default.toml --format table
```

### 3. 运行测试

```bash
python -m pytest kv_monitor/tests/ -v
# 21 tests, 全部通过
```

---

## 系统架构

```
kv_monitor/
├── src/kv_monitor/
│   ├── models.py              ← 核心数据结构（BlockState, HeatResult, HeatTier）
│   ├── state_tracker.py       ← Block/Request 影子状态机
│   ├── heat_calculator.py     ← 热度计算公式 H(block) = αA + βR + γS + δP + εL
│   ├── heat_policy.py         ← 自适应阈值（PID 控制器）
│   ├── simulator.py           ← 仿真请求事件流生成器
│   ├── exporter.py            ← 结果导出（JSON / Rich 表格 / CSV）
│   ├── config.py              ← TOML 配置加载
│   ├── cli.py                 ← CLI 入口（simulate / monitor）
│   └── ...
├── config/default.toml        ← 热度权重、PID 参数、阈值默认值
├── tests/
│   ├── test_heat_calculator.py ← 6 测试：公式正确性
│   ├── test_state_tracker.py   ← 7 测试：状态机生命周期
│   └── test_simulator.py       ← 8 测试：端到端仿真导出
└── DESIGN.md                  ← 架构设计文档
```

---

## 核心模块详解

### 1. state_tracker.py — 影子状态机

**作用**：在不修改 vLLM 源码的前提下，维护一个 KV cache block 状态的完整镜像。

**输入**：事件流（来自 simulator 或真实 ZMQ subscriber）：
- `allocate_block(block_id, layer_id, position, ...)` — 分配新 block
- `free_block(block_id)` — 释放 block
- `set_request_status(request_id, RUNNING/WAITING/FINISHED)` — 请求状态变更
- `advance_step()` — 时间步进（活跃 block 自动标记为"被访问"）

**关键设计决策**：在 decode 阶段，所有活跃请求的所有 block **每步都被读取**。因此 A（attention_salience）分量的区分力来自**请求状态**而非访问频率——RUNNING 请求的 block 获得 EMA=1.0 的访问标记，WAITING/FINISHED 的 block 访问 EMA 逐渐衰减。

**输出**：`dict[int, BlockState]`，包含：
```
BlockState:
  block_id: int           # 全局唯一 block ID
  layer_id: int           # 所属 Transformer 层 (0 ~ num_layers-1)
  num_layers: int         # 总层数
  ref_count: int          # 引用计数（前缀缓存共享）
  position_in_seq: int    # 在序列中的 token 位置
  is_sink: bool           # 是否为序列首 token（attention sink）
  is_recent: bool         # 是否在最近 N 个 token 窗口内
  last_access_step: int   # 上次被访问的步骤号
  access_count_ema: float # 访问频率的指数滑动平均
  owner_request_id: str   # 所属请求 ID
  owner_status: Enum      # 请求状态 (RUNNING / WAITING / FINISHED)
```

### 2. heat_calculator.py — 热度计算引擎

**热度公式**：
```
H(block) = α·A + β·R + γ·S + δ·P + ε·L
```

| 分量 | 权重 | 含义 | 计算方式 |
|---|---|---|---|
| **A** (attention_salience) | 0.35 | 访问活跃度 | `access_count_ema`（RUNNING 请求的 block = 1.0，完成后衰减） |
| **R** (recency) | 0.20 | 最近访问时间衰减 | `e^(-λ · idle_steps)`，其中 idle_steps = 当前步 - 最后访问步 |
| **S** (sharing_degree) | 0.25 | 前缀缓存共享价值 | `ref_count / max_observed_ref_count`（被越多请求共享的 block 越热） |
| **P** (position_bias) | 0.10 | 序列位置偏差 | `0.5 × is_sink + 0.5 × is_recent`（首 token 和最近 token 获得 boost） |
| **L** (layer_significance) | 0.10 | 层级重要性 | `layer_id / (num_layers - 1)`（深层比浅层权重更高） |

**每个 HeatResult 包含完整的 5 分量明细**：
```json
{
  "block_id": 851,
  "heat_score": 0.9214,
  "tier": "hot",
  "components": {
    "attention_salience":  {"weight": 0.35, "raw": 1.000, "weighted": 0.350, "detail": "ema_access: 1.000"},
    "recency":            {"weight": 0.20, "raw": 1.000, "weighted": 0.200, "detail": "idle_steps: 0, decay: 1.000"},
    "sharing_degree":     {"weight": 0.25, "raw": 1.000, "weighted": 0.250, "detail": "ref_count: 3"},
    "position_bias":      {"weight": 0.10, "raw": 0.500, "weighted": 0.050, "detail": "sink: True, recent: False"},
    "layer_significance": {"weight": 0.10, "raw": 0.714, "weighted": 0.071, "detail": "layer: 5/8"}
  }
}
```

### 3. heat_policy.py — 自适应阈值

使用 **PID 控制器**动态调整热/温/冷分类阈值：

```
KV cache 压力 = 已分配 blocks / 总 blocks

压力 > 目标 (0.75)         → 提高 θ_hot / θ_warm（积极驱逐冷数据腾空间）
压力 < 目标 - 0.1           → 降低 θ_hot / θ_warm（保留更多热数据在 GPU）
```

阈值范围：θ_hot ∈ [0.40, 0.95]，θ_warm ∈ [0.15, θ_hot - 0.10]

### 4. simulator.py — 仿真事件生成器

**不依赖任何外部服务**，生成符合真实 LLM 解码行为的请求级事件流：

1. **请求生成**：泊松过程，约每 `mean_request_interval` 步生成一个请求
2. **序列长度**：高斯分布，均值 `mean_request_length`，标准差 30%
3. **Block 分配**：每个请求按 `seq_len / block_size` 分配 blocks，跨所有层
4. **前缀缓存模拟**：新请求的首 block 以 `prefix_hit_rate` 概率命中已有 block（共享）
5. **请求生命周期**：随机从 WAITING → RUNNING → FINISHED
6. **KV cache 压力**：实时计算 `allocated / total_blocks`

---

## 配置详解 (`config/default.toml`)

```toml
[weights]
alpha = 0.35     # attention_salience — 访问活跃度
beta = 0.20      # recency — 时间衰减
gamma = 0.25     # sharing_degree — 前缀缓存共享价值
delta = 0.10     # position_bias — 位置偏差
epsilon = 0.10   # layer_significance — 层级权重

# 五个权重之和必须 = 1.0

[policy]
target_pressure = 0.75       # 目标 GPU 显存占用率
theta_hot_default = 0.70     # H ≥ 0.70 为热数据
theta_warm_default = 0.30    # H ∈ [0.30, 0.70) 为温数据
# H < 0.30 为冷数据
```

**调参建议**：
- 如果前缀缓存在你的场景中很重要 → 提高 `gamma`
- 如果长序列泛化更重要 → 提高 `beta`（时间衰减更激进地驱逐旧数据）
- 如果 attention sink 现象明显 → 提高 `delta`
- 如果深层/浅层行为差异大 → 提高 `epsilon`

---

## CLI 参数参考

```
python -m kv_monitor simulate --help

  --blocks INT           总 KV cache block 数 (default: 4096)
  --requests INT         最大并发请求数 (default: 8)
  --layers INT           Transformer 层数 (default: 8)
  --steps INT            仿真步数 (default: 60)
  --block-size INT       每 block 的 token 数 (default: 16)
  --max-seq-len INT      最大序列长度 (default: 2048)
  --request-interval FLOAT  请求生成间隔步数 (default: 2.0)
  --request-length FLOAT   平均请求长度 (default: 200.0)
  --prefix-hit-rate FLOAT  前缀缓存命中率 (default: 0.3)
  --seed INT             随机种子 (default: 42)
  --format {json,table,csv}  输出格式 (default: table)
  --top-n INT            表格显示前 N 个 block (default: 20)
  --output PATH          输出文件路径
  --config PATH          TOML 配置文件路径
```

**重要**：确保 `blocks >= layers × ceil(request_length / block_size)`，否则无法调度任何请求。

---

## 输出解读

### 终端表格输出示例

```
Step 40  —  1729 blocks
Hot: 332  Warm: 1216  Cold: 181  Avg Heat: 0.525  Pressure: 20.09%  Theta: hot=0.70 warm=0.30

   block_id     H     tier    A (attn)    R (recency)   S (share)    P (pos)     L (layer)
   ────────  ──────  ────   ──────────   ────────────  ──────────   ─────────   ──────────
     851     0.9214  HOT    1.000→0.350   1.000→0.200   1.000→0.250  0.500→0.050  0.714→0.071
     737     0.8524  HOT    1.000→0.350   1.000→0.200   0.667→0.167  0.500→0.050  0.857→0.086
     ...
```

解读：
- **block_id 851**: 总分 0.921（> θ_hot=0.70 → HOT），A=0.350（活跃请求的 block），R=0.200（刚刚被访问），S=0.250（被 3 个请求共享，ref_count=3），Layer 5/8。这是共享前缀缓存的首 block，得分最高。
- **block_id 737**: S 分量较低（ref_count=2），但 Layer 7/8 的 L 分量更高。

---

## 与 vLLM 真实集成的路径（后续开发）

真实监控模式需要 vLLM 启动时开启 KV cache events：

```bash
# 1. 启动 vLLM 并开启 KV events PUB socket
vllm serve meta-llama/Llama-3.2-1B \
  --kv-cache-config '{"enable_kv_cache_events": true, "publisher": "zmq"}'

# 2. 启动 kv_monitor 守护进程
python -m kv_monitor monitor \
  --events-url tcp://localhost:5555 \
  --metrics-url http://localhost:8000/metrics \
  --format json --output live_heat.json
```

当前 `monitor` 命令为骨架（输出提示信息），完整实现需要：
1. `zmq_subscriber.py`：连接 vLLM 的 `ZmqEventPublisher` PUB socket，接收 `BlockStored`/`BlockRemoved` 事件
2. `metrics_collector.py`：轮询 vLLM 的 `/metrics` endpoint，获取 `num_requests_running`、`gpu_cache_usage_perc` 等指标
3. 上述两个模块输出的事件格式与 `simulator.py` 完全一致，`state_tracker.py` 和 `heat_calculator.py` 无需任何修改即可接入

---

## 项目统计

| 指标 | 数值 |
|---|---|
| 源文件 | 11 个 Python 模块 |
| 测试文件 | 4 个（含 conftest.py） |
| 测试用例 | 21 个 |
| 测试通过率 | 100% (21/21) |
| 配置文件 | 1 个 TOML + 1 个 pyproject.toml |
| 文档 | DESIGN.md + USAGE_GUIDE.md |
| 外部依赖 | msgspec, numpy, rich (可选), pyzmq (可选) |
