#!/usr/bin/env python3
"""Generate synthetic long-context prompts from available local text or
built-in Lorem-style text, so the benchmark can run without HF network.

Usage:
    python benchmark/download_longbench.py            # try HF first, fallback
    python benchmark/gen_local_prompts.py             # synthetic only
    python benchmark/gen_local_prompts.py --count 100 --min-tokens 2000
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
_TASKS = ["narrativeqa", "qasper", "gov_report", "multifieldqa_en"]


# ── built-in content pool ──────────────────────────────────────────────

_POOL = [
    "The transformer architecture revolutionized natural language processing by introducing the self-attention mechanism. "
    "Unlike recurrent neural networks that process tokens sequentially, the transformer attends to all positions in the "
    "input sequence simultaneously. This parallelization enables training on much larger datasets. The key innovation is "
    "the scaled dot-product attention, computed as softmax(QK^T/√d_k)V, where Q, K, V are learned linear projections "
    "of the input embeddings. Multi-head attention allows the model to jointly attend to information from different "
    "representation subspaces at different positions. Positional encodings are added to the input embeddings to inject "
    "sequence order information since the attention mechanism itself is permutation-invariant. The architecture consists "
    "of an encoder stack and a decoder stack, each composed of multiple identical layers. Each layer contains a "
    "multi-head self-attention sublayer followed by a position-wise feed-forward network. Residual connections and "
    "layer normalization are applied around each sublayer. The feed-forward network consists of two linear transformations "
    "with a ReLU activation in between. The encoder processes the input sequence and produces contextual representations. "
    "The decoder generates the output sequence autoregressively, attending to both its own previous outputs and the "
    "encoder output. Masked self-attention in the decoder prevents positions from attending to future positions. "
    "The original transformer was designed for machine translation but was quickly adapted to many other tasks. "
    "BERT used only the encoder stack for bidirectional representation learning with a masked language modeling objective. "
    "GPT used only the decoder stack for autoregressive language modeling and zero-shot task transfer. "
    "Later models like T5 reframed all NLP tasks as text-to-text transformations. "
    "Scaling laws show that model performance improves predictably with increases in model size, dataset size, and compute. "
    "Large language models exhibit emergent abilities like in-context learning, chain-of-thought reasoning, and code generation. "
    "Efficient attention variants like sparse attention, linear attention, and flash attention reduce the quadratic complexity "
    "of standard self-attention, enabling processing of much longer sequences. "
    "The key-value cache mechanism stores computed key and value tensors during autoregressive decoding to avoid redundant computation. "
    "As sequence length grows, the KV cache becomes the dominant memory consumer, motivating research into cache compression, "
    "eviction policies, and offloading strategies. Prefix caching exploits the fact that many requests share common prefixes, "
    "allowing blocks of KV cache to be shared across requests and reducing memory pressure. "
    "PagedAttention applies virtual memory techniques to the KV cache, managing it in fixed-size blocks that can be "
    "allocated, shared, and evicted independently. This eliminates memory fragmentation and enables more efficient batching. "
    "Continuous batching dynamically adds and removes requests from the active batch as they complete or arrive, "
    "improving throughput compared to static batching. Speculative decoding uses a smaller draft model to propose "
    "multiple tokens that are then verified by the large model in parallel, reducing latency without quality loss. "
    "Quantization reduces model size by representing weights and activations with fewer bits, typically 4-bit or 8-bit, "
    "enabling deployment on resource-constrained hardware. Post-training quantization applies quantization to a trained model, "
    "while quantization-aware training incorporates quantization during the training process for better accuracy. "
    "Mixture of Experts (MoE) models activate only a subset of their parameters for each input, increasing model capacity "
    "without proportionally increasing compute cost. Each token is routed to the top-k most relevant experts, "
    "whose outputs are combined. Load balancing ensures experts are utilized evenly during training. "
    "Retrieval augmented generation (RAG) enhances language models by retrieving relevant documents from an external "
    "knowledge base before generating responses. This grounds the model in factual information and reduces hallucination. "
    "The documents are typically encoded into dense vectors and indexed for efficient similarity search. "
    "Long-context models extend the maximum sequence length from the typical 2K-4K tokens to 32K, 128K, or even 1M tokens. "
    "This is achieved through position interpolation, RoPE scaling, or modified attention patterns like ring attention. "
    "AI safety research focuses on alignment, interpretability, and robustness to ensure models behave as intended. "
    "Reinforcement learning from human feedback (RLHF) fine-tunes models using human preference judgments to align them with human values. "
    "Constitutional AI uses a set of principles to guide model behavior without requiring extensive human feedback. "
    "Knowledge distillation transfers knowledge from a large teacher model to a smaller student model, compressing capabilities. "
    "Data augmentation techniques like back-translation, synonym replacement, and paraphrasing increase training data diversity. "
    "Model evaluation benchmarks like MMLU, HumanEval, and GSM8K assess language understanding, code generation, and mathematical reasoning. "
    "Deployment optimization includes techniques like kernel fusion for combining element-wise operations, "
    "operation scheduling for minimizing data movement, and memory planning for reducing peak memory usage. "
    "The attention mechanism computes relevance scores between all pairs of input tokens, producing a context-aware "
    "representation where each token is influenced by every other token. This global context modeling is essential for "
    "understanding long-range dependencies in text. However, the quadratic memory cost of storing the full attention "
    "matrix makes it impractical for very long sequences without specialized optimizations. "
    "The software development lifecycle includes requirements analysis, system design, implementation, testing, "
    "deployment, and maintenance. Agile methodologies emphasize iterative development, continuous feedback, and "
    "adaptability to changing requirements. Version control systems like Git track changes to source code and "
    "enable collaboration among developers. Continuous integration and continuous deployment (CI/CD) pipelines "
    "automate the build, test, and release process, reducing manual errors and accelerating delivery cycles. "
    "Cloud computing provides on-demand access to computing resources including servers, storage, databases, "
    "and networking. Infrastructure as a Service (IaaS) offers virtual machines and storage, Platform as a Service "
    "(PaaS) provides managed application platforms, and Software as a Service (SaaS) delivers ready-to-use applications. "
    "Containerization technologies like Docker package applications with their dependencies for consistent deployment "
    "across environments. Orchestration platforms like Kubernetes manage containerized applications at scale, "
    "handling scheduling, scaling, and fault recovery automatically. "
    "Database management systems organize data for efficient storage and retrieval. Relational databases use SQL and "
    "enforce schema constraints, while NoSQL databases offer flexible schemas for unstructured data. "
    "Distributed systems coordinate multiple computers to work together as a single system. Consensus algorithms "
    "like Paxos and Raft ensure agreement on shared state despite failures. The CAP theorem states that a distributed "
    "system can simultaneously provide only two of consistency, availability, and partition tolerance. "
    "Machine learning pipelines include data collection, preprocessing, feature engineering, model selection, "
    "hyperparameter tuning, training, evaluation, and deployment. Cross-validation estimates model performance "
    "by partitioning data into training and validation sets. Ensemble methods combine multiple models to improve "
    "predictions through techniques like bagging, boosting, and stacking. "
    "Deep learning uses neural networks with many layers to learn hierarchical representations. Convolutional "
    "neural networks excel at processing grid-like data such as images. Recurrent neural networks process sequences "
    "by maintaining hidden states that capture temporal dependencies. "
    "Operating systems manage hardware resources and provide common services for application programs. Process "
    "scheduling allocates CPU time among competing processes. Virtual memory allows processes to use more memory "
    "than physically available by swapping pages between RAM and disk. "
    "Compilers translate source code written in high-level languages into machine code executable by processors. "
    "The compilation process includes lexical analysis, parsing, semantic analysis, optimization, and code generation. "
    "Just-in-time compilation combines interpretation with native code generation for improved runtime performance. "
]


def _generate_long_prompt(min_tokens: int = 2000) -> str:
    import random
    rng = random.Random()
    pieces = []
    token_est = 0
    pool = _POOL.copy()
    rng.shuffle(pool)
    # avg ~1.3 tokens/word estimate
    while token_est < min_tokens:
        piece = pool[token_est % len(pool)]
        pieces.append(piece)
        token_est += len(piece.split())
    return "".join(pieces)


def generate(task: str, count: int, min_tokens: int) -> list[dict]:
    prompts = []
    for i in range(count):
        # vary token target to get diverse lengths
        tgt = min_tokens + (i % 5) * (min_tokens // 4)
        text = _generate_long_prompt(tgt)
        prompts.append({
            "task": task,
            "idx": i,
            "prompt": text,
            "answers": [],
        })
    return prompts


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic long prompts for benchmark")
    parser.add_argument("--count", type=int, default=100, help="Total prompts across all tasks")
    parser.add_argument("--min-tokens", type=int, default=500, help="Minimum tokens per prompt")
    parser.add_argument("--tasks", nargs="*", default=_TASKS)
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    per_task = max(1, args.count // len(args.tasks))

    for task in args.tasks:
        prompts = generate(task, per_task, args.min_tokens)
        out = DATA_DIR / f"{task}.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(prompts, f, ensure_ascii=False, indent=2)
        print(f"{task}: {len(prompts)} prompts -> {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
