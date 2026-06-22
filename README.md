# llm-infra-lab

A small, end-to-end LLM infrastructure project: **fine-tune a model with
distributed data/parameter sharding on Kubernetes, serve it with vLLM, and
benchmark the serving path under load.** Two halves of the production lifecycle
— training and inference — wired together with the orchestration and
measurement that sit between them.

This is a portfolio/learning project, not a framework. The goal is to show the
moving parts clearly enough to reason about: process groups and collectives,
sharding strategy, the GPU scheduling boundary in Kubernetes, tensor
parallelism for serving, and how throughput and tail latency actually move when
you turn the concurrency knob.

---

## What's here

```
training/   FSDP/DDP fine-tuning of a small causal LM, launched by torchrun
serving/    vLLM benchmark sweep (vllm bench serve) + plotting
docker/     train and serve images
k8s/        single-node Job, multi-node Kubeflow PyTorchJob, vLLM Deployment, PVC
scripts/    local run helpers + a GitHub publish helper
results/    where benchmark CSVs and plots land (you generate these)
```

## The architecture

```
        TRAIN                                    SERVE + BENCHMARK
  ┌──────────────────┐                      ┌──────────────────────────┐
  │ torchrun         │   checkpoint (PVC)   │ vLLM OpenAI server        │
  │  ├ rank0 → GPU0  │ ───────────────────► │  tensor-parallel across   │
  │  └ rank1 → GPU1  │                      │  GPUs                     │
  │ FSDP: shard      │                      └────────────┬─────────────┘
  │ params/grads/opt │                                   │
  │ NCCL all-gather  │                      ┌────────────▼─────────────┐
  │ + reduce-scatter │                      │ vllm bench serve          │
  └──────────────────┘                      │  sweep concurrency,       │
                                            │  record TTFT/TPOT/thpt    │
                                            └──────────────────────────┘
```

## Training: what it demonstrates

`training/train_fsdp.py` is a deliberately readable distributed training loop.
The interesting decisions, and why:

- **DDP vs FSDP, behind one flag.** DDP replicates the full model on every GPU
  and all-reduces gradients each step — simple but memory-bound by the largest
  model that fits on one device. FSDP (`FULL_SHARD`, the ZeRO-3 equivalent)
  shards parameters, gradients, *and* optimizer state across ranks and gathers
  each layer just-in-time, trading extra communication for the ability to train
  models far larger than a single GPU. The script supports both so the
  trade-off is concrete rather than theoretical.
- **Wrapping at the decoder-layer boundary.** FSDP's `transformer_auto_wrap_policy`
  shards per transformer block, which is the unit that balances communication
  granularity against gather overhead.
- **`torchrun` owns the topology.** The script never hard-codes ranks. It reads
  `RANK` / `LOCAL_RANK` / `WORLD_SIZE` from the environment, so the *same* code
  runs under `--standalone` on one node and under a c10d rendezvous across many
  nodes — which is exactly what the Kubeflow operator sets up.
- **Throughput accounting.** It logs tokens/sec per GPU and per cluster, because
  "is the second GPU actually helping?" is the first question you ask and the
  log should answer it directly.
- **Rank-aware checkpointing.** For FSDP it gathers the sharded state dict onto
  rank 0 with CPU offload before writing once, instead of every rank racing to
  write the same file.

## Serving + benchmark: what it demonstrates

`serving/benchmark.py` drives the modern `vllm bench serve` CLI across a grid of
concurrency levels and records the metrics that matter for an inference SLA:

- **Request throughput** and **output-token throughput** (the supply side).
- **TTFT** (time to first token) — what a user feels before anything appears.
- **TPOT / ITL** (time per output token / inter-token latency) — the streaming
  smoothness after the first token.

Concurrency is the axis worth sweeping because it exposes how **continuous
batching** behaves: a healthy engine keeps TTFT roughly flat while output
throughput climbs with load, right up until the GPU saturates and tail latency
turns the corner. `serving/plot_results.py` draws exactly that pair of curves,
and you can overlay multiple tensor-parallel sizes to see the throughput-vs-
latency trade of sharding the model across more GPUs.

---

## Running it

You need **GPUs**. There aren't any in CI, and the committed repo intentionally
ships no fake numbers — the point is to run it on real hardware and report what
you measure. Two affordable ways to get a multi-GPU box:

- Rent an on-demand 2×GPU instance (e.g. 2×A100/L40S/L4) by the hour on a GPU
  cloud, or
- Spin up a small GPU node pool on a managed Kubernetes cluster.

### Local (single node, no Kubernetes)

```bash
pip install -r requirements.txt

# train across 2 GPUs with FSDP
GPUS=2 STRATEGY=fsdp ./scripts/run_local_train.sh

# benchmark vLLM with tensor parallelism = 2
MODEL=Qwen/Qwen2.5-0.5B TP=2 ./scripts/run_local_bench.sh
```

### Kubernetes

```bash
# build & push images (edit YOUR_REGISTRY in the manifests + here)
docker build -f docker/train.Dockerfile -t YOUR_REGISTRY/llm-infra-lab-train:latest .
docker build -f docker/serve.Dockerfile -t YOUR_REGISTRY/llm-infra-lab-serve:latest .

kubectl apply -f k8s/pvc.yaml

# single-node multi-GPU training
kubectl apply -f k8s/train-job-singlenode.yaml
kubectl logs -f job/llm-train-singlenode

# OR multi-node training via the Kubeflow training-operator
kubectl apply -f k8s/train-pytorchjob.yaml

# serve, then port-forward and benchmark against it
kubectl apply -f k8s/vllm-deployment.yaml
kubectl port-forward svc/vllm-server 8000:8000 &
python serving/benchmark.py --model Qwen/Qwen2.5-0.5B --tensor-parallel 2 \
    --concurrencies 1 4 16 64 --out results/sweep_tp2.csv
python serving/plot_results.py --csv results/sweep_tp2.csv
```

---

## Results

> Fill this in after your run. This is the part that makes the project *real*
> rather than scaffolding — a reviewer wants your numbers and your reading of
> them, on hardware you name.

**Setup:** _e.g. 2×A100 40GB, Qwen2.5-0.5B, seq_len 1024, FSDP FULL_SHARD._

**Training throughput**

| strategy | GPUs | tok/s/GPU | tok/s/cluster | scaling efficiency |
|----------|------|-----------|---------------|--------------------|
| DDP      | 1    |           |               | 1.00× (baseline)   |
| DDP      | 2    |           |               |                    |
| FSDP     | 2    |           |               |                    |

**Serving sweep** (`results/throughput.png`, `results/ttft_p99.png`)

| concurrency | TP | output tok/s | p99 TTFT (ms) | mean TPOT (ms) |
|-------------|----|--------------|---------------|----------------|
| 1           | 2  |              |               |                |
| 16          | 2  |              |               |                |
| 64          | 2  |              |               |                |

**What I observed:** _2–4 sentences. Where did throughput plateau? Where did
p99 TTFT start climbing? Did TP=2 help or did communication overhead eat the
gain at this model size? That reading is the most valuable thing in this
README._

---

## Notes & honest limitations

- Defaults target a small model (Qwen2.5-0.5B) so the whole loop runs cheaply.
  At that size FSDP's sharding gains are modest and communication overhead is
  visible — which is itself a useful thing to measure and explain. The
  trade-off flips as the model grows; note that when you scale up.
- The "multi-node" path is wired for the Kubeflow training-operator but the
  cheapest credible demonstration is single-node, multi-GPU. Both are included.
- Image tags should be pinned to versions your cluster's drivers support before
  anything goes near production.
