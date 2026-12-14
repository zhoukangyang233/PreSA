# Deploying PreSA (Predictive Sparse Attention) on Qwen3.8-27B

This guide covers deploying **Predict, Don't Wait** sparse-attention decoding for **Qwen3.8-27B** on 4×H200 (`TP=4`) or 8×H200 (`DP=2 × TP=4`) with SGLang, plus applying our standalone dense-serving PRs on **SGLang 1.0.0**.

---

## 1. Hardware & Why `TP=4` Matches Qwen3.8-27B

Qwen3.8-27B is a 64-layer hybrid model (**48 Gated DeltaNet layers + 16 full-attention layers** at `L3, L7, ..., L63`, `H=5120`, 24 query heads, **4 KV heads**, `head_dim=256`).

- **Exact 1:1 KV-head sharding (`TP=4`):** Each GPU owns **1 KV head (6 query heads)** per full-attention layer with zero KV duplication. `TP=8` would duplicate the KV cache 2× while doubling NVSwitch traffic; `TP=1/2` cuts aggregate HBM bandwidth 2–4× and limits high-concurrency long-context capacity.
- **KV-cache capacity:** Block-128 FP8 weights take only ~7.4 GiB/GPU on 141 GiB H200 GPUs, leaving >100 GiB/GPU for dynamic KV and GDN states (**~5.28M KV tokens per `TP=4` replica** at `--mem-fraction-static 0.78 --mamba-full-memory-ratio 0.22`, or **>10.5M tokens** on `8×H200`).
- **Rank-local per-group indexing:** Because each rank owns 1 KV group, per-group indexer keys (`G=4, D=128`) require zero cross-rank communication and match the per-GPU HBM traffic of a shared-key (`G=1`) indexer.

---

## 2. SGLang Compatibility Matrix

| Component | Target SGLang Version | Status & Verification |
| --- | --- | --- |
| **Full Lookahead Hadamard-INT4 Sparse Decode (`sglang_qwen38_sparse.py`)** | SGLang `0.5.17` / `0.5.23` (`HEAD=535afdd`) | **Production-verified:** `11.40 ms` vs `27.50 ms` (`2.41×`) at `32×128K` (`k=4096`); 445v445 Terminal-Bench 2.1 (`72.13%` vs `70.79%`, `k=3072`, `-17.1%` 8-GPU energy) |
| **Pure Sparse Decode Plugin (`layer_boundary` + `sgl_fa3`)** | **SGLang `1.0.0`** | **Verified (`6e12994`):** Zero monkey-patching of `DecoderLayer.forward`, `32×128K = 11.73 ms` vs `29.57 ms` dense (`2.52×`, `8,574 tok/s`, stock default `30.86 ms`), `2,338/2,338` zero-diff dense parity on 4×H200 TP=4 (`tests/test_sglang10_sparse_compat.py`) |
| **Standalone Dense-Serving PRs (`#10`, `#13`, `#14`)** | **SGLang `1.0.0`** | **Production-verified:** 10/10 CPU tests (`tests/test_sglang10_pr_patches.py`) + 4×H200 TP=4 GPU A/B (`docs/upstream_prs/v1_0_0/`) |

---

## 3. Verified Production Configuration (`4×H200 TP=4`)

### Key Invariants (Do Not Violate)

| Setting | Verified Value | Why |
| --- | --- | --- |
| Weights | Block-128 FP8 (`qwen3.8-27b-fp8-block128`) | ~7.45 GiB/rank, statistically lossless vs BF16 |
| Main KV Cache | `--kv-cache-dtype bf16` | FP8 KV degrades 16K/64K NIAH (`6/7/7` vs `10/9/7`) |
| GDN State | `--mamba-ssm-dtype float32` | BF16 GDN degrades NIAH (`7/8/6`) |
| Attention & Spec | FA3 (`--page-size 64`) + EAGLE-3 (`q=4`) | Shared identically by both dense and sparse baselines |
| Sparse Geometry | `k=3072`, `sink=4`, `local=124`, `dense_above=0` | `q=4` verify reserves 4 sinks + 127 recent = 131 fixed + 2,941 learned slots |
| Indexer Format | `L-4` (`shift=4`), `D=128`, `R=2`, **Hadamard-INT4** | `66 B/tok/layer/GPU` (`97.4 µs/layer`, `4.28×` vs FP8), zero retraining |
| Overlap Schedule | `SYNC_MODE=s3_ar`, `SYNC_SLICE_CTAS=400`, `SYNC_GREEN_AR_SMS=0` | 6 slices overlapped in NVSwitch AR windows, zero race conditions |
| Prefill | **Dense FA3** (no block-sparse prefill, no prefill CUDA graph) | Block-32 sparse prefill raises NLL by `+0.551` |

### Quickstart: OpenAI-Compatible Server (`scripts/serve_qwen38_sparse.py`)

For standard API serving on **stock SGLang `1.0.0`** (uses native `layer_boundary` + `sgl_fa3`, zero monkey-patching of `DecoderLayer.forward`) or **SGLang `0.5.17`/`0.5.23`**, use [`scripts/serve_qwen38_sparse.py`](../scripts/serve_qwen38_sparse.py). `--sparse-ckpt` accepts either a local `.pt` file or a Hugging Face repository ID:

```bash
python3 scripts/serve_qwen38_sparse.py \
  --model-path /path/to/Qwen3.8-27B-FP8-Block128 \
  --sparse-ckpt zky233/PreSA-Qwen3.8-27B \
  --tp 4 \
  --port 30000 \
  --enable-eagle3
```

Pass `--dry-run` to inspect the resolved `sglang.launch_server` command and environment variables before starting, or `--dense` to launch the exact matched dense FP8 baseline.

### Manual Environment Variables & Benchmark Runner

Set your local model directory and indexer checkpoint path:

```bash
export MODEL_PATH="/path/to/Qwen3.8-27B-FP8-Block128"
export INDEXER_CKPT="/path/to/l4_d128_polished_45M_64k.pt"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

Activate the verified `L-4` Hadamard-INT4 sparse decode plugin via environment variables (see [`docs/BEST_RECIPE.md`](BEST_RECIPE.md) and [`scripts/run_slot1_sglang_tb21_x2.py`](../scripts/run_slot1_sglang_tb21_x2.py) for the Terminal-Bench launcher wrapper):

```bash
# Core sparse indexer & Hadamard-INT4 SM90 kernel
export SGLANG_QWEN38_SPARSE_CKPT="$INDEXER_CKPT"
export SGLANG_QWEN38_SPARSE_ARCH="d128_s4"
export SGLANG_QWEN38_SPARSE_K=3072
export SGLANG_QWEN38_SPARSE_SINK=4
export SGLANG_QWEN38_SPARSE_LOCAL=124
export SGLANG_QWEN38_SPARSE_DENSE_ABOVE=0
export SGLANG_SPARSE_IK_INT4_HAD=1
export SGLANG_SPARSE_NATIVE_FA3_GQA=1
export SGLANG_SPARSE_SR3_FAST_OUT=1
export SGLANG_SPARSE_C2F_TOPK=0

# NVSwitch all-reduce overlap schedule (6 slices)
export SGLANG_SPARSE_SYNC_MODE="s3_ar"
export SGLANG_SPARSE_SYNC_SLICE_CTAS=400
export SGLANG_SPARSE_SYNC_GREEN_AR_SMS=0
export SGLANG_SPARSE_DEFER_K_SCATTER_TO_OPROJ_AR=1
export SGLANG_SPARSE_DOWN_PROJ_AR_OVERLAP=1
export SGLANG_SPARSE_PREFILL_K_OVERLAP=1
export SGLANG_SPARSE_MTP_SHARE_LAST_PAIR=1
export SGLANG_SPARSE_MTP_EXTEND_SHARE=1
```

Or run directly through the locked single-replica runner:

```bash
python3 -u scripts/run_slot1_sglang_tb21_x2.py \
  --slot 1 \
  --arm-name l4_d128_s4_int4_k3072_s4_l124 \
  --preset v2_clean_tb21 \
  --model-path "$MODEL_PATH" \
  --sparse-ckpt "$INDEXER_CKPT" \
  --sparse-arch d128_s4 \
  --sparse-k 3072 \
  --sparse-sink 4 \
  --sparse-local 124 \
  --sparse-dense-above-len 0 \
  --page-size 64
```

---

## 4. Indexer Checkpoint & Training Recipe

The deployed checkpoint (`l4_d128_polished_45M_64k.pt`) is a lightweight frozen-backbone `L-4` lookahead indexer (`D=128`, `R=2`, `G=4`, mix-LSE, 50% RoPE, Q/K RMSNorm, Muon) trained on Longmino + SWE-smith + OpenThoughts3 code and polished at 64K context (`96.45%` / `92.69%` / `81.77%` `Mass@3072` on SWE-smith at 16K/64K/128K).

- **Drop-in +1.83 pp upgrade recipe (Suites F/G):** Adding PoSE + 40 steps (10.3M tokens) of 64K continued training lifts 128K `Mass@3072` from `82.01%` to **`83.84%`** at zero inference overhead.
- **Training & data preparation:** See [`reproduce.sh`](../reproduce.sh), [`results/README.md`](../results/README.md), and [`scripts/train_track1a_v2_balancing.py`](../scripts/train_track1a_v2_balancing.py).
- **Zero-retrain INT4 deployment:** Hadamard rotation (`SGLANG_SPARSE_IK_INT4_HAD=1`) is applied purely at inference time on the BF16 checkpoint—no INT4 QAT is required.

---

## 5. Applying Standalone SGLang 1.0.0 Dense-Serving PRs

Even without sparse attention, three zero-dependency dense-serving patches are cleanly ported to **SGLang 1.0.0** in [`docs/upstream_prs/v1_0_0/`](upstream_prs/v1_0_0/):

| Patch | What It Fixes | Verified 4×H200 TP=4 Gain |
| --- | --- | --- |
| [`pr10_tokenizer_no_cuda_init.patch`](upstream_prs/v1_0_0/pr10_tokenizer_no_cuda_init.patch) | Prevents eager CUDA init in frontend/tokenizer workers | GPU 0 VRAM: `618 → 0 MiB` (1w), `1,236–2,472 → 0 MiB` (4w) |
| [`pr13_eagle_decode_zero_growth.patch`](upstream_prs/v1_0_0/pr13_eagle_decode_zero_growth.patch) | Skips tensor alloc & H2D copy on 0-growth EAGLE decode steps (`33.0%` of steps) | `-0.393 ms` (`28.547 → 28.154 ms`), byte-identical (`max|Δlp|=0`) |
| [`pr14_fa3_draft_extend_replay_dedup.patch`](upstream_prs/v1_0_0/pr14_fa3_draft_extend_replay_dedup.patch) | Reuses captured FA3 `DRAFT_EXTEND_V2` replay metadata | `-0.106 ms` (`28.547 → 28.441 ms`), byte-identical (`max|Δlp|=0`) |

Verify on CPU before applying:

```bash
pytest tests/test_sglang10_pr_patches.py -v
```
