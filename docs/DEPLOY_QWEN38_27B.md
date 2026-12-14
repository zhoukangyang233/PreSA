# Deploying PreSA (Predictive Sparse Attention) on Qwen3.8-27B

This guide covers deploying **PreSA** (*Predict, Don't Wait*) sparse-attention decoding for **Qwen3.8-27B** on 4×H200 (`TP=4`) or 8×H200 (`DP=2 × TP=4`) with stock **SGLang 1.0.0** or **SGLang 0.5.17**, plus our archived standalone SGLang 1.0.0 dense-serving patches.

---

## 1. Hardware & Why `TP=4` Matches Qwen3.8-27B

Qwen3.8-27B is a 64-layer hybrid model (**48 Gated DeltaNet layers + 16 full-attention layers** at `L3, L7, ..., L63`, `H=5120`, 24 query heads, **4 KV heads**, `head_dim=256`).

- **Exact 1:1 KV-head sharding (`TP=4`):** Each GPU owns **1 KV head (6 query heads)** per full-attention layer with zero KV duplication. `TP=8` duplicates the KV cache 2× while doubling NVSwitch traffic; `TP=1/2` cuts aggregate HBM bandwidth 2–4× and limits high-concurrency long-context capacity.
- **KV-cache capacity:** Block-128 FP8 weights take ~7.4 GiB/GPU on 141 GiB H200 GPUs, leaving >100 GiB/GPU for dynamic KV and GDN states (**~5.28M KV tokens per `TP=4` replica** at `--mem-fraction-static 0.78 --mamba-full-memory-ratio 0.22`, or **>10.5M tokens** on `8×H200`).
- **Rank-local per-group indexing:** Because each rank owns 1 KV group, per-group indexer keys (`G=4, D=128`) require zero cross-rank communication and match the per-GPU HBM traffic of a shared-key (`G=1`) indexer.

---

## 2. SGLang Compatibility Matrix

| Component | Target SGLang Version | Status & Verification |
| --- | --- | --- |
| **Full Lookahead Hadamard-INT4 Sparse Decode (`sglang_qwen38_sparse.py`)** | SGLang `0.5.17` (+ runtime fastpath hooks) | **Verified on 4×H200 / 8×H200:** `11.40 ms` vs `27.50 ms` (`2.41×`) at `32×128K` (`k=4096`); 445v445 Terminal-Bench 2.1 (`72.13%` vs `70.79%`, `k=3072`, `-17.1%` 8-GPU energy) |
| **Zero-Fork Sparse Decode Plugin (`layer_boundary` + `sgl_fa3`)** | **Stock SGLang `1.0.0`** | **Verified on 4×H200 TP=4:** No SGLang fork and no `DecoderLayer.forward` patch (rebinds `FlashAttentionBackend` / model attention hooks at runtime). `32×128K`: `11.73 ms` (`8,574 tok/s`) vs `29.57 ms` tuned dense (`2.52×`; `30.86 ms` stock default; `2,338/2,338` dense-vs-dense parity); standalone deployment-guide check measured `12.036 ms`. CPU contract tests in `tests/test_sglang10_sparse_compat.py`. |
| **Archived Dense-Serving Patches (`#10`, `#13`, `#14`)** | **Stock SGLang `1.0.0`** | **Verified:** 10/10 CPU tests in `tests/test_sglang10_pr_patches.py` when `SGLANG10_SOURCE` + `SGLANG10_PYTHON` are configured (1 pass / 9 skipped without stock 1.0.0 source), plus 4×H200 TP=4 GPU A/B in [`docs/upstream_prs/v1_0_0/`](upstream_prs/v1_0_0/). |

---

## 3. Verified Production Configuration (`4×H200 TP=4`)

### Key Invariants

| Setting | Verified Value | Why |
| --- | --- | --- |
| Weights | Block-128 FP8 | Reported numbers used locally quantized Block-128 FP8 (`scripts/quantize_qwen38_block_fp8.py`, keeping MTP and small GDN params in BF16); the quickstart also accepts official `Qwen/Qwen3.8-27B-FP8` |
| Main KV Cache | `--kv-cache-dtype bf16` | FP8 KV degrades 16K/64K NIAH (`6/7/7` vs `10/9/7`) |
| GDN State | `--mamba-ssm-dtype float32` | BF16 GDN degrades NIAH (`7/8/6`) |
| Attention & Spec | FA3 (`--page-size 64`) + EAGLE on native MTP head (`q=4`) | Uses `--speculative-algorithm EAGLE` on Qwen3.8-27B's built-in MTP head (no external draft model). Note: in Terminal-Bench 2.1, the dense arm used FlashInfer, `mem=0.80`, `mamba=0.30`, `max_running=36`/replica, while sparse used FA3, `mem=0.78`, `mamba=0.22`, `max_running=48`/replica (see [`docs/BEST_RECIPE.md`](BEST_RECIPE.md)). |
| Sparse Geometry | `k=3072` (quality / TB2.1) or `k=4096` (archived 0.5.17 decode microbench), `sink=4`, `local=124`, `dense_above=0` | `q=4` verify reserves 4 sinks + 127 recent = 131 fixed slots + remaining learned top-`k` slots |
| Indexer Format | `L-4` (`shift=4`), `D=128`, `R=2`, **Hadamard-INT4** | `66 B/tok/layer/GPU` (`97.4 µs/layer`, `4.28×` vs our Triton FP8 reference), zero INT4 retraining |
| Overlap Schedule | `SYNC_MODE=s3_ar`, `SYNC_ONLY_SLICE=1`, `SYNC_SLICE_CTAS=400`, `SYNC_GREEN_AR_SMS=0` | 6 bounded slices overlapped in NVSwitch AR windows, zero race conditions |
| Prefill | **Dense FA3** (`PREFILL_K_OVERLAP=0`, no block-sparse prefill, no prefill CUDA graph) | Block-32 sparse prefill raises NLL by `+0.551` |

### Quickstart: OpenAI-Compatible Server (`scripts/serve_qwen38_sparse.py`)

First install stock SGLang 1.0.0 dependencies (Python ≥ 3.11, CUDA 13.0, Hopper SM90a / H200; see [`envs/requirements-sglang10.txt`](../envs/requirements-sglang10.txt)):

```bash
pip install -r envs/requirements-sglang10.txt
```

Then launch the server via [`scripts/serve_qwen38_sparse.py`](../scripts/serve_qwen38_sparse.py). `--sparse-ckpt` accepts either a local `.pt` file or a Hugging Face repo ID (`zky233/PreSA-Qwen3.8-27B`), verifies the canonical SHA-256 digest automatically, enables native MTP EAGLE (`q=4`) by default, and exports the exact `d128_s4` environment profile:

```bash
python3 scripts/serve_qwen38_sparse.py \
  --model-path Qwen/Qwen3.8-27B-FP8 \
  --sparse-ckpt zky233/PreSA-Qwen3.8-27B \
  --tp 4 \
  --port 30000
```

Pass `--dry-run` to inspect the resolved `sglang.launch_server` command and environment variables before starting, `--no-eagle` to disable speculative decoding, or `--dense` to launch dense FA3 FP8 serving under the same server flags and memory caps.

### Manual Environment Variables & Benchmark Runner

Set your local model directory and indexer checkpoint path:

```bash
export MODEL_PATH="/path/to/qwen3.8-27b-fp8-block128"
export INDEXER_CKPT="/path/to/l4_d128_polished_45M_64k.pt"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

Activate the verified `L-4` (`d128_s4`) Hadamard-INT4 sparse decode environment variables (identical to `SPARSE_ARCH_ENV["d128_s4"]` in [`scripts/_tb21_common.py`](../scripts/_tb21_common.py); see [`docs/BEST_RECIPE.md`](BEST_RECIPE.md) for the full 0.5.17 recipe):

```bash
# Core sparse indexer & Hadamard-INT4 SM90 kernel
export SGLANG_QWEN38_SPARSE_CKPT="$INDEXER_CKPT"
export SGLANG_QWEN38_SPARSE_K=3072
export SGLANG_SPARSE_SINK_TOKENS=4
export SGLANG_SPARSE_LOCAL_WINDOW=124
export SGLANG_SPARSE_DENSE_ABOVE_LEN=0
export SGLANG_SPARSE_PREDICTIVE_SHIFT=4
export SGLANG_SPARSE_IK_INT4_HAD=1
export SGLANG_SPARSE_IK_FP8=1
export SGLANG_SPARSE_W7_BALANCED=1
export SGLANG_SPARSE_NATIVE_FA3_GQA=1
export SGLANG_SPARSE_SR3_FAST_OUT=1
export SGLANG_SPARSE_C2F_TOPK=0
export SGLANG_SPARSE_D32_ACC_FP16=0
export SGLANG_SPARSE_WGMMA_V3=0
export SGLANG_SPARSE_FUSED_ADAPTER=0
export SGLANG_SPARSE_ADAPTER_FOLD_NORM=0
export SGLANG_SPARSE_SR3_PDL=0

# NVSwitch all-reduce overlap schedule (6 slices)
export SGLANG_SPARSE_SYNC_ONLY_SLICE=1
export SGLANG_SPARSE_SYNC_MODE="s3_ar"
export SGLANG_SPARSE_SYNC_SLICE_CTAS=400
export SGLANG_SPARSE_SYNC_GREEN_AR_SMS=0
export SGLANG_SPARSE_SYNC_JOIN_BEFORE_GEMM=0
export SGLANG_SPARSE_DEFER_K_SCATTER_TO_OPROJ_AR=1
export SGLANG_SPARSE_DOWN_PROJ_AR_OVERLAP=1
export SGLANG_SPARSE_PREFILL_K_OVERLAP=0
export SGLANG_SPARSE_MTP_SHARE_LAST_PAIR=1
export SGLANG_SPARSE_MTP_EXTEND_SHARE=1
export SGLANG_VERIFY_STAGE_BREADCRUMB=1
```

Or run a single 4×H200 replica through the Terminal-Bench runner (`--slot 0` uses GPUs 0–3; on an 8×H200 node, `DP=2` runs `--slot 0` and `--slot 1`):

```bash
python3 -u scripts/run_slot1_sglang_tb21_x2.py \
  --slot 0 \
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

The deployed checkpoint (`l4_d128_polished_45M_64k.pt`) is a lightweight frozen-backbone `L-4` lookahead indexer (`D=128`, `R=2`, `G=4`, mix-LSE, 50% RoPE, Q/K RMSNorm, Muon) trained on Longmino + SWE-smith + OpenThoughts3 (`44.9M` total tokens across the 16K and 64K stages; `96.45%` / `92.69%` / `81.77%` `Mass@3072` on SWE-smith at 16K/64K/128K).

- **Offline PoSE headroom (Suites F/G, no checkpoint released):** Adding PoSE + 40 steps (`10.3M` tokens) of 64K continued training lifts offline 128K `Mass@3072` from `82.01%` to **`83.85%`** (`+1.84 pp`, raw `0.83845`) pending online serving evaluation.
- **Training & data preparation:** See [`reproduce.sh`](../reproduce.sh), [`results/README.md`](../results/README.md), and [`scripts/train_track1a_v2_balancing.py`](../scripts/train_track1a_v2_balancing.py).
- **Zero-retrain INT4 deployment:** Hadamard rotation (`SGLANG_SPARSE_IK_INT4_HAD=1`) is applied purely at inference time on the FP32-stored checkpoint—no INT4 QAT is required.

---

## 5. Archived Standalone SGLang 1.0.0 Dense-Serving Patches

Three standalone dense-serving patches ported to **SGLang 1.0.0** are archived in [`docs/upstream_prs/v1_0_0/`](upstream_prs/v1_0_0/):

| Patch | What It Fixes | Verified 4×H200 TP=4 Gain |
| --- | --- | --- |
| [`pr10_tokenizer_no_cuda_init.patch`](upstream_prs/v1_0_0/pr10_tokenizer_no_cuda_init.patch) | Prevents eager CUDA init in frontend/tokenizer workers | GPU 0 VRAM: `618 → 0 MiB` (1w), `1,236–2,472 → 0 MiB` (4w) |
| [`pr13_eagle_decode_zero_growth.patch`](upstream_prs/v1_0_0/pr13_eagle_decode_zero_growth.patch) | Skips tensor alloc & H2D copy on 0-growth EAGLE decode steps (`33.0%` of steps) | `-0.393 ms` (`28.547 → 28.154 ms`), byte-identical (`max|Δlp|=0`) |
| [`pr14_fa3_draft_extend_replay_dedup.patch`](upstream_prs/v1_0_0/pr14_fa3_draft_extend_replay_dedup.patch) | Reuses captured FA3 `DRAFT_EXTEND_V2` replay metadata | `-0.106 ms` (`28.547 → 28.441 ms`), byte-identical (`max|Δlp|=0`) |

To run all 10 CPU checks (requires `SGLANG10_SOURCE` pointing to extracted stock SGLang 1.0.0 source and `SGLANG10_PYTHON` — see [`docs/upstream_prs/v1_0_0/README.md`](upstream_prs/v1_0_0/README.md)):

```bash
pytest tests/test_sglang10_pr_patches.py -v
```
