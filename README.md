# PreSA — *Predict, Don't Wait*: Co-Scheduling Sparse-Attention Token Selection in Long-Context Agent Serving

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Hugging Face Checkpoint](https://img.shields.io/badge/HuggingFace-zky233%2FPreSA--Qwen3.8--27B-yellow.svg)](https://huggingface.co/zky233/PreSA-Qwen3.8-27B)
[![SGLang 1.0.0 Plugin](https://img.shields.io/badge/SGLang-1.0.0%20Zero--Fork%20Plugin-green.svg)](docs/DEPLOY_QWEN38_27B.md)

**PreSA** (*Predictive Sparse Attention*) speeds up long-context decoding on frozen hybrid attention models (**Qwen3.8-27B**) by predicting sparse token selection four layers ahead, compressing indexer keys on-the-fly to **Hadamard-INT4** (`66 B/token/layer/GPU`, zero retraining), and co-scheduling bounded scoring slices inside tensor-parallel NVSwitch all-reduce windows within a single CUDA graph.

1. **Cross-layer prediction (`L-4`):** Full-attention layer $L$'s sparse query is predicted from the hidden state $h_{L-4}$ entering the previous full-attention layer, opening a 4-layer scheduling window while keeping all backbone weights frozen (`126.5M` indexer params = `0.47%` of 27B, `~45M` polish tokens).
2. **Contention-aware co-scheduling:** Scoring runs on a side CUDA stream in bounded slices paced at existing all-reduce boundaries across layers $L{-}4 \dots L{-}1$; Hopper cluster top-$k$ finishes just before layer $L$ hands exact indices to unmodified FlashAttention-3.
3. **Zero-retrain Hadamard-INT4 indexer keys:** Keys are rotated with a Walsh-Hadamard transform and stored as symmetric per-token INT4 (`64 B` payload + `2 B` FP16 scale), speeding up scoring **4.28×** (`97.4 µs/layer` vs `417.2 µs/layer` FP8 Triton, 0B register spill) without INT4 retraining.

![Where token selection runs: DSA (a) vs PreSA (b)](docs/figures/method_overview.png)

---

## Headline Results (`Qwen3.8-27B` FP8, NVIDIA H200, SGLang + EAGLE-3)

### 1. Single-Replica Decode Speed (`4×H200`, `TP=4`)

| Workload / Regime | FP8 Dense | PreSA (Ours) | Speedup |
| --- | ---: | ---: | ---: |
| `32 × 64K` (hardened SGLang 0.5.17, `k=4096`) | 18.04 ms (5,608 tok/s) | **10.40 ms (9,951 tok/s)** | **1.73×** latency / **1.77×** tok/s |
| `64 × 64K` (hardened SGLang 0.5.17, `k=4096`) | 31.53 ms (6,477 tok/s) | **15.35 ms (13,153 tok/s)** | **2.05×** latency / **2.03×** tok/s |
| `32 × 128K` (hardened SGLang 0.5.17, `k=4096`) | 27.50 ms (3,457 tok/s) | **11.40 ms (8,904 tok/s)** | **2.41×** latency / **2.58×** tok/s |
| `32 × 128K` (**stock SGLang 1.0.0 plugin**, zero monkey-patching) | 29.57 ms (30.86 ms default) | **11.73 ms (8,574 tok/s)** | **2.52×** (`2,338/2,338` zero-diff dense parity) |
| Hopper SM90a Hadamard-INT4 scorer microbenchmark | 417.2 µs/layer (FP8 Triton) | **97.4 µs/layer** | **4.28×** (`66 B/token/layer/GPU`, 0B spill) |

### 2. Long-Context Quality & Coding Agents (`k=3072`)

| Benchmark | FP8 Dense | PreSA (Ours) | Difference |
| --- | ---: | ---: | ---: |
| **900 paired 32K–128K retrieval/aggregation prompts** (`q=4`) | Dense baseline | **PreSA** | **`+0.78 pp`** (statistically indistinguishable) |
| **150 paired 192K (`196,608`-token) retrieval prompts** (`multivalue`, `vt`, `cwe`) | Dense baseline | **PreSA (`1.6%` ctx)** | **`0.0 pp`** (95% CI `[-4.67, +4.67] pp`) |
| **Terminal-Bench 2.1 Avg@5** (`8×H200`, `DP=2 × TP=4`, `89 × 5 = 445/arm`) | 70.79% (315/445) | **72.13% (321/445)** | **`+1.35 pp`** (95% CI `[-2.47, +5.17] pp`) |
| **Terminal-Bench 2.1 All@5** (solved in all 5 trials) | 38 / 89 | **45 / 89** | **`+7 tasks`** |
| **Terminal-Bench 2.1 median task wall time** | 1.00× | **1.51× faster** (`74/89` faster) | Mean LLM call `36.60 s → 16.67 s` (**2.20×**) |
| **Terminal-Bench 2.1 timeouts & 8-GPU energy** | 66 timeouts / 8.75 kWh | **50 timeouts / 7.25 kWh** | **`-24.2%` timeouts / `-17.1%` energy** *(partially reflects wider sparse admission cap)* |

![Decode step latency and Terminal-Bench progress](docs/figures/results_overview.png)

---

## Quick Start 1: Serve Pre-Trained PreSA on Stock SGLang 1.0.0 (No Retraining)

The deployed PreSA indexer checkpoint (`l4_d128_polished_45M_64k.pt`, 506 MB, `126.5M` params) is hosted on Hugging Face at **[`zky233/PreSA-Qwen3.8-27B`](https://huggingface.co/zky233/PreSA-Qwen3.8-27B)**.

```bash
git clone https://github.com/zhoukangyang233/PreSA && cd PreSA

python3 scripts/serve_qwen38_sparse.py \
  --model-path Qwen/Qwen3.8-27B-FP8 \
  --sparse-ckpt zky233/PreSA-Qwen3.8-27B \
  --tp 4 --port 30000
```

`scripts/serve_qwen38_sparse.py` downloads `l4_d128_polished_45M_64k.pt`, verifies its SHA-256 (`0dc5198fb98ac64ba2aacb8bbd0b479ab90b6a26ab7f608e54a5ef7d18288359`), and launches an OpenAI-compatible SGLang 1.0.0 server via the native `layer_boundary` + `sgl_fa3` plugin interface — **no SGLang fork and no monkey-patching of `DecoderLayer.forward`**. See [`docs/DEPLOY_QWEN38_27B.md`](docs/DEPLOY_QWEN38_27B.md) for full tuning invariants.

---

## Quick Start 2: Rebuild Every Archived Table and Figure (No GPU, ~10 seconds)

```bash
git clone https://github.com/zhoukangyang233/PreSA && cd PreSA
pip install matplotlib        # optional, only for the figures
./reproduce.sh                # same as: python3 reproduce/make_tables.py
```

This reads the raw result files in [`results/`](results/), recomputes the archived report tables (bootstrap confidence intervals included), writes `outputs/tables.md` and `outputs/figure*.png`, and verifies every archived figure/table entry:

```
## Check against the report: 392/392 numbers match
```

---

## Reproducing the GPU Experiments

Everything goes through one script, [`reproduce.sh`](reproduce.sh). The GPU stages keep models, data, and checkpoints under `$PDW` (default `/tmp/pdw`):

| Stage | Command | Hardware | What it produces |
| --- | --- | --- | --- |
| Tables & figures | `./reproduce.sh` | CPU only | `outputs/tables.md`, `outputs/figure*.png`, report parity check |
| Setup & FP8 quant | `./reproduce.sh setup` | 1 GPU | Downloads `Qwen/Qwen3.8-27B` and builds Block-128 FP8 weights |
| Training corpus | `./reproduce.sh data` | CPU | Longmino + SWE-smith + OpenThoughts3 packed 16K/64K corpus |
| Indexer training | `./reproduce.sh train` | 8 GPUs | Trains the deployed indexer from scratch (optional — download pre-trained from [`zky233/PreSA-Qwen3.8-27B`](https://huggingface.co/zky233/PreSA-Qwen3.8-27B) to skip) |
| Indexer ablations | `./reproduce.sh ablations` | 8 GPUs | Controlled ablations & quantization Pareto audit (Suites A, D, E, F, G) |
| Scorer microbench | `./reproduce.sh scorer` | 1 H200 | Hadamard-INT4 vs FP8 scoring latency per layer (`97.4` vs `417.2 µs`) |
| Decode speed | `./reproduce.sh decode` | 4 H200 | Decode-cycle latency & Nsight breakdowns at `32×64K`, `64×64K`, `32×128K` |
| Terminal-Bench 2.1 | `./reproduce.sh tbench` | 8 H200 | Terminal-Bench 2.1 paired evaluation (5 trials/task per arm) |

**Software.** Serving: Python 3.12, CUDA 13.0, stock **SGLang 1.0.0** (native `layer_boundary` + `sgl_fa3` plugin via [`scripts/serve_qwen38_sparse.py`](scripts/serve_qwen38_sparse.py)) or stock **SGLang 0.5.17** ([`envs/requirements-serving.txt`](envs/requirements-serving.txt), injected cleanly via [`sparseattn/decode/_sitecustomize_boot.py`](sparseattn/decode/_sitecustomize_boot.py)). Training: PyTorch 2.13 + Triton ([`envs/requirements-training.txt`](envs/requirements-training.txt)). Hopper SM90a kernels JIT-compile on first use with `nvcc`.

The full serving settings for both arms are documented in [`docs/BEST_RECIPE.md`](docs/BEST_RECIPE.md) and [`docs/DEPLOY_QWEN38_27B.md`](docs/DEPLOY_QWEN38_27B.md).

---

## Where Each Part of PreSA Lives

| Component | Code |
| --- | --- |
| Standalone SGLang 1.0.0 launcher + HF checkpoint downloader | [`scripts/serve_qwen38_sparse.py`](scripts/serve_qwen38_sparse.py), [`tests/test_serve_qwen38_sparse.py`](tests/test_serve_qwen38_sparse.py) |
| Indexer (per-group keys, $R$ query sub-heads, mix-LSE, partial RoPE, input shift) | [`sparseattn/research/indexer_v2.py`](sparseattn/research/indexer_v2.py) (`IndexerV2Config`, `CleanGroupIndexer`) |
| Teacher (SVD) initialization from frozen backbone Q/K | [`sparseattn/research/multi_student_trainer.py`](sparseattn/research/multi_student_trainer.py) (`init_teacher_exact_svd`) |
| 4-layer lookahead training & ablation suites | [`scripts/train_track1_r8_and_l4.py`](scripts/train_track1_r8_and_l4.py), [`scripts/train_track1a_v2_balancing.py`](scripts/train_track1a_v2_balancing.py) |
| SGLang integration (stock 1.0.0 `layer_boundary` + `sgl_fa3`, 0.5.17 overlap schedule) | [`sparseattn/decode/sglang_qwen38_sparse.py`](sparseattn/decode/sglang_qwen38_sparse.py), [`tests/test_sglang10_sparse_compat.py`](tests/test_sglang10_sparse_compat.py) |
| Hadamard-INT4 keys: fused rotate + quantize + scatter, SM90a INT4 scorer | [`sparseattn/decode/hopper_d128_int4_cuda.py`](sparseattn/decode/hopper_d128_int4_cuda.py) |
| Top-$k$ over scored positions (Hopper thread-block clusters) | [`sparseattn/decode/fast_selector.py`](sparseattn/decode/fast_selector.py), [`sparseattn/decode/fast_paged_topk.cu`](sparseattn/decode/fast_paged_topk.cu) |
| Sparse attention over selected positions (unmodified FlashAttention-3) | [`sparseattn/decode/_native_fa3_gqa.py`](sparseattn/decode/_native_fa3_gqa.py) |
| Shared dense/sparse serving baseline optimizations (0.5.17) | [`sparseattn/decode/sglang_qwen38_fastpath.py`](sparseattn/decode/sglang_qwen38_fastpath.py), [`sparseattn/decode/sglang_scheduler_patches.py`](sparseattn/decode/sglang_scheduler_patches.py) |
| Archived standalone SGLang 1.0.0 dense patches (Appendix reference) | [`docs/upstream_prs/v1_0_0/`](docs/upstream_prs/v1_0_0/), [`tests/test_sglang10_pr_patches.py`](tests/test_sglang10_pr_patches.py) |

---

## Notes on Archived Result Files

[`results/README.md`](results/README.md) maps archived tables and figures to their raw files:

- **Terminal-Bench, sparse arm.** Full per-task summaries were archived for the dense arm only; sparse-arm counts and 8-GPU node energy readings are transcribed from the run report into [`results/terminal_bench/final_5x/sparse_d128_s4_reported.json`](results/terminal_bench/final_5x/sparse_d128_s4_reported.json), and `make_tables.py` notes this explicitly.
- **Decode benchmark `k`.** The archived 0.5.17 sparse decode runs set `SGLANG_SPARSE_K=3072` (unread by that runtime), so they ran at default `k=4096` (as stated in the paper). `run_decode_bench.py` matches that default; pass `--sparse-k 3072` to match Terminal-Bench.
- **Decode-benchmark prompts.** Captured Terminal-Bench agent sessions are not public, so `run_decode_bench.py` falls back to public SWE-smith trajectories (override with `PDW_DECODE_CORPUS`).
- **Indexer training.** Ablation suites run directly as coded; `./reproduce.sh train` recreates the 4-stage schedule of the deployed checkpoint, or download the exact deployed checkpoint directly from [`zky233/PreSA-Qwen3.8-27B`](https://huggingface.co/zky233/PreSA-Qwen3.8-27B).

---

## Team & Contributors

PreSA was developed as a course project for [MIT 6.5940 (TinyML and Efficient AI Computing, Fall 2026)](https://efficientml.ai/courses/2026-fall-65940) by:

| Contributor | Role & Contributions |
| --- | --- |
| **Kangyang Zhou** ([`@zhoukangyang233`](https://github.com/zhoukangyang233), `zky233@mit.edu`) | Architected, built, and evaluated the PreSA sparse decoding system and hardened FP8 serving baseline on Qwen3.8-27B: indexer training and controlled ablations, contention-aware lookahead co-scheduling, Hopper SM90a Hadamard-INT4 / cluster top-$k$ / GDN kernels, SGLang 0.5.17 and SGLang 1.0.0 sparse integration, decode speed & Terminal-Bench 2.1 experiments, Qwen3-4B 128K extrapolation & `long_gen_cot v2` forensics; poster and report writing. |
| **Honjar Xing** ([`@Honeybee1023`](https://github.com/Honeybee1023), `honjar@mit.edu`) | Baseline implementations (Quest, RetrievalAttention) and oracle top-$k$ evaluation establishing the sparse selection accuracy reference; early indexer design and training (candidate-stage architectures, coverage-based training); initial open-source release packaging and offline reproduction harness (`reproduce.sh` / `make_tables.py`); poster and report writing. |
| **Jiangqi Dai** (`jqdai@mit.edu`) | Oracle top-$k$ and DSA baseline studies on Qwen3-4B; evaluation pipeline. |
| **Grace Yuan** (`yuangc@mit.edu`) | Quest baseline and evaluation; content-cluster indexer on Qwen3.5-4B; poster and report writing. |
| **Jacqueline Wang** (`wangyj05@mit.edu`) | Evaluation pipeline extensions (MRCR, OOLONG, LongBench Pro, custom indexer integration); dense and oracle top-$k$ analyses on Qwen3-4B; poster and report writing. |

---

## Citation

```bibtex
@misc{zhou2026presa,
  title        = {Predict, Don't Wait: Co-Scheduling Sparse-Attention Token Selection in Long-Context Agent Serving},
  author       = {Zhou, Kangyang and Xing, Honjar and Dai, Jiangqi and Yuan, Grace and Wang, Jacqueline},
  howpublished = {MIT 6.5940 Course Project Report},
  year         = {2026},
  url          = {https://github.com/zhoukangyang233/PreSA}
}
```

## License

Apache License 2.0 (see [LICENSE](LICENSE)). The decode plugin integrates with SGLang (Apache 2.0).
