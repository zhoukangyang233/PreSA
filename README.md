# PreSA — *Predict, Don't Wait*: Co-Scheduling Sparse-Attention Token Selection in Long-Context Agent Serving

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Report (PDF)](https://img.shields.io/badge/Report-PDF-red.svg)](docs/PreSA_report.pdf)
[![Hugging Face Checkpoint](https://img.shields.io/badge/HuggingFace-zky233%2FPreSA--Qwen3.8--27B-yellow.svg)](https://huggingface.co/zky233/PreSA-Qwen3.8-27B)
[![SGLang 1.0.0 Plugin](https://img.shields.io/badge/SGLang-1.0.0%20Zero--Fork%20Plugin-green.svg)](docs/DEPLOY_QWEN38_27B.md)

**PreSA** (*Predictive Sparse Attention*) speeds up long-context decoding on frozen hybrid attention models (**Qwen3.8-27B**) by predicting sparse token selection four layers ahead, compressing indexer keys on-the-fly to **Hadamard-INT4** (`66 B/token/layer/GPU`, zero INT4 retraining), and co-scheduling bounded scoring slices inside tensor-parallel NVSwitch all-reduce windows within a single CUDA graph.

![PreSA 2.52× decode speedup on Qwen3.8-27B FP8 (32×128K, 4×H200)](docs/figures/presa_demo.gif)

1. **Cross-layer prediction (`L-4`):** Full-attention layer $L$'s sparse query is predicted from the hidden state $h_{L-4}$ entering the previous full-attention layer, opening a 4-layer scheduling window while keeping all backbone weights frozen (`126.5M` indexer params = `0.47%` of 27B; `44.9M` total tokens across the 16K and 64K training stages).
2. **Contention-aware co-scheduling:** Scoring runs on a side CUDA stream in bounded slices paced at existing all-reduce boundaries across layers $L{-}4 \dots L{-}1$; Hopper cluster top-$k$ finishes just before layer $L$ hands exact indices to unmodified FlashAttention-3.
3. **Zero-retrain Hadamard-INT4 indexer keys:** Keys are rotated with a Walsh-Hadamard transform and stored as symmetric per-token INT4 (`64 B` payload + `2 B` FP16 scale), speeding up scoring **4.28×** (`97.4 µs/layer` vs `417.2 µs/layer` against our Triton FP8 reference: `2.00×` smaller payload × `2.14×` SM90a kernel efficiency, 0B register spill) without INT4 retraining.

![Where token selection runs: DSA (a) vs PreSA (b)](docs/figures/method_overview.png)

---

## Headline Results (`Qwen3.8-27B` FP8, NVIDIA H200, SGLang + EAGLE on native MTP head)

### 1. Single-Replica Decode Speed (`4×H200`, `TP=4`)

| Workload / Regime | FP8 Dense | PreSA (Ours) | Speedup |
| --- | ---: | ---: | ---: |
| `32 × 64K` (hardened SGLang 0.5.17, `k=4096`) | 18.04 ms (5,608 tok/s) | **10.40 ms (9,951 tok/s)** | **1.73×** latency / **1.77×** tok/s |
| `64 × 64K` (hardened SGLang 0.5.17, `k=4096`) | 31.53 ms (6,477 tok/s) | **15.35 ms (13,153 tok/s)** | **2.05×** latency / **2.03×** tok/s |
| `32 × 128K` (hardened SGLang 0.5.17, `k=4096`) | 27.50 ms (3,457 tok/s) | **11.40 ms (8,904 tok/s)** | **2.41×** latency / **2.58×** tok/s |
| `32 × 128K` (**stock SGLang 1.0.0 zero-fork plugin**) | 29.57 ms tuned (30.86 ms default) | **11.73 ms (8,574 tok/s)** | **2.52×** *(29.57 ms adds 5 native config fixes; 2,338/2,338 dense-vs-dense parity; standalone deploy check: 12.036 ms)* |
| Hopper SM90a Hadamard-INT4 scorer microbenchmark | 417.2 µs/layer (our Triton FP8 ref) | **97.4 µs/layer** | **4.28×** (`2.00×` payload × `2.14×` kernel; `66 B/tok/layer/GPU`, 0B spill) |

### 2. Long-Context Quality & Coding Agents (`k=3072`)

| Benchmark | FP8 Dense | PreSA (Ours) | Difference |
| --- | ---: | ---: | ---: |
| **900 paired 32K–128K retrieval/aggregation prompts** (`q=4`) | 92.3% (831/900) | **93.1% (838/900)** | **`+0.78 pp`** (95% CI `[-0.33, +1.89] pp`) |
| **150 paired 192K (`196,608`-token) retrieval prompts** (`multivalue`, `vt`, `cwe`) | Dense baseline | **PreSA (`1.6%` ctx)** | **`0.0 pp`** corrected (95% CI `[-4.67, +4.67] pp`; raw `+0.67 pp`) |
| **Terminal-Bench 2.1 Avg@5** (`8×H200`, `DP=2 × TP=4`, `89 × 5 = 445/arm`) | 70.79% (315/445) | **72.13% (321/445)** | **`+1.35 pp`** (95% CI `[-2.47, +5.17] pp`) |
| **Terminal-Bench 2.1 All@5** (solved in all 5 trials) | 38 / 89 | **45 / 89** | **`+7 tasks`** |
| **Terminal-Bench 2.1 median task wall time** | 1.00× | **1.51× faster** (`74/89` faster) | Mean LLM call `36.60 s → 16.67 s` (**2.20×**); *sparse also ran wider admission cap (`48×2` vs `36×2`) & FA3 vs FlashInfer* |
| **Terminal-Bench 2.1 timeouts & 8-GPU energy** | 66 timeouts / 8.75 kWh | **50 timeouts / 7.25 kWh** | **`-24.2%` timeouts / `-17.1%` energy** *(partially reflects wider sparse admission cap)* |

![Decode step latency and Terminal-Bench progress](docs/figures/results_overview.png)

### 3. Real Terminal-Bench 2.1 Replays (100% Recorded Harbor Trial Timestamps)

Full 89-task × 5-trial (`445 vs 445`) live replay on `8×H200` (`DP=2 × TP=4`; `321/445 = 72.13%` vs `315/445 = 70.79%`, `All@5 45/89` vs `38/89`, `-24.2%` timeouts, `-17.1%` 8-GPU energy; sparse arm also ran a wider admission cap `48×2` vs `36×2`):

![Terminal-Bench 2.1 445-vs-445 Real Trial Replay](docs/figures/tb21_replay.gif)

Illustrative 5-trial single-task replay on `distribution-search` (`5/5 PASS` on both arms; PreSA emits **+20% more output tokens** on average — `40.6K` vs `33.9K` — at **2.24×** higher effective output speed `107.2` vs `47.9 tok/s`; across all 89 tasks / 445 trials, PreSA achieves **1.51×** median paired task speedup [`74/89` faster] and **2.20×** faster mean LLM call latency `36.60 s → 16.67 s`):

![Single-Task Real Replay: distribution-search](docs/figures/tb21_single_task.gif)

---

## Quick Start 1: Serve Pre-Trained PreSA on Stock SGLang 1.0.0 (No Retraining)

The deployed PreSA indexer checkpoint (`l4_d128_polished_45M_64k.pt`, 506 MB, `126.5M` params) is hosted on Hugging Face at **[`zky233/PreSA-Qwen3.8-27B`](https://huggingface.co/zky233/PreSA-Qwen3.8-27B)**.

First install stock SGLang 1.0.0 dependencies on a 4×H200 (Hopper SM90a, CUDA 13.0, Python ≥ 3.11; see [`envs/requirements-sglang10.txt`](envs/requirements-sglang10.txt)), then launch an OpenAI-compatible server with **no SGLang fork and no `DecoderLayer.forward` patch** (runtime hooks into `FlashAttentionBackend` and model attention boundaries):

```bash
git clone https://github.com/zhoukangyang233/PreSA && cd PreSA
pip install -r envs/requirements-sglang10.txt

python3 scripts/serve_qwen38_sparse.py \
  --model-path Qwen/Qwen3.8-27B-FP8 \
  --sparse-ckpt zky233/PreSA-Qwen3.8-27B \
  --tp 4 --port 30000
```

`scripts/serve_qwen38_sparse.py` downloads `l4_d128_polished_45M_64k.pt`, verifies its canonical SHA-256 digest (`0dc5198fb98ac64ba2aacb8bbd0b479ab90b6a26ab7f608e54a5ef7d18288359`) automatically, enables SGLang EAGLE speculative decoding (`q=4`) on Qwen3.8-27B's native MTP head, and exports the canonical `d128_s4` (`L-4`, Hadamard-INT4, `s3_ar`) environment. Pass `--dry-run` to inspect the resolved launch command and environment without GPUs, or `--dense` for dense FA3 serving. *(Note: reported benchmark numbers used locally quantized Block-128 FP8 via `scripts/quantize_qwen38_block_fp8.py`, which keeps MTP and small GDN parameters in BF16; official `Qwen/Qwen3.8-27B-FP8` also works directly.)* Full serving options are documented in [`docs/DEPLOY_QWEN38_27B.md`](docs/DEPLOY_QWEN38_27B.md) and [`docs/BEST_RECIPE.md`](docs/BEST_RECIPE.md).

---

## Quick Start 2: Reproduce 392 Archived Report Numbers & Figures Offline (CPU, ~10 s)

Every archived number checked in `reproduce/make_tables.py` (**392/392 exact matches**) and the report data plots regenerate on CPU with only Python 3 and `matplotlib`:

```bash
git clone https://github.com/zhoukangyang233/PreSA && cd PreSA
pip install -r requirements.txt
./reproduce.sh            # checks 392/392 archived report numbers, writes outputs/tables.md & outputs/figures/
```

*(Newer post-archive entries—the 900-pair / 192K retrieval tables, 97.4 vs 417.2 µs scorer microbenchmark, SGLang 1.0.0 plugin row, and exact 126.5M parameter count—are documented in the report and are not yet part of `make_tables.py`.)*

---

## Full GPU Reproduction Stages (`./reproduce.sh`)

Every stage writes under `$PDW` (default `/tmp/pdw`, overridable via `export PDW=...`). Stages beyond `tables` and `test` need NVIDIA H200 GPUs (CUDA 13.0, Hopper SM90a).

| Stage | Command | Hardware | What It Runs |
| --- | --- | --- | --- |
| Archived tables & plots | `./reproduce.sh tables` | CPU | Verifies 392/392 archived report numbers (`reproduce/make_tables.py`) & renders figures |
| CPU unit tests | `./reproduce.sh test` | CPU | Launcher, recipe-guard, and runtime contract tests |
| Serving & training envs | `./reproduce.sh setup` | CPU / GPU | Installs SGLang 0.5.17 & training venvs (`envs/`); for SGLang 1.0.0 use `envs/requirements-sglang10.txt` |
| Training corpus | `./reproduce.sh data` | CPU | Longmino + SWE-smith + OpenThoughts3 packed 16K/64K corpus |
| Indexer training | `./reproduce.sh train` | 8×H200 | 4-stage `L-4` (`D=128, R=2, G=4`) indexer training (~6 h; or use HF checkpoint above) |
| Controlled ablations | `./reproduce.sh ablations` | 8×H200 | Suites A/D/E/F/G + PTQ / Hadamard Pareto audit |
| Scorer microbenchmark | `./reproduce.sh scorer` | 1×H200 | Hopper SM90a Hadamard-INT4 kernel microbenchmark (`97.4 µs/layer`) |
| Decode speed (`64K`/`128K`) | `./reproduce.sh decode` | 4×H200 | Single-replica FP8 dense vs PreSA decode benchmark |
| Terminal-Bench 2.1 (5×) | `./reproduce.sh tbench` | 8×H200 | Full `89 × 5 = 445` trial/arm coding-agent evaluation via Harbor + Singularity |

---

## Repository Layout & Key Components

We do not fork SGLang; runtime hooks load via `PYTHONPATH` (`sitecustomize.py`) on stock SGLang 1.0.0 or SGLang 0.5.17 (note: the 0.5.17 experiments also enabled our runtime fastpath hooks in `sglang_qwen38_fastpath.py` and `sglang_scheduler_patches.py`):

| Component | Entry Points |
| --- | --- |
| Standalone SGLang 1.0.0 / 0.5.17 OpenAI launcher | [`scripts/serve_qwen38_sparse.py`](scripts/serve_qwen38_sparse.py), [`docs/DEPLOY_QWEN38_27B.md`](docs/DEPLOY_QWEN38_27B.md) |
| Lookahead sparse runtime & `s3_ar` co-scheduling | [`sparseattn/decode/sglang_qwen38_sparse.py`](sparseattn/decode/sglang_qwen38_sparse.py) |
| Hopper SM90a Hadamard-INT4 scorer & cluster top-$k$ | [`sparseattn/decode/hopper_d128_int4_cuda.py`](sparseattn/decode/hopper_d128_int4_cuda.py), [`sparseattn/decode/fast_paged_topk.cu`](sparseattn/decode/fast_paged_topk.cu) |
| CUDA GDN verify & deferred state commit | [`sparseattn/decode/gdn_verify_cuda.cu`](sparseattn/decode/gdn_verify_cuda.cu), [`sparseattn/decode/gdn_verify_v7_cuda.py`](sparseattn/decode/gdn_verify_v7_cuda.py), [`sparseattn/decode/gdn_deferred_commit.py`](sparseattn/decode/gdn_deferred_commit.py) |
| Indexer architecture & training / ablation scripts | [`sparseattn/research/multi_student_trainer.py`](sparseattn/research/multi_student_trainer.py), [`scripts/train_track1_r8_and_l4.py`](scripts/train_track1_r8_and_l4.py), [`scripts/train_track1a_v2_balancing.py`](scripts/train_track1a_v2_balancing.py) |
| Serving fastpath & scheduler runtime hooks (0.5.17) | [`sparseattn/decode/sglang_qwen38_fastpath.py`](sparseattn/decode/sglang_qwen38_fastpath.py), [`sparseattn/decode/sglang_scheduler_patches.py`](sparseattn/decode/sglang_scheduler_patches.py) |
| Archived standalone SGLang 1.0.0 dense patches | [`docs/upstream_prs/v1_0_0/`](docs/upstream_prs/v1_0_0/), [`tests/test_sglang10_pr_patches.py`](tests/test_sglang10_pr_patches.py) |

---

## Notes on Archived Result Files

[`results/README.md`](results/README.md) maps archived tables and figures to their raw files:

- **Terminal-Bench, sparse arm.** Full per-task summaries were archived for the dense arm only; sparse-arm counts and 8-GPU node energy readings are transcribed from the run report into [`results/terminal_bench/final_5x/sparse_d128_s4_reported.json`](results/terminal_bench/final_5x/sparse_d128_s4_reported.json), and `make_tables.py` notes this explicitly.
- **Decode benchmark `k`.** The archived 0.5.17 sparse decode runs set `SGLANG_SPARSE_K=3072` (unread by that runtime, which reads `SGLANG_QWEN38_SPARSE_K`, default `4096`), so those decode benchmarks ran at `k=4096` (as stated in the report). Quality and Terminal-Bench evaluations ran at `k=3072`. `run_decode_bench.py` matches the `k=4096` default; pass `--sparse-k 3072` to match Terminal-Bench.
- **Decode-benchmark prompts.** Captured Terminal-Bench agent sessions are not public, so `run_decode_bench.py` falls back to public SWE-smith trajectories (override with `PDW_DECODE_CORPUS`); absolute latencies can vary slightly with prompt length distribution and speculative acceptance rate.
- **Indexer training.** Exact shell commands from the original 4-stage run were not saved verbatim; `./reproduce.sh train` recreates the 4-stage schedule of the deployed checkpoint, or download the exact deployed checkpoint directly from [`zky233/PreSA-Qwen3.8-27B`](https://huggingface.co/zky233/PreSA-Qwen3.8-27B).

---

## Team & Contributors

PreSA was developed as a course project for [MIT 6.5940 (TinyML and Efficient AI Computing, Fall 2026)](https://hanlab.mit.edu/courses/2026-fall-65940) by:

| Contributor | Role & Contributions |
| --- | --- |
| **Kangyang Zhou** ([`@zhoukangyang233`](https://github.com/zhoukangyang233), `zky233@mit.edu`) | Architected, built, and evaluated the PreSA sparse decoding system and hardened FP8 serving baseline on Qwen3.8-27B: indexer training and controlled ablations, contention-aware lookahead co-scheduling, Hopper SM90a Hadamard-INT4 / cluster top-$k$ / GDN kernels, SGLang 0.5.17 and SGLang 1.0.0 sparse integration, decode speed & Terminal-Bench 2.1 experiments, Qwen3-4B 128K extrapolation & `long_gen_cot v2` forensics; poster and report writing. |
| **Honjar Xing** ([`@Honeybee1023`](https://github.com/Honeybee1023), `honjar@mit.edu`) | Baseline implementations (Quest, RetrievalAttention) and oracle top-$k$ evaluation establishing the sparse selection accuracy reference; early indexer design and training (candidate-stage architectures, coverage-based training); initial open-source release packaging and offline reproduction harness (`reproduce.sh` / `make_tables.py`); poster and report writing. |
| **Jiangqi Dai** ([`@jqdai23`](https://github.com/jqdai23), `jqdai@mit.edu`) | Oracle top-$k$ and DSA baseline studies on Qwen3-4B; evaluation pipeline. |
| **Grace Yuan** ([`@graceyc`](https://github.com/graceyc), `yuangc@mit.edu`) | Quest baseline and evaluation; content-cluster indexer on Qwen3.5-4B; poster and report writing. |
| **Jacqueline Wang** ([`@Woooooffy`](https://github.com/Woooooffy), `wangyj05@mit.edu`) | Evaluation pipeline extensions (MRCR, OOLONG, LongBench Pro, custom indexer integration); dense and oracle top-$k$ analyses on Qwen3-4B; poster and report writing. |

---

## Citation

Full course project report: [**`PreSA_report.pdf`**](docs/PreSA_report.pdf).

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
