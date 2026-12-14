# SGLang 1.0.0 frontend and EAGLE patches

Each patch applies independently from **inside the `sglang/` package** with `patch -p1`. All 39 touched files match the upstream release commit byte for byte. The Linux x86-64 CPython 3.12 wheel has SHA-256 `b4a3d63c0ec9ff3fe67bcf3f2cdf981e310ee31204ecf16c356a4b8b8412f47c`. Its 5,325 Python files matched the live copy. [Upstream v1.0.0 source](https://github.com/sgl-project/sglang/tree/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang) · [Release wheel](https://pypi.org/project/sglang/1.0.0/#files)

| Patch | Change in 1.0.0 | CPU verification |
|---|---|---|
| [#10 — Keep CUDA out of Qwen text frontend startup](pr10_tokenizer_no_cuda_init.patch) | Separate accelerator execution from configuration, worker launch, and Qwen tokenizer startup. Use CPU transforms for the built-in warmup PNG with CPU feature transport. | Held the CUDA tripwire through TP4 FA3 EAGLE argument resolution, the single-tokenizer frontend, a four-tokenizer launch with a fresh worker, detokenizers, text tokenization, and image warmup dispatch. |
| [#13 — Skip tensor construction on zero-growth EAGLE decode](pr13_eagle_decode_zero_growth.patch) | `srt/speculative/eagle_utils.py:1341` checks the existing reservation before creating two CPU int32 vectors and copying them to the device. `srt/mem_cache/allocation.py:847` supplies the common row-width check. | Zero growth, mixed growth, page sizes 1 and 64, mirrored and mirrorless batches, and row overflow exercised with the production sizing, allocation and request-ledger code. |
| [#14 — Reuse captured FA3 draft-extend metadata](pr14_fa3_draft_extend_replay_dedup.patch) | `srt/speculative/eagle_draft_extend_cuda_graph_runner.py:724` identifies the backend whose update was recorded at line 541. `srt/layers/attention/flashattention_backend.py:830` selects the captured bucket and publishes the host maxima before replay at runner line 761. | Tested bucket identity, ragged query lengths in a padded bucket, SWA write-location refresh and fallback dispatch. Device execution, output parity and timing are reported in the GPU A/B table below. |

All line numbers refer to **stock** 1.0.0. The numbers #10, #13 and #14 are this project's labels for the three proposals.

## Reproduce on CPU and build isolated A/B arms

From the repository root, with Bash, GNU patch and Python 3.12, obtain the exact published source and package data in a fresh scratch directory. The download and source-level tests need no SGLang installation.

```bash
set -euo pipefail
repo=$(pwd -P)
patch_dir="$repo/docs/upstream_prs/v1_0_0"
scratch=$(mktemp -d)
wheel="$scratch/sglang-1.0.0-cp312-cp312-manylinux_2_34_x86_64.whl"
curl -fsSL 'https://files.pythonhosted.org/packages/d4/6c/ec65f3bb23108dc8a800f0d141be48aec0faf53b6f0ccd4539121428a7a7/sglang-1.0.0-cp312-cp312-manylinux_2_34_x86_64.whl' -o "$wheel"
echo "b4a3d63c0ec9ff3fe67bcf3f2cdf981e310ee31204ecf16c356a4b8b8412f47c  $wheel" | sha256sum -c -
unzip -q "$wheel" 'sglang/*' -d "$scratch/stock"
export SGLANG10_SOURCE="$scratch/stock/sglang"
python3.12 -B tests/test_sglang10_pr_patches.py -v

for file in "$patch_dir"/*.patch; do
    name=$(basename "$file" .patch)
    arm="$scratch/$name"
    mkdir "$arm"
    cp -a "$SGLANG10_SOURCE" "$arm/sglang"
    patch --dry-run --batch --forward --fuzz=0 -p1 -d "$arm/sglang" -i "$file"
    patch --batch --forward --fuzz=0 -p1 -d "$arm/sglang" -i "$file"
done
```

For the full suite, set `SGLANG10_PYTHON` to the absolute path of a dependency-complete SGLang 1.0.0 interpreter and `SGLANG10_MODEL` to a local Qwen3.8-27B FP8 tokenizer/config directory. The harness copies and applies #10 independently of #13 and #14. No weights are read. The original benchmark metadata has config SHA-256 `c6217861067c30562ef37bd84223eacb1159d1c7488b7d520d2ef166e84dd38a`. This public fixture also passed single-tokenizer startup. Its FP8 metadata differs from the benchmark's locally staged quantization config. [Pinned public model files](https://huggingface.co/Qwen/Qwen3.8-27B-FP8/tree/c3a462cc3d38cf351f3b26cbd763469eeb74ef81)

```bash
export SGLANG10_MODEL="$scratch/qwen-metadata"
mkdir -p "$SGLANG10_MODEL"
revision=c3a462cc3d38cf351f3b26cbd763469eeb74ef81
for f in config.json generation_config.json preprocessor_config.json video_preprocessor_config.json \
         tokenizer.json tokenizer_config.json chat_template.jinja merges.txt vocab.json; do
    curl -fsSL "https://huggingface.co/Qwen/Qwen3.8-27B-FP8/resolve/$revision/$f" -o "$SGLANG10_MODEL/$f"
done
CUDA_VISIBLE_DEVICES='' "$SGLANG10_PYTHON" -B tests/test_sglang10_pr_patches.py -v
```

For a subsequent A/B, select `arm="$scratch/stock"` or one candidate directory. From a neutral directory, preflight each arm with the same dependency interpreter. Launch the normal benchmark with the same `PYTHONPATH` inherited by its workers. Use identical model and draft revisions, backend, page size, graph buckets, prompts, lengths, sampling, seeds and concurrency across the pair. Verify zero-growth frequency for #13 and the actual backend type, bucket and replay event for #14.

```bash
(cd "$scratch" && PYTHONPATH="$arm" "$SGLANG10_PYTHON" -B -c \
 'import pathlib, sglang, sys; p = pathlib.Path(sglang.__file__).resolve().parent; assert p == pathlib.Path(sys.argv[1]).resolve() / "sglang"; print(p)' "$arm")
```

For an upstream checkout at the linked commit, `git apply --check --directory=python/sglang "$file"` from the repository root checks a selected patch. Applying it in an isolated checkout produces the normal upstream paths for review.

## GPU A/B results (4xH200, TP=4, Qwen3.8-27B-FP8, FA3, EAGLE, 32x128K)

Each patch was overlaid on an unmodified SGLang 1.0.0 installation through `PYTHONPATH` and compared with the
stock package on the same node.

| Patch | Measured effect | Output parity |
|---|---|---|
| #10 | Frontend memory on GPU 0: 618 MiB -> 0 MiB with one tokenizer worker; 1,236-2,472 MiB -> 0 MiB with four | 32/32 requests OK |
| #13 | Median decode step 28.547 -> 28.154 ms (-0.393 ms, -1.38%); 33.0% of EAGLE steps had zero growth | 209/209 greedy tokens and log-probs identical |
| #14 | Median decode step 28.547 -> 28.441 ms (-0.106 ms) | 209/209 greedy tokens and log-probs identical |

Step times are the median wall time per decode step from Nsight Systems CUDA-graph node traces. The CPU suite
(`tests/test_sglang10_pr_patches.py`) passes 10/10 with a dependency-complete SGLang 1.0.0 interpreter.
