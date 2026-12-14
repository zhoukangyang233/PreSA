#!/usr/bin/env bash
# One entry point for every experiment in the report.
#
#   ./reproduce.sh                 # = ./reproduce.sh tables  (CPU, ~10 s): rebuild all tables/figures from results/
#   ./reproduce.sh test            # CPU unit tests of the serving and training code
#   ./reproduce.sh setup           # GPU node: environments, Qwen3.8-27B download, block-128 FP8 conversion
#   ./reproduce.sh data            # training corpus (Longmino + SWE-smith + OpenThoughts3) and evaluation packs
#   ./reproduce.sh train           # train the deployed indexer (8 GPUs)
#   ./reproduce.sh ablations       # indexer ablations + quantization audit: Suites A, D, E, F, G + offline PTQ eval (8 GPUs)
#   ./reproduce.sh scorer          # INT4 vs FP8 scorer microbenchmark (1 H200)
#   ./reproduce.sh decode          # decode-cycle latency benchmark (4 H200)
#   ./reproduce.sh tbench          # Terminal-Bench 2.1, 5 trials per arm (8 H200 per arm)
#
# GPU stages keep all large state under /tmp/pdw (models, corpus, checkpoints, caches). Point it at a fast local
# disk with a symlink:  ln -s /path/to/nvme /tmp/pdw.   Override the GPU count with NGPU=<n>.
set -euo pipefail
cd "$(dirname "$0")"

PDW=${PDW:-/tmp/pdw}
MODEL_BF16=$PDW/models/qwen3.8-27b
MODEL_FP8=$PDW/models/qwen3.8-27b-fp8-block128
CKPT=$PDW/checkpoints/l4_d128_polished_45M_64k.pt
CORPUS=$PDW/corpus_coding_long_v1
TRAIN_PY=${TRAIN_PY:-$PDW/venv-train/bin/python}
SGLANG_PY=${PDW_SGLANG_PY:-$PDW/venv-sglang/bin/python}
NGPU=${NGPU:-8}
VALS=val-swesmith-16384,val-swesmith-65536,val-swesmith-131072

stage_tables() {
  python3 reproduce/make_tables.py "$@"
}

stage_test() {
  local py=python3
  [ -x "$TRAIN_PY" ] && py=$TRAIN_PY
  "$py" -m pytest -q tests "$@"
}

stage_setup() {
  command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/"; exit 1; }
  mkdir -p "$PDW/models" "$PDW/checkpoints"
  if [ ! -x "$SGLANG_PY" ]; then
    uv venv --python 3.12 "$PDW/venv-sglang"
    uv pip install --python "$PDW/venv-sglang/bin/python" --prerelease=allow \
      --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match \
      -r envs/requirements-serving.txt
  fi
  if [ ! -x "$TRAIN_PY" ]; then
    uv venv --python 3.12 "$PDW/venv-train"
    uv pip install --python "$PDW/venv-train/bin/python" -r envs/requirements-training.txt
  fi
  [ -f "$MODEL_BF16/config.json" ] || "$TRAIN_PY" scripts/download_model.py qwen3.8-27b --output "$MODEL_BF16"
  [ -f "$MODEL_FP8/config.json" ] || "$TRAIN_PY" scripts/quantize_qwen38_block_fp8.py --src "$MODEL_BF16" --dst "$MODEL_FP8"
  [ -f "$CKPT" ] || echo "Indexer checkpoint missing: download it to $CKPT (see README) or run ./reproduce.sh data train"
}

stage_data() {
  # ~135M-token Longmino sample (OLMo 3 long-context mix), tokenized with the Qwen3.8 tokenizer
  "$TRAIN_PY" -m sparseattn.training_data longmino --output "$PDW/longmino-135m/raw" --fraction 0.0029
  "$TRAIN_PY" -m sparseattn.training_data tokenize --raw "$PDW/longmino-135m/raw" --output "$PDW/longmino-135m/tokens" \
    --tokenizer "$MODEL_BF16" --special-tokens source-eos --workers 8
  # Mixes Longmino with SWE-smith and OpenThoughts3; held-out SWE-smith repositories form the evaluation packs
  "$TRAIN_PY" -m sparseattn.research.build_filtered_coding_corpus --out-dir "$CORPUS" --tokenizer "$MODEL_BF16" \
    --longmino-tokens "$PDW/longmino-135m/tokens"
}

stage_train() {
  local out=$PDW/train_deployed
  local run="torchrun --nproc_per_node $NGPU"
  # Stage 1: lookahead 0, teacher init, 16K packs (one pass) then a 64K continuation
  $run -m sparseattn.research.multi_student_trainer --specs configs/indexer_stage1_teacher_init.json \
    --model "$MODEL_BF16" --corpus "$CORPUS" --plan "$CORPUS/plan-16384" \
    --val16-corpus "$CORPUS" --val16-plan "$CORPUS/val-swesmith-16384" \
    --val64-corpus "$CORPUS" --val64-plan "$CORPUS/val-swesmith-65536" \
    --target-tokens 185000000 --milestones-m 0,64,185 --use-shared-p-stripe --output "$out/stage1_16k"
  "$TRAIN_PY" - "$out" <<'EOF'
import json, sys
out = sys.argv[1]
spec = json.load(open("configs/indexer_stage1_teacher_init.json"))
spec[0]["init_ckpt"] = f"{out}/stage1_16k/{spec[0]['name']}/weights-tok185M.pt"
spec[0].pop("teacher_init")
json.dump(spec, open(f"{out}/stage1_64k_spec.json", "w"), indent=1)
EOF
  $run -m sparseattn.research.multi_student_trainer --specs "$out/stage1_64k_spec.json" \
    --model "$MODEL_BF16" --corpus "$CORPUS" --plan "$CORPUS/plan-65536" \
    --val16-corpus "$CORPUS" --val16-plan "$CORPUS/val-swesmith-16384" \
    --val64-corpus "$CORPUS" --val64-plan "$CORPUS/val-swesmith-65536" \
    --target-tokens 64000000 --milestones-m 0,32,64 --use-shared-p-stripe --output "$out/stage1_64k"
  local warm=$out/stage1_64k/s2_ti_rope64_d128_muon_1e3/weights-tok64M.pt
  # Stages 2-4: retrain the query projection on h_{L-4} (lookahead 4); 16K, 16K at 0.45x LR, then 64K at 0.15x LR
  $run scripts/train_track1_r8_and_l4.py --only l4_d128_s2_warm_muon --warm-ckpt "$warm" --model "$MODEL_BF16" \
    --corpus-dir "$CORPUS" --train-plan plan-16384 --steps 320 --out-dir "$out/stage2"
  $run scripts/train_track1_r8_and_l4.py --only l4_d128_s2_warm_muon --warm-ckpt "$warm" --model "$MODEL_BF16" \
    --corpus-dir "$CORPUS" --train-plan plan-16384 --steps 240 --lr-scale 0.45 \
    --resume-student-dir "$out/stage2" --out-dir "$out/stage3"
  $run scripts/train_track1_r8_and_l4.py --only l4_d128_s2_warm_muon --warm-ckpt "$warm" --model "$MODEL_BF16" \
    --corpus-dir "$CORPUS" --train-plan plan-65536 --steps 40 --lr-scale 0.15 \
    --resume-student-dir "$out/stage3" --out-dir "$out/stage4"
  mkdir -p "$(dirname "$CKPT")"
  cp "$out/stage4/l4_d128_s2_warm_muon/weights-final.pt" "$CKPT"
  echo "Deployed-style indexer written to $CKPT"
}

stage_ablations() {
  local out=$PDW/ablations
  local run="torchrun --nproc_per_node $NGPU scripts/train_track1a_v2_balancing.py --model $MODEL_BF16 --corpus-dir $CORPUS --val-plans $VALS --dump-per-layer-eval"
  $run --suite poster_clean_r_shift_ablation --steps 320 --out-dir "$out/suite_a_r_shift"            # lookahead x sub-heads
  $run --suite poster_clean_d_scaling_ablation --steps 640 --out-dir "$out/suite_d_scaling"         # key width, Figure 4
  $run --suite suite_e_arch_and_recipe --steps 640 --out-dir "$out/suite_e_arch_and_recipe"         # architecture, Hadamard vs RoPE
  $run --suite suite_f_longctx_pose_and_qat --steps 640 --out-dir "$out/suite_f_longctx_pose_and_qat"  # QAT, PoSE
  $run --suite suite_g_64k_polish --steps 40 --train-plan plan-65536 --init-from-dir "$out" \
    --out-dir "$out/suite_g_64k_polish"                                                              # 64K polish
  for s in suite_d_scaling suite_e_arch_and_recipe suite_f_longctx_pose_and_qat suite_g_64k_polish; do
    torchrun --nproc_per_node "$NGPU" scripts/eval_suite_quant_pareto.py --model "$MODEL_BF16" --corpus-dir "$CORPUS" \
      --suite-dir "$out/$s" --out-json "$out/$s/quant_pareto_v2.json"                               # PTQ / Hadamard audit
  done
  echo "Compare $out/*/metrics_summary.json and quant_pareto_v2.json with results/indexer_ablations/."
}

stage_scorer() {
  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} PYTHONPATH=. "$SGLANG_PY" tests/test_d128_int4_kernel.py --bench
}

stage_decode() {
  PDW_SGLANG_PY="$SGLANG_PY" "$SGLANG_PY" reproduce/run_decode_bench.py --model "$MODEL_FP8" --ckpt "$CKPT" --gpus "${GPUS:-0,1,2,3}"
}

stage_tbench() {
  # Needs Apptainer/Singularity on the node and the 89 Terminal-Bench 2.1 tasks at $PDW/terminal-bench-2.1/tasks.
  [ -d "$PDW/terminal-bench-2.1/tasks" ] || { echo "Put the Terminal-Bench 2.1 tasks at $PDW/terminal-bench-2.1/tasks"; exit 1; }
  if [ ! -x "$PDW/venv-harbor/bin/python" ]; then
    uv venv --python 3.12 "$PDW/venv-harbor"
    uv pip install --python "$PDW/venv-harbor/bin/python" harbor
  fi
  [ -f "$PDW/tb21-sif/prepull_manifest.json" ] || "$PDW/venv-harbor/bin/python" scripts/prepull_tb21_images.py
  for arm in sglang_fp8_v2_dense sglang_fp8_v2_sparse_d128_s4; do
    "$SGLANG_PY" -u scripts/run_e2e_x5_master.py --preset v2_clean_tb21 --arms "$arm" --repeats 5 \
      --concurrency 128 --max-concurrent-cpu-heavy 8 --enable-prefill-delayer --skip-swepro
  done
}

cmd=${1:-tables}
shift || true
case "$cmd" in
  tables|test|setup|data|train|ablations|scorer|decode|tbench) "stage_$cmd" "$@" ;;
  *) sed -n '2,15p' "$0"; exit 1 ;;
esac
