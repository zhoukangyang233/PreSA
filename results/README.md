# Result files

Raw outputs of the runs reported in the report. `python3 reproduce/make_tables.py` rebuilds every table and
figure from these files. Mass@k (attention coverage) values are stored as fractions; the tables show percent.

| Report item | Files | Fields |
|---|---|---|
| Qwen3-4B selector study (appendix) | `qwen3_4b/long_gen_cot_scores.jsonl` | one score per (benchmark v1/v2, arm, item); 160 items per arm. Arm names: `bf16:dense_k1024` (dense), `bf16:oracle_gqa_8g_k4096` (oracle), `bf16:r1_k4096` (learned indexer), `bf16:r1_L5_8_k4096` (layers 5-8 dense), `bf16:quest_page16_k4096`, `bf16:sink_window_k4096`; `fp8:` = FP8 KV and indexer keys |
| | `qwen3_4b/long_gen_cot_v2_128k.manifest.json` | seed and hashes of the 160 benchmark items |
| Qwen3-4B decode throughput (appendix) | `qwen3_4b/decode_throughput_128k.json` | single-H200 decode, best concurrency `b`, `tok_s`, `step_ms` |
| Decode-cycle latency, cycle anatomy, sparse-stream activity, Figure 1a | `decode_speed/{dense,sparse}_{c32_64k,c64_64k,c32_128k}.json` | `nsys_contention.wall_ms` (cycle time), `steady_steps`, `categories_us_per_step` and `top_kernels` (per-kernel Nsight breakdown), `drive.sgl_pure_tps_p50` (tok/s), `drive.accept_len_p50`, `extra_env` (every serving flag; the sparse runs fell back to k=4096, see the report) |
| Scheduling design space (b), quiet 3-arm study | `decode_speed/quiet_overlap_d16_k2048/summary.json` | step time per shape: `q_floor_ar64` (recent-k proxy), `q_d16v2_ser_nc1` (serial), `q_d16v2_s1ar_gar32_c400_nc1` (overlap) |
| | `decode_speed/bench_receipt.json` | pass/fail of the six runs |
| Scheduling design space (a), historical builds | `decode_speed/fp8_scorer_cta_sweep/` | FP8 D128 traces at 132 and 336 scorer CTAs (32x128K) |
| | `decode_speed/early_bf16_scheduling_reported.json` | early BF16 32x64K builds, transcribed (raw traces not archived) |
| Terminal-Bench table, Figure 1b | `terminal_bench/final_5x/dense_fp8_final_summary.json` | full summary of the dense arm: per-task pass counts and durations, wall-clock progress, router call statistics |
| | `terminal_bench/final_5x/sparse_d128_s4_reported.json` | sparse arm and 8-GPU energy, transcribed from the paired run report (raw summary not archived) |
| Earlier Terminal-Bench runs (appendix) | `terminal_bench/earlier_runs/2026-11-28_*/` | full summaries of the 2-trial runs; paired CIs recomputed by `make_tables.py` |
| | `terminal_bench/earlier_runs/reported_numbers.json` | 11-26 and 11-27 runs (summaries not archived) |
| Lookahead and sub-head sweep | `indexer_ablations/suite_a_r_shift/metrics_summary.json`, `suite_a_per_layer/` | arms `rs_d128_s{shift}_r{R}`; `students.<arm>.val["val-swesmith-131072"].m3072` |
| Key-width sweep | `indexer_ablations/suite_d_scaling/metrics_summary.json` | arms `ds_d{D}_s{0,4}_r2` |
| Controlled ablations (a) | `indexer_ablations/suite_e_arch_and_recipe/metrics_summary.json` | base `ab_anchor_d128_mixlse`; `ab_act_lse`, `ab_act_max`, `ab_act_relu`, `ab_d128_rope128`, `ab_shared_k_g1`, `ab_d128_rope0`, `ab_layer_share2`, `ab_adamw_only` |
| Controlled ablations (b), quantization audit, Figure 4b | `indexer_ablations/*/quant_pareto_v2.json` | `val["val-swesmith-131072"].<arm>.<quant mode>` with `m3072`, `k_kurtosis`, `bytes_per_tok`; 15 quantization modes x 7 budgets |
| QAT, PoSE, 64K polish | `indexer_ablations/suite_f_longctx_pose_and_qat/`, `suite_g_64k_polish/` | arms `pf_*` and `pol_*` |
| Per-layer loss (Figure 4a), budget-reallocation proof | `indexer_ablations/suite_d_scaling/per_layer_eval.json`, `quant_pareto_v2.json` (`per_layer_bf16`) | per full-attention layer (`layer_id` 3, 7, ..., 63) |
| Deployed checkpoint coverage | `indexer_ablations/deployed_checkpoint/` | 16K / 64K / 128K Mass@3072 |

Every suite folder also has `curve.jsonl` (training curve) and `per_layer_eval_ema.json`. Suite B
(`suite_b_relu_balancing`) holds the ReLU sub-head balancing regularizers mentioned in Appendix D.
