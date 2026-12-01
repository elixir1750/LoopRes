# Qwen3-1.7B paper-aligned Huginn / Ouro SFT

## Current checkpoint policy — 2026-11-30

The user replaced three retained checkpoints with a rolling policy: save every1,000 optimizer updates, keep the latest one complete model/optimizer/RNG checkpoint, and evaluate only the final12,000-step checkpoint. Each new save is written under a hidden pending directory, checked for required model shards, distributed optimizer state, all rank RNG files and final trainer metadata, then atomically published. Only after publication is the previous complete checkpoint deleted. A failed new save leaves the old recovery checkpoint intact. During replacement, old and new files briefly coexist; the steady count is one per baseline.

The4,000-step intermediate mathematical evaluation is cancelled;8,000 had no separate benchmark job. Final five-maths/two-code coverage is retained. All old frozen payloads and historical results remain intact. Old unsubmitted final-evaluation entries are disabled until refrozen against a future training attempt. Both most recent formal trainings have failed from disk quota; no formal job has been resubmitted by this policy change. Fresh storage evidence must protect runtime logs as well as rotating checkpoints; the previous storage proof is explicitly rejected by the preparation and training guards.

The following sections describe historical configurations and launches; their three-checkpoint policy is superseded by the current policy above.

Updated 2026-11-29 (UTC+8). This record supersedes the historical 235B/global32/6515-step training configuration. Historical attempts and their results remain intact.

Both runs use Qwen3-1.7B-Base, Qwen3-8B distilled conversations, seed42, maximum packed length16384, eight GPUs, batch1/rank and gradient accumulation2 (global16). The existing dataset has241914 seed42 packed samples: floor(floor(241914/8)/2)=15119 available updates, capped to12000 actual updates. Warmup is360 updates; LR3e-5 cosine to3e-6; AdamW beta0.9/0.95, matrix weight decay0.01, clip1; BF16 mixed precision with FP32 master/reductions. Full model and optimizer checkpoints are retained at4000/8000/12000. The base is freshly initialized, without reusing the old training state.

The model, loss, and trainer implementation are byte-identical to the successful actual eight-GPU smoke; those prior smokes used global32 and are source/runtime evidence, not a claim that the new global16 run has already completed a smoke. The submitted workers validate the full base/data hashes and recompute the12000-step schedule before training. The initial version of this document incorrectly said that they also reran the targeted configuration/evaluation regressions; the actual command ledger contains no such phase. A separate independent compute audit on2026-11-30 checked those regressions against the frozen active sources:7 tests and11 subtests passed, with no failures or skips. Actual new metrics and throughput remain pending while jobs queue.

| Baseline | Submitted job | Frozen training attempt |
| --- | --- | --- |
| huginn | `lr-261129195259-paperh` | `/plm-shared/zhangleheng/LoopRes/exp/runs/261129-195259_huginn-8b-teacher-global16-12000-step-sft` |
| ouro | `lr-261129195302-papero` | `/plm-shared/zhangleheng/LoopRes/exp/runs/261129-195302_ouro-8b-teacher-global16-12000-step-sft` |

Storage audit found about148GiB in this project and no ELF core dumps. Only disposable terminal pip/uv cache files were removed (4478758912 allocated bytes, about4.17GiB); models, data, checkpoints and evidence are retained. Future workers disable core dumps. The initial fallocate implementation was stopped after it proved slow on this filesystem; its record is retained. The successful storage attempt below uses file-length reservations whose quota effect is verified from actual available-space reduction, plus a real fsynced write probe. Six28GiB reservations (168GiB total) are locked for the checkpoints and released by each training supervisor two steps before saving. Remaining unused reservations are released if the corresponding parent becomes terminal. This reserves project capacity; it does not raise the shared filesystem's administrative quota.

Storage proof: `/plm-shared/zhangleheng/LoopRes/exp/tests/261129-195151_quota-accounted-checkpoint-reservation/evidence/result-verification.json`.

After complete checkpoint4000, each baseline runs all five full mathematical benchmarks (2775 case/sample slots). After all12000 updates, full checkpoint verification, native reload generation, and scheduler/worker success, each baseline runs all five maths plus HumanEval+/MBPP+ (4187 slots). MiniSGL uses validated FP16 fused operators, paged KV, CUDA graphs and continuous batching. Sampling remains0.6/0.95/20, maximum32768 output tokens, all original problems and original judges. Code repeats are4/2, AIME/AMC repeats16. Evaluation precision differs from the already completed BF16 official-reference chain and must be disclosed. No failed job is retried automatically, and no reduced benchmark is substituted.

Login-only controller: `/plm-shared/zhangleheng/LoopRes/exp/tests/261129-195427_paper-baselines-minisgl-pipeline-controller`, PID4043644. It queries only exact project job IDs every180 seconds, submits each frozen evaluation at most once, and records per-benchmark scores and completion. It performs no model/data work on login. Its `outputs/state.json` is the current pipeline status; `outputs/pipeline-complete.json` is written only after every requested evaluation passes.

| Baseline | Checkpoint | Prepared evaluation job | Scope |
| --- | ---: | --- | --- |
| huginn | 4000 | `lr-261129195336-ph4eval` | 5 maths |
| huginn | 12000 | `lr-261129195339-ph12eval` | 5 maths + 2 code |
| ouro | 4000 | `lr-261129195341-po4eval` | 5 maths |
| ouro | 12000 | `lr-261129195344-po12eval` | 5 maths + 2 code |

Canonical machine-readable records:

- `exp/runs/PAPER_BASELINE_TRAINING_INTENTS.json`
- `exp/runs/PAPER_BASELINE_EVALUATION_INTENTS.json`
- `exp/runs/PAPER_BASELINE_PIPELINE_CONTROLLER.json`

All four evaluations are prepared and waiting for their actual checkpoints; preparation is not a benchmark result. At the last observation (2026-11-29 19:54 UTC+8), both training jobs were Queued. The controller was independently confirmed alive, and all six training/evaluation source manifests and frozen spec bindings were verified. No new training or evaluation result is claimed at this point.

Recipe source: [LoopRes §3.1 and Appendix A.2–A.5](https://arxiv.org/html/2611.31094v2#A2). The older official report/controller inputs are not resumed, because they bind the superseded training recipe.


## Independent alignment audit (2026-11-30 UTC+8)

The actual configurations copied by both running trainers match their rendered job configs byte for byte. All recorded learning rates were compared with the12000-step,360-warmup cosine schedule; maximum absolute error is below1e-18. Both logs reach exactly3e-5 at update360, and all recorded metrics are finite. The separate compute audit independently repacked the full8B dataset:241914 packed samples,15119 available updates per rank at8x1xGA2,12000 actual scheduled updates.

Audit job `lr-261130013459-paperaudit` is Succeeded, exit0/SUCCESS. The seven configuration/evaluation regression tests passed, as did source bindings to both currently running attempts. Verification: `/plm-shared/zhangleheng/LoopRes/exp/tests/261130-013459_active-paper-baseline-input-and-regression-audit/evidence/result-verification.json`.

The model structures match the published LoopRes AppendixA.2 descriptions; the Huginn diagonal retention/injection parameterization was additionally checked against the cited Parcae ZOH/Euler definition. This is evidence for matching the published training recipe and described baselines, not proof of identical author RNG states, kernels, or scores. MiniSGL evaluation remainsFP16 and differs from the already completedBF16 official-reference evaluation. Final benchmarks have not yet completed.
