# MiniSGL serving for Huginn-2x and Ouro-2x

The native `RecurrentForCausalLM` checkpoints now load directly in MiniSGL.
Model configuration selects Huginn or Ouro; no weight conversion is required.
Continuous batching, paged KV caches and CUDA graph decode use MiniSGL's normal scheduler.

Validation is complete for this integration: four current-code FP32 model/cache
checks, fused FP16 sampling calibration, five evaluation-command tests, the
offline EOS regression, actual continuous batching, two real32768-token finite
generations, and eight concurrent HTTP requests per model all passed.
Formal checkpoint4000/final6515 benchmark scores remain outside this integration result.
SFT training continues with its original FSDP2 implementation.

## Measured throughput

One A100-SXM4-80GB; identical existing20-update smoke weights and32 MATH prompts,
256 non-EOS output tokens per request. Loading, graph preparation and warmup are
excluded. These are fixed-workload inference measurements, not full benchmark scores.

| Baseline | HF BF16 batch4 token/s | MiniSGL FP16 batch4 token/s | Same-batch speedup | MiniSGL FP16 batch32 token/s | Batch32 vs HF4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Huginn | 49.9 | 466.9 | 9.36x | 3050.7 | 61.13x |
| Ouro | 50.6 | 461.7 | 9.13x | 3085.7 | 61.03x |

Batch32 changes concurrency as well as the backend. Long-context evaluation
has a different throughput; the full32768-token check below is a separate
single-request stability check that also synchronously verifies every logit.

| Baseline | Returned tokens | Finite-logit checks | Long generation seconds | HTTP requests |
| --- | ---: | --- | ---: | ---: |
| Huginn | 32768 | Every generated position | 334.6 | 8 |
| Ouro | 32768 | Every generated position | 333.4 | 8 |

Continuous admission was exercised with four active slots and requested
lengths64/1/128/2/192/3/32/16; new requests entered while older requests were
still decoding. Every request returned its exact budget.

## Implementation

- Huginn runs 7 prelude layers, a 14-layer core three times and 7 coda layers.
  Its learned diagonal retention, learned time scale and dense injection matrix
  load from the native checkpoint, with zero initial recurrent state.
- Ouro runs all 28 layers twice and applies the shared final RMSNorm after each
  loop, including the state fed into the next loop. The final loop is read out.
- Both allocate 56 distinct attention cache slots. Every request retains its own
  cache positions as requests enter and leave a continuous batch.
- FP16 production uses MiniSGL's native fused Qwen3 norms, rotary embedding,
  activation and merged projections. FP32/BF16 retain a diagnostic path that
  preserves HF intermediate casts and projection widths.
- Offline requests retain a terminal EOS token when `ignore_eos=True`; ordinary
  EOS stopping retains its previous behavior.

## Precision

`python -m scripts.serve` and `python -m scripts.eval_pinned --backend minisgl`
select FP16 for saved Huginn/Ouro baseline checkpoints. `--dtype` and
`--server-dtype` respectively allow an explicit choice. Official LoopRes and
plain Qwen checkpoints retain their previous dtype default.

This is an inference precision choice. Checkpoint files, SFT precision, dataset,
seed, training schedule and the original evaluation sampling/judges are unchanged.
The HF throughput comparison uses the existing BF16 batch4 implementation;
MiniSGL throughput uses FP16, with the precision difference recorded explicitly.

The earlier BF16 absolute-logit guard remains failed: real Ouro prefill top20
mean difference was 0.0807692334 against its 0.08 limit. A subsequent BF16
sampling calibration also failed one Huginn prefill maximum. These attempts
are preserved; they are not described as passed. Independent FP32 full-forward
and cached-decode tests passed for both tiny trained-like and real 1.7B models.
FP16 was then tested with the same frozen native-variability calibration limits.

| Real 20-step checkpoint | FP16 mean top20 sampling TVD to FP32, prefill | FP16 mean TVD, cached batch32 | Worst native HF BF16 mean, prefill / cached |
| --- | ---: | ---: | ---: |
| Huginn | 0.004869 | 0.003451 | 0.035666 / 0.031771 |
| Ouro | 0.022228 | 0.011282 | 0.152113 / 0.134693 |

Calibration uses three independent random prompts, 16 forced decode positions
per prompt, native HF BF16 batches 1/3/4/32, and MiniSGL decode batches 4/32.
It compares canonical temperature0.6/top20/top-p0.95 distributions to the FP32
reference. This is numerical validation, not final checkpoint benchmark accuracy.
The real validation weights are the existing 20-update smoke checkpoints;
formal checkpoint4000/final6515 have not yet been produced or evaluated here.

## Evaluation

Run only inside an allocated compute worker with immutable inputs and a fresh
output directory. For a complete saved baseline checkpoint:

```bash
/plm-shared/zhangleheng/LoopRes/.venv-loopres/bin/python -m scripts.eval_pinned \
  --checkpoint "$LOOPRES_CHECKPOINT" \
  --data /plm-shared/zhangleheng/LoopRes/data/benchmarks \
  --output "$LOOPRES_EVAL_OUTPUT" \
  --backend minisgl \
  --server-python /plm-shared/zhangleheng/LoopRes/.venv-minisgl/bin/python \
  --server-dtype float16 --gpus 4 \
  --benchmarks math500 amc23 aime25 aime26 olympiadbench --seed 0
```

The full original sampling budget remains32768 output tokens, with65536 serving
capacity for prompt plus output. No repeat cutoff is enabled. Full original
samples and judges remain in `scripts.eval`; code benchmarks retain the verified
Apptainer sandbox and require its executable through `--apptainer`.

The broader reproduction goal remains paused. Preparing MiniSGL evaluation
intents does not resume that goal or stop/restart its existing training jobs.

## Selected future evaluations

The canonical prepared intent index is `exp/runs/BASELINE_CHECKPOINT_EVALUATION_INTENTS.json`; all four entries now select fused MiniSGL FP16 and preserve complete original benchmark counts. They have not been submitted by this integration.

The broader goal is still paused. Its old frozen HF checkpoint/report controllers need new inputs when that goal resumes; see `exp/runs/BASELINE_CHECKPOINT_BACKEND_TRANSITION.json`. Existing immutable HF and earlier MiniSGL attempts remain preserved.

## Evidence

- Failed absolute BF16 check: `exp/tests/261129-093517_minisgl-huginn-ouro-strict-fp32-bf16-cached-validation`.
- Failed BF16 variability calibration: `exp/tests/261129-094834_minisgl-bf16-sampling-native-variability-calibration`.
- Passed fused FP16/current FP32 validation: `exp/tests/261129-101310_minisgl-fused-fp16-current-fp32-and-sampling-validation/evidence/result-verification.json`.
- Earlier unfused candidate passed numerical calibration at `exp/tests/261129-095402_minisgl-fp16-inference-versus-independent-fp32-reference`; its subsequent throughput parent `261129-095928_minisgl-fp16-throughput-full-budget-and-http-validation` failed a batch32 output-length check. Its Huginn components measured50.785 HF-BF16 token/s and245.400 unfused MiniSGL-FP16 token/s; these are historical partial results.
- Passed final fused throughput/full-budget/HTTP attempt: `exp/tests/261129-102005_minisgl-fused-fp16-throughput-and-output-accounting-validation/evidence/result-verification.json`.
- Canonical local feature completion: `exp/tests/BASELINE_MINISGL_RELEASE.json` (the broader reproduction remains incomplete).
