# Qwen3-1.7B LoopRes baseline reproduction

User plan: `/plm-shared/zhangleheng/LET/docs/tasks/261128-010500_loopres-qwen3-1.7b-repro/plan.md`.
Official source: `NUS-HPC-AI-Lab/LoopRes`, commit `f5315fd5221fb5a19469459eb03b272fe33b4121`.
Branch: `codex/loopres-qwen3-repro`. This workspace is independent of LET and InfiLoop.

<!-- minisgl-integration-261129 -->
## MiniSGL recurrent integration (2026-11-29 10:50 CST)

Huginn-2x and Ouro-2x now load directly in MiniSGL with the validated fused FP16
profile. Numerical/cache, continuous-batching, EOS accounting, actual32768-token
finite generation and HTTP checks passed. The fresh paired A100 measurements and
precision scope are in [the integration report](minisgl-recurrent.md).

The canonical checkpoint intent index now selects MiniSGL FP16. These four
prepared evaluations have not been submitted; the overall reproduction goal
remains paused. Its old frozen HF checkpoint/report controllers require fresh
inputs before resuming. The dated status snapshot below remains historical;
this change does not establish formal training completion or new model scores.
<!-- /minisgl-integration-261129 -->

<!-- current-verified-status -->
## Current verified status (2026-11-28 22:50 CST)

This is an incomplete reproduction. Prepared inputs and live controllers do not
establish completed training or benchmark results.

| Requirement | Verified state |
| --- | --- |
| Environment and native model/adapter validation | Passed:59 CPU and16 GPU parameterized test executions,0 failures/skips; distinct methods34/4. |
| Both raw SFT subsets,16k preparations, weights and benchmark assets | Complete; main235B dataset gives6515 updates at global batch32 for one epoch. |
| Corrected official MiniSGL MATH500 and code | Complete: MATH50080.80%; HumanEval base/plus76.22/72.56%; MBPP base/plus78.84/67.33%. Full original cases/samples and32768-token budget. |
| Required official native-HF MATH500 | Exact job `lr-261128101602-refevalctx` is Running; 256/500 saved replies. No full HF score claimed. |
| Both actual8GPU20-update smokes | Complete: exact scheduler Succeeded, worker exit0/SUCCESS,17 small root artifacts rehashed; both8-rank20-update runs finite, saved/reloaded, and native generate calls returned tokens. Early sample texts repeat; answer quality remains unverified by smoke. |
| Fresh Huginn/Ouro main runs | Both submitted: Huginn: queued; Ouro: queued. Logged formal updates: Huginn: 0/6515; Ouro: 0/6515. Fresh seed42/base; one epoch6515 updates, max_steps12000 upper bound, save4000/final6515. |
| Checkpoint/final benchmarks and scientific report | Prepared and gated; not executed. All five maths at4000/final and both code tasks at final remain required. |

The official reference used an8B teacher and12000 training updates; the new
baselines retain the requested235B teacher and6515-update one-epoch schedule.
See [reference comparison details](reference-comparison-addendum.md).
No numerical official training-loss log is present in the pinned checkpoint
bundle or checked-out source. Its availability question remains unanswered;
no official loss curve is fabricated.

Authoritative evidence:

- [Complete asset verification](../exp/tests/261128-093540_shared-proxy-assets-and-verified-base-cache/evidence/result-verification.json).
- [Native validation/source continuity](../exp/tests/261128-143035_complete-checkpoint-benchmark-submission-controller/evidence/validated-source-continuity.json).
- [Corrected official full evaluation](../exp/tests/261128-131525_official-full-reference-evaluation-with-verified-budget/evidence/result-verification.json).
- [Huginn22:49 CST exact-job scheduling diagnostic](../exp/tests/261128-224937_huginn-formal-exact-job-scheduling-diagnostics/evidence/diagnostic-conclusion.json) and [Ouro diagnostic](../exp/tests/261128-224937_ouro-formal-exact-job-scheduling-diagnostics/evidence/diagnostic-conclusion.json): both PENDING; no explicit wait reason exposed. The cause remains undetermined.
- [Historical18:10 CST queue diagnostic](../exp/tests/261128-181025_queued-eight-gpu-wait-reason-follow-up/evidence/diagnostic-conclusion.json): pending then, without an exposed reason; the worker started at19:46 CST.
- [Complete real eight-GPU smoke verification](../exp/tests/261128-094903_real-eight-gpu-twenty-step-baseline-smokes/evidence/result-verification.json) and [generation-check scope](../exp/tests/261128-094903_real-eight-gpu-twenty-step-baseline-smokes/evidence/generation-scope-clarification.json).
- Exact-job query ledgers are under each attempt's `evidence/`; controller
  `outputs/state.json` files are observations and never replace worker results.

Earlier sections below retain the dated experiment history, including failures
and superseded limitations. Their historical status must be read with this
snapshot and each attempt's immutable evidence.
<!-- /current-verified-status -->

## Model definitions and deviations from the plan's fallback

The plan gives the paper precedence over its fallback adapters/objectives.
[LoopRes v2, Appendix A.2](https://arxiv.org/html/2611.31094v2#A2) defines:

- Huginn: 7 prelude layers, 14 core layers repeated three times, 7 coda layers.
  The core input is `rho * previous_core_output + B * prelude_output`, with zero
  initial state, initial `rho=sqrt(1/5)`, and `B=I`. This is the paper's Parcae
  diagonal injection, rather than the plan's fallback concatenation adapter.
  Following [Parcae section4.1](https://arxiv.org/html/2604.12946#S4.SS1),
  the retention is `exp(-exp(log_step + log_rate))`, and the input injection is
  `exp(log_step) * B`. The positive learned time scale starts at one, the
  diagonal log rate initializes the specified retention, and B starts at I.
  Both learned vectors are retained rather than absorbing the time scale
  into another parameter. The injection matrix remains unconstrained. No extra input normalization is added,
  preserving the pretrained single-loop function. The injection is shared over
  core loops. Retention/time-scale are vectors (no decay), B is a matrix (0.01 decay).
- Ouro: all 28 layers repeated twice. Each loop output passes through the shared
  final RMSNorm before it is read by the next loop. The objective averages the
  two token cross-entropies uniformly; inference reads the final loop. The
  paper's retrofit removes the original learned exit gate.

Both execute 56 decoder layers per token, tie the original embeddings/head, and
retain separate KV slots for every physical-layer/loop pair. Native HF generate
and registered AutoModel checkpoint save/load are covered by CPU/GPU tests.

## Environment

Canonical `.venv-loopres` reuses the pinned PT image's torch 2.12 nightly, CUDA
13.2, FlashAttention 2.7.4.post1 and Triton 3.6.0. Transformers is exactly 4.52.4.
This intentionally exceeds upstream's torch metadata upper bound; actual CPU,
Triton forward/backward, FA2 packing and FSDP2 behavior must pass before training.
The separate `.venv-minisgl` does not modify this environment.

Workers use local `/tmp/<exact-job-id>` for TMPDIR, Triton and Inductor caches.
The image additionally needs its CUDA include directories in CPATH and
`TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas`; these are frozen in worker inputs.

## Serving and scoring

`scripts.serve_hf` provides `/generate_ids`, `/v1/models` for unchanged
`scripts.eval`, plus nonstreaming `/v1/chat/completions`. It uses registered HF
models and native generate with left-padded microbatches. Temperature, top-k,
top-p are applied in HF's order; every request owns its seeded torch.Generator.
Its sampled token is passed to native generation as the unique finite logit,
which preserves native cache/mask/EOS handling without using global RNG state.
Production evaluation uses the unmodified 0.6 / 0.95 / 20 / 32768 config.
No repeat detector, truncation, shortened budget, or replacement judge is used.
Tiny tests with shorter limits verify transport/sampling; they are not benchmark
results or a replacement for the required full official-checkpoint MATH500 run.

## Training gates and unresolved inputs

`configs/huginn_2x.yaml` and `configs/ouro_2x.yaml` preserve the user plan's
8 GPUs x batch 1 x gradient accumulation 4, seed42, one epoch and max12000.
The original trainer caps the packed one-epoch schedule at max_steps rather than
repeating data. The asset stage must report the actual number of optimizer
updates available before formal training is launched. The paper's Table7 uses
16 sequences per update; the user plan specifies 32. This is a recorded protocol
difference, not a silent hyperparameter change.

`scripts.train --stop-after 20` stops a smoke at 20 updates while keeping its
full-schedule learning rate. Each formal job must restart from fresh seed42.
Tiny one-rank FSDP2 checks do not satisfy the real 8-GPU, 16k, 20-update gate.
That gate also requires finite loss/gradients, pretrained initial-loss comparison,
peak memory and seconds/update, 12000-step projection, save/reload/inference.

All attempts have immutable inputs, checksums, exact control-plane ledgers and
separate scheduler/worker/artifact evidence. Failed attempts remain intact.
No M3, ordered_softor_decay or GLM-Gate implementation belongs to this task.

## Official code benchmark assets

Both full releases are downloaded and SHA256-verified on compute:
HumanEvalPlus-v0.1.10 has164 problems; MbppPlus-v0.2.0 has378 problems, matching
[the paper Table8](https://arxiv.org/html/2611.31094v2#A5).
Evidence: `exp/tests/261128-020847_evalplus-paper-count-correction/evidence/result-verification.json`.

The actual PT worker permits combined user/mount/network namespaces. Apptainer
is not preinstalled. The official non-setuid1.5.5 Debian package was downloaded
with the published SHA256 and extracted locally. Its loader requires
`libsubid.so.4`, absent from the image; the official Shadow4.13 ABI4 library was built in a project prefix. No working code sandbox or model code score
is claimed until original containment, clean environment and no-network flags
pass. The unified evaluator accepts both code benchmarks and an explicit
Apptainer binary; five focused adapter/grading tests pass.

Overnight sandbox limitation (before normal-proxy recovery): the Apptainer CLI starts after the ABI4 library and
project-local ELF RUNPATH repair, but original isolation flags have not passed
on the minimal trusted rootfs. The official EvalPlus Docker image cannot be
pulled through the configured proxy because registry-1.docker.io receives a
certificate for Facebook domains. TLS validation remains enabled. No official
code benchmark result is available, and code runtime support is still unproven.
Evidence: `exp/tests/261128-022750_apptainer-rpath-clean-reexec-check/evidence/goal-progress-audit.json`.

The official local-image builder successfully initialized the trusted test
rootfs, but the original isolation flags still returned255. A separate execution
matrix also returned255 for plain output, environment/network observation,
known exit status, and independent user-namespace chroot. This does not prove a
specific host-policy cause; actual code sandbox execution remains unverified.
Latest bounded evidence: `exp/tests/261128-024302_apptainer-payload-rootfs-isolation-matrix/evidence/blocked-audit.json`.


## Normal PT proxy recovery (2026-11-28 morning CST)

At the user's request, we consulted SP3O thread `allin` and LET thread
`查看代码库和 T 集群手册`. Both identify the general-proxy entry as
`source /plm-shared/.bashrc` followed by `proxy_on`, distinct from Codex transport.
SP3O's prior success concerned login-node W&B, not worker HF model downloads.
The earlier Zsh-path-only lookup missed this shared Bash entry.

A fresh isolated compute child loaded this entry without exporting its values
into the scheduler spec, argv or logs. It selects a different proxy from the
previous LET private `general_proxy` setting. The official SFT API returned200
at revision `8547d9e6095c7cb792a7c3503222db5694a5e01a`; GitHub returned200 and the
Docker registry returned its expected unauthenticated401 with valid TLS. The
base-model API request still had one connection failure. This is not a claim
that every endpoint or redirected file already works.

Verified diagnostic evidence:
`exp/tests/261128-093105_shared-bash-profile-proxy-health/evidence/result-verification.json`.
Active asset job: `lr-261128093540-shassets`, attempt
`exp/tests/261128-093540_shared-proxy-assets-and-verified-base-cache`.
Both SFT incomplete files have grown on compute, proving actual file transfer;
neither raw subset,16k preprocessing nor full asset completion is yet claimed.
The existing public Qwen3-1.7B-Base cache has been copied on compute into the
project checkpoint directory. Its3,441,185,608-byte weight matches the official
SHA256 `6df85b39330e5a425ee36253d0f894e4387e4f0a15b9c53cb467d668e6b3a841`.
Its revision is `ea980cb0a6c2ae4b936e82123acc929f1cec04c1`; small files match
cached Hugging Face Git blob metadata. Full copy provenance is in the active
attempt's `outputs/base-cache-provenance.json`. No source-cache files were changed.

The download child uses only normal HTTP(S) proxy variables from that loader,
the official HF endpoint and explicit localhost bypass. No direct public proxy
bypass, alternate mirror, Codex proxy or disabled TLS was used. The old failed
attempts remain intact. The complete reproduction goal is active and unfinished;
real8GPU smokes, official-checkpoint evaluations and both formal trainings remain.


## Gated follow-up control (2026-11-28 09:51 CST)

The official-checkpoint plus full500 MATH500 asset download runs independently
as `lr-261128094351-refmath`, so Phase3 can overlap the larger SFT preparation.
The two downstream jobs have frozen inputs/specs and are initially unsubmitted:
`lr-261128094902-refeval` (4GPU official native inference and full MATH500 through
minisgl when compatible plus mandatory nativeHF) and `lr-261128094903-smoke8`
(8GPU both required16k GA4twenty-update baseline smokes).

A login-control-only supervisor is running under
`exp/tests/261128-095106_gated-followup-login-supervisor`.
It polls only the two exact asset IDs, verifies scheduler completion separately
from exit0/SUCCESS/artifact hashes, then submits each corresponding frozen job
once. It also monitors and checks both downstream results. Unknown observations
cause another observation of the same job, never a workload restart. Ambiguous
submission is reconciled once against the exact deterministic ID. This process
runs no installs, preprocessing, model code or tests on the login node.

This does not start either formal training or satisfy the full reproduction
goal. The formal one-epoch/globalbatch32/max12000 schedule follows the original
trainer; actual packed counts determine its length. All final full benchmark
evaluations and plots remain required.


## Full output-budget correction (2026-11-28 10:15 CST)

The downloaded official checkpoint declares32768 maximum positions. Upstream
minisgl caps output at `context - input_length`, so requesting32768 output tokens
with its default context would silently shorten every prompt's budget. The
pinned evaluator now provisions65536 context positions, checks each actual
prompt plus the full32768 output budget before sending it, and rejects any
server log reporting a budget adjustment. This is an explicit serving-capacity
deviation from the default upstream context; weights, RoPE frequencies, sampling
and judges are unchanged. The checkpoint configuration itself is not modified.

The existing minisgl sequence override did not extend its RoPE table. Its model
configuration now consistently extends the RoPE cache when the serving context
is increased. A compute-only regression job passed both original-grading and
budget-rejection tests plus an actual A100 GPU check: the original RoPE prefix
is bitwise identical and extended boundary positions are finite. This verifies
configuration/cache behavior; full real-checkpoint500-problem evaluation is
still pending. Evidence:
`exp/tests/261128-101219_minisgl-full-output-budget-validation/evidence/result-verification.json`.

The old login supervisor was stopped before either downstream submission. The
unsubmitted evaluation intent was superseded by the corrected frozen attempt;
the unchanged8GPU smoke intent is retained. `exp/tests/LATEST_GATED_SUPERVISOR`
identifies the replacement. The full reproduction objective remains active.


## Official EvalPlus image and real isolation (2026-11-28 10:19 CST)

The normal shared proxy successfully built `docker://ganler/evalplus:v0.3.1`.
On the full official image, the original `--contain --cleanenv --net --network
none` flags ran successfully: only loopback was visible and download credentials
were absent. This supersedes the earlier minimal-rootfs execution limitation;
it does not establish a specific cause for the earlier255 exits. The image tag
currently contains Python package `evalplus==0.4.0.dev2`; that actual version is
recorded, while the fixed official problem releases remain164 HumanEval+ and378
MBPP+ problems. No package was silently replaced inside the image.

Attempt `exp/tests/261128-100117_official-evalplus-image-shared-proxy` remains
failed because its launcher-help probe required exit0; Python Fire printed the
correct usage and returned2. Both the image build and original isolation probe
had already returned0. The failed attempt and its image are preserved.
A separate offline recovery/verification job `lr-261128102310-coderef` copies
that image, validates the help behavior and executes all canonical references
through real EvalPlus with the original isolation flags. It publishes the
canonical sandbox only after both complete fixtures pass. These are toolchain
checks, never model benchmark scores. Full model code evaluation is still pending.


## Unmodified EvalPlus checker limitation (2026-11-28 10:43 CST)

All164 original HumanEval+ canonical programs execute through the original
sandbox and EvalPlus;163 pass and only HumanEval/32 is reported failed. A real
container diagnosis confirms that the unchanged reference satisfies every one
of its100 base and788 extra inputs at the original1e-4 tolerance. The checker's
`find_zero` special-oracle branch continues before recording success/progress;
the outer checker rejects its empty details and reports failure. This is a
checker bookkeeping false-negative, not a bad Newton reference. The initial
Newton hypothesis was disproved before any reference override was executed.

To retain the requested original scoring protocol, no oracle, problem, reference
program or production model score is patched or excluded. The full164-problem
denominator remains; this checker's theoretical HumanEval maximum is163/164.
Evidence includes the actual888 successful oracle checks and reproducible
empty-details failure:
`exp/tests/261128-104202_evalplus-original-judge-full-fixture-validation/outputs/original-checker32-diagnosis.json`.
The active full-suite validation also runs all378 original MBPP+ references.
Its fixture reports are toolchain evidence, never model benchmark scores.


Both full original-reference scoring commands returned0 and emitted every task:
HumanEval base/plus163/164 (the confirmed32 checker issue), MBPP base378/378
and plus377/378 (only Mbpp/255's large combinations stress case). The latter's
exact failure cause is not established; default resource limits remain intact.
The reference programs and all cases/oracles are unchanged. These raw outcomes
are retained. Requiring every canonical program to score100 was an extra probe
assumption, not a user requirement or a reason to change the production judge.

A separate artifact recovery/publication job `lr-261128105008-codepub` verifies
all542 original program/input/result identities, preserves the failed postcheck
attempt, copies and hashes the complete official image and rechecks original
isolation before publishing the canonical sandbox. Full proof is under
`exp/tests/261128-105008_evalplus-verified-original-runtime-publication`.
No trained-model code benchmark score is available yet.


## Code runtime published and verified (2026-11-28 10:58 CST)

`lr-261128105008-codepub` succeeded with exit0/SUCCESS and verified root artifact
hashes. The complete official sandbox is now
`data/benchmarks/evalplus-v0.3.1`; its manifest contains31,393 file/link entries.
Its copied checker hash matches the diagnosed original image, and the original
containment, clean environment and no-network flags passed again. Evidence:
`exp/tests/261128-105008_evalplus-verified-original-runtime-publication/evidence/result-verification.json`.

The optional-runtime condition in the user plan is now satisfied. Actual model
HumanEval+ and MBPP+ evaluations are therefore part of the remaining full scope:
164 and378 problems respectively, four samples/problem, original grading and
recorded limitations. They cannot be omitted on the obsolete overnight proxy
or minimal-rootfs failure. Reference fixtures above are not model scores. The
remaining mandatory model/data/math/smoke/formal training stages remain active.


## Real checkpoint evaluation and cache reuse (2026-11-28 11:15 CST)

The independent official checkpoint/full500 MATH500 asset job completed with
verified upstream LFS checksums and full task count. The gated4GPU job
`lr-261128101602-refevalctx` started. Original `scripts.infer` returned0 with
nonempty thinking/content and the boxed answer42 for17+25; its wall time was
190.21 seconds, including startup/generation. That is an inference check, not a
training-step measurement or a benchmark score. All four minisgl servers have
loaded the actual checkpoint and finished CUDA graph capture; full500 sampling
has begun. The subsequent mandatory nativeHF full500 run remains required.

The independent verified checkpoint was copied on compute into the full asset
job's missing HF local-dir download cache. All12 public files and public
commit/etag/timestamp metadata were checked; atomic `RENAME_NOREPLACE` succeeded.
This avoids a duplicate model transfer when the parent later requests the same
revision. The parent's frozen inputs, original snapshot download and upstream
LFS checks are unchanged. Evidence:
`exp/tests/261128-111410_verified-official-reference-download-cache-warmup/evidence/result-verification.json`.

The full SFT/16k preparation, both real8GPU training smokes, actual epoch/step
count measurement, both formal trainings and all prescribed final evaluations
and scientific plots remain unfinished.


## Official card comparison scope

The downloaded checkpoint's immutable model card states training on Qwen3-8B
replies and reports82.2% MATH500 at one sample. The user plan explicitly selects
Qwen3-235B-A22B for the new Huginn/Ouro main runs and prepares both datasets.
That plan is retained. Final tables must label the teacher mismatch; accuracy
differences across these checkpoints alone do not isolate architecture effects.
The model card and original repository eval.yaml both use2 samples for MBPP+;
HumanEval+ uses4. The earlier note incorrectly claimed4 for MBPP+: no config
or actual evaluation was changed. Preserve the original note's evidence and
read its corrected sample count in
`exp/tests/261128-101602_official-full-output-budget-math500-evaluation/evidence/reference-card-protocol-correction.json`.
The card hash and teacher fields in the earlier evidence remain valid.


## Official native-HF full code evaluation launched

The original isolated EvalPlus runtime is ready, so the conditional code
evaluation requirement applies. Job `lr-261128114128-refcode` independently
requests all HumanEval+164x4 and MBPP+378x2 generations (1412 total), using
the official pinned checkpoint and native-HF backend intended for new baselines.
It verifies the entire original sandbox and model files on compute, retains
original grading and known checker limitations, and never counts reference
fixture scores as actual model scores. No result is available at launch.
Attempt: `exp/tests/261128-114128_official-native-hf-full-code-evaluation`.
The existing SFT preparation and both-backend MATH500 jobs keep running.


## Official full MATH500: minisgl completed

Seed0, one sample on every one of500 pinned MATH500 problems scored
**85.4% (427/500)** with the original math_verify grader. The initial
argument/capacity check recorded max prompt814, requested output32768, and
context65536. A later exact-length regression found an overlap-scheduler
boundary bug; this score is historical pending a corrected full rerun.
This is the measured official checkpoint result, distinct from its model card
claim82.2%. The same job automatically moved to mandatory full native-HF
MATH500; that result is not yet available. Full reproduction remains incomplete.
Verified substage evidence:
`exp/tests/261128-101602_official-full-output-budget-math500-evaluation/evidence/minisgl-math500-result-verification.json`.


## Recurrent minisgl numerical validation submitted

The Huginn/Ouro inference adapter reuses existing physical layers and
per-invocation KV slots. Huginn retains learned diagonal retention plus dense
input injection; Ouro applies the shared final norm after every loop.
Job `lr-261128120756-minibase` checks independent HF full causal logits against
minisgl prefill and identical-prefix cached CUDA graph decode, on both trained-like
perturbed toy parameters and full1.7B base weights. Adapter use for final
benchmarks is conditional on passing. The mandatory full official native-HF
MATH500, all real training smokes and both formal trainings remain required.
Attempt: `exp/tests/261128-120756_recurrent-minisgl-independent-hf-numerical-validation`.


## Overlap output-length boundary correction

The first recurrent numerical validation failed its exact returned-token
assertion after prefill and cached-logit comparisons. Inspection identified
`finished = not req.can_decode`: overlapping scheduling already advances GPU
length one token ahead of delivered host replies. Stop on
`req.host_len >= req.max_device_len` after appending each reply instead.
The failed attempt and original85.4% MATH500 result are preserved. The earlier
budget check covered request arguments/capacity and missed actual delivered
length. New validation keeps the numerical tolerances and checks actual
non-EOS outputs at budgets1/2/3/16/32768. A corrected full minisgl MATH500
rerun is required; full native-HF MATH500 and code jobs keep running.
Correction evidence: `exp/tests/261128-101602_official-full-output-budget-math500-evaluation/evidence/minisgl-math500-budget-correction.json`.

Corrected validation submitted as `lr-261128123615-minilen`, with explicit
failed-attempt predecessor, unchanged numeric tolerances, and actual32768-token
delivery regression under65536 context. Attempt: `exp/tests/261128-123615_recurrent-inference-exact-output-budget-validation`.


## Both complete raw SFT subsets verified

All19,618,935,490 raw bytes from pinned dataset revision8547d9e are
downloaded and full-file SHA256-verified on compute for both235B and8B teacher
subsets, then atomically published at `data/LoopRes-Qwen3-SFT`. The worker
has entered235B16k preparation. Actual token counts, packing counts, full
preparation and all later training/evaluation requirements remain pending.
Evidence: `exp/tests/261128-093540_shared-proxy-assets-and-verified-base-cache/evidence/both-raw-sft-download-verification.json`.


## Training horizon follows the requested one-epoch schedule

The user plan specifies epochs1 and max_steps12000. The original trainer first
constructs the requested epoch data order, then slices that finite schedule at
max_steps. Thus12000 is an upper bound, not a requirement to repeat data.
The main runs retain8GPUs x batch1 x GA4, seed42 and one epoch. Actual packed
counts will determine the completed updates and LR horizon; the report will
show that duration separately from the requested12000-step throughput projection.
The previous note treating this as a mandatory user decision over-interpreted
the plan. Repeating data or changing GA would change the requested protocol.

The plan specifically requires full native-HF MATH500 validation. Full
HumanEval+/MBPP+ remain required with original counts, samples, max output and
EvalPlus judges; their generation backend can use the validated minisgl path
shared with the final baseline evaluations. An earlier choice to run full
native-HF code generation is not an additional user requirement. Any backend
replacement will preserve partial outputs and must wait for actual output-budget
and numerical validation before submitting the complete replacement.


## Full reference backend replacement

The optional native-HF code job `lr-261128114128-refcode` was exactly
stopped and reconciled as Stopped; all23 complete replies and all logs
are retained, with no complete score claimed. The frozen replacement requests
fresh MATH500500x1, HumanEval+164x4 and MBPP+378x2 on minisgl,1912 generations,
with the same pinned problems, sampling and original judges. Submission waits
for verified actual32768-token delivery and baseline numerical checks. The
mandatory full native-HF MATH500 job remains running. This frees4GPUs while
preserving the complete requested evaluation scope.
Stop evidence: `exp/tests/261128-114128_official-native-hf-full-code-evaluation/evidence/stopped-for-complete-minisgl-replacement.json`.

The final unsubmitted replacement intent is `lr-261128130425-refmc`,
which also retains original scripts.eval.main descriptor-limit initialization.
The prior125846 intent is preserved as superseded-before-submit.
Final intent: `exp/tests/261128-130425_corrected-official-minisgl-full-math-code-with-original-runtime`; submit only after the
exact-budget and four-case numerical validation are verified successful.


## Main235B16k dataset complete

All572,442 raw questions remain in the prepared dataset:2,712,079,394
tokens and2,629,750,128 labelled tokens. Seed42 greedily packs208,503 samples
at maximum length16384. Original8GPU x batch1 x GA4 gives6515 optimizer
updates in one epoch, capped above by max_steps12000. Main training remains
one epoch; report actual6515-update time separately from the12000-step
throughput projection. The8B subset is preparing, and full asset success,
both real training smokes and formal runs remain pending.
Evidence: `exp/tests/261128-093540_shared-proxy-assets-and-verified-base-cache/evidence/main235b-preparation-verification.json`.


## Independent budget and baseline numeric evidence

The corrected length case independently passed exact1/2/3/16/32768
non-EOS delivered-token checks and cached CUDA graph execution. The enclosing
validation job remains Failed: real Huginn cached decode had a top20 mean
difference0.0875 above the per-position0.08 threshold. No tolerance was relaxed
and the baseline minisgl adapter is not declared validated. These are separate
requirements: official LoopRes reference evaluation can consume the verified
shared-scheduler length component, while recurrent numerical diagnosis continues.
No failed worker SUCCESS marker is created or changed. Budget-only evidence: `exp/tests/261128-123615_recurrent-inference-exact-output-budget-validation/evidence/output-length-component-verification.json`.


## Full Phase2 complete and real8GPU smokes submitted

Job `lr-261128093540-shassets` is Succeeded with exit0/SUCCESS and all
root artifact hashes verified. Both raw SFT subsets, both16k preparations,
base/reference weights, all5 full math datasets, both original code problem
files and the original isolated sandbox are ready. The8B subset retains
572,442 of572,448 raw rows under the original filter, with3,102,342,942
tokens and241,914 packed samples. The main235B one-epoch schedule is6515
updates. The exact-ID supervisor automatically submitted the required
`lr-261128094903-smoke8`, both real8GPU20-update smokes, after verifying
this full asset result. No smoke or formal-training success is claimed yet.
Evidence: `exp/tests/261128-093540_shared-proxy-assets-and-verified-base-cache/evidence/result-verification.json`.

The active complete reference job is `lr-261128131525-refbudget`: all1912
new generations on the original official model path, with budget-only proof
explicitly scoped and the recurrent numerical failure retained. The previous
130425 intent is preserved as superseded-before-submit. Full native-HF
MATH500 and real8GPU training smokes continue separately.
Active attempt: `exp/tests/261128-131525_official-full-reference-evaluation-with-verified-budget`.

Independent precision diagnosis submitted as `lr-261128132914-numprobe`,
measuring native full/cached BF16/FP32 and minisgl on identical forced prefixes,
with original Qwen3 base as a control. It records distributions without
relaxing the current thresholds or declaring baseline minisgl validation.
Attempt: `exp/tests/261128-132914_recurrent-numeric-bf16-fp32-cache-control-diagnosis`.


## Native precision controls and inference arithmetic (2026-11-28 13:56 CST)

Numeric-control job `lr-261128132914-numprobe` completed with scheduler
Succeeded, exit0, SUCCESS and23 root artifact hashes verified. It does not
itself validate either baseline adapter. On the identical forced48 positions,
native HF BF16 cached-vs-full has mean0.03737/max0.25 for Huginn and
mean0.03711/max0.25 for the original Qwen3 base. Their largest single-position
means are0.08125 and0.13125, exceeding the mistaken per-callback0.08 mean
criterion. FP32 native cached/full agrees to max0.0000611. MiniSGL Huginn
cached-vs-FP32 mean0.04060 is comparable to native BF16-vs-FP32 mean0.04341.
The original Qwen3 base has much larger early random-prompt BF16/FP32 prefill
outliers (max7.297); all positions are retained in the diagnostic report.
Evidence: `exp/tests/261128-132914_recurrent-numeric-bf16-fp32-cache-control-diagnosis/evidence/result-verification.json`.

`test_minisgl_baselines.py` now applies the original mean limits to each
complete prompt's positions in both prefill and16-token cached decode, in
line with the original parity test's sequence mean. Numeric values remain
0.004/0.025/0.025 for toy mean/max/near-tie margin and0.08/0.5/0.25 for real
weights. Every point still receives the same maximum-error and near-tie
checks; no positions are discarded. Native HF generate's raw cached logits
are an additional independent reference alongside the retained full-forward
reference. Job `lr-261128134518-minicache` passed both perturbed toy cases
and real Huginn, then failed real Ouro prefill (max0.75, mean0.11110).
That whole job remains Failed and the recurrent backend is not activated.

Baseline-only `minisgl/models/loop/recurrent.py` now materializes the same
BF16 boundaries as HF: residual addition before FP32 RMS reduction,
normalized BF16 values before learned scale multiplication, and BF16 SiLU
before gated multiplication. This leaves original LoopRes serving and the
HF training models unchanged. New job `lr-261128135538-miniround` must pass
all four cases, native full/cached references, actual CUDA graph replay and
exact1/2/3/16/32768 non-EOS output counts before activation. No numerical
threshold is increased. The change is under validation, not yet proven to
resolve the real Ouro discrepancy.

## Prepared formal runs with the actual smoke gate

The complete requested fresh-seed42 formal inputs/specs are frozen at:
`exp/runs/261128-134849_huginn-fresh-seed42-one-epoch-training` and
`exp/runs/261128-134851_ouro-fresh-seed42-one-epoch-training`.
They retain8GPU/16k/GA4/global32, one epoch, max12000 upper bound and
save4000/final6515. They never resume the smoke weights. The compute worker
requires BOTH actual20-update training smokes, binds model/trainer/config
source and dependency manifests to those smokes, verifies all training data
and base weights, and checks every update, full checkpoints and final native
reload generation. Full benchmark evaluation remains a separate requirement.

The login-only once-only submission controller is live under
`exp/tests/261128-135135_real-smoke-gated-formal-submission-controller`.
It queries only the exact smoke job, verifies scheduler success separately
from worker/artifact validity, and submits each formal run once only after
both smokes pass. As of this record the smoke job is still Queued; neither
formal run has been submitted. The existing native-HF/reference evaluation
controller continues independently. Full reproduction remains active.

The remaining official-reference full AMC23/AIME25/AIME26/OlympiadBench
intent is frozen but unsubmitted at
`exp/tests/261128-135341_official-full-remaining-four-math-benchmarks`.
It requests all2275 original-protocol generations and retains the scoped
length proof without treating that proof's failed parent as successful.
No additional evaluation GPUs are occupied by this pending intent.


## Further native-operation matching and layout fix

Job `lr-261128135538-miniround` passed both toys and real Huginn but remains
Failed: real Ouro prefill had max0.59375/mean0.08177, still above the original
0.5/0.08 limits. The baseline adapter additionally preserves native HF's
BF16 cosine/sine cast, separate rotary products/sum, and separate Q/K/V and
gate/up GEMM widths. This reduces arithmetic differences without changing
model weights, architecture, test positions or tolerances.

The first new job `lr-261128140538-minirotary` failed CUDA graph warmup
before numerical validation: returning contiguous K from the new rotary broke
the KV store's requirement that K/V share the merged QKV row stride. The fix
writes the computed Q/K rotation back into the original views, preserving
that layout. New immutable job `lr-261128140846-ropelayout` is Running and
checks real Ouro first, then real Huginn and both perturbed toys, retaining
all independent native full/cached references and exact32768 output lengths.
The recurrent minisgl path remains unvalidated until all four cases pass.
All failed attempts, logs and inputs remain intact; no thresholds are raised.
HF model/trainer sources and the two prepared formal-training intents are
unchanged. The real8GPU smoke gate still controls formal submission.


## Production baseline backend decision (2026-11-28 14:17 CST)

The final optional inference experiment passed real Ouro's full-prefill checks
but failed the added native cached reference (max0.75). Independent Ouro
control job `lr-261128141237-ouroprobe` is Succeeded, exit0/SUCCESS and21
root artifact hashes verified. Native HF's own single-vs-batched BF16 cache
has max1.0; its FP32 cached/full maximum is0.0000429. Both saved BF16 full
and cached references recompute exactly. Current minisgl BF16 cached-vs-full
mean0.08503 also exceeds the unchanged0.08 criterion. The prototype therefore
has NOT passed, and no threshold is raised or failed result reclassified.

Production Huginn/Ouro evaluation will use the plan's requested native HF
adapter, already covered by registered-model save/reload/generation and
transport/sampling tests. The optional minisgl recurrent source, validation
CLI and registration/config changes are removed from the working branch;
all exact prototypes and failures remain in immutable attempt inputs/logs.
The last complete prototype is preserved under
`exp/tests/261128-141237_ouro-independent-bf16-fp32-cache-control-diagnosis/inputs/project`.
Resolution evidence is in that attempt's
`evidence/optional-prototype-resolution.json`. No minisgl baseline support
is claimed. The original official LoopRes minisgl path, verified exact output
length fix and65536 context support remain. Running/prepared jobs keep their
own frozen sources; no live or historical input is changed.

This removes an optional acceleration prototype, not any requested model,
training gate, benchmark or sample. Both formal trainings keep the same
native HF models and trainer source as the actual smoke attempt. The full
native-HF official MATH500 and full official maths/code evaluations continue.
The real8GPU20-update smoke gate still controls formal-training submission.
Full reproduction remains active and incomplete.


## Complete checkpoint evaluation pipeline prepared (2026-11-28 14:40 CST)

All four required native-HF evaluation inputs/specs are frozen, unsubmitted:

| Baseline | Checkpoint | Full tasks | Attempt |
| --- | --- | --- | --- |
| Huginn |4000|Five maths,2775 sample slots|`exp/runs/261128-142557_huginn-checkpoint4000-full-math-hf-evaluation`|
| Huginn |6515|Five maths plus both code sets,4187 slots|`exp/runs/261128-142559_huginn-checkpoint6515-full-math-and-code-hf-evaluation`|
| Ouro |4000|Five maths,2775 sample slots|`exp/runs/261128-142600_ouro-checkpoint4000-full-math-hf-evaluation`|
| Ouro |6515|Five maths plus both code sets,4187 slots|`exp/runs/261128-142601_ouro-checkpoint6515-full-math-and-code-hf-evaluation`|

Priority MATH500/AMC23/AIME25 finish first; AIME26/OlympiadBench follow, then
final-checkpoint HumanEval+/MBPP+. Every task retains all original problems,
repeats and seed0,0.6/0.95/20/32768 sampling and original graders. The original
client's identical-prompt/sample cache reuse, if any, is reported separately
from full required case/sample coverage, rather than excluding any case.

The login-only controller is live at
`exp/tests/261128-143035_complete-checkpoint-benchmark-submission-controller`.
It submits each job once after the parent is Running/Succeeded and checkpoint
trainer metadata, eight RNG states, sharded state metadata and a completed
logged optimizer update are present. Models/data/runtime bulk checks and
all evaluation execute on compute. It waits until both8GPU formal runs have
started or completed before introducing new4GPU evaluations. The remaining
full official four-math intent additionally waits for the corrected official
MATH500+code job's verified completion. No workloads are retried automatically.
This controller only submits; it does not declare training or benchmarks done.

Current native model/trainer/HF-server source is byte-identical to the
completed native validation: original JUnit has59CPU and16GPU parameterized
executions,0failed/0skipped, corresponding to34CPU and4GPU distinct test
methods. Earlier34/4 summaries counted method names, not parameterized cases.
Current context-budget adapter source also matches the completed2regressions
and actual GPU RoPE extent/prefix validation. Source-continuity evidence is
`exp/tests/261128-143035_complete-checkpoint-benchmark-submission-controller/evidence/validated-source-continuity.json`.
These checks do not replace actual8GPU smokes, formal training or benchmarks.
Standalone scientific plotting dependencies are already available in the
pinned training environment (Matplotlib3.10.8/NumPy2.1.0). Final plots and
report still require the actual complete training/evaluation data.


## Complete scientific report stage prepared (2026-11-28 15:03 CST)

The final report worker is frozen but unsubmitted at
`exp/runs/261128-145245_full-reproduction-result-audit-and-scientific-report`.
Its login-only gate is live under
`exp/tests/261128-145611_all-results-gated-final-report-controller`.
It requires exact Succeeded observations plus complete worker artifacts for
all ten dynamic jobs: real8GPU smokes, both formal runs, four checkpoint
benchmark jobs, corrected official MATH500+code, full official native-HF
MATH500 and remaining official four-math evaluation. Static environment,
asset and original runtime evidence are also checked on compute.

The compute report verifies root/nested/data/model/checkpoint manifests,
per-question mathematical sample counts and raw means, and original code
case/sample coverage and pass@1 recomputation. It exports the complete
training curves, measured throughput/memory, final benchmark comparison and
4000-to6515 mathematical comparison as PNG/PDF/SVG, with full CSV/JSON and
Markdown tables. No figure or score is fabricated at preparation time.

The report distinguishes final-loop Huginn CE from Ouro's two-loop mean CE,
uses the actual6515-update one-epoch schedule and separately projects12000
updates from measured smoke throughput, and labels teacher/backend differences.
The official checkpoint's unbundled training-loss series is not synthesized.
Original code-runtime/checker limitations and the excluded historical truncated
85.4% result are stated explicitly. A prepared scope flag about score
recomputation describes a required future step; its non-executed state is
clarified in `evidence/prepared-scope-field-clarification.json`.

Even after the report worker succeeds, root must inspect the actual scientific
figures and audit every user-plan requirement before marking the goal complete.
At this stage no report has executed, the real8GPU smokes remain Queued, and
both formal trainings are still unsubmitted. Full reproduction remains active.


## Official reference horizon checked against the pinned card

The canonical model card, SHA256-verified against the asset manifest,
explicitly states12,000 training updates on Qwen3-8B replies. Main baselines
retain the user-configured235B teacher, global32 and one epoch,6515 updates.
The card does not state the complete official optimizer/batch schedule.
Teacher and training-update exposure both differ and must accompany scores.
The pinned checkpoint bundle and checked-out source contain no numerical
training-loss series. The audit does not claim that an inaccessible external
dashboard cannot exist. Final publication must include
`docs/reference-comparison-addendum.md` alongside the report, without changing
original worker outputs or their manifests.
Evidence: `exp/runs/261128-145245_full-reproduction-result-audit-and-scientific-report/evidence/reference-training-horizon-and-loss-log-audit.json`.


## Corrected complete official MATH500 and code scores verified

Job `lr-261128131525-refbudget` is Succeeded with exit0/SUCCESS and all20
root artifact hashes verified; its24 nested output files were hashed and
checked on compute. All1912 fresh generations and all original cases/samples
completed with0.6/0.95/20/32768 sampling and65536 serving capacity.228 replies
actually reached32768 saved non-EOS tokens. No old MATH500 replies were reused.

| Complete benchmark | Cases x samples | Original score |
| --- | ---: | ---: |
| MATH500 |500x1|80.80%|
| HumanEval+ base / plus |164x4|76.22% /72.56%|
| MBPP+ base / plus |378x2|78.84% /67.33%|

This is the current corrected official reference. Historical85.4% remains
archived and is excluded from the final comparison. The score change is not
attributed to the one-token correction alone: these are distinct fresh runs
with a different concurrent benchmark mix and numerical/sampling execution.
Original code-grading limitations remain attached and scores are unadjusted.
Full native-HF MATH500, the remaining4official mathematical benchmarks, actual
8GPU smokes, both formal trainings and their full evaluations remain required.
Verification: `exp/tests/261128-131525_official-full-reference-evaluation-with-verified-budget/evidence/result-verification.json`.


## Compute-node capacity observation (2026-11-28 15:58 CST)

A bounded read-only1GPU observation, `lr-261128155517-hwcap`, succeeded with
exit0/SUCCESS and verified root files. Its actual hardware-reading body took
under one second. The observed node reports128 logical CPUs and
1003.25GiB physical memory; its assigned device
is an A100-SXM4-80GB. This probe's cgroup separately enforces8CPU and32GiB,
so host totals are not confused with resources assigned to the probe.

The observed host totals are above the smoke request's64CPU/512GiB. This does
not establish free resources, eight-GPU topology/availability, queue quota,
placement eligibility or the actual queue reason. No original smoke or formal
resource settings are changed on this evidence. The exact original8GPU smoke
remains Queued; mandatory native-HF MATH500 remains Running.
Evidence: `exp/tests/261128-155517_read-only-compute-node-hardware-capacity/evidence/result-verification.json`.


## Supplemental exact-job queue diagnostics (2026-11-28 16:50 CST)

The installed client's standard JobSchema omits raw condition fields. Two
separately frozen, preflight-validated, read-only observations queried only
`lr-261128094903-smoke8`: one status-field read, followed by an annotation-key
read because the returned conditions lacked a reason. Each made exactly one
GET through the same pinned2026.7.1 client and PT namespace. No unfiltered
response or credentials were saved; the normal audited controller remains
the scheduler-status authority.

The original response is PENDING, with two PENDING transitions at05:20:07/08UTC.
Neither condition contains a reason/message. The returned annotation and
metadata keys contain no scheduling hints. The installed API client has no
exact queue-quota method; broad job/node inventory was not queried. The actual
queue/placement cause remains unknown. The observed128CPU/1003GiB host totals
do not establish eight-GPU availability. Original smoke/formal resources and
all mandatory training/evaluation gates remain intact.

Conclusion and bounded filtered observations:
`exp/tests/261128-164851_queued-eight-gpu-scheduling-annotation-diagnostics/evidence/diagnostic-conclusion.json`.


## Final report copy with reviewed figures prepared (2026-11-28 16:56 CST)

The final compute-only packaging intent is frozen/rendered and unsubmitted:
`exp/runs/261128-165454_full-report-copy-with-reviewed-figures-and-reference-context`, job `lr-261128165454-reportpub`.
It requires the complete source report, source file hashes, and a root review
proof tied to actual inspection of all four PNG figures and review of scientific
labels/tables/reference context. Root must confirm the source report's exact
Succeeded state before submission. The required proof does not exist yet.

On compute it verifies/copies every report file, retains all PNG/PDF/SVG files
byte-for-byte, appends the frozen reference comparison addendum to a separate
report copy, includes the comparison-context audit and writes new provenance
and file hashes. Original worker outputs and manifests remain untouched.
No model or plotting code executes in this packaging stage. The current
prepared state is not a report result, image-review pass or goal completion.
Official training-loss availability remains a separate final-audit item.
Contract: `exp/runs/261128-165454_full-report-copy-with-reviewed-figures-and-reference-context/evidence/review-required.json`.


## Published validation-loss figure and missing training logs (2026-11-28 17:05 CST)

The pinned reference was downloaded as a complete snapshot without file filters;
its12 files contain no numerical training log. Public model metadata, the
[official README](https://github.com/NUS-HPC-AI-Lab/LoopRes) and the public
log search did not provide such a log. The web tool could not inspect the HF
revision tree directly, so this does not establish global or private-dashboard
absence. The existing human log-source question remains unanswered.

[Paper Appendix B.2, Figure9](https://arxiv.org/html/2611.31094v2) shows validation
loss minus SFT validation loss, averaging1000 steps per point, for2x/4x compute.
It is not treated as per-step training CE of the downloaded checkpoint.
Our planned Huginn/Ouro training curves and this published metric remain
separately labelled; no series is synthesized from the figure.
Evidence: `exp/runs/261128-165454_full-report-copy-with-reviewed-figures-and-reference-context/evidence/official-loss-public-source-check.json`.


## Actual eight-GPU submission payload checked (2026-11-28 17:31 CST)

The actual accepted client submission body requests one worker replica with
8GPU/64CPU/512GiB memory/64GiB shared memory, original queue/image/RDMA and
NORMAL priority1. No extra client node affinity, machine selector or retry
field is present. This checks the submitted payload, not server-injected queue
policy or free eight-GPU capacity. No resource or workload changes were made.
Evidence: `exp/tests/261128-094903_real-eight-gpu-twenty-step-baseline-smokes/evidence/submission-resource-shape-audit.json`.


## Verified real eight-GPU20-update smoke results (2026-11-28 20:10 CST)

Both baselines ran on the same node with8 A100-SXM4-80GB GPUs,16k sequences,batch1/rank,GA4 and seed42. The official one-epoch horizon stays6515;12000 is its upper cap.

| Model | Steady s/update | Peak allocated / reserved GiB | Projected6515 h | Projected12000 h |
| --- | ---: | ---: | ---: | ---: |
| Huginn | 15.51 | 20.38 / 24.96 | 28.06 | 51.69 |
| Ouro | 16.26 | 20.17 / 24.23 | 29.43 | 54.21 |

Throughput excludes the first two updates and checkpoint writing. Peak memory is the maximum across eight ranks including saves. Projections describe training-update compute; queue and benchmark wall time remain separate.

Huginn initial base/retrofit token CE is1.01247/1.32572; Ouro is1.01247/5.68912. Logged step1/20 CE is1.31206/1.18650 for Huginn and5.54470/4.02973 for Ouro. All40 logged updates and gradient norms are finite. Huginn reports final-loop CE; Ouro reports the uniform mean of its two loop CEs, matching [paper Appendix A.2](https://arxiv.org/html/2611.31094v2#A2). The higher Ouro initial loss is retained in the record.

Both original functional native-generate checks passed after actual checkpoint reload. Inspecting the raw128-token samples shows prompt repetition for Huginn and repeated characters for Ouro. These samples do not validate correct answering or converged quality. Original pass flags and outputs remain intact; the full fresh training and complete benchmarks are still required.

Formal submissions: `lr-261128134849-fthuginn` and `lr-261128134851-ftouro`. Both use fresh base weights and seed42; the20-step smoke weights are never resumed. Their submit receipts match their frozen spec hashes and clean shared-CLI provenance. The once-only formal-submission controller exited normally after both submissions; the checkpoint and report controllers remain responsible for subsequent gates.


## Paper-aligned rerun activated (2026-11-29)

The user explicitly requested fixing disk quota and switching both baselines to8B teacher/global16/12000 actual steps, followed by complete MiniSGL evaluation. The current authoritative execution record is [paper-aligned-baselines.md](paper-aligned-baselines.md). Both new SFT jobs have been submitted, the quota-accounted168GiB checkpoint reservation is verified, and a new login-only once-only evaluation controller is live. Historical235B/global32/6515 records and old unsubmitted evaluation intents are retained as history; do not restart their controllers.


## Rolling checkpoint policy (2026-11-30)

The user changed both baselines to save every1000 optimizer updates and retain only the latest complete checkpoint. New saves are staged, validated and atomically published before old checkpoint removal. The4000-step intermediate evaluation is cancelled; final12000-step five-maths/two-code evaluation remains. The current configs and helpers implement save_steps1000/save_total_limit1. Validation is submitted on compute with synthetic states confined to node-local scratch. Its exact job and status are recorded in `exp/runs/PAPER_BASELINE_CHECKPOINT_POLICY.json`; a login-only observer records the final result and never launches training. Formal training remains failed pending a new storage plan covering runtime logs as well as checkpoints.
