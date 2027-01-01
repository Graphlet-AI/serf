# Scratchpad

## Background and Motivation

### Task: Contrastive Embedding Fine-Tuning for Entity Resolution

In entity resolution, blocking recall forms the hard theoretical upper bound on end-to-end recall: any true match pair that blocking fails to co-cluster into a shared block can never be presented to the downstream LLM matcher. Profiling on the Leipzig and DeepMatcher benchmarks revealed that missed pairs during blocking accounted for over 59% of all missed pairs.

While general-purpose sentence transformers like `BAAI/bge-small-en-v1.5` provide strong off-the-shelf semantic embeddings, they are trained on broad retrieval/STS corpora. Domain-specific entity resolution involves specialized titles, abbreviations, model numbers, and catalog texts. Drawing patterns from [Graphlet-AI/eridu](https://github.com/Graphlet-AI/eridu), this task introduces contrastive fine-tuning (`serf fine-tune`) to adapt the sentence transformer representations using labeled matches and negatives. This produces tighter semantic clusters for entities without requiring complex custom classifier heads, preserving fast FAISS-based semantic blocking.

### Task: GEPA Prompt Optimization Given Improved Semantic Blocking

Contrastive fine-tuning (`serf fine-tune all`) produced a unified embedding checkpoint (`data/models/fine-tuned-all-bge-small-contrastive`) that significantly improves blocking performance across all 5 benchmark datasets:

- +4.99% overall holdout blocking recall lift (1,688 -> 1,782 recovered gold pairs).
- Amazon-Google experienced a massive +23.58% recall jump (0.6705 -> 0.9062), recovering 83 previously unreachable gold pairs.
- Downstream candidate pairs presented to the LLM matcher decreased by 13.1% overall (and by 28.2% on DBLP-ACM, 20.8% on DBLP-Scholar), demonstrating much tighter clusters.

Simultaneously, split budgets in `config.yml` were resized to target 35 validation examples (rather than the old 4-6 examples), resolving the validation saturation and selection noise observed in early GEPA runs (where <26% of validation gains transferred to holdout).

With the new blocking representations producing tighter blocks with higher recall, the goal of this task is to run GEPA to optimize the DSPy per-dataset matching prompts against the actual blocks produced by the improved blocking pipeline, measuring true generalization on held-out evaluation splits.

The first GEPA optimization run on `dblp-acm` (student `openai/gpt-oss-120b-maas`, teacher
`gemini/gemini-3.5-flash-lite`) completed with exit 0 but produced nothing usable: the saved program
`data/gepa_logs/dblp-acm-first/dblp-acm_gepa.json` still holds the original `BlockMatch`
instructions. The goal of this task is to find and fix why the run could not learn anything, then
start a clean run that actually has optimization signal.

The DBLP-ACM reference point remains the raw (unoptimized) baseline: Precision 0.9353 /
Recall 0.4748 / F1 0.6299.

## Key Challenges and Analysis

1. **The valset could not score anything.** `sample_blocked_splits` took train blocks first and left
   val/holdout with the leftover loose records; `chunk_records` then packed those random records
   into synthetic blocks. Random chunks contain almost no true duplicate pairs, and pair-level F1 of
   an empty gold set is 0.0, so all 9 candidate programs tied at 0.0 and GEPA kept candidate 0.
   On DBLP-ACM the leftovers were also nearly empty: 81 train blocks / 1 val record / 0 holdout.
2. **The Vertex access token was static.** `_create_vertex_maas_lm` minted one service-account token
   and handed it to `dspy.LM` as `api_key`. Tokens live about an hour; 215 rollouts in the last
   quarter of the run failed with 401 `ACCESS_TOKEN_EXPIRED`, adding spurious zeros.
3. **Output truncation.** 257 warnings about `max_tokens=8192` truncation, plus the
   `Failed to unpack prediction and trace` warnings that follow from it.
4. **Constraints to preserve.** The double `openai/openai/` publisher prefix is required by Vertex's
   OpenAI-compatible endpoint; a raw `ya29.` token must still be accepted as-is; splits must stay
   disjoint by entity id; `train_blocks` counts blocks while `val_records`/`holdout_records` count
   records.

### Contrastive Embedding Fine-Tuning Analysis

1. **Split Separation (Rule 1)**: Must strictly segregate `train`, `val`, and `holdout` match groups. The evaluator passed to `SentenceTransformerTrainer` for checkpoint selection (`load_best_model_at_end`) must use `val_records`, and the final comparison must be measured on `holdout_records`.
2. **Negative Pair Mining**: ER datasets are bipartite with high class imbalance. Mining negatives by drawing random cross-source pairs outside ground truth (default ratio 3.0 negatives per positive) provides hard contrastive signal.
3. **Loss Functions**: Support `ContrastiveLoss` (margin-based distance), `OnlineContrastiveLoss` (focusing only on hard negatives and hard positives), `MultipleNegativesRankingLoss` (in-batch negatives), and `CoSENTLoss`.
4. **Dual Evaluation**: Measure both pair-classification metrics (cosine F1, accuracy, average precision) and downstream blocking recall via `evaluate_blocking` on the holdout split before and after training.
5. **Instruction Prompt Preservation**: BGE embeddings require the prompt prefix (`models.embedding_prompt`) which must be applied consistently across training pairs, evaluator pairs, and blocking inference.

### GEPA Prompt Optimization Under Improved Blocking Analysis

1. **Alignment with Blocking Improvements**: The blocks presented to the student LM (GPT OSS 120b) and teacher LM (Gemini 3.8 Flash) must reflect the tighter clusters and higher-recall groupings generated by the improved blocking models. Supporting `--blocking-model` and `--blocking-strategy` in `serf train` and `train_dataset` allows GEPA to optimize directly against the fine-tuned contrastive embedder (`data/models/fine-tuned-all-bge-small-contrastive`) or configured strategy.
2. **State Isolation**: `run_log_dir` must hash the blocking model and blocking strategy in addition to the instructions and split sizes, preventing candidate programs and validation scores from different blocking representations from colliding in `data/gepa_logs`.
3. **Validation & Holdout Resolution**: With the updated split sizes (35 validation examples, 35 holdout examples), GEPA has enough granularity (3% per example) to prevent premature saturation and selection overfitting.
4. **Autonomous Execution in Background**: GEPA optimization over dozens of rollouts takes wall-clock time; executing in tmux with proper logging ensures non-blocking, reliable progress without terminal timeouts.

## High-level Task Breakdown

### GEPA Prompt Optimization Given Improved Blocking Task

1. Add `--blocking-model` and `--blocking-strategy` support to `train_dataset` in `src/serf/dspy/train.py`, defaulting to fine-tuned contrastive checkpoint `data/models/fine-tuned-all-bge-small-contrastive` if present or config `models.embedding`.
2. Update `run_log_dir` in `src/serf/dspy/train.py` to include `blocking_model` and `blocking_strategy` in its state directory fingerprint.
3. Add `--blocking-model` and `--blocking-strategy` options to `serf train` CLI in `src/serf/cli/main.py`.
4. Add `--blocking-model` option to `serf benchmark` CLI in `src/serf/cli/main.py` for symmetry.
5. Write and update unit tests in `tests/test_train.py` and `tests/test_cli.py`.
6. Launch GEPA training (`serf train`) on target datasets (e.g. `amazon-google` and `dblp-acm`) using the improved blocking model in a tmux background session.
7. Record validation and holdout scores in `experiments/gepa-tuning-results.md` and `.cursor/scratchpad.md`.
8. Run `pytest`, `ruff check --fix`, `ruff format`, `zuban check src tests`.
9. Commit, push, and update PR #23.

### Contrastive Embedding Fine-Tuning Task

1. Refine `src/serf/embedding/fine_tune.py`:
   - Enforce strict split hygiene (val evaluator for trainer, holdout evaluator only for pre/post benchmark).
   - Support `OnlineContrastiveLoss` and `CoSENTLoss` alongside `ContrastiveLoss` and `MNRL`.
   - Align text extraction with `Entity.text_for_embedding` and `Entity.json_for_embedding`.
   - Pass `prompts` argument to `SentenceTransformerTrainingArguments` and evaluator to keep BGE instruction prefix consistent.
   - Emit standard `VERDICT: ...` line and silence noisy HTTP logs per `train-sentence-transformers` skill.
2. Update unit tests in `tests/test_fine_tune.py` and CLI tests in `tests/test_cli.py`.
3. Run contrastive fine-tuning on benchmark dataset (`dblp-acm`), measuring holdout metrics and blocking recall delta.
4. Run comparison across loss types or datasets if informative.
5. Record benchmark results in `experiments/embedding-contrastive-finetuning.md` and update `scratchpad.md`.
6. Run unified cross-dataset contrastive fine-tuning (`serf fine-tune all`) across all 5 benchmark datasets.
   - Evaluated on 1,885 holdout gold pairs across all datasets.
   - Overall blocking recall lifted from 0.8955 to 0.9454 (+0.0499 delta, recovering 94 previously unreachable gold pairs).
   - Candidate pairs for the matcher decreased by 13.1% (144,531 down to 125,608).
7. Run `pytest`, `ruff check --fix`, `ruff format`, and `zuban check src tests`.
8. Commit, push, and update PR #23.

### Previous Tasks (Historical)

1. Tests first: starvation and normal cases for the split sampler, mocked token-refresh tests.
2. Rewrite `sample_blocked_splits` to partition whole blocks, val and holdout budgets first.
3. Add `VertexRefreshingLM` and wire it into `create_lm`.
4. Update `prepare_dataset_splits`, the `serf optimize` CLI, and the README.
5. Verify the real Vertex `max_tokens` ceiling with a live probe, then raise `models.max_tokens`.
6. `pytest` (excluding live suites), `ruff format`, `ruff check --fix`, `zuban check`.
7. Live smoke: student call, forced-expiry refresh, teacher call, DBLP-ACM split sizes.
8. Commit each logical change, push, document the failed run, update PR 21.
9. Start a fresh GEPA run and confirm non-zero val scores early.

## Current task: apply BENCHMARKS.md lessons to the per-dataset signatures

`BENCHMARKS.md` records measured discriminativeness, agreement-on-matches against
agreement-on-near-misses, and real match/mismatch examples per dataset. The per-dataset DSPy
signatures in `serf.dspy.dataset_signatures` were written from the _literature_ before that
profiling existed, so several of their instructions are now contradicted by measurement. The
task is to move the measured findings into the signature docstrings and field descriptions and
prove the F1 change with an A/B on identical samples.

Contradictions found by reading the two side by side:

| Dataset        | Signature currently says                     | BENCHMARKS.md measured                                                                                                                            |
| -------------- | -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| dblp-acm       | year within one year                         | year agrees on 100% of matches, 12.8% of near misses; the headline mismatch is a conference paper and its journal version, differing only in year |
| dblp-acm       | judge venue semantically                     | venue is a five-row bijection; the crosswalk is known exactly                                                                                     |
| abt-buy        | compare model numbers for equality           | equality finds 47% of matches, containment after stripping all separators finds 82% at a 2.5% false positive rate                                 |
| abt-buy        | price cannot decide a match                  | 61.5% of matches within 25% against 20.1% of near misses, when both sides have one                                                                |
| amazon-google  | price cannot decide a match                  | 79.9% within 25% against 24.0%; the most useful non-title attribute of any product dataset here                                                   |
| amazon-google  | (nothing about codes)                        | only 15% of pairs carry a code, so looking for one is wasted effort                                                                               |
| walmart-amazon | different model numbers are evidence against | true, but Amazon's `modelno` is often descriptive text (`high power`, `with csr`), so the value has to be checked first                           |
| walmart-amazon | an incompatible category matters             | category agrees on 4.4% of matches against 2.2% of near misses and Walmart's is frequently wrong; it is noise                                     |
| dblp-scholar   | years should agree within a year             | Scholar writes `2002.0`, so string comparison agrees on 0% and numeric comparison on 99.96%                                                       |

Protocol: `serf benchmark --signature-mode per-dataset --sample-records 1000 --seed 42
--max-iterations 1`, all five datasets, baseline arm measured before the edit and improved arm
after, same samples and same blocking. One iteration isolates the signature from the multi-round
merge cascade.

### Result: the findings help on three datasets and hurt on two

Five arms, same sample and seed throughout. Where an arm left a prompt byte-identical the DSPy
completion cache replayed it exactly, which is what makes the arms comparable at all.

| Dataset        | baseline | vetoes | +coverage | +condensed | +additive | adopted    | delta   |
| -------------- | -------- | ------ | --------- | ---------- | --------- | ---------- | ------- |
| dblp-acm       | 0.9568   | 0.9799 | 0.9883    | 0.9883     | 0.9883    | **0.9788** | +0.0220 |
| dblp-scholar   | 0.9192   | 0.8893 | 0.9026    | 0.8966     | 0.8811    | **0.9189** | -0.0003 |
| abt-buy        | 0.8038   | 0.7747 | 0.8226    | 0.8226     | 0.8226    | **0.8413** | +0.0375 |
| amazon-google  | 0.7521   | 0.6971 | 0.7661    | 0.7661     | 0.7661    | **0.7619** | +0.0098 |
| walmart-amazon | 0.8921   | 0.8000 | 0.8507    | 0.8696     | 0.8551    | **0.8905** | -0.0016 |
| mean           | 0.8648   | 0.8282 | 0.8661    | 0.8686     | 0.8626    | **0.8783** | +0.0135 |

The first arm wrote each measured agreement rate in as a hard rule and lost 3.7 F1 points,
almost all of it recall, because an agreement rate is not a coverage rate. `modelno` decides
Walmart-Amazon when present and is unusable on 31.8% of its gold pairs; Amazon-Google's
`manufacturer` is unusable on 82.2%; Abt-Buy's price on 79.4%; Scholar omits the year on 54.1%
of rows. Stating the first number without the second turns a decider into a vetoer, and the
matcher rejects every pair that could not take the test. DBLP-ACM was the one dataset that
improved on the first arm, and it is the one whose constraint holds on _every_ gold pair.

Two prompts also contradicted themselves, which is the same bug twice: Abt-Buy called code
containment near-decisive and then told the matcher to reject a code differing by a trailing
character, which is exactly what containment matches (`MDREX55WH` in `MDREX55WHI`);
Walmart-Amazon said to compare title-extracted codes character by character and illustrated it
with `cb40` against `cb400a`, a truncation only containment resolves.

DBLP-Scholar and Walmart-Amazon never recovered across four framings, so they keep the shorter
literature prompt with a note in the docstring saying why. Their quirks are mostly corruption an
LLM reads through unaided — mojibake, `2002.0`, collapsed whitespace — so naming them buys no
capability and costs length and rejection pressure. The last arm also moved the
one-attribute-difference rule out of the shared block rules and into the three docstrings that
gained from it, which is what finally returned those two datasets to parity.

Adopted: three datasets up, two at parity, precision up on all five, mean **+0.0135 F1**. Recorded
in `experiments/per-dataset-signature-baseline.md` and summarised in the README.

## Project Status Board

- [x] Tests for block-partitioned splits and token refresh
- [x] `sample_blocked_splits` partitions blocks with val/holdout reserved first
- [x] `VertexRefreshingLM` refreshes service-account tokens with a safety margin
- [x] `prepare_dataset_splits`, CLI, and README updated
- [x] `models.max_tokens` raised to 32768 after a live endpoint probe
- [x] 226 tests pass; ruff and zuban clean
- [x] Live smoke: refresh path exercised, DBLP-ACM splits are 59 / 7 / 15 blocks
- [x] Commits pushed to `cursor/gpt-oss-student-gepa-66f9`
- [x] Failed first run recorded in `experiments/gepa-dblp-acm-first-run.md`
- [x] Per-run GEPA `log_dir` so runs stop resuming each other's state
- [x] Fresh run started in tmux session `gepa-dblp-acm-v2`; iteration 0 valset score 0.4109 over 7/7
- [ ] GEPA v2 run finishes and produces an optimized program to compare against F1 0.6299
- [x] Baseline benchmark report for all five datasets, generic vs per-dataset signatures
- [x] Blocking recall traced as the real cap on recall; three blocking bugs found and fixed
- [x] `serf blocking-sweep` added: scores embeddings on co-blocked gold pairs, no LLM calls
- [x] Nine embeddings swept over all five full datasets; `BAAI/bge-small-en-v1.5` wins
- [x] `models.embedding` / `models.embedding_prompt` set to the winner, docs reconciled
- [x] LOW / HIGH embedding tiers added, selectable with `serf benchmark --embedding-tier`
- [x] Large candidates chosen from MTEB clustering and swept; no large model is worth the CPU
- [x] JSON all-fields blocking strategy added; loses on 27 of 30 cells, kept off by default
- [x] `dspy.XMLAdapter` block loss found and fixed: 6 of 33 blocks parsed, now 29 of 33
- [x] 1K abt-buy sample run on both tiers; LOW F1 0.9038, HIGH F1 0.8963
- [x] Public ER leaderboard located and SERF placed against it in the README
- [x] Magellan and DeepMatcher technical reports converted to Markdown under `docs/papers/`
- [x] `serf profile-benchmark` added: Spark SQL EDA over the five benchmarks
- [x] `BENCHMARKS.md` written: lessons from both reports plus a page per dataset
- [x] `serf mteb-rank` added: scores candidates on any MTEB category from the `mteb/results` dataset
- [x] Measured which MTEB category predicts blocking recall; clustering +0.0165, PairClassification +0.5714
- [x] Five matching-category candidates swept; `GIST-large-Embedding-v0` best ever at 0.9031 mean
- [x] `--blocking-strategy union` added: name and JSON blockings kept together, not swapped
- [x] Distinct blocked-pair accounting so overlapping blocks do not double-bill the matcher
- [x] Union measured on all five datasets: 0.8765 to 0.9284 mean recall for 1.76x the pairs
- [x] BENCHMARKS.md findings moved into the per-dataset signatures and typed field descriptions
- [x] Six-arm prompt A/B on identical samples: mean F1 0.8648 to 0.8783, precision up on all five
- [x] Findings adopted only where they beat the prompt they replaced; the other two say why in-prompt
- [x] Regression tests pin each adopted instruction to the measurement that forced it
- [x] LOW / HIGH tiers removed; one blocking embedding, `BAAI/bge-small-en-v1.5`, always
- [x] `assets/DSPy-Flex.md` written from four sources, every API claim checked against dspy 3.3.1
- [x] `serf prompts` added: renders each signature's instructions, fields and XML skeleton, no LLM call
- [x] Pre-GEPA prompt report captured for all five signatures plus the shared one
- [x] `serf train` added: GEPA over the per-dataset signature with an enumerating feedback metric
- [x] `DatasetMatcher` loads a trained program; `serf benchmark --trained-prompts` measures it
- [x] Empty-block scoring hole fixed in both `er_metric` and the new dataset metric
- [x] 517 tests pass; ruff, ruff format and zuban clean
- [x] Remaining three datasets rerun at `--max-iterations 3`; all five now measured at 1 vs 3
- [x] Iteration finding written up: recall up on all five, precision down on all five, mean F1 -0.0895
- [x] Merge/expansion closure identified as the cause and demonstrated with the repo's own functions
- [x] Live `serf train` smoke run on DBLP-ACM: validation 0.9848 -> 1.0000, program saved
- [x] `serf prompts --trained` and `serf benchmark --trained-prompts` verified against the saved program
- [x] HTML-entity parse failure found by the training run and fixed in `RepairingXMLAdapter`
- [x] Rewrote README to be clean, human-centric, and technically precise without agentic filler
- [x] Implement short-form embedding fine-tuning via contrastive learning for labeled datasets (CLI `serf fine-tune`)
- [x] Add tests for dataset generation, loss, and CLI command
- [x] Verified with pytest, ruff, zuban
- [x] Port and adapt research documentation from PR #19 (`docs/MISSION.md`, `docs/CODING_STANDARDS.md`, `docs/ID_INVARIANTS.md`, `docs/RESEARCH_LOOP.md`)
- [x] Add "Read These First" to `CLAUDE.md`, update `README.md` and `docs/SERF_LONG_SHOT_PLAN.md` with doc cross-references
- [x] Run test suite, linters, and type checks
- [x] Push branch and open new PR #24 based on `cursor/embedding-contrastive-finetune-66f9`
- [x] Add `--blocking-model` and `--blocking-strategy` to `train_dataset`, `serf train`, and `run_log_dir`
- [x] Add `--blocking-model` to `serf benchmark`
- [x] Unit tests for blocking model/strategy in `tests/test_train.py` and `tests/test_cli.py`
- [x] Vertex AI rate limit retry handler with exponential backoff and safe token refresh in `VertexRefreshingLM`
- [x] Launch GEPA training on `amazon-google` and `dblp-acm` with improved blocking in tmux session `gepa-train`
- [x] Configure teacher model to `gemini/gemini-4-argon` with `models.teacher_reasoning_effort: "medium"` in `config.yml` and `src/serf/dspy/lm.py`
- [x] Complete GEPA training with improved blocking model and record validation & holdout metrics in `experiments/gepa-tuning-results.md`
- [x] Configure `gemini/gemini-4-neon` teacher with `models.teacher_reasoning_effort: "large"` (`reasoning_effort="high"`) and run 5-dataset GEPA training + disjoint holdout evaluation
- [x] Update teacher model to `gemini/gemini-helium` (`models.teacher_reasoning_effort: "large"`, `reasoning_effort="high"`) and run 5-dataset GEPA training + disjoint holdout evaluation
- [x] Upgrade `gemini/gemini-helium` teacher to maximum (`xhigh`, `thinkingLevel="xhigh"`) reasoning effort and rerun 5-dataset GEPA training + disjoint holdout evaluation
- [x] Add Dataset 1 (`opensanctions-pairs`) and Dataset 2 (`usorg-bench`) to `config.yml`, `src/serf/eval/benchmarks.py`, `src/serf/dspy/schemas/`, `src/serf/dspy/dataset_signatures.py`, and test suite
- [x] Run baseline holdout benchmark (`serf benchmark --eval-split holdout --max-iterations 3 --signature-mode per-dataset`) on `opensanctions-pairs` and `usorg-bench`
- [x] Run contrastive embedding fine-tuning (`serf fine-tune`) on `opensanctions-pairs` and `usorg-bench`
- [x] Run GEPA prompt optimization (`serf train`) with `gemini/gemini-helium` (`xhigh`) teacher and evaluate on disjoint holdout splits for `opensanctions-pairs` and `usorg-bench`
- [x] Final verification: linters, typecheck, tests, commit, push, update PR

## Executor's Feedback or Assistance Requests

- **GEPA Prompt Optimization with Improved Contrastive Blocking**:

  - Wired `--blocking-model` and `--blocking-strategy` into `serf train` CLI and `train_dataset`.
  - Added `--blocking-model` to `serf benchmark` CLI.
  - Included blocking model and strategy in `run_log_dir` SHA-256 fingerprinting so training cache/logs never collide across different embedding or blocking setups.
  - Implemented exponential backoff retry in `VertexRefreshingLM` for Vertex AI MaaS 429 / ResourceExhausted rate limit errors with up to 6 retry attempts.
  - Strengthened `_is_auth_error` to catch `invalid_api_key` and litellm's client-level token sync.
  - Set `optimize.num_threads: 16` in `config.yml` (`src/serf/dspy/optimize.py`, `src/serf/dspy/train.py`) to run 16 concurrent I/O-bound LLM calls.
  - Fine-tuned `data/models/fine-tuned-dblp-acm-bge-small-contrastive` on `dblp-acm` (holdout blocking recall 0.9961, reducing matcher candidate comparisons by 29% from 26,735 to 18,969).
  - Set `models.request_timeout_seconds: 90` in `config.yml` and added exponential backoff retry for transport errors, timeouts, and rate limits in `VertexRefreshingLM`.
  - Configured `dspy.settings.configure(max_errors=100)` in `optimize_module`.
  - Updated `models.teacher` to `"gemini/gemini-4-argon"` and added `models.teacher_reasoning_effort: "medium"` in `config.yml` and `src/serf/dspy/lm.py`.
  - Parallelized `score_on_examples` in `src/serf/dspy/train.py` with `ThreadPoolExecutor` (`optimize.num_threads: 16`).
  - Disabled `mlflow.autolog.log_traces_from_compile` in `config.yml` to eliminate SQLite trace-logging connection pool bottlenecks during multi-threaded GEPA compilation.
  - Completed GEPA training on `dblp-acm` with the fine-tuned contrastive blocking model (`data/models/fine-tuned-dblp-acm-bge-small-contrastive`), student `openai/gpt-oss-120b-maas`, and teacher `gemini/gemini-4-argon` (`medium` reasoning effort):
    - Validation F1 improved from **0.9842** (Candidate 0) to **0.9915** (Candidate 2, +0.0073, Pareto frontier **0.9955**, 33 of 35 validation blocks at 1.0000).
    - Holdout F1 (36 blocks, 1,100 held-out records): `serf train` end-to-end holdout evaluation improved from **0.9803** (Candidate 0) to **0.9849** (Candidate 2, **+0.0046**); a second independent pass scored **0.9836** vs **0.9789** (-0.0048, within ~0.01 LLM run-to-run variance; both prompts scored 1.0000 on 30 of 36 holdout blocks).
    - Saved winning program to `data/trained_prompts/dblp-acm_gepa.json` and recorded results in `experiments/gepa-tuning-results.md`.
  - Completed GEPA training on `abt-buy` (`data/models/fine-tuned-abt-buy-bge-small-contrastive`, 22 train / 25 val / 25 holdout examples):
    - Validation F1 improved from **0.8791** (Candidate 0) to **0.9761** (Candidate 2, **+0.0970**, Pareto frontier **0.9891**).
    - Disjoint holdout F1 improved from **0.9152** to **0.9517** (**+0.0365**).
    - Saved winning program to `data/trained_prompts/abt-buy_gepa.json`.
  - Completed GEPA training on `amazon-google` (`data/models/fine-tuned-amazon-google-bge-small-contrastive`, 66 train / 35 val / 35 holdout examples):
    - Validation F1 improved from **0.8253** (Candidate 0) to **0.9236** (Candidate 3, **+0.0983**, Pareto frontier **0.9290**).
    - Disjoint holdout F1 improved from **0.8213** to **0.8982** (**+0.0769**).
    - Saved winning program to `data/trained_prompts/amazon-google_gepa.json`.
  - Completed GEPA training on `walmart-amazon` (`data/models/fine-tuned-walmart-amazon-bge-small-contrastive`, 140 train / 35 val / 42 holdout examples):
    - Validation F1 improved from **0.8745** (Candidate 0) to **0.9471** (Candidate 2, **+0.0726**, Pareto frontier **0.9709**).
    - Disjoint holdout F1 improved from **0.8785** to **0.9533** (**+0.0748**).
    - Saved winning program to `data/trained_prompts/walmart-amazon_gepa.json`.
  - Completed GEPA training on `dblp-scholar` (`data/models/fine-tuned-dblp-scholar-bge-small-contrastive`, 119 train / 35 val / 44 holdout examples):
    - Validation F1 improved from **0.6016** (Candidate 0) to **0.9685** (Candidate 1, **+0.3669**, Pareto frontier **0.9807**).
    - Disjoint holdout F1 improved from **0.6661** to **0.9577** (**+0.2916**).
    - Saved winning program to `data/trained_prompts/dblp-scholar_gepa.json`.
  - Set `kwargs.setdefault("num_retries", 0)` in `VertexRefreshingLM.__init__` (`src/serf/dspy/lm.py`) so `dspy.LM`'s inner retry loop does not multiply `VertexRefreshingLM.forward`'s outer retry loop (`4 * 7 = 28` attempts).
  - Disabled `mlflow.autolog.log_traces` and `mlflow.autolog.log_traces_from_eval` in `config.yml` so `serf train` exits immediately after holdout evaluation without hanging in MLflow's `atexit` trace exporter.
  - Opened pull request #27 on branch `cursor/gepa-tuning-contrastive-blocking-66f9`.
  - Addressed PR #30 review feedback:
    - Kept `openai/gpt-oss-120b-maas` as student (`models.student`) and updated teacher (`models.teacher`) to `gemini/gemini-4-neon` (`medium` reasoning effort), removing all `gpt-6-luna` / `OPENAI_API_KEY` additions.
    - Removed `benchmarks.require_disjoint_eval` and made excluding training and validation records from the evaluation loop unconditional (`select_eval_split` filters out `train` and `val` records before blocking/matching on `--eval-split all`, `serf benchmark` unconditionally rejects any split or sample overlapping `train` or `val`, and `exclude_training_from_eval` always filters evaluation pairs and gold pairs).
  - Completed new 5-dataset GEPA training run with `gemini/gemini-4-neon` as teacher configured at `models.teacher_reasoning_effort: "large"` (`reasoning_effort="high"`, `models.teacher_request_timeout_seconds: 360`) on branch `cursor/gepa-neon-training-66f9`:
    - `dblp-acm`: validation F1 `0.9845 -> 0.9949` (`+0.0104`, Pareto front `1.0000`), disjoint holdout F1 `0.9863 -> 0.9891` (`+0.0028`).
    - `abt-buy`: validation F1 `0.9125 -> 0.9688` (`+0.0563`, Pareto front `0.9797`), disjoint holdout F1 `0.9075 -> 0.9569` (`+0.0494`).
    - `amazon-google`: validation F1 `0.8241 -> 0.8430` (`+0.0189`, Pareto front `0.8789`), disjoint holdout F1 `0.8121 -> 0.8562` (`+0.0441`).
    - `walmart-amazon`: validation F1 `0.8576 -> 0.9495` (`+0.0919`, Pareto front `0.9654`), disjoint holdout F1 `0.8528 -> 0.9686` (`+0.1158`).
    - `dblp-scholar`: validation F1 `0.5784 -> 0.9585` (`+0.3801`, Pareto front `0.9675`), disjoint holdout F1 `0.6671 -> 0.9661` (`+0.2990`).
    - 5-dataset mean F1: validation `0.8314 -> 0.9429` (`+0.1115`), disjoint holdout `0.8452 -> 0.9474` (`+0.1022`), surpassing the Argon teacher run on 4 of 5 datasets (`dblp-acm`, `abt-buy`, `walmart-amazon`, and `dblp-scholar`).
  - Completed new 5-dataset GEPA training run with `gemini/gemini-helium` as teacher configured at `models.teacher_reasoning_effort: "large"` (`reasoning_effort="high"`, `max_tokens: 65536`, `models.teacher_request_timeout_seconds: 360`) on branch `cursor/gepa-helium-training-66f9`:
    - `dblp-acm` (`--max-metric-calls 155`): validation F1 `0.9847 -> 0.9887` (`+0.0040`, Pareto front `0.9898`), disjoint holdout F1 `0.9879 -> 0.9908` (`+0.0029`, surpassing Neon `0.9891` and Argon `0.9849`).
    - `abt-buy` (`--max-metric-calls 155`): validation F1 `0.9077 -> 0.9771` (`+0.0694`, Pareto front `0.9885`, surpassing Neon `0.9688` and Argon `0.9761`), disjoint holdout F1 `0.9225 -> 0.9527` (`+0.0302`).
    - `amazon-google` (`--max-metric-calls 320`): validation F1 `0.8300 -> 0.8555` (`+0.0255`, Pareto front `0.8828`, surpassing Neon `0.8430`), disjoint holdout F1 `0.8028 -> 0.8527` (`+0.0498`).
    - `walmart-amazon` (`--max-metric-calls 480`): validation F1 `0.8811 -> 0.9227` (`+0.0416`, Pareto front `0.9374`), disjoint holdout F1 `0.8784 -> 0.9199` (`+0.0415`) while preserving valid block partition semantics.
    - `dblp-scholar` (`--max-metric-calls 320`): validation F1 `0.5758 -> 0.9616` (`+0.3858`, Pareto front `0.9687`, surpassing Neon `0.9585`), disjoint holdout F1 `0.6825 -> 0.9565` (`+0.2740`).
    - 5-dataset mean F1: validation `0.8359 -> 0.9411` (`+0.1053`, Pareto front mean `0.9534`), disjoint holdout `0.8548 -> 0.9345` (`+0.0797`).
  - Upgraded `gemini/gemini-helium` teacher to maximum (`xhigh`) reasoning effort (`models.teacher_reasoning_effort: "xhigh"` mapped to LiteLLM `thinkingConfig: {"thinkingLevel": "xhigh", "includeThoughts": True}`, registered `gemini/gemini-helium` in `litellm.model_cost` with `"supports_xhigh_reasoning_effort": True`, included `teacher_reasoning_effort` in `run_log_dir` SHA-256 fingerprint, and pinned `dspy<3.4.0` so `dspy.LM` uses LiteLLM rather than `lm15` which clamps `xhigh` to `high`) and reran 5-dataset GEPA training:
    - `dblp-acm` (`--max-metric-calls 320`): validation F1 `0.9861 -> 0.9890` (`+0.0029`, Pareto front `0.9907`), disjoint holdout F1 `0.9817 -> 0.9874` (`+0.0057`).
    - `abt-buy` (`--max-metric-calls 155`): validation F1 `0.9181 -> 0.9695` (`+0.0514`, Pareto front `0.9758`), disjoint holdout F1 `0.9125 -> 0.9610` (`+0.0485`, highest `abt-buy` holdout F1 across all teacher runs).
    - `amazon-google` (`--max-metric-calls 320`): validation F1 `0.8082 -> 0.8521` (`+0.0439`, Pareto front `0.8830`), disjoint holdout F1 `0.8262 -> 0.8368` (`+0.0106`).
    - `walmart-amazon` (`--max-metric-calls 480`): validation F1 `0.8941 -> 0.9038` (`+0.0098`, Pareto front `0.9327`), disjoint holdout F1 `0.8547 -> 0.9019` (`+0.0472`).
    - `dblp-scholar` (`--max-metric-calls 320`): validation F1 `0.5667 -> 0.6512` (`+0.0845`, Pareto front `0.6723`), disjoint holdout F1 `0.6836 -> 0.7379` (`+0.0543`).
    - 5-dataset mean F1 (`xhigh`, strict block-partition outputs): validation `0.8346 -> 0.8731` (`+0.0385`, Pareto front mean `0.8909`), disjoint holdout `0.8517 -> 0.8850` (`+0.0332`).
  - Pinned `"dspy-ai>=3.0.3,<3.4.0"` and `"dspy>=3.0.3,<3.4.0"` in `pyproject.toml` because `dspy>=3.4.0` introduced `lm15`, which clamps Gemini `xhigh` reasoning effort to `high` and rejects the Vertex MaaS double-publisher model path `openai/openai/gpt-oss-120b-maas` in `dspy 3.5.0`.
  - Added Dataset 1 (`opensanctions-pairs`, Smith et al., NeurIPS 2026 Evaluations and Datasets Track, `arXiv:2603.11051`, 3,000 entity-disjoint analyst-judged pairs = 6,000 records, 1,956 gold pairs) and Dataset 2 (`usorg-bench`, `tensorust/usorg-bench@v1.0.1`, 4,760 entity-disjoint pairs = 9,520 records, 2,025 gold pairs):
    - Configured split budgets in `config.yml` (`opensanctions-pairs`: `3600 / 1200 / 1200` yielding `111 / 40 / 38` usable examples; `usorg-bench`: `6000 / 1200 / 1200` yielding `184 / 40 / 38` usable examples).
    - Added downloaders and DeepMatcher-format `data.zip` builders (`_build_opensanctions_zip`, `_build_usorg_bench_zip`) and string-typed CSV loading (`_STRING_COLUMNS` for `zip5`, `identifiers`, and `birth_date`) in `src/serf/eval/benchmarks.py`.
    - Added typed record schemas in `src/serf/dspy/schemas/opensanctions_pairs.py` (`OpenSanctionsLeftRecord`, `OpenSanctionsRightRecord`, `OpenSanctionsPairsCandidate`) and `src/serf/dspy/schemas/usorg_bench.py` (`UsorgLeftRecord`, `UsorgRightRecord`, `UsorgBenchCandidate`).
    - Profiled both datasets via Spark SQL (`serf profile-benchmark`) and added `OpenSanctionsPairsBlockMatch` and `UsorgBenchBlockMatch` to `src/serf/dspy/dataset_signatures.py`.
    - Updated `tests/test_benchmarks.py`, `tests/test_dataset_schemas.py`, `tests/test_dataset_signatures.py`, `tests/test_splits.py`, and `tests/test_fine_tune.py` (791 passed).
  - Measured baseline 3-iteration end-to-end holdout benchmarks (`serf benchmark --eval-split holdout --max-iterations 3 --signature-mode per-dataset --concurrency 8`), ran contrastive embedding fine-tuning (`serf fine-tune`), and completed GEPA prompt optimization (`serf train`) with `gemini/gemini-helium` (`xhigh`) teacher on both new datasets (`seed=42`, `0%` train/val overlap):
    - **`opensanctions-pairs`** (`1,200` holdout records, `460` gold pairs):
      - **Baseline 3-iteration holdout benchmark** (raw `bge-small-en-v1.5` + untrained signature): Precision **0.9953**, Recall **0.9239**, **F1 0.9583** (`425` TP, `2` FP, `427` scored pairs).
      - **Contrastive fine-tuning** (`serf fine-tune opensanctions-pairs --epochs 2 --batch-size 16`): holdout cosine F1 `0.9492 -> 0.9566` (`+0.0075`), holdout blocking recall `0.9217 -> 0.9239` (`+0.0022`).
      - **Contrastive blocker + untrained signature (3-iteration holdout)**: Precision **0.9977**, Recall **0.9304**, **F1 0.9629** (`+0.0046` over raw baseline, `428` TP, `1` FP).
      - **GEPA prompt optimization (`serf train`, `111` train / `35` val / `39` holdout blocks, `--max-metric-calls 320`)**: validation F1 `0.9830 -> 0.9855` (`+0.0025`, Candidate 1, Pareto frontier `0.9944`, `32/35` val blocks at `1.0000`), single-pass holdout block F1 `0.9729 -> 0.9753` (`+0.0023`), 3-iteration holdout pair F1 `0.9432` (Precision `0.9881`, Recall `0.9022`). Saved to `data/trained_prompts/opensanctions-pairs_gepa.json`.
    - **`usorg-bench`** (`1,201` holdout records, `321` gold pairs):
      - **Baseline 3-iteration holdout benchmark** (raw `bge-small-en-v1.5` + untrained signature): Precision **0.9759**, Recall **0.7570**, **F1 0.8526** (`243` TP, `6` FP, `249` scored pairs).
      - **Contrastive fine-tuning** (`serf fine-tune usorg-bench --epochs 2 --batch-size 32`): holdout cosine AP `0.9460 -> 0.9608` (`+0.0148`), holdout blocking recall `0.7259 -> 0.7757` (`+0.0498`, `233 -> 249` gold pairs, `-18.2%` missed gold pairs, `-3.4%` candidate pairs).
      - **Contrastive blocker + untrained signature (3-iteration holdout)**: Precision **0.9721**, Recall **0.7601**, **F1 0.8531** (`+0.0005` over raw baseline, `244` TP, `7` FP).
      - **GEPA prompt optimization (`serf train`, `186` train / `35` val / `38` holdout blocks, `--max-metric-calls 640`)**: validation F1 `0.9306 -> 0.9360` (`+0.0054`, Candidate 11, Pareto frontier `0.9698`, `18/35` val blocks at `1.0000`), single-pass macro-block holdout F1 `0.9046 -> 0.8870`, and **3-iteration end-to-end holdout pair F1 `0.8627` (`+0.0101` over baseline and `+0.0096` over contrastive untrained; Precision `0.9919`, Recall `0.7632`, `245` TP, `2` FP — cutting false positives by 71.4%)**. Saved to `data/trained_prompts/usorg-bench_gepa.json`.

- **Research & Architecture Documentation Port from PR #19**:

  - Analyzed PR #19 (`cursor/serf-long-shot-plan-system-b0d4`) against current working branch (`cursor/embedding-contrastive-finetune-66f9`).
  - PR #19 contained 4 high-value foundational documentation files:
    1. `docs/MISSION.md`: Project mission, 4 core claims, scaling argument, hard constraints, and paper roadmap.
    2. `docs/CODING_STANDARDS.md`: Engineering philosophy, anti-patterns, Spark dataflow conventions, adapted to document Zuban static type checking.
    3. `docs/ID_INVARIANTS.md`: Specification of the identifier-conservation contract, MDM lowest-ID master convention, stripping/restoring block-local mapped integers, and two-phase recovery.
    4. `docs/RESEARCH_LOOP.md`: Karpathy-style research loop, evaluation protocols, metric set, cost accounting per 1,000 records, and experiment registry E1-E8 (cleaned up stray characters from original PR).
  - Also ported the "Read These First" orientation block into `CLAUDE.md`, added the documentation summary table to `README.md`, and added the document relationship table to `docs/SERF_LONG_SHOT_PLAN.md`.
  - Discarded outdated/conflicting components from PR #19:
    - Outdated `src/serf/cli/main.py` changes (from March 2026, which lacked modern options like `--signature-mode`, `--trained-prompts`, `--eval-split`, etc.).
    - Deletion of `docs/QUICKSTART.md` (which remains current and useful).
    - Deletion of Zuban typechecking hook from `.pre-commit-config.yaml` and `CLAUDE.md`.
    - Stale speculative embedding model suggestions (`microsoft/harrier-oss-v1-0.6b`), which were superseded by BGE small and contrastive fine-tuning.

- **Embedding fine-tuning design**:

  - Module `serf.embedding.fine_tune` created to support contrastive fine-tuning using `SentenceTransformerTrainer` with `ContrastiveLoss` (or `MultipleNegativesRankingLoss`).
  - Labeled dataset generation from benchmark datasets: pairing entities across sources based on labels (matches as positive pairs label 1.0, non-matches/hard-negatives as negative pairs label 0.0).
  - Uses `BAAI/bge-small-en-v1.5` as default base model (modern small embedding) instead of intfloat.
  - CLI `serf fine-tune` with arguments for `--dataset`, `--model`, `--output-dir`, `--epochs`, `--batch-size`, `--learning-rate`, `--margin`, `--loss`, etc.
  - Evaluation via `BinaryClassificationEvaluator` and clustering/blocking evaluation on holdout.

- **The HIGH tier needs a decision.** The instruction was to default HIGH to a bge model after
  trying intfloat. `intfloat/multilingual-e5-large-instruct` was measured and lost (0.8705 mean
  blocking recall against LOW's 0.8765), so HIGH is `BAAI/bge-large-en-v1.5` at 0.8665. But
  `mixedbread-ai/mxbai-embed-large-v1` measured best of every large model at 0.8842 and is also
  faster than bge-large. If HIGH is meant to be "the best large model" rather than "the bge large
  model", change one line in `config.yml`.
- **Nothing large beats LOW by enough to matter.** mxbai is the only large model ahead of the 33M
  default, by 0.0077 mean blocking recall for six times the CPU. Two of the four large models are
  behind it. The LOW default should stay the default. _(Superseded below.)_

- **The HIGH tier now has a clear answer.** Selecting candidates on MTEB PairClassification instead
  of clustering surfaced `avsolatorio/GIST-large-Embedding-v0`, which beats the configured
  `bge-large-en-v1.5` on both recall and speed: 0.9031 against 0.8665 mean blocking recall, 250s
  against 315s. It is the first large model to dominate HIGH on both axes, so `models.embedding_high`
  is a one-line change away from being strictly better. Left unchanged pending a decision, because
  changing HIGH invalidates the recorded end-to-end abt-buy comparison. _(Resolved below: the tier
  was removed rather than repointed.)_

- **The tier question is closed: there is no HIGH tier.** Every measurement above said the large tier
  was the worse setting — 0.8665 against 0.8765 mean blocking recall, 0.8963 against 0.9038 end-to-end
  F1 on abt-buy, at six times the embedding CPU — so `--embedding-tier` only ever offered a way to
  make a run slower and less accurate at once. `models.embedding_low` / `models.embedding_high` and
  the CLI option are gone; `models.embedding` now names `BAAI/bge-small-en-v1.5` literally. Swapping
  in `GIST-large-Embedding-v0` is still the one-line change it always was, just without a second
  runtime code path to keep honest.

- **Union blocking is off by default and the default may be wrong.** It gains +0.0520 mean blocking
  recall over name-only on all five datasets, and over +0.10 on both product datasets, for 1.76x the
  pairs the matcher must judge. Pairs are LLM calls, so this is a spend decision rather than a
  technical one. The sensible middle is per-dataset: union on walmart-amazon and amazon-google,
  name-only on dblp-acm where it buys 0.0021 for twice the comparisons.

- The v2 run is deliberately left running; do not kill tmux session `gepa-dblp-acm-v2`.
  Log: `/opt/cursor/artifacts/gepa_dblp_acm_v2.log`, output: `data/gepa_logs/dblp-acm-v2`.
- Two of the seven DBLP-ACM val blocks (the 100-record ones) still fail with
  `Adapter JSONAdapter failed to parse the LM response` and score 0, which caps the achievable
  valset score. Worth investigating separately: either cap `er.blocking.max_block_size` for
  optimization or make the adapter fallback more forgiving.
- A val block that happens to contain no gold pairs still scores 0.0 under `er_metric`, because
  `f1_score` returns 0.0 for an empty gold set. One of the seven DBLP-ACM val blocks is in that
  position. It is a constant drag on the average rather than a blocker, but if future runs look
  flat this is the first thing to revisit.

- Every recorded F1 number predates the blocking fixes and the embedding change, so all of them
  understate the current pipeline, worst on amazon-google and walmart-amazon. Re-running the LLM
  baselines costs real inference spend, so it needs a decision rather than an assumption. Related
  open calls: whether to flip the default `--signature-mode` from `generic` to `per-dataset`, and
  whether `er.max_iterations` should be per-dataset given dblp-scholar's precision collapse at
  three passes.

## Lessons

- **Experimental guidelines now live in `.cursor/rules/ml-experiments.mdc`.** Fifteen rules, each
  tied to the incident in this repo that motivated it, with the split-contamination rule first.
  `CLAUDE.md` carries the one-paragraph version under "Critical Rules" because Claude Code does not
  read `.cursor/rules/`. Every factual claim in it is re-derived by
  `/opt/cursor/artifacts/verify_rule_claims.py` (12/12 reproduce) rather than trusted from the
  writeups.
- **`_scaled_budgets` can still starve validation, and this is unfixed.** Writing the rule above
  surfaced it: `sample_random_splits` fills val first, but when the requested budgets exceed the
  dataset `_scaled_budgets` scales all three _proportionally_, so a dominant train budget zeroes
  evaluation — `_scaled_budgets(4910, 200, 200, 10**9)` returns `(0, 0, 4909)`, which is exactly the
  1-record-val failure from the first GEPA run coming back through another door. Latent only because
  the configured budgets are of similar size; Abt-Buy's 2,173 records already scale 1000/1000/2000
  down to `(543, 543, 1086)`. Not fixed because honoring fill order under scaling would cut Abt-Buy's
  train split from 1,086 records to 173, which is a planner decision, not a cleanup. The function's
  docstring asserts both "val is never starved" and proportional scaling; the second wins.

- **Benchmark with `--max-iterations 3`, always.** Standing instruction from the planner. The earlier
  prompt A/B arms used `--max-iterations 1` to keep the six runs affordable, which measures a
  single-pass pipeline rather than the shipping one and makes those F1 numbers incomparable to the
  README and `experiments/` figures. Three is also the `er.max_iterations` config default and the
  CLI default, so the flag is belt-and-braces rather than an override. It is for comparability, not
  because it scores better: measured on all five datasets it costs 0.0895 mean F1 against one
  iteration.

- **A later ER round is priced in precision, and the price scales with what already merged.**
  Three iterations raised recall on all five datasets and lowered precision on all five; only
  Abt-Buy and DBLP-ACM come out ahead on F1. `merge_matched_entities` collapses each connected
  component, and `expand_pairs` then asserts every cross pair between two merged components, so one
  wrong pair between components of a and b records costs a x b false record pairs. DBLP-Scholar
  loses 0.4846 F1 because Google Scholar holds several records per publication, so its components
  are large: 299 round-3 decisions were scored as 1,080 record pairs, 776 of them false. Merging a
  lot is not the problem — DBLP-ACM sheds 46.6% of its entities in one round and amplifies 1.01x.
  Merging into large components is.

- **Pick the baseline arm by its prompts, not by its label.** The first version of the 1-vs-3
  iteration chart compared the three-iteration runs against the per-dataset arm of the original
  signature A/B, which ran the pre-profiling prompts. That mixes a prompt change into an iteration
  comparison and it flipped a conclusion: Amazon-Google looked like a +0.0664 gain and is actually a
  -0.0301 loss. The correct baseline is `sig_final2`, the adopted-prompt arm, and it is verifiable
  rather than assumed — because DSPy's cache is prompt-keyed, each three-iteration run's round-1
  predicted-pair count reproduces the one-iteration arm exactly (466 / 374 / 243 / 62 / 272).

- **`f1_score` returns 0.0 when both sets are empty, which is wrong for a feedback metric.**
  `precision` returns 0.0 on an empty prediction, so a block with no true pair scored zero for
  emitting nothing — the only correct answer available. Both `er_metric` and the per-dataset metric
  now special-case that as 1.0. Left alone it teaches GEPA to guess.

- **Extracting a shared module can be cheaper than breaking an import cycle.** `serf.dspy.train`
  needs `typed_sides` from `serf.match.dataset_matcher`, and the matcher needs to load what training
  saved. Putting the loader in `train` would cycle, so the path and loader live in
  `serf.dspy.trained`, which depends only on `dataset_signatures` and `config`.

- **GEPA's `auto` budget barely shrinks with the example count.** `auto=light` asked for 404 metric
  calls on 8 train + 6 val examples and still 388 on 2 + 2, because the budget is driven by the
  candidate count rather than the set size. What changes is the wall time per rollout: the 8/6 run
  averaged 32s per rollout and projected 3.6 hours, the 2/2 run averaged 1.7s and finished in 11
  minutes. Shrink the sets to make a smoke run affordable, not the preset.

- **Pre-commit silently skips untracked files.** `pre-commit run --files <new file>` reports nothing
  and passes until the file is `git add`ed. A new Markdown file will look prettier-clean when it is
  not. Also: `pre-commit run --all-files` reformats long-committed Markdown that predates the hook,
  so check `git status` afterwards and revert files the change did not touch.

- **`config.get(key)` raises `KeyError` for a missing key; it does not return `None`.** It returns a
  default only when one is passed as the second argument. A test that a config key is gone has to use
  `pytest.raises(KeyError)`, not `assert config.get(key) is None`.

- **A tuning knob whose every setting but the default measured worse is not a knob, it is a trap.**
  The LOW / HIGH embedding tiers cost a CLI option, four config keys and a second runtime code path
  so that a user could opt into 0.0100 less mean blocking recall for six times the embedding CPU.
  Configure the alternative candidates in the sweep lists where the sweep can measure them; do not
  promote a losing option into the runtime interface.

- **An agreement rate is not a coverage rate, and only the pair of them licenses a veto.** Writing
  every measured "agrees on X% of matches against Y% of near misses" into the prompts as a rule cost
  3.7 mean F1, almost all of it recall, because the attribute is frequently missing: `modelno` is
  unusable on 31.8% of Walmart-Amazon's gold pairs, `manufacturer` on 82.2% of Amazon-Google's,
  price on 79.4% of Abt-Buy's. DBLP-ACM improved on that arm and is the only dataset whose
  constraint holds on 100% of gold pairs with 0% missing. Always pair a discriminativeness claim in
  a prompt with "and here is what to do when it is absent".
- **Read a new prompt rule against the example that is supposed to prove it.** Two signatures
  contradicted themselves on their own worked examples: Abt-Buy called code containment
  near-decisive and then said to reject codes differing by a trailing character, which is
  `MDREX55WH` inside `MDREX55WHI`; Walmart-Amazon said to compare title codes character by character
  and illustrated it with the truncation `cb40` against `cb400a`. Both were measured findings turned
  into rules that fight each other.
- **A rule true of every dataset can still belong in only some of the prompts.** The
  one-attribute-difference finding holds on all five, but "so compare that field exactly" is only
  safe where the field is present. Shared, it cost DBLP-Scholar and Walmart-Amazon recall; moved
  into the three docstrings that gained from it, it returned those two to parity.
- **More measured detail is not monotonically better.** DBLP-Scholar and Walmart-Amazon lost F1
  under four framings of their own profiling and kept the shorter literature prompt. Their quirks
  are corruption an LLM reads through unaided, so naming them adds length and rejection pressure
  without adding capability. Record why a prompt was left alone, in the prompt, or the next reader
  reads it as unfinished work.
- **The DSPy completion cache makes prompt A/Bs both safe and cheap.** It is keyed by the full
  prompt, so a changed docstring is always a cache miss and no arm can contaminate another, while an
  unchanged one replays byte for byte: three datasets reproduced 0.9883 / 0.8226 / 0.7661 exactly in
  16 seconds across three arms. The corollary is that editing a signature while a run is in flight
  silently changes the arm of any dataset that imports afterwards, so finish edits first.
- **Blocking recall is a hard ceiling, so measure it before blaming the LLM.** 2,060 of 3,479 missed
  gold pairs across four full runs were pairs never placed in the same block, against 594 the matcher
  actually looked at and rejected. A blocking-only sweep needs no LLM calls, so it costs CPU time
  instead of inference spend, and it isolates the question completely.
- **Check that a cap cannot swallow the parameter it guards.** `nlist = min(n // target, sqrt(n))`
  makes `target_block_size` silently unreachable above n = target squared, which is 900 records at
  the default. Removing it was a strict improvement on both axes at once: dblp-scholar recall 0.2469
  to 0.9205 _and_ blocks shrinking from 84.2 to 29.9 records. A knob that stops responding above a
  threshold is worse than no knob.
- **A measurement taken over a bug ranks the bug.** The embedding sweep was run once before the
  cluster-count fix and once after, and the ranking did not survive: `all-mpnet-base-v2` led the
  first table and finished sixth in the second. Re-run comparative benchmarks after fixing anything
  in the shared path, and discard the earlier numbers rather than reconciling them.
- **Bigger embeddings are not better for blocking.** The 278M `multilingual-e5-base` finished last of
  nine and the 33M `bge-small-en-v1.5` beat it by 0.046 mean recall at 2.6x the speed. Blocking only
  asks whether the true match lands in the same Voronoi cell, and multilingual capacity is wasted on
  English benchmarks. Blocking also re-embeds every record on every ER round, so model size is paid
  `er.max_iterations` times per run, not once.
- **Instruction prefixes barely matter for symmetric tasks.** e5 and bge are trained with a required
  prefix, but adding it to blocking averaged −0.0011 on `multilingual-e5-base`. Both sides of a
  blocking comparison carry the same prefix, so a constant offset largely cancels. It matters for
  asymmetric retrieval, not for clustering.
- **Linux caps a single argv entry at 128 KB (`MAX_ARG_STRLEN`).** Passing entity ids to a subprocess
  as one argument raised `OSError: [Errno 7]` past roughly 13,000 entities. Pass collections through
  a temp file. This one hid for a while because a subagent had patched it at runtime and never
  committed the fix, so the logs showed it working while the committed code could not run at all.
- **Reserve evaluation budgets before training budgets.** Sampling train first and giving validation
  the leftovers silently starves validation whenever a dataset produces few blocks. On DBLP-ACM,
  4910 records became 82 blocks, so train took 81 of them and val got a single record. Partition
  whole blocks and fill the val and holdout budgets first.
- **A validation set must be able to score.** Packing random leftover records into synthetic blocks
  creates examples with no true duplicate pairs, so pair-level F1 is 0.0 for every candidate and the
  optimizer has nothing to select on. Validation examples have to be the same kind of object as
  training examples: real semantic blocks with real gold pairs. A whole GEPA run can exit 0 and look
  healthy while learning nothing - always check that the initial val score is non-zero.
- **Never hand a long-running optimizer a static OAuth token.** Google service-account tokens expire
  after about an hour. Wrap the LM so it refreshes from the credentials object before each request
  (`credentials.expired` plus a safety margin) instead of minting one token at construction time.
  DSPy 3.3.1 makes this easy: `LM.forward`/`aforward` merge `self.kwargs` per call, and `api_key` is
  excluded from the cache key, so mutating `self.kwargs["api_key"]` is safe.
- **Optimizer state directories must be per run.** GEPA silently resumes from whatever state lives
  in `log_dir`. Because `optimize.log_dir` was the shared `data/gepa_logs`, the first re-run started
  at iteration 93 with the previous run's candidates and its stale 1-example valset coverage. Point
  `log_dir` at the run's own output directory and check the first log lines say `Iteration 0`.
- **Long background runs need their own process group.** The first v2 attempt died at exit 143
  (SIGTERM) three minutes in, with no OOM pressure recorded. Launching the command with
  `setsid nohup ... &` inside the tmux pane kept it alive.
- **Measure endpoint limits, do not guess them.** The Vertex `gpt-oss-120b-maas` endpoint accepted
  `max_tokens` up to 65536 and rejected 131072 only because input and output share a 131072 token
  context, so 8192 was needlessly truncating the student's reasoning plus XML output.

- **A lazily imported module is only safe if one thread reaches it first.** The generic matcher lost
  27 of 33 blocks on `dblp-acm` to `partially initialized module 'litellm' has no attribute
'completion'`. DSPy resolves litellm through `dspy.utils.lazy_import.require`, which returns
  whatever `sys.modules` already holds, and MLflow's tracing hook runs a plain `import litellm` from
  inside a traced call. While that import was part way through, `sys.modules["litellm"]` held a
  module whose spec was still `_initializing`, so every other matcher thread's first touch raised.
  `EntityMatcher` made this easy to hit by building its LM and predictor lazily _inside_ the thread
  pool, so ~8 threads took their first litellm touch at once and each minted its own Vertex token.
  Two fixes, both needed: import litellm at the top of `serf.dspy.lm` so it is executed once
  single-threaded, and `warm_up()` the LM and predictor on the calling thread before
  `resolve_blocks` fans out. The failure was silent - `resolve_block` catches every exception and
  degrades the block to `error_recovery` - so a run reported recall 0.1092 and looked like a result.
  Count and report degraded blocks so this can never read as a real number again.
- **One matching pass cannot beat its own blocking.** Recall of 0.52 / 0.48 / 0.14 against precision
  above 0.9 is the signature of gold pairs that were never co-blocked, not of a weak matcher. The
  benchmark now defaults to `er.max_iterations: 3`, and each round re-blocks the entities the
  previous round merged. The loop used to feed the _matcher's_ resolved entities forward, which the
  per-dataset matcher returns unchanged, so `--max-iterations 3` was a no-op for the typed arm; it
  now merges connected components of predicted pairs itself, uniformly for both arms.
- **`auto_scale_by_iteration` does nothing at benchmark scale.** `FAISS_SCRIPT` caps the IVF cell
  count at `sqrt(n)`: `nlist = min(n // target_block_size, sqrt(n))`. At n = 1001 the cap binds for
  every target at or below 31, so targets of 30, 15 and 10 all produce the identical 31 blocks of
  average size 32.3. Auto-scaling only bites while `n < target_block_size^2`, i.e. below ~900
  records for a target of 30. Re-blocking on later iterations still repartitions, but because the
  entity count drops, not because of the scaling. Left as is - changing the cap would move every
  benchmark number.
- **[OUTDATED - resolved]** **`models.embedding` and the docs disagree.** `config.yml` sets
  `models.embedding: "intfloat/multilingual-e5-base"`, while `CLAUDE.md` lists Qwen3 embeddings as a
  key technology and `README.md` phase 1 says "Qwen3 sentence embeddings" (though its stack table
  correctly says multilingual-e5-base). Not changed - it needs a decision, and swapping the
  embedding model would invalidate every blocking number recorded so far.

- **Typed per-dataset signatures beat the generic one on all five datasets.** On identical
  1,000-record match-group samples (seed 42, one iteration, same blocking) the per-dataset
  signatures scored mean **+0.1128 F1** over `BlockMatch`: dblp-acm +0.0666, dblp-scholar +0.1222,
  abt-buy +0.0827, amazon-google +0.1654, walmart-amazon +0.1272. Precision improved on all five,
  reaching 1.0000 on dblp-scholar and abt-buy, because splitting the block into one typed input
  field per source makes a same-source pair inexpressible; the generic arm merges two Amazon
  listings with each other. They are also cheaper: 2.5x fewer dollars on dblp-scholar and 6.4x on
  walmart-amazon, since the typed output is a list of matched pairs rather than an echo of every
  entity in the block. Full write-up in `experiments/per-dataset-signature-baseline.md`.
- **gpt-oss-120b sometimes wraps its answer in a harmony envelope.** `{"final": "{...}"}` defeats
  XMLAdapter, then defeats the JSONAdapter retry, and the block is lost even though the payload
  inside is a complete answer - one dropped dblp-acm block held 28 well-formed matches. It cost the
  generic arm 12 blocks across the five datasets and the typed arm 1; long outputs trip it more
  often, which is part of why the echo-the-whole-block contract loses. Unwrapping the envelope in a
  custom adapter is the cheapest recall win available.
- **Quote the blocking ceiling before blaming the matcher.** Co-blocked gold pairs cap recall at
  0.9538 / 0.9094 / 0.8563 / 0.5594 / 0.8667 for dblp-acm / dblp-scholar / abt-buy / amazon-google /
  walmart-amazon at target 30. amazon-google's 0.5217 recall is 93% of everything blocking made
  reachable, so its low score is a blocking problem; on dblp-acm the typed arm hit 454 of 454
  reachable pairs, so there is nothing left there for a prompt to win.
- **Pin the code when an experiment spans arms.** Concurrent work on this branch changed
  `serf benchmark` between arms twice (a three-iteration default, then transitive pair expansion),
  which silently redefines the metric mid-A/B. Extracting the commit with
  `git archive <sha> | tar -x -C /tmp/serf-ab` and running that copy made the ten runs comparable.
- **Never name a shell variable `TMUX`.** tmux reads `TMUX` from the environment as its socket path,
  so `TMUX="tmux -f ..."` in a driver script launched from inside a pane makes every child tmux call
  fail with `error creating tmux -f ... (No such file or directory)`. Sessions then vanish in
  seconds and the runs look like instant failures with empty logs.

- **An adapter error naming the wrong adapter means a silent fallback fired.** The matcher is
  configured with `dspy.XMLAdapter` and logged `Adapter JSONAdapter failed to parse`, because
  `ChatAdapter.__call__` catches any parse failure, re-runs the request through `JSONAdapter` and
  raises the _fallback's_ error. Only 6 of 33 abt-buy blocks were parsing on the first call; the
  other 27 were paying for two inferences and the ones whose fallback also failed were lost
  outright. Replay real blocks with `XMLAdapter(use_json_adapter_fallback=False)` to see the real
  error - a synthetic four-entity block looks like a success from the outside because the fallback
  answers correctly.
- **XML has no null and no bare ampersand.** Three distinct defects, all in the same place. A `dict`
  output field renders as one flat tag, so the model writes JSON into the body and Pydantic gets a
  `str`. An optional field has no null literal, so the model writes the word `null` and Pydantic
  gets `'null'` for a `bool | None`. And `xml.etree.ElementTree` rejects the whole document over one
  unescaped `&`, which every product catalog contains (`Office Home & Student`, `AT&T`). Two
  `field_validator`s on `Entity` and a `RepairingXMLAdapter` that escapes stray metacharacters and
  retries took first-call parses from 6 of 33 to 29 of 33, and abt-buy 1K from F1 0.8875 to 0.9038.
  This supersedes the harmony-envelope lesson above: the envelope only appears in the JSON fallback,
  so keeping the XML parse working avoids it almost entirely.
- **MTEB clustering rank does not predict blocking recall.** `codefuse-ai/F2LLM-0.6B` tops MTEB(eng,
  v2) clustering among models within 3B parameters and 1024 dimensions at 0.6036 and finishes _last_
  on blocking recall at 0.7888. `BAAI/bge-small-en-v1.5` has the second-lowest clustering score in
  the same candidate list and the second-best blocking recall. Choosing embeddings from the
  leaderboard alone would have made the pipeline worse; sweep them on the actual task.
- **Read MTEB from `mteb/results`, not the leaderboard Space.** The Space renders client-side, so a
  fetch of the page returns no numbers. The parquet dataset has all 688 models and every task score.
- **Papers With Code is gone.** `paperswithcode.com` redirects to `huggingface.co/papers/trending`.
  The leaderboards survive at `opencodepapers-b7572d.gitlab.io`, which renders server-side, so the
  entity-resolution boards for abt-buy and amazon-google can be scraped directly. dblp-acm,
  dblp-scholar and walmart-amazon have no board there.
- **Cite what a leaderboard is actually measuring.** Every entry on the ER boards scores pair
  classification: the candidate pairs are given and the model labels them. SERF resolves end to end,
  so its recall carries the pairs blocking never proposed. The numbers belong side by side with that
  caveat attached, not in a rank.
- **Two of the five benchmarks cannot be scored fairly at face value.** Amazon-Google and
  Walmart-Amazon ship a _labelled candidate set_, not a complete mapping: 11,460 of 4,397,038
  possible pairs (0.26%) and 10,242 of 56,376,996 (0.018%). A pair outside the gold set is usually
  a pair nobody looked at, so a correct match there is scored as a false positive. Of the hardest
  non-gold pairs we surface, only 20.8% and 10.8% are confirmed negatives. Abt-Buy, DBLP-ACM and
  DBLP-Scholar ship complete Leipzig mappings and do not have this problem.
- **Measure an attribute on matches _and_ on near misses, or the number means nothing.** Brand
  agrees on 86.5% of Walmart-Amazon matches, which sounds decisive until you see it agrees on 41.5%
  of the hardest non-matches. `modelno` agrees on 67.8% against 0.26%. The gap is the signal, not
  the level.
- **Normalise before comparing or every attribute looks useless.** DBLP-ACM venue agrees on 0% of
  matches as a string and 100% through a five-row crosswalk. DBLP-Scholar year agrees on 0% as a
  string, because Scholar stores it as a float and writes `2002.0`, and 99.96% as a number. Abt-Buy
  model codes agree on 47.3% exactly and 82.0% by substring containment after stripping every
  separator, which beats the entire product name as a discriminator.
- **`pymupdf4llm` via `uvx` converts these PDFs well.** `uvx --from pymupdf4llm --with pymupdf`
  keeps figure text in `<!-- Start of picture text -->` blocks and reconstructs tables. Strip
  `\ufffd`, trailing whitespace and runs of blank lines afterwards.
- **Cache a Spark view before asking it more than one question.** The near-miss token self-join in
  `serf profile-benchmark` was recomputed for each of eight downstream queries and ran the 64K-row
  dblp-scholar side out of heap. One `.cache()` fixed it and cut the dataset's runtime from 24.3s
  to 13.1s.
- **Do not alias a pair-view column `a_name` when a table has a column called `name`.** Abt-Buy
  does, so the name projection and the shared-column projection collided and Spark raised
  `AMBIGUOUS_REFERENCE`. The aliases are `left_key` and `right_key` now, which cannot collide with
  anything `a_`- or `b_`-prefixed.
- **Pick the benchmark category by the decision, not by the mechanism.** Blocking runs k-means, so
  MTEB _clustering_ looked like the matching category. It correlates with measured blocking recall
  at Spearman +0.0165 over thirteen models, which is nothing, and it would have picked the two worst
  models in the list first and second. `PairClassification` correlates at +0.5714, because its tasks
  ask whether two short texts denote the same thing — the decision blocking has to preserve, not the
  algorithm blocking happens to use. Selecting on it found a model 0.0366 better than the configured
  HIGH tier and faster. There is no MTEB task type named "matching"; `PairClassification` is it.
- **A 0.57 correlation chooses the pool, not the winner.** PairClassification's own top scorer among
  the new candidates, `llmrails/ember-v1` at 87.37, measured _last_ of the five, because it collapses
  to 0.7953 on abt-buy while the others sit near 0.89. Use the leaderboard to decide what to sweep,
  then sweep it.
- **Test an augmentation as an augmentation before writing it off.** JSON blocking lost on 27 of 30
  cells as a _replacement_ for name blocking, by up to 0.34, and that looked conclusive. Kept
  alongside name blocking instead of instead of it, the same JSON view gains +0.0520 mean recall and
  wins on all five datasets, including dblp-acm where JSON alone scores 0.2070. Two weak-but-
  uncorrelated views beat one strong view; the question "does A beat B" is not the question "does
  A add to B".
- **Overlapping blocks break every metric that assumes disjointness.** Once a record is in a name
  block and a JSON block, `block_of[left] == block_of[right]` silently under-counts co-blocking and
  `sum(size * (size - 1) / 2)` double-bills the matcher for pairs both views found. Membership has
  to become `dict[int, set[int]]` with a set-intersection test, and the pair count a distinct count
  over packed `(left << 32) | right` ints. Keep the arithmetic fast path for when the blocks really
  are disjoint, guarded by `sum(sizes) == len(distinct ids)`.
- **JSON texts are roughly 10x longer than names, so large models cost 10x on the JSON pass.** A
  five-dataset union sweep with `bge-large-en-v1.5` projected at four to five hours against 32
  seconds for `bge-small`. Scope large-model union runs to the one dataset that motivates them.
- **`mteb/results` is the leaderboard without the browser.** The Space renders client-side, so
  scraping it returns nothing. The dataset is four parquet parts keyed
  `model_name, model_revision, task_name, split, language, subset, score`; filter `split == "test"`
  and `subset == "default"` and take the max score per model and task across revisions.
- **Some leaderboard leaders will not load.** `KiteFishAI/Nano-Em1-0.6B-v2.1` tops
  PairClassification at 89.9 and raises `Cannot use chat template functions because
tokenizer.chat_template is not set`, because it is an LLM-based embedder. Load-test a candidate
  before planning a sweep around it.
- **`/cursor/stores/self/` is a FUSE mount without `mmap` support.** `safetensors` (`model.safetensors`)
  and `diskcache` (SQLite WAL in `.dspy_cache`) both call `mmap` and fail with `OSError: [Errno 22]
Invalid argument` if pointed at `/cursor/stores/self/`. Keep `data/models` and `~/.dspy_cache` on
  local container disk, and symlink only JSON/pickle directories (`data/gepa_logs`,
  `data/trained_prompts`, `data/benchmarks`) to the persistent store.
- **GEPA's rollout bar updates per batch, not per block.** `dspy.GEPA` stays at `0/520` until all
  35 validation blocks finish. Read `len(dspy.cache.disk_cache)` to observe block-by-block student
  completions during a batch.
- **`dspy>=3.4.0` swaps `litellm` for `dspy._vendor.lm15` by default (`engine="auto"`).** `lm15`
  checks `gemini_level_class(model)`, which matches only `gemini-3` and `gemini-4` substrings, so
  `gemini-helium` falls back to `thinkingBudget: 24576` instead of `thinkingLevel: "xhigh"` (and
  `lm15` clamps `xhigh` to `high` even for level-class models). Pinning `dspy<3.4.0` (`3.3.1`) plus
  registering `gemini/gemini-helium` in `litellm.model_cost` with
  `"supports_xhigh_reasoning_effort": True` routes requests through `litellm.completion` with
  `thinkingConfig: {"thinkingLevel": "xhigh", "includeThoughts": True}`.
- **Scale `nlist` by `k_clusters` in multi-centroid FAISS blocking.** Assigning each record to `k=3`
  nearest centroids without scaling `nlist` (`(n * k) // target_block_size`) triples average block
  size, triggers arbitrary `max_block_size` slicing, and inflates candidate pairs by 43%. Scaling
  `nlist` keeps average block size near `target_block_size` (`~28–29`) and lifts 7-dataset mean
  `BF1` by `+0.0531` while reaching `0.9941` mean Round-1 holdout recall (`union`, `k=3`).
- **Keep Slavic legal-form normalization scoped to Cyrillic and Slavic prefixes.** Applying
  `cleanco.basename` broadly to English titles strips `"pc"` from software products (`amazon-google`).
  Stripping only Russian/Ukrainian spelled-out and abbreviated legal forms plus unified East-Slavic
  Cyrillic-to-Latin transliteration raises `opensanctions-pairs` holdout Cyrillic firm recall from
  `10/20` (`50%`) to `17/20` (`85%`) at `k=1` and `20/20` (`100%`) under `union` at `k=3` with zero
  regression on English datasets.

