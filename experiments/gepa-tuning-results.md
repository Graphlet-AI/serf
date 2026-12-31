# GEPA prompt tuning, scored on held-out data

Budgets follow the per-dataset split configuration in `config.yml` (`benchmarks.datasets`):
for `dblp-acm`, **2,700 train / 1,100 validation / 1,100 holdout** records (yielding 90 train,
35 validation, and 36 holdout blocks at `target_block_size=30`), with the holdout reserved and
scored only once, after GEPA has finished.

```bash
uv run serf train --dataset dblp-acm \
  --blocking-model data/models/fine-tuned-dblp-acm-bge-small-contrastive \
  --num-threads 16
```

The point of the holdout column is that it is the only one that answers a
question. GEPA selects candidates on validation, so a validation gain is partly
the selection showing through; the holdout measures whether the rewritten
prompt is actually better on records nothing in the run was allowed to see.

## Results

### Gemini Helium teacher (`models.teacher_reasoning_effort: "xhigh"`) with `union` blocking and `k_clusters=3`

Trained with the shipped default pipeline (`models.embedding: BAAI/bge-small-en-v1.5`,
`er.blocking.strategy: union` (`normalized` Slavic-aware name + `json`), `er.blocking.k_clusters: 3`
with `nlist` scaled by `k_clusters`, `models.student: openai/gpt-oss-120b-maas`,
`models.teacher: gemini/gemini-helium`, `seed=42`). Multi-view `union` + `k=3` blocking yields
`1,405` usable disjoint holdout blocks across the seven datasets (5.9x the `239` blocks under
`name, k=1`), reducing holdout variance while keeping validation capped at `35` blocks.

| Dataset (`union`, `k=3`, 35-val)           | Train ex | Val ex | Holdout ex | Val: written → trained | Holdout: written → trained | Holdout gain |
| ------------------------------------------ | -------: | -----: | ---------: | ---------------------- | -------------------------- | -----------: |
| dblp-acm (`--max-metric-calls 320`)        |      526 |     35 |        217 | 0.9924 → 0.9993        | 0.9889 → 0.9884            |      -0.0005 |
| abt-buy (`--max-metric-calls 320`)         |      137 |     35 |        152 | 0.9036 → 0.9277        | 0.9035 → 0.9443            |  **+0.0408** |
| amazon-google (`--max-metric-calls 480`)   |      336 |     35 |        201 | 0.8430 → 0.8430        | 0.8476 → 0.8476            |       0.0000 |
| walmart-amazon (`--max-metric-calls 320`)  |      750 |     35 |        200 | 0.9379 → 0.9689        | 0.9049 → 0.9183            |  **+0.0135** |
| dblp-scholar (`--max-metric-calls 320`)    |      519 |     35 |        204 | 0.6623 → 0.7048        | 0.6754 → 0.7109            |  **+0.0355** |
| opensanctions-pairs (`--max-metric-calls 320`) |  544 |     35 |        216 | 0.9672 → 0.9713        | 0.9795 → 0.9829            |  **+0.0034** |
| usorg-bench (`--max-metric-calls 320`)¹    |     1058 |     35 |        215 | 0.9065 → 0.9572        | 0.9129 → 0.9470            |  **+0.0342** |
| **5-dataset mean (`union`, `k=3`)**        |          |        |      `974` | **0.8678 → 0.8888**    | **0.8640 → 0.8819**        |  **+0.0179** |
| **7-dataset mean (`union`, `k=3`)**        |          |        |    `1,405` | **0.8876 → 0.9103**    | **0.8875 → 0.9056**        |  **+0.0181** |

¹ Two of `215` `usorg-bench` holdout blocks hit a 60s Vertex student request timeout and scored `0.0` per Rule 13.

### Previous Gemini Helium teacher (`models.teacher_reasoning_effort: "xhigh"`, `name` blocking, `k_clusters=1`)

| Dataset                                  | Train ex | Val ex | Holdout ex | Val: written → trained | Holdout: written → trained | Holdout gain |
| ---------------------------------------- | -------: | -----: | ---------: | ---------------------- | -------------------------- | -----------: |
| dblp-acm (contrastive, 35-val)           |       90 |     35 |         36 | 0.9861 → 0.9890        | 0.9817 → 0.9874            |  **+0.0057** |
| abt-buy (contrastive, 25-val)            |       22 |     25 |         25 | 0.9181 → 0.9695        | 0.9125 → 0.9610            |  **+0.0485** |
| amazon-google (contrastive, 35-val)      |       65 |     35 |         35 | 0.8082 → 0.8521        | 0.8262 → 0.8368            |  **+0.0106** |
| walmart-amazon (contrastive, 35-val)     |      144 |     35 |         41 | 0.8941 → 0.9038        | 0.8547 → 0.9019            |  **+0.0472** |
| dblp-scholar (contrastive, 35-val)       |      116 |     35 |         45 | 0.5667 → 0.6512        | 0.6836 → 0.7379            |  **+0.0543** |
| opensanctions-pairs (contrastive, 35-val)|      111 |     35 |         39 | 0.9830 → 0.9855        | 0.9729 → 0.9753            |  **+0.0023** |
| usorg-bench (contrastive, 35-val)        |      186 |     35 |         38 | 0.9306 → 0.9360        | 0.9046 → 0.8870            |      -0.0176 |
| **5-dataset mean (Helium `xhigh`)**      |          |        |            | **0.8346 → 0.8731**    | **0.8517 → 0.8850**        |  **+0.0332** |
| **7-dataset mean (Helium `xhigh`)**      |          |        |            | **0.8695 → 0.8982**    | **0.8766 → 0.8982**        |  **+0.0216** |

### Three-iteration end-to-end holdout benchmark (`serf benchmark --eval-split holdout --max-iterations 3`) on the two new datasets

| Dataset             | Pipeline configuration                                                | Precision  | Recall     | Holdout F1 | TP / FP / Gold |
| ------------------- | --------------------------------------------------------------------- | ---------: | ---------: | ---------: | -------------: |
| opensanctions-pairs | Baseline (`bge-small-en-v1.5` + untrained signature)                  |     0.9953 |     0.9239 |     0.9583 | 425 / 2 / 460  |
| opensanctions-pairs | Contrastive fine-tuned blocker + untrained signature                  | **0.9977** | **0.9304** | **0.9629** | 428 / 1 / 460  |
| opensanctions-pairs | Contrastive fine-tuned blocker (`name, k=1`) + GEPA-trained signature (`--trained-prompts`) |     0.9881 |     0.9022 |     0.9432 | 415 / 5 / 460  |
| opensanctions-pairs | **`union, k=3` (`bge-small-en-v1.5`) + new GEPA-trained signature (`--trained-prompts`)** | **0.9955** | **0.9565** | **0.9756** | **440 / 2 / 460** (442 pred / 442 scored) |
| usorg-bench         | Baseline (`bge-small-en-v1.5`, `name, k=1` + untrained signature)     |     0.9759 |     0.7570 |     0.8526 | 243 / 6 / 321  |
| usorg-bench         | Contrastive fine-tuned blocker (`name, k=1`) + untrained signature    |     0.9721 |     0.7601 |     0.8531 | 244 / 7 / 321  |
| usorg-bench         | Contrastive fine-tuned blocker (`name, k=1`) + GEPA-trained signature (`--trained-prompts`) | **0.9919** |     0.7632 |     0.8627 | 245 / 2 / 321  |
| usorg-bench         | **`union, k=3` (`bge-small-en-v1.5`) + new GEPA-trained signature (`--trained-prompts`)** |     0.9358 | **0.9533** | **0.9444** | **306 / 21 / 321** (328 pred / 327 scored) |

### Gemini Helium teacher (`models.teacher_reasoning_effort: "large"`)

| Dataset                              | Train ex | Val ex | Holdout ex | Val: written → trained | Holdout: written → trained | Holdout gain |
| ------------------------------------ | -------: | -----: | ---------: | ---------------------- | -------------------------- | -----------: |
| dblp-acm (contrastive, 35-val)       |       90 |     35 |         36 | 0.9847 → 0.9887        | 0.9879 → 0.9908            |  **+0.0029** |
| abt-buy (contrastive, 25-val)        |       22 |     25 |         25 | 0.9077 → 0.9771        | 0.9225 → 0.9527            |  **+0.0302** |
| amazon-google (contrastive, 35-val)  |       65 |     35 |         35 | 0.8300 → 0.8555        | 0.8028 → 0.8527            |  **+0.0498** |
| walmart-amazon (contrastive, 35-val) |      144 |     35 |         41 | 0.8811 → 0.9227        | 0.8784 → 0.9199            |  **+0.0415** |
| dblp-scholar (contrastive, 35-val)   |      116 |     35 |         45 | 0.5758 → 0.9616        | 0.6825 → 0.9565            |  **+0.2740** |
| **5-dataset mean (Helium `large`)**  |          |        |            | **0.8359 → 0.9411**    | **0.8548 → 0.9345**        |  **+0.0797** |

### Previous Gemini 4 Neon teacher (`models.teacher_reasoning_effort: "large"`)

| Dataset                              | Train ex | Val ex | Holdout ex | Val: written → trained | Holdout: written → trained | Holdout gain |
| ------------------------------------ | -------: | -----: | ---------: | ---------------------- | -------------------------- | -----------: |
| dblp-acm (contrastive, 35-val)       |       90 |     35 |         36 | 0.9845 → 0.9949        | 0.9863 → 0.9891            |  **+0.0028** |
| abt-buy (contrastive, 25-val)        |       22 |     25 |         25 | 0.9125 → 0.9688        | 0.9075 → 0.9569            |  **+0.0494** |
| amazon-google (contrastive, 35-val)  |       69 |     35 |         35 | 0.8241 → 0.8430        | 0.8121 → 0.8562            |  **+0.0441** |
| walmart-amazon (contrastive, 35-val) |      139 |     35 |         42 | 0.8576 → 0.9495        | 0.8528 → 0.9686            |  **+0.1158** |
| dblp-scholar (contrastive, 35-val)   |      118 |     35 |         44 | 0.5784 → 0.9585        | 0.6671 → 0.9661            |  **+0.2990** |
| **5-dataset mean (Neon `large`)**    |          |        |            | **0.8314 → 0.9429**    | **0.8452 → 0.9474**        |  **+0.1022** |

### Previous Gemini 4 Argon teacher (`models.teacher_reasoning_effort: "medium"`)

| Dataset                              | Train ex | Val ex | Holdout ex | Val: written → trained | Holdout: written → trained | Holdout gain |
| ------------------------------------ | -------: | -----: | ---------: | ---------------------- | -------------------------- | -----------: |
| amazon-google (default BGE, 6-val)   |       33 |      6 |         32 | 0.8997 → 0.9376        | 0.8550 → 0.8566            |  **+0.0016** |
| dblp-acm (contrastive fine-tuned)    |       90 |     35 |         36 | 0.9842 → 0.9915        | 0.9803 → 0.9849            |  **+0.0046** |
| abt-buy (contrastive fine-tuned)     |       22 |     25 |         25 | 0.8791 → 0.9761        | 0.9152 → 0.9517            |  **+0.0365** |
| amazon-google (contrastive, 35-val)  |       66 |     35 |         35 | 0.8253 → 0.9236        | 0.8213 → 0.8982            |  **+0.0769** |
| walmart-amazon (contrastive, 35-val) |      140 |     35 |         42 | 0.8745 → 0.9471        | 0.8785 → 0.9533            |  **+0.0748** |
| dblp-scholar (contrastive, 35-val)   |      119 |     35 |         44 | 0.6016 → 0.9685        | 0.6661 → 0.9577            |  **+0.2916** |
| **5-dataset mean (Argon `medium`)**  |          |        |            | **0.8329 → 0.9613**    | **0.8523 → 0.9492**        |  **+0.0969** |

## Gemini Helium (`xhigh` / maximum reasoning effort) across all five datasets

With `models.teacher: "gemini/gemini-helium"` and `models.teacher_reasoning_effort: "xhigh"`
(mapped to LiteLLM `thinkingConfig: {"thinkingLevel": "xhigh", "includeThoughts": True}`,
`max_tokens=65536`, and `models.teacher_request_timeout_seconds: 480`), the reflection teacher
optimizes all five benchmark datasets while strictly preserving disjoint block-partition output
semantics (`0.8346 → 0.8731` validation mean F1, **+0.0385**; `0.8517 → 0.8850` disjoint holdout
mean F1, **+0.0332**; Pareto frontier mean **0.8909**):

- **`dblp-acm` (`90` train / `35` val / `36` holdout blocks, `--max-metric-calls 320`)**:
  - **Candidate 0 (shipped baseline)**: validation F1 **0.9861**, holdout F1 **0.9817**.
  - **Candidates 1–3 (Iterations 1–6)**: validation F1 `0.9828 → 0.9627 → 0.9844`, Pareto frontier **0.9898**.
  - **Candidate 4 (Iteration 7, winner)**: validation F1 **0.9890** (**+0.0029** over baseline,
    31 of 35 validation blocks at 1.0000), Pareto frontier **0.9907**, disjoint holdout F1
    **0.9874** (**+0.0057** over baseline).
  - Saved `8,112 → 26,824` character instructions to `data/trained_prompts/dblp-acm_gepa.json`.

- **`abt-buy` (`22` train / `25` val / `25` holdout blocks, `--max-metric-calls 155`)**:
  - **Candidate 0 (shipped baseline)**: validation F1 **0.9181**, holdout F1 **0.9125**.
  - **Candidates 1 and 2 (Iterations 1 and 2)**: validation F1 **0.9406** and **0.9664**, Pareto frontier **0.9697**.
  - **Candidate 3 (Iteration 3, winner)**: validation F1 **0.9695** (**+0.0514** over baseline,
    16 of 25 validation blocks at 1.0000), Pareto frontier **0.9758**, disjoint holdout F1
    **0.9610** (**+0.0485** over baseline, the highest `abt-buy` holdout F1 across all teacher runs).
  - Saved `9,338 → 28,130` character instructions to `data/trained_prompts/abt-buy_gepa.json`.

- **`amazon-google` (`65` train / `35` val / `35` holdout blocks, `--max-metric-calls 320`)**:
  - **Candidate 0 (shipped baseline)**: validation F1 **0.8082**, holdout F1 **0.8262**.
  - **Candidates 1–4 (Iterations 1–5)**: climbed steadily `0.8274 → 0.8273 → 0.8392 → 0.8505`.
  - **Candidate 5 (Iteration 6, winner)**: validation F1 **0.8521** (**+0.0439** over baseline),
    Pareto frontier **0.8830**, disjoint holdout F1 **0.8368** (**+0.0106** over baseline).
  - Saved `8,993 → 35,172` character instructions to `data/trained_prompts/amazon-google_gepa.json`.

- **`walmart-amazon` (`144` train / `35` val / `41` holdout blocks, `--max-metric-calls 480`)**:
  - **Candidate 0 (shipped baseline)**: validation F1 **0.8941**, holdout F1 **0.8547**.
  - **Candidate 1 (Iteration 1, winner)**: validation F1 **0.9038** (**+0.0098** over baseline),
    Pareto frontier **0.9327** (across Candidates 1–11), disjoint holdout F1 **0.9019**
    (**+0.0472** over baseline).
  - Saved `7,315 → 13,244` character instructions to `data/trained_prompts/walmart-amazon_gepa.json`.

- **`dblp-scholar` (`116` train / `35` val / `45` holdout blocks, `--max-metric-calls 320`)**:
  - **Candidate 0 (shipped baseline)**: validation F1 **0.5667**, holdout F1 **0.6836**.
  - **Candidates 1–5 (Iterations 3–10)**: derived an explicit per-block cap selection rule (`K=2` vs
    `K=3` based on match-multiplicity counts `A` and `B`) under strict disjoint block-partition
    output semantics (`0.6374 → 0.6450`).
  - **Candidate 6 (Iteration 11, winner)**: validation F1 **0.6512** (**+0.0845** over baseline),
    Pareto frontier **0.6723**, disjoint holdout F1 **0.7379** (**+0.0543** over baseline).
  - Saved `6,379 → 20,395` character instructions to `data/trained_prompts/dblp-scholar_gepa.json`.

- **`opensanctions-pairs` (`111` train / `35` val / `39` holdout blocks, `--max-metric-calls 320`)**:
  - **Candidate 0 (shipped baseline)**: validation F1 **0.9830** (31 of 35 validation blocks at 1.0000),
    single-pass holdout block F1 **0.9729**, 3-iteration end-to-end holdout pair F1 **0.9583**
    (raw BGE blocker) and **0.9629** (contrastive fine-tuned blocker; Precision **0.9977**, Recall **0.9304**).
  - **Candidate 1 (Iteration 2, winner)**: validation F1 **0.9855** (**+0.0025** over baseline,
    32 of 35 validation blocks at 1.0000), Pareto frontier **0.9944** (33 of 35 validation blocks
    at 1.0000 across Candidates 0–7), single-pass disjoint holdout block F1 **0.9753**
    (**+0.0023** over baseline), 3-iteration end-to-end holdout pair F1 **0.9432** (Precision **0.9881**,
    Recall **0.9022**).
  - Saved `9,572 → 15,649` character instructions to `data/trained_prompts/opensanctions-pairs_gepa.json`.

- **`usorg-bench` (`186` train / `35` val / `38` holdout blocks, `--max-metric-calls 640`)**:
  - **Candidate 0 (shipped baseline)**: validation F1 **0.9306** (14 of 35 validation blocks at 1.0000),
    single-pass holdout block F1 **0.9046**, 3-iteration end-to-end holdout pair F1 **0.8526**
    (raw BGE blocker; Precision **0.9759**, Recall **0.7570**) and **0.8531** (contrastive fine-tuned
    blocker; Precision **0.9721**, Recall **0.7601**).
  - **Candidates 1–10 (Iterations 1–10)**: climbed to validation F1 **0.9341** (`Cand 10`, 15 of 35
    validation blocks at 1.0000).
  - **Candidate 11 (Iteration 11, winner)**: validation F1 **0.9360** (**+0.0054** over baseline,
    18 of 35 validation blocks at 1.0000), Pareto frontier **0.9698** (23 of 35 validation blocks
    at 1.0000 across Candidates 0–15), single-pass unweighted holdout block F1 **0.8870**, and
    3-iteration end-to-end holdout pair F1 **0.8627** (**+0.0101** over baseline; Precision
    **0.9919**, Recall **0.7632**, cutting false positives by 71.4% from 7 down to 2 while lifting
    recall from 0.7570 to 0.7632).
  - Saved `7,804 → 14,295` character instructions to `data/trained_prompts/usorg-bench_gepa.json`.

## Gemini Helium (`large` / `"high"` reasoning effort) across all five datasets

With `models.teacher: "gemini/gemini-helium"` and `models.teacher_reasoning_effort: "large"`
(mapped to LiteLLM `reasoning_effort="high"`, `max_tokens=65536`, and
`models.teacher_request_timeout_seconds: 360`), the reflection teacher optimizes all five
benchmark datasets (`0.8359 → 0.9411` validation mean F1, **+0.1053**; `0.8548 → 0.9345`
disjoint holdout mean F1, **+0.0797**; Pareto frontier mean **0.9534**):

- **`dblp-acm` (`90` train / `35` val / `36` holdout blocks, `--max-metric-calls 155`)**:
  - **Candidate 0 (shipped baseline)**: validation F1 **0.9847**, holdout F1 **0.9879**.
  - **Candidate 1 (Iteration 1)**: validation F1 **0.9854**, Pareto frontier **0.9872**.
  - **Candidate 2 (Iteration 2)**: validation F1 **0.9845**, Pareto frontier **0.9898**.
  - **Candidate 3 (Iteration 7, winner)**: validation F1 **0.9887** (**+0.0040** over baseline,
    31 of 35 validation blocks at 1.0000), Pareto frontier **0.9898**, disjoint holdout F1
    **0.9908** (**+0.0029** over baseline, surpassing both Neon's **0.9891** and Argon's **0.9849**).
  - Saved `8,112 → 9,009` character instructions to `data/trained_prompts/dblp-acm_gepa.json`.

- **`abt-buy` (`22` train / `25` val / `25` holdout blocks, `--max-metric-calls 155`)**:
  - **Candidate 0 (shipped baseline)**: validation F1 **0.9077**, holdout F1 **0.9225**.
  - **Candidate 1 (Iteration 1)**: validation F1 **0.9693**, Pareto frontier **0.9832**.
  - **Candidate 2 (Iteration 2, winner)**: validation F1 **0.9771** (**+0.0694** over baseline,
    surpassing both Neon's **0.9688** and Argon's **0.9761**), Pareto frontier **0.9885**,
    disjoint holdout F1 **0.9527** (**+0.0302** over baseline, surpassing Argon's **0.9517**).
  - **Candidates 3 and 4 (Iterations 3 and 4)**: validation F1 **0.9571** and **0.9462**,
    Pareto frontier **0.9885**.
  - Saved `9,338 → 11,884` character instructions to `data/trained_prompts/abt-buy_gepa.json`.

- **`amazon-google` (`65` train / `35` val / `35` holdout blocks, `--max-metric-calls 320`)**:
  - **Candidate 0 (shipped baseline)**: validation F1 **0.8300**, holdout F1 **0.8028**.
  - **Candidates 1 and 2 (Iterations 1 and 2)**: validation F1 **0.8386** and **0.8067**,
    Pareto frontier **0.8716**.
  - **Candidate 3 (Iteration 3, winner)**: validation F1 **0.8555** (**+0.0255** over baseline,
    surpassing Neon's **0.8430**), Pareto frontier **0.8761** (reaching **0.8828** by Iteration 7),
    disjoint holdout F1 **0.8527** (**+0.0498** over baseline).
  - **Candidates 4–7 (Iterations 4, 6, 7, 8)**: validation F1 `0.8261 → 0.8406 → 0.8153 → 0.8398`.
  - Saved `8,993 → 11,416` character instructions to `data/trained_prompts/amazon-google_gepa.json`.

- **`walmart-amazon` (`144` train / `35` val / `41` holdout blocks, `--max-metric-calls 480`)**:
  - **Candidate 0 (shipped baseline)**: validation F1 **0.8811**, holdout F1 **0.8784**.
  - **Candidate 1 (Iteration 1)**: validation F1 **0.8962**, Pareto frontier **0.9163**.
  - **Candidates 2–8 (Iterations 2–11)**: explored domain rules (model-number prefix/suffix
    normalization, distributor/storefront brand aliases, scientific-notation model numbers, and
    1-to-2 vs 1-to-3+ group bounding while preserving valid block partitions), lifting the
    Pareto frontier to **0.9374**.
  - **Candidate 9 (Iteration 12)**: validation F1 **0.9094**.
  - **Candidate 10 (Iteration 13, winner)**: validation F1 **0.9227** (**+0.0416** over baseline,
    24 of 35 validation blocks at 1.0000), Pareto frontier **0.9374**, disjoint holdout F1
    **0.9199** (**+0.0415** over baseline) while keeping valid partition output semantics.
  - Saved `7,315 → 20,643` character instructions to `data/trained_prompts/walmart-amazon_gepa.json`.

- **`dblp-scholar` (`116` train / `35` val / `45` holdout blocks, `--max-metric-calls 320`)**:
  - **Candidate 0 (shipped baseline)**: validation F1 **0.5758**, holdout F1 **0.6825**.
  - **Candidates 1–4 (Iterations 1–6)**: refined OCR corruption, swapped author initials/first
    names (`S Sunita, T Shiby, A Rakesh` ↔ `S Sarawagi, S Thomas, R Agrawal`), and leaked
    title/venue fields (`0.5882 → 0.6246 → 0.6085`).
  - **Candidate 5 (Iteration 9)**: validation F1 **0.9465** (**+0.3707** over baseline),
    Pareto frontier **0.9465**.
  - **Candidate 6 (Iteration 10)**: validation F1 **0.9598**, Pareto frontier **0.9653**.
  - **Candidate 7 (Iteration 12, winner)**: validation F1 **0.9616** (**+0.3858** over baseline,
    surpassing Neon's **0.9585**), Pareto frontier **0.9687**, disjoint holdout F1 **0.9565**
    (**+0.2740** over baseline).
  - Saved `6,379 → 17,103` character instructions to `data/trained_prompts/dblp-scholar_gepa.json`.

## Gemini 4 Neon (`large` / `"high"` reasoning effort) across all five datasets

With `models.teacher: "gemini/gemini-4-neon"` and `models.teacher_reasoning_effort: "large"`
(mapped to LiteLLM `reasoning_effort="high"` and `models.teacher_request_timeout_seconds: 360`),
the reflection teacher spends 15,000–25,000 reasoning tokens per reflection call before
emitting detailed instruction rewrites (`8,490` to `24,774` characters). On four of the five
datasets (`dblp-acm`, `abt-buy`, `walmart-amazon`, and `dblp-scholar`), Gemini 4 Neon (`large`)
surpassed the previous Gemini 4 Argon (`medium`) disjoint holdout F1:

- **`dblp-acm` (`90` train / `35` val / `36` holdout blocks)**:
  - **Candidate 0 (shipped baseline)**: validation F1 **0.9845**, holdout F1 **0.9863**.
  - **Candidate 1 (Iteration 1)**: validation F1 **0.9900**, Pareto frontier **0.9936**.
  - **Candidate 2 (Iteration 2, winner)**: validation F1 **0.9949** (**+0.0104** over baseline,
    30 of 35 validation blocks at 1.0000), Pareto frontier **1.0000** (every single one of the
    35 validation blocks solved at 1.0000 by `{Candidate 0, Candidate 1, Candidate 2}`),
    disjoint holdout F1 **0.9891** (**+0.0028** over baseline, surpassing Argon's **0.9849**).
  - **Candidate 3 (Iteration 12)**: validation F1 **0.9887**.
  - Saved `8,112 → 14,607` character instructions to `data/trained_prompts/dblp-acm_gepa.json`.

- **`abt-buy` (`22` train / `25` val / `25` holdout blocks)**:
  - **Candidate 0 (shipped baseline)**: validation F1 **0.9125**, holdout F1 **0.9075**.
  - **Candidate 1 (Iteration 1)**: validation F1 **0.9670**, Pareto frontier **0.9760**.
  - **Candidate 2 (Iteration 2)**: validation F1 **0.9662**, Pareto frontier **0.9788**.
  - **Candidate 3 (Iteration 3)**: validation F1 **0.9679**, Pareto frontier **0.9797**.
  - **Candidate 4 (Iteration 4, winner)**: validation F1 **0.9688** (**+0.0563** over baseline),
    Pareto frontier **0.9797**, disjoint holdout F1 **0.9569** (**+0.0494** over baseline,
    surpassing Argon's **0.9517**).
  - Saved `9,338 → 24,774` character instructions to `data/trained_prompts/abt-buy_gepa.json`.

- **`walmart-amazon` (`139` train / `35` val / `42` holdout blocks, `--max-metric-calls 320`)**:
  - **Candidate 0 (shipped baseline)**: validation F1 **0.8576**, holdout F1 **0.8528**.
  - **Candidates 1–5 (Iterations 2, 5, 6, 7, 11)**: climbed steadily `0.8743 → 0.8756 → 0.8792 → 0.8815`
    (Pareto frontier **0.9188**).
  - **Candidate 6 (Iteration 12, winner)**: validation F1 **0.9495** (**+0.0919** over baseline,
    30 of 35 validation blocks at 1.0000), Pareto frontier **0.9654**, disjoint holdout F1
    **0.9686** (**+0.1158** over baseline, surpassing Argon's **0.9533** by **+0.0153**).
  - Saved `7,315 → 10,628` character instructions to `data/trained_prompts/walmart-amazon_gepa.json`.

- **`dblp-scholar` (`118` train / `35` val / `44` holdout blocks)**:
  - **Candidate 0 (shipped baseline)**: validation F1 **0.5784**, holdout F1 **0.6671**.
  - **Candidate 1 (Iteration 1, winner)**: validation F1 **0.9585** (**+0.3801** over baseline),
    disjoint holdout F1 **0.9661** (**+0.2990** over baseline, surpassing Argon's **0.9577** by
    **+0.0084**).
  - **Candidates 2 and 3 (Iterations 2 and 3)**: validation F1 **0.9528** and **0.9499**,
    lifting the Pareto frontier aggregate to **0.9675**.
  - Saved `6,379 → 8,490` character instructions to `data/trained_prompts/dblp-scholar_gepa.json`.

- **`amazon-google` (`69` train / `35` val / `35` holdout blocks, `--max-metric-calls 480`)**:
  - **Candidate 0 (shipped baseline)**: validation F1 **0.8241**, holdout F1 **0.8121**.
  - **Candidates 1–8 (Iterations 1–10)**: climbed `0.7907 → 0.8006 → 0.8090 → 0.8151 → 0.8227 → 0.8244`
    (Pareto frontier **0.8553**).
  - **Candidate 9 (Iteration 11, winner)**: validation F1 **0.8430** (**+0.0189** over baseline),
    Pareto frontier **0.8789** (by Iteration 13), disjoint holdout F1 **0.8562** (**+0.0441**
    over baseline).
  - Saved `8,993 → 11,768` character instructions to `data/trained_prompts/amazon-google_gepa.json`.

## Abt-Buy with contrastive fine-tuned blocking (25 validation blocks, 25 holdout blocks)

Blocking with `data/models/fine-tuned-abt-buy-bge-small-contrastive` over the
672 train / 751 validation / 750 holdout record splits (`seed=42`) produced 22
train examples, 25 validation examples, and 25 holdout examples. Across 5 GEPA
iterations with student `openai/gpt-oss-120b-maas` and teacher
`gemini/gemini-4-argon` (`reasoning_effort="medium"`):

- **Candidate 0 (shipped baseline)**: validation F1 **0.8791** (21.98 / 25
  blocks), holdout F1 **0.9152**.
- **Candidate 1 (Iteration 1)**: validation F1 **0.9647** (+0.0856 over
  baseline).
- **Candidate 2 (Iteration 2, winner)**: validation F1 **0.9761** (**+0.0970**
  over baseline, 24.40 / 25 blocks), Pareto frontier **0.9891**, disjoint
  holdout F1 **0.9517** (**+0.0365** over baseline).
- **Candidates 3 and 4 (Iterations 3 and 5)**: validation F1 **0.9566** and
  **0.9547**.

The winning `AbtBuyBlockMatch` instructions (`9,338 → 12,821` characters, saved
to `data/trained_prompts/abt-buy_gepa.json`) added:

1. Stripping retailer/kit suffixes (`BD`, `KIT`, `2PK`, `B2`, `360`) and brand
   prefixes (`SON` in `SONKDLS32XBR9`) and checking `abt.description` for
   manufacturer model codes when `abt.name` lists an internal SKU.
2. Fallback matching via exact product identity when one side lacks a model
   code (`Linksys EtherFast 5-Port Workgroup Switch` ↔ `Linksys EZXS55W`).
3. Using exact or within-25% price agreement to confirm fallback matches rather
   than vetoing pairs with missing prices.

## Amazon-Google with contrastive fine-tuned blocking (35 validation blocks, 35 holdout blocks)

Blocking with `data/models/fine-tuned-amazon-google-bge-small-contrastive` over
the 2,388 train / 1,101 validation / 1,100 holdout record splits (`seed=42`)
produced 66 train examples, 35 validation examples, and 35 holdout examples.
Across 3 GEPA iterations:

- **Candidate 0 (shipped baseline)**: validation F1 **0.8253** (28.88 / 35
  blocks), holdout F1 **0.8213**.
- **Candidates 1 and 2 (Iterations 1 and 2)**: validation F1 **0.8042** and
  **0.7659**.
- **Candidate 3 (Iteration 3, winner)**: validation F1 **0.9236** (**+0.0983**
  over baseline, 32.32 / 35 blocks), Pareto frontier **0.9290**, disjoint
  holdout F1 **0.8982** (**+0.0769** over baseline).

### Why 1-to-N datasets gain +7.7 to +38.1 F1 points from GEPA reflection

In `src/serf/dspy/train.py`, `predicted_pairs` extracts all 2-element
combinations (`combinations(group.record_ids, 2)`) from every group in
`prediction.resolved` without filtering out same-source pairs (`left >= 100000`
and `right >= 100000`) and without calling `build_partition`. On 1-to-N
datasets (`amazon-google`, `walmart-amazon`, and `dblp-scholar`), one left-side
entity frequently matches multiple right-side duplicate listings. When the
baseline prompt places `[left_1, right_1, right_2]` into a single 3-element
group, `predicted_pairs` emits `(right_1, right_2)` and scores it as a false
positive against the strictly bipartite ground truth (Rule 5 of
`.cursor/rules/ml-experiments.mdc`).

During GEPA reflection, `gemini/gemini-4-argon` read the `make_dataset_metric`
error feedback (`"Emitted N pair(s) that are NOT matches: (100xxx, 100yyy)"`)
and rewrote the output formatting instructions on `amazon-google`,
`walmart-amazon`, and `dblp-scholar` to emit separate 2-element
`[left_record_id, right_record_id]` groups for each cross-source match rather
than 3+ element groups, eliminating same-source false positives on both
validation and holdout splits.

## Walmart-Amazon with contrastive fine-tuned blocking (35 validation blocks, 42 holdout blocks)

Blocking with `data/models/fine-tuned-walmart-amazon-bge-small-contrastive`
over the 5,321 train / 1,701 validation / 1,700 holdout record splits
(`seed=42`, `val_blocks=35`) produced 140 train examples, 35 validation
examples, and 42 holdout examples:

- **Candidate 0 (shipped baseline)**: validation F1 **0.8745** (initial pass;
  **0.9039** on full 35-block evaluation), holdout F1 **0.8785** (36.90 / 42
  blocks).
- **Candidate 1 (Iteration 1)**: validation F1 **0.9163** (32.07 / 35 blocks).
- **Candidate 2 (Iteration 4, winner)**: validation F1 **0.9471** (**+0.0726**
  over initial baseline, 33.15 / 35 blocks), Pareto frontier **0.9709**,
  disjoint holdout F1 **0.9533** (**+0.0748** over baseline, 40.04 / 42
  blocks).
- **Candidate 3 (Iteration 6)**: validation F1 **0.9135** (31.97 / 35 blocks).

The winning `WalmartAmazonBlockMatch` instructions (`7,315 → 6,984` characters,
saved to `data/trained_prompts/walmart-amazon_gepa.json`) enforce emitting
separate 2-element `[walmart_record_id, amazon_record_id]` groups when one
Walmart product matches multiple Amazon listings, plus character-by-character
normalized model number comparison against both `amazon.modelno` and
`amazon.title`.

## DBLP-Scholar with contrastive fine-tuned blocking (35 validation blocks, 44 holdout blocks)

Blocking with `data/models/fine-tuned-dblp-scholar-bge-small-contrastive` over
the 4,672 train / 2,100 validation / 2,101 holdout record splits (`seed=42`,
`val_blocks=35`) produced 119 train examples, 35 validation examples, and 44
holdout examples:

- **Candidate 0 (shipped baseline)**: validation F1 **0.6016** (initial pass;
  **0.5880** on 35-block evaluation), holdout F1 **0.6661** (29.31 / 44
  blocks). Because one DBLP paper frequently matches 2 to 6 Scholar entries in
  the same block, placing `[dblp_id, scholar_1, scholar_2, ...]` into a single
  group caused quadratic same-source `(scholar_i, scholar_j)` false positives
  in `predicted_pairs`.
- **Candidate 1 (Iteration 1, winner)**: validation F1 **0.9685** (**+0.3669**
  over initial baseline, 33.90 / 35 blocks), disjoint holdout F1 **0.9577**
  (**+0.2916** over baseline, 42.14 / 44 blocks).
- **Candidate 2 (Iteration 3)**: validation F1 **0.9649** (33.77 / 35 blocks).
- **Candidate 3 (Iteration 4)**: validation F1 **0.9679** (33.88 / 35 blocks),
  lifting the Pareto frontier aggregate to **0.9807**.

The winning `DblpScholarBlockMatch` instructions (`6,379 → 6,410` characters,
saved to `data/trained_prompts/dblp-scholar_gepa.json`) instruct the student to
emit a 2-element `[dblp_record_id, scholar_record_id]` group for each matching
Scholar entry and never place two Scholar records into the same group.

## DBLP-ACM with contrastive fine-tuned blocking and 35 validation blocks

Raising the validation budget from 200 records (6 blocks) to 1,100 records (35
blocks) and blocking with the contrastive fine-tuned BGE-small model
(`data/models/fine-tuned-dblp-acm-bge-small-contrastive`) resolved the 6-block
validation saturation. Across 4 GEPA reflection iterations with student
`openai/gpt-oss-120b-maas` and teacher `gemini/gemini-4-argon`
(`reasoning_effort="medium"`):

- **Candidate 0 (shipped baseline)**: validation F1 **0.9842** (34.45 / 35
  blocks; imperfect on blocks 10, 14, 19, 21, 24, 29, 33), holdout F1 **0.9803**
  (`serf train` end-to-end holdout pass; **0.9836** on a second independent
  pass).
- **Candidate 1 (Iteration 1)**: validation F1 **0.9783**, Pareto frontier
  **0.9883** (resolved blocks 10, 19, and 29 to 1.0).
- **Candidate 2 (Iteration 2, winner)**: validation F1 **0.9915** (+0.0073 over
  baseline, 34.70 / 35 blocks, 33 of 35 validation blocks at 1.0000), Pareto
  frontier **0.9955**, holdout F1 **0.9849** (**+0.0046** over baseline in the
  `serf train` holdout pass; **0.9789** on a second pass, within the ~0.01
  run-to-run LLM nondeterminism band).
- **Candidate 3 (Iteration 4)**: validation F1 **0.9841** (34.44 / 35 blocks).

### Holdout block-by-block decomposition (`dblp-acm`, 36 blocks)

Both Candidate 0 and Candidate 2 scored **1.0000 on 30 of the 36 holdout
blocks**. On the 6 blocks where they differed:

- **Trained prompt won on 3 holdout blocks** by recovering subtitle, prefix, and
  missing-author true matches that the baseline prompt rejected:
  - **Block 14 (`0.9677 → 1.0000`, +0.0323)**: Recovered `(666, 100588)` where
    DBLP had `authors='?'` and title `'Title, Foreword, Preface to the Special Issue on Spatial Database Systems, Index Vol. 3'` vs ACM `'Special issue on spatial database systems'`.
  - **Block 24 (`0.9565 → 1.0000`, +0.0435)**: Recovered `(730, 100741)` where
    ACM appended the book authors as a subtitle (`'Data warehousing and business intelligence for e-commerce: by Alan R. Simon & Steven L. Shaffer'`).
  - **Block 25 (`0.9714 → 1.0000`, +0.0286)**: Recovered `(2077, 101532)` where
    ACM prefixed `'Tutorial on storage technology: RAID and beyond'`.
- **Baseline scored higher on 3 holdout blocks**:
  - **Block 23 (`0.7500 → 0.6667`, -0.0833)**: Block 23 contains two 2001 DBLP
    `"Reminiscences on Influential Papers"` columns edited by Kenneth A. Ross
    (`304` and `968`) and one 2001 ACM `"Reminiscences on Influential Papers"`
    entry (`100551`) that omits the contributors. Candidate 0 merged all three
    into one group (emitting a same-source false positive `(304, 968)` alongside
    both cross-source pairs, F1 = 0.750). Candidate 2 enforced strict 1-to-1
    bipartite matching (eliminating the same-source false positive) and paired
    `968` with `100551` (F1 = 0.667).
  - **Blocks 9 (`0.9130 → 0.8636`), 18 (`1.0000 → 0.9091`), and 19 (`1.0000 → 0.9474`)**:
    Single-ID copy transpositions by the student LM in large (19–23 pair) blocks,
    reflecting standard ~0.01 run-to-run student generation variance.

## The validation set saturates at 200 records on four of the five datasets

Amazon-Google was the one dataset picked to go first under the older 200-record
validation budget precisely because its six validation examples score around
0.84 and can therefore order candidates. Abt-Buy at 200 validation records
showed the opposite:

```
Iteration 15: New valset pareto front scores: {0: 0.96, 1: 1.0, 2: 1.0, 3: 1.0, 4: 0.966, 5: 1.0}
Iteration 15: Best score on valset: 0.9875862068965517
Iteration 16: All subsample scores perfect for parent 3. Skipping.
```

Four of the six examples are already perfect, the aggregate is 0.9876, and GEPA
has begun skipping iterations because it cannot separate its candidates. That is
the same saturation DBLP-ACM showed in `gepa-example-yield.md`, and it is
expected on Walmart-Amazon and DBLP-Scholar too: every dataset except
Amazon-Google is easy enough that six examples run out of discriminating power.

So the honest summary of the 200-record validation configuration is that **200
validation records selects usefully on one of five datasets**. Raising
`dblp-acm` to 1,100 validation records (35 blocks) gave GEPA 7 imperfect
validation blocks to reflect on and lifted validation F1 from 0.9842 to 0.9915
(Pareto front 0.9955). Because the hand-tuned `DblpAcmBlockMatch` signature
already incorporates the dataset's venue crosswalk and exact-year rules from
`BENCHMARKS.md`, baseline holdout F1 is already 0.9836 (30 of 36 blocks at
1.0000), leaving almost no headroom above the ~0.01 LLM variance floor.

## What the Amazon-Google result shows

On Amazon-Google, GEPA improved its validation score by **+0.0379** and its
holdout score by **+0.0016**.

Without the holdout pass this run would have been reported as a 3.8-point win.
The honest reading is that it is worth approximately nothing: +0.0016 is far
inside the roughly 0.01 run-to-run variance these tasks show, so the trained
prompt is indistinguishable from the shipped one on data neither was fitted to.
Almost the entire validation gain was GEPA finding the six validation examples
rather than finding a better prompt.

This is the failure mode rule 1 of `.cursor/rules/ml-experiments.mdc` exists to
catch, and it is worth noting that the earlier trained-versus-untrained figure
this project published — DBLP-ACM at 0.9906 against 0.9737 — was a validation
comparison on both sides and is now known to be the same kind of number.

Two things follow for the setup rather than for the prompt:

- **Six validation examples is too few to select on.** 200 records yield 4 to 6
  scoreable blocks (`gepa-example-yield.md`), and a Pareto front over six
  examples can be climbed without generalising. Sizing validation to ~35
  blocks (1,100 records on `dblp-acm`) gives GEPA genuine multi-block signal.
- **The holdout pass has to stay.** It costs one parallelized pass over ~36
  blocks per prompt and it is the difference between reporting a validation
  climb and measuring out-of-sample generalisation.

## Provenance

- **amazon-google (6-val baseline)**: Trained on commit `94fc91a` (`seed=42`).
  Log: `/opt/cursor/artifacts/train_amazon-google.log`.
- **dblp-acm**: Trained on branch `cursor/gepa-tuning-contrastive-blocking-66f9`
  (`seed=42`, `blocking_model=data/models/fine-tuned-dblp-acm-bge-small-contrastive`,
  `student=openai/gpt-oss-120b-maas`, `teacher=gemini/gemini-4-argon` with
  `reasoning_effort=medium`). Logs:
  `/opt/cursor/artifacts/gepa_train_dblp_acm.log`,
  `/opt/cursor/artifacts/holdout_cand0.log`,
  `/opt/cursor/artifacts/holdout_cand2.log`. State:
  `data/gepa_logs/dblp-acm/b931915107de/gepa_state.bin`. Program:
  `data/trained_prompts/dblp-acm_gepa.json`.
- **abt-buy**: Trained on branch `cursor/gepa-tuning-contrastive-blocking-66f9`
  (`seed=42`, `blocking_model=data/models/fine-tuned-abt-buy-bge-small-contrastive`,
  `student=openai/gpt-oss-120b-maas`, `teacher=gemini/gemini-4-argon` with
  `reasoning_effort=medium`). Log:
  `/opt/cursor/artifacts/gepa_train_abt_buy.log`. State:
  `data/gepa_logs/abt-buy/497740abeb55/gepa_state.bin`. Program:
  `data/trained_prompts/abt-buy_gepa.json`.
- **amazon-google (contrastive, 35-val)**: Trained on branch
  `cursor/gepa-tuning-contrastive-blocking-66f9` (`seed=42`,
  `blocking_model=data/models/fine-tuned-amazon-google-bge-small-contrastive`,
  `student=openai/gpt-oss-120b-maas`, `teacher=gemini/gemini-4-argon` with
  `reasoning_effort=medium`). Log:
  `/opt/cursor/artifacts/gepa_train_amazon_google.log`. State:
  `data/gepa_logs/amazon-google/f8ab36ba6388/gepa_state.bin`. Program:
  `data/trained_prompts/amazon-google_gepa.json`.
- **walmart-amazon**: Trained on branch
  `cursor/gepa-tuning-contrastive-blocking-66f9` (`seed=42`,
  `blocking_model=data/models/fine-tuned-walmart-amazon-bge-small-contrastive`,
  `student=openai/gpt-oss-120b-maas`, `teacher=gemini/gemini-4-argon` with
  `reasoning_effort=medium`). Log:
  `/opt/cursor/artifacts/gepa_train_walmart_amazon.log`. State:
  `data/gepa_logs/walmart-amazon/3e5d73eb72fc/gepa_state.bin`. Program:
  `data/trained_prompts/walmart-amazon_gepa.json`.
- **dblp-scholar**: Trained on branch
  `cursor/gepa-tuning-contrastive-blocking-66f9` (`seed=42`,
  `blocking_model=data/models/fine-tuned-dblp-scholar-bge-small-contrastive`,
  `student=openai/gpt-oss-120b-maas`, `teacher=gemini/gemini-4-argon` with
  `reasoning_effort=medium`). Log:
  `/opt/cursor/artifacts/gepa_train_dblp_scholar.log`. State:
  `data/gepa_logs/dblp-scholar/6d4a5d87e2d4/gepa_state.bin`. Program:
  `data/trained_prompts/dblp-scholar_gepa.json`.
- **Gemini 4 Neon (`large`) 5-dataset training run**: Trained on branch
  `cursor/gepa-neon-training-66f9` (`seed=42`,
  `student=openai/gpt-oss-120b-maas`, `teacher=gemini/gemini-4-neon` with
  `teacher_reasoning_effort=large` mapped to `reasoning_effort="high"`):
  - `dblp-acm` (`--max-metric-calls 155 --num-threads 8`): Log
    `/opt/cursor/artifacts/gepa_neon_train_dblp-acm.log`, state
    `data/gepa_logs/dblp-acm/ef1df1cc47de/gepa_state.bin`, program
    `data/trained_prompts/dblp-acm_gepa.json`.
  - `abt-buy` (`--max-metric-calls 155 --num-threads 8`): Log
    `/opt/cursor/artifacts/gepa_neon_train_abt-buy.log`, state
    `data/gepa_logs/abt-buy/02ebad0eb9a8/gepa_state.bin`, program
    `data/trained_prompts/abt-buy_gepa.json`.
  - `amazon-google` (`--max-metric-calls 480 --num-threads 8`): Logs
    `/opt/cursor/artifacts/gepa_neon_train_amazon-google.log` and
    `/opt/cursor/artifacts/gepa_neon_train_amazon-google_320.log`, state
    `data/gepa_logs/amazon-google/797b027ca334/gepa_state.bin`, program
    `data/trained_prompts/amazon-google_gepa.json`.
  - `walmart-amazon` (`--max-metric-calls 320 --num-threads 8`): Log
    `/opt/cursor/artifacts/gepa_neon_train_walmart-amazon.log`, state
    `data/gepa_logs/walmart-amazon/59a3f3c3fae8/gepa_state.bin`, program
    `data/trained_prompts/walmart-amazon_gepa.json`.
  - `dblp-scholar` (`--max-metric-calls 155 --num-threads 6`): Log
    `/opt/cursor/artifacts/gepa_neon_train_dblp-scholar.log`, state
    `data/gepa_logs/dblp-scholar/d086b6bcc8ad/gepa_state.bin`, program
    `data/trained_prompts/dblp-scholar_gepa.json`.
- **Gemini Helium (`large`) 5-dataset training run**: Trained on branch
  `cursor/gepa-helium-training-66f9` (`seed=42`,
  `student=openai/gpt-oss-120b-maas`, `teacher=gemini/gemini-helium` with
  `teacher_reasoning_effort=large` mapped to `reasoning_effort="high"`):
  - `dblp-acm` (`--max-metric-calls 155 --num-threads 6`): Log
    `/opt/cursor/artifacts/gepa_helium_train_dblp-acm.log`, state
    `data/gepa_logs/dblp-acm/1116d48f7ac2/gepa_state.bin`, program
    `data/trained_prompts/dblp-acm_gepa.json`.
  - `abt-buy` (`--max-metric-calls 155 --num-threads 6`): Log
    `/opt/cursor/artifacts/gepa_helium_train_abt-buy.log`, state
    `data/gepa_logs/abt-buy/cac34b2b9445/gepa_state.bin`, program
    `data/trained_prompts/abt-buy_gepa.json`.
  - `amazon-google` (`--max-metric-calls 320 --num-threads 6`): Logs
    `/opt/cursor/artifacts/gepa_helium_train_amazon-google.log` and
    `/opt/cursor/artifacts/gepa_helium_train_amazon-google_320.log`, state
    `data/gepa_logs/amazon-google/2f7e0f8d9dce/gepa_state.bin`, program
    `data/trained_prompts/amazon-google_gepa.json`.
  - `walmart-amazon` (`--max-metric-calls 480 --num-threads 6`): Logs
    `/opt/cursor/artifacts/gepa_helium_train_walmart-amazon.log`,
    `/opt/cursor/artifacts/gepa_helium_train_walmart-amazon_320.log`, and
    `/opt/cursor/artifacts/gepa_helium_train_walmart-amazon_480.log`, state
    `data/gepa_logs/walmart-amazon/aca5f403fd23/gepa_state.bin`, program
    `data/trained_prompts/walmart-amazon_gepa.json`.
  - `dblp-scholar` (`--max-metric-calls 320 --num-threads 6`): Logs
    `/opt/cursor/artifacts/gepa_helium_train_dblp-scholar.log` and
    `/opt/cursor/artifacts/gepa_helium_train_dblp-scholar_320.log`, state
    `data/gepa_logs/dblp-scholar/e74d828cbb2c/gepa_state.bin`, program
    `data/trained_prompts/dblp-scholar_gepa.json`.
- **Gemini Helium (`xhigh` / maximum effort) 5-dataset training run**: Trained on branch
  `cursor/gepa-helium-training-66f9` (`seed=42`,
  `student=openai/gpt-oss-120b-maas`, `teacher=gemini/gemini-helium` with
  `teacher_reasoning_effort=xhigh` mapped to `thinkingLevel="xhigh"`):
  - `dblp-acm` (`--max-metric-calls 320 --num-threads 6`): Logs
    `/opt/cursor/artifacts/gepa_helium_xhigh_train_dblp-acm.log` and
    `/opt/cursor/artifacts/gepa_helium_xhigh_train_dblp-acm_320.log`, state
    `data/gepa_logs/dblp-acm/d826e40b1cde/gepa_state.bin`, program
    `data/trained_prompts/dblp-acm_gepa.json`.
  - `abt-buy` (`--max-metric-calls 155 --num-threads 6`): Log
    `/opt/cursor/artifacts/gepa_helium_xhigh_train_abt-buy.log`, state
    `data/gepa_logs/abt-buy/27a36b153634/gepa_state.bin`, program
    `data/trained_prompts/abt-buy_gepa.json`.
  - `amazon-google` (`--max-metric-calls 320 --num-threads 6`): Log
    `/opt/cursor/artifacts/gepa_helium_xhigh_train_amazon-google.log`, state
    `data/gepa_logs/amazon-google/e23c5186b8db/gepa_state.bin`, program
    `data/trained_prompts/amazon-google_gepa.json`.
  - `walmart-amazon` (`--max-metric-calls 480 --num-threads 6`): Log
    `/opt/cursor/artifacts/gepa_helium_xhigh_train_walmart-amazon.log`, state
    `data/gepa_logs/walmart-amazon/73e1be5f25ee/gepa_state.bin`, program
    `data/trained_prompts/walmart-amazon_gepa.json`.
  - `dblp-scholar` (`--max-metric-calls 320 --num-threads 6`): Log
    `/opt/cursor/artifacts/gepa_helium_xhigh_train_dblp-scholar.log`, state
    `data/gepa_logs/dblp-scholar/57975971474f/gepa_state.bin`, program
    `data/trained_prompts/dblp-scholar_gepa.json`.
  - `opensanctions-pairs` (`--max-metric-calls 320 --num-threads 6`,
    `--blocking-model data/models/fine-tuned-opensanctions-pairs-bge-small-contrastive`):
    Logs `/opt/cursor/artifacts/gepa_helium_xhigh_train_opensanctions-pairs.log`,
    `/opt/cursor/artifacts/bench_holdout_untrained_opensanctions-pairs.log`,
    `/opt/cursor/artifacts/bench_holdout_contrastive_untrained_opensanctions-pairs.log`, and
    `/opt/cursor/artifacts/bench_holdout_contrastive_trained_opensanctions-pairs.log`, state
    `data/gepa_logs/opensanctions-pairs/83ec5366e0df/gepa_state.bin`, program
    `data/trained_prompts/opensanctions-pairs_gepa.json`.
  - `usorg-bench` (`--max-metric-calls 640 --num-threads 6`,
    `--blocking-model data/models/fine-tuned-usorg-bench-bge-small-contrastive`):
    Logs `/opt/cursor/artifacts/gepa_helium_xhigh_train_usorg-bench.log`,
    `/opt/cursor/artifacts/gepa_helium_xhigh_train_usorg-bench_480.log`,
    `/opt/cursor/artifacts/gepa_helium_xhigh_train_usorg-bench_640.log`,
    `/opt/cursor/artifacts/bench_holdout_untrained_usorg-bench.log`,
    `/opt/cursor/artifacts/bench_holdout_contrastive_untrained_usorg-bench.log`, and
    `/opt/cursor/artifacts/bench_holdout_contrastive_trained_usorg-bench.log`, state
    `data/gepa_logs/usorg-bench/215125dbfa5c/gepa_state.bin`, program
    `data/trained_prompts/usorg-bench_gepa.json`.
- **Gemini Helium (`xhigh`) 7-dataset training run with `union` blocking and `k_clusters=3`**:
  Trained on branch `cursor/gepa-helium-training-66f9` (`seed=42`,
  `blocking_model=BAAI/bge-small-en-v1.5`, `blocking_strategy=union`, `k_clusters=3`,
  `student=openai/gpt-oss-120b-maas`, `teacher=gemini/gemini-helium`,
  `teacher_reasoning_effort=xhigh`, `--num-threads 8`):
  - `dblp-acm` (`--max-metric-calls 320`): Log
    `/opt/cursor/artifacts/gepa_union_k3_train_dblp-acm.log`, state
    `data/gepa_logs/dblp-acm/9cbff49005ec/gepa_state.bin`, program
    `data/trained_prompts/dblp-acm_gepa.json`.
  - `abt-buy` (`--max-metric-calls 320`): Log
    `/opt/cursor/artifacts/gepa_union_k3_train_abt-buy.log`, state
    `data/gepa_logs/abt-buy/8fad14774d99/gepa_state.bin`, program
    `data/trained_prompts/abt-buy_gepa.json`.
  - `amazon-google` (`--max-metric-calls 480`): Logs
    `/opt/cursor/artifacts/gepa_union_k3_train_amazon-google.log` and
    `/opt/cursor/artifacts/gepa_union_k3_train_amazon-google_480.log`, state
    `data/gepa_logs/amazon-google/81b02d96e670/gepa_state.bin`, program
    `data/trained_prompts/amazon-google_gepa.json`.
  - `walmart-amazon` (`--max-metric-calls 320`): Log
    `/opt/cursor/artifacts/gepa_union_k3_train_walmart-amazon.log`, state
    `data/gepa_logs/walmart-amazon/8af8eb027306/gepa_state.bin`, program
    `data/trained_prompts/walmart-amazon_gepa.json`.
  - `dblp-scholar` (`--max-metric-calls 320`): Log
    `/opt/cursor/artifacts/gepa_union_k3_train_dblp-scholar.log`, state
    `data/gepa_logs/dblp-scholar/762deeefe2c7/gepa_state.bin`, program
    `data/trained_prompts/dblp-scholar_gepa.json`.
  - `opensanctions-pairs` (`--max-metric-calls 320`): Logs
    `/opt/cursor/artifacts/gepa_union_k3_train_opensanctions-pairs.log` and
    `/opt/cursor/artifacts/bench_holdout_union_k3_trained_opensanctions-pairs.log`, state
    `data/gepa_logs/opensanctions-pairs/e45f55f672fe/gepa_state.bin`, program
    `data/trained_prompts/opensanctions-pairs_gepa.json`.
  - `usorg-bench` (`--max-metric-calls 320`): Logs
    `/opt/cursor/artifacts/gepa_union_k3_train_usorg-bench.log` and
    `/opt/cursor/artifacts/bench_holdout_union_k3_trained_usorg-bench.log`, state
    `data/gepa_logs/usorg-bench/931953a60823/gepa_state.bin`, program
    `data/trained_prompts/usorg-bench_gepa.json`.
