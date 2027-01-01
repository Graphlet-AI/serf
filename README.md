# SERF: Semantic Entity Resolution Framework

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12+-blue.svg)](https://python.org)

SERF is an open-source Python framework for **semantic entity resolution and canonicalization** (match and merge). It combines a 33M-parameter CPU embedding blocker (`BAAI/bge-small-en-v1.5` + FAISS) with DSPy-orchestrated Large Language Models (LLMs) for whole-block entity matching, schema alignment, and field-level canonical record merging.

With **just an open-weight 120B student model (`openai/gpt-oss-120b-maas`), multi-centroid `union` blocking (`k=3`), and DSPy GEPA reflective prompt optimization**—and zero LLM weight fine-tuning—SERF reaches **99.41% mean Round-1 holdout blocking recall** across seven benchmarks (including **100.0%** on Ukrainian and Russian Cyrillic firms in `opensanctions-pairs`), **90.56% seven-dataset mean block-partition F1 across 1,405 disjoint holdout blocks** (`gemini/gemini-helium` at `xhigh` reasoning effort), and **97.56%** (`opensanctions-pairs`) and **94.44%** (`usorg-bench`) three-iteration end-to-end holdout F1 while enforcing **100% identifier conservation**. On the five classic Leipzig / DeepMatcher benchmarks under single-centroid contrastive blocking (`name, k=1`), GEPA with `gemini/gemini-4-argon` reached **94.92% five-dataset mean disjoint holdout F1** (**98.49%** on DBLP-ACM, **95.77%** on DBLP-Scholar, **95.33%** on Walmart-Amazon, **95.17%** on Abt-Buy, and **89.82%** on Amazon-Google).

<div align="center">
  <img src="assets/entity_resolution.png" alt="Stages of entity resolution: blocking, matching, merging" width="600px" />
  <p><em>Source: <a href="https://medium.com/data-science/entity-resolution-identifying-real-world-entities-in-noisy-data-3e8c59f4f41c">Entity Resolution: Identifying Real-World Entities in Noisy Data</a></em></p>
</div>

---

## Why SERF?

Entity resolution across heterogeneous data sources is notoriously difficult:

- **Quadratic complexity ($O(N^2)$)** makes naive pairwise comparisons intractable at scale.
- **Rule-based heuristics and fuzzy joins** are brittle and require endless manual tuning.
- **Pure embedding similarity** works for coarse semantic grouping but fails to distinguish fine-grained differences (e.g., product model numbers, storage capacities, edition years).

SERF solves this by combining the speed of dense vector search with the reasoning capabilities of LLMs in a modular, multi-iteration pipeline:

1. **Semantic Blocking**: Dense embeddings (`BAAI/bge-small-en-v1.5`) and FAISS IVF index cluster records into small candidate blocks, filtering out 99%+ of non-matches without quadratic blowup.
2. **Whole-Block Partition Matching**: Rather than evaluating pairwise links independently, the LLM views all records in a candidate block simultaneously and outputs entity partitions (clusters). This prevents contradictory pairwise decisions (e.g., $A=B$, $B=C$, but $A \neq C$).
3. **Auditable Canonical Records**: Merged entities receive newly minted UUIDs while preserving full transitive lineage (`source_uuids`). Multi-valued attributes are deduplicated using type-aware semantic policies.
4. **Multi-Round Iterative Resolution**: Resolved entities are re-blocked and matched over multiple iterations. Records separated in the first round of coarse blocking get additional opportunities to merge.
5. **Prompt Optimization with GEPA**: Self-improving matching signatures powered by DSPy's Generative Prompt Optimization (GEPA), with strict train/validation/holdout data separation.

---

## Architecture & Data Flow

```text
Raw Records
    │
    ▼
[ 1. Semantic Blocking ] ──> Dense vector embeddings + FAISS IVF
    │                        Groups records into manageable blocks (e.g., 30–50 records)
    ▼
[ 2. Partition Matching ] ──> DSPy + LLM (XMLAdapter)
    │                         Partitions each block into resolved entity clusters
    ▼
[ 3. Canonical Merging ]  ──> Mints new UUIDs, records complete source lineage,
    │                         and deduplicates attributes by field semantics
    ▼
[ 4. Multi-Round Loop ]   ──> Re-blocks surviving canonical records for N iterations
    │
    ▼
Resolved Knowledge Graph
```

| Component           | Technology                                                                             |
| ------------------- | -------------------------------------------------------------------------------------- |
| **Package Manager** | [uv](https://docs.astral.sh/uv/)                                                       |
| **Data Processing** | [PySpark 4.x](https://spark.apache.org/) (optional distributed ETL & graph operations) |
| **LLM Framework**   | [DSPy](https://dspy.ai/) with `XMLAdapter` for structured XML/Pydantic outputs         |
| **Embeddings**      | `BAAI/bge-small-en-v1.5` via [Sentence-Transformers](https://sbert.net/)               |
| **Vector Indexing** | [FAISS](https://github.com/facebookresearch/faiss) (`IndexIVFFlat`)                    |
| **Prompt Tuning**   | DSPy GEPA (student/teacher reflection optimization)                                    |
| **Code Quality**    | Ruff (linting & formatting), zuban / mypy (static type checking)                       |

---

## The Resolved Record Data Model

Entity resolution merges multiple input records into unified canonical entities. To ensure data integrity, auditability, and no information loss, SERF enforces strict record conventions:

1. **UUID-Native Identity**: Every input entity has a UUID. When records merge, SERF mints a new UUID and records all constituent record UUIDs—including transitively merged ones—in `source_uuids`. Unmatched records preserve their original identity.
2. **Singular and List Fields via DSPy Field Annotations**: Every field in an entity schema compiles into a DSPy `Annotated[..., dspy.OutputField(...)]` annotation that tells the LLM how to compare and merge values at the field level:
   - **Singular fields (`cardinality: single`)**: The LLM compares candidate values across matched records and selects the single best, most complete, and accurate value.
   - **List fields (`cardinality: list`)**: The LLM compares values across matched records and deduplicates them into a list of individual values (for example, collapsing spelling or street/unit abbreviation variants into individual addresses or names while keeping distinct addresses or names separate).
3. **Type-Aware Merge Semantics**: Field values carry type-specific merge instructions and policies:

| Field Type                                       | Default Dedupe                  | Field-Level Merge Semantics                                                                                                      |
| ------------------------------------------------ | ------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `name`, `address`                                | Fuzzy (`dedupe: fuzzy`)         | Collapse spelling, initial, and street/unit abbreviation variants into the most complete form; keep distinct values separate.    |
| `identifier`, `email`, `phone`, `url`, `numeric` | Normalization (`dedupe: exact`) | Collapse case, punctuation, or scheme variants that denote the same value; keep distinct identifiers, phones, or URLs separate. |
| `text`                                           | Preserved (`dedupe: none`)      | Keep all distinct freeform text descriptions as separate list items, or select the most informative text when marked `single`.   |

### Example: Before and After Merging

```python
# Input records
[
    {"uuid": "11111111-...", "name": "Russell Jurney", "state": "CA"},
    {"uuid": "22222222-...", "name": "Russell H. Jurney", "state": "CA", "source_uuids": ["33333333-..."]},
    {"uuid": "44444444-...", "name": "Bob Dorf", "state": "NY"}
]

# Output canonical records
[
    {
        "uuid": "99999999-...",  # Newly minted UUID
        "name": ["Russell H. Jurney"],  # Fuller variant retained
        "state": ["CA"],  # Duplicate values deduplicated
        "source_uuids": ["11111111-...", "22222222-...", "33333333-..."]  # Full lineage preserved
    },
    {
        "uuid": "44444444-...",  # Unmatched record retained unchanged
        "name": ["Bob Dorf"],
        "state": ["NY"],
        "source_uuids": []
    }
]
```

### Declaring Schemas

You can define explicit entity schemas and merge policies in YAML:

```yaml
entity: Person
description: Cleaned person entity with contact details.
fields:
  - name: display_name
    type: name
    cardinality: single
    description: Primary display name, given name first.
    required: true
  - name: aliases
    type: name
    cardinality: list
    description: Known alternate names and aliases.
  - name: addresses
    type: address
    cardinality: list
    description: Street addresses, deduplicated into individual addresses.
  - name: state
    type: address
    description: Two-letter state abbreviation.
    merge:
      dedupe: exact # Exact matching prevents merging "CA" and "GA"
  - name: email
    type: email
    description: Email addresses.
  - name: bio
    type: text
    description: Freeform biography, preserved as array.
```

Inspect schemas, view generated DSPy signatures (`MergePerson`, `MatchAndMergePerson`), and test merge policies directly via the CLI:

```bash
# View resolved field policies, Pydantic models, and DSPy merge signatures
serf schema schemas/person.yml

# Merge records against a schema using DSPy field-level LLM annotations
serf schema schemas/person.yml --merge records.json --use-llm
```

---

## Quick Start

### Installation

Prerequisites:

- **Python 3.12+**
- **Java 11, 17, or 21** (required for PySpark operations)

Install dependencies using `uv`:

```bash
git clone https://github.com/Graphlet-AI/serf.git
cd serf
uv sync --extra dev
```

### Configure API Keys

Set your LLM credentials in a `.env` file or export them in your shell:

```bash
# Vertex AI / Google Cloud (for GPT OSS 120b student model)
export GOOGLE_CLOUD_PROJECT="your-gcp-project"
export VERTEX_AI_TOKEN="your-vertex-token"

# Gemini API (for Gemini Helium teacher/reflection model)
export GEMINI_API_KEY="your-gemini-api-key"
```

### Quick Python Example

```python
import asyncio
from serf.block.pipeline import SemanticBlockingPipeline
from serf.match.matcher import EntityMatcher
from serf.merge.canonical import canonicalize_groups

async def main():
    records = [
        {"id": 1, "name": "Apple iPhone 14 Pro 128GB Space Black", "price": "999"},
        {"id": 2, "name": "iPhone 14 Pro, 128 GB, Black", "price": "999.00"},
        {"id": 3, "name": "Samsung Galaxy S23 Ultra 256GB", "price": "1199"}
    ]

    # 1. Block records semantically
    blocking = SemanticBlockingPipeline(target_block_size=50)
    blocks, metrics = blocking.run(records)

    # 2. Match entities in blocks using LLM
    matcher = EntityMatcher()
    resolutions = await matcher.resolve_blocks(blocks)

    # 3. Canonicalize matches into unified records
    canonical_entities = canonicalize_groups(resolutions.groups, records)
    print(canonical_entities)

asyncio.run(main())
```

---

## CLI Reference

SERF provides a comprehensive Click CLI for running pipelines, evaluating benchmarks, and tuning prompts.

### 1. Core Entity Resolution Pipeline

```bash
# Run the complete end-to-end ER pipeline on your data
serf resolve --input data/entities.csv --output data/resolved/ --iteration 3

# Run individual pipeline stages
serf block --input data/entities.csv --output data/blocks/ --method semantic
serf match --input data/blocks/ --output data/matches/
serf eval --input data/matches/
serf edges --input data/graph_edges.parquet --output data/resolved_edges/
```

### 2. Benchmarks & Evaluation

SERF includes built-in loaders and evaluation runners for seven entity resolution benchmarks: the five standard Leipzig / DeepMatcher benchmarks (`dblp-acm`, `abt-buy`, `walmart-amazon`, `amazon-google`, `dblp-scholar`) plus two entity-disjoint real-world organization and sanctions benchmarks (`opensanctions-pairs` and `usorg-bench`):

```bash
# Download a benchmark dataset
serf download --dataset dblp-acm

# Run end-to-end benchmark evaluation
serf benchmark --dataset dblp-acm --output data/results/

# Run benchmark with multi-iteration re-blocking (default is 3 iterations)
serf benchmark --dataset dblp-acm --max-iterations 3

# Benchmark with union blocking (default: Slavic-normalized name + JSON, k=3 centroids)
serf benchmark --dataset amazon-google --blocking-strategy union --k-clusters 3

# Benchmark with rich blocking (union + non-redundant exact INN/OGRN/LEI/EIN identifier blocks)
serf benchmark --dataset opensanctions-pairs --blocking-strategy rich --k-clusters 3

# Profile dataset attributes and match discriminativeness with Spark SQL
serf profile-benchmark --dataset abt-buy --output data/abt_buy_profile.md
```

### 3. Prompt Optimization with DSPy GEPA

SERF uses GEPA to iteratively optimize DSPy matching signatures, using a student LM (`openai/gpt-oss-120b-maas`) guided by a reflection teacher LM (`gemini/gemini-helium` at `xhigh` / maximum reasoning effort):

```bash
# Inspect generated DSPy signatures and rendered prompts
serf prompts --dataset abt-buy

# Train a benchmark dataset's prompt with GEPA and a contrastive fine-tuned blocker
serf train --dataset dblp-acm \
  --blocking-model data/models/fine-tuned-dblp-acm-bge-small-contrastive \
  --num-threads 16

# Evaluate the trained prompt on the disjoint holdout split
serf benchmark --dataset dblp-acm --signature-mode per-dataset \
  --trained-prompts --eval-split holdout --max-iterations 3
```

### 4. Blocking Analysis, Embedding Sweeps & Contrastive Fine-Tuning

Evaluate and compare embedding models purely on candidate blocking recall without spending LLM tokens, or fine-tune embedding representations using contrastive learning:

```bash
# Sweep candidate embeddings across all blocking strategies (name, normalized, json, union, rich) with k=3
serf blocking-sweep --dataset dblp-acm --blocking-strategy all --k-clusters 3 --output data/blocking_sweep.json

# Rank candidate embeddings against published MTEB benchmark categories
serf mteb-rank --candidate-set all --sweep data/blocking_sweep.json

# Contrastive embedding fine-tuning with hard-negative mining and alias augmentation
serf fine-tune dblp-acm --model BAAI/bge-small-en-v1.5 --epochs 2 --batch-size 32 \
  --strategy union --hard-negative-ratio 0.5 --include-aliases --k-clusters 3 \
  --output-dir data/models/fine-tuned-dblp-acm-bge-small-contrastive --seed 42
```

---

## Latest Performance Results (`gpt-oss-120b`, `union` + `k=3` Blocking, and GEPA)

Most entity resolution papers test **pair classification (`PC-full` / `PC-down`)**: an oracle hands a fine-tuned cross-encoder or LLM a pre-selected list of candidate pairs, and the model answers yes or no to each pair in isolation. If a blocker would have missed a pair in real life, pair classification never finds out. If merging $A=B$ and $B=C$ would collapse a cluster across rounds, pair classification never sees that either.

SERF runs **whole-block entity resolution** on raw tables using **only an open-weight 120B student model (`openai/gpt-oss-120b-maas`) and DSPy GEPA reflective prompt optimization**—with **zero LLM weight fine-tuning** and a 33M-parameter CPU blocker (`BAAI/bge-small-en-v1.5`). Every number below carries its split (`holdout`, `validation`, or `all` full-table) and protocol label.

### 1. Multi-Centroid (`k=3`) and Slavic-Normalized `union` Blocking (7-Dataset Holdout)

Scaling FAISS `nlist` by `k_clusters=3`, combining Slavic-normalized names with full-record JSON (`er.blocking.strategy: union`), and stripping Russian/Ukrainian corporate legal-form prefixes with unified East-Slavic Cyrillic-to-Latin transliteration (`serf.block.normalize.normalize_for_blocking`) lifts **7-dataset mean Round-1 disjoint holdout blocking recall from `86.80%` to `99.41%` (`+12.61` points)** with `BAAI/bge-small-en-v1.5` (`seed=42`, `target_block_size=30`, `max_block_size=100`).

| Configuration (`BAAI/bge-small-en-v1.5`, `seed=42`) | 7-Dataset Mean Holdout PC | 7-Dataset Mean Holdout RR | 7-Dataset Mean Holdout BF1 | Mean Candidate Pairs | `opensanctions-pairs` Non-Stub PC | `opensanctions-pairs` Cyrillic RU/UA Firms |
| :-------------------------------------------------- | ------------------------: | ------------------------: | -------------------------: | -------------------: | --------------------------------: | -----------------------------------------: |
| `name`, `k=1` (previous default)                    |                    86.80% |                    96.48% |                     90.98% |               27,561 |                   94.58% (419/443) |                              50.0% (10/20) |
| `normalized`, `k=1`                                 |                    86.79% |                    96.47% |                     90.95% |               27,664 |                   96.16% (426/443) |                              85.0% (17/20) |
| `union`, `k=1`                                      |                    94.62% |                    93.76% |                 **94.12%** |               50,969 |                   98.42% (436/443) |                              90.0% (18/20) |
| `normalized`, `k=3` (scaled `nlist`)                |                    97.02% |                    89.74% |                     93.20% |               82,545 |                   99.10% (439/443) |                              90.0% (18/20) |
| **`union`, `k=3` (scaled `nlist`, shipped default)** |                **99.41%** |                    82.41% |                     90.05% |              145,083 |              **100.00% (443/443)** |                         **100.0% (20/20)** |

### 2. Latest 7-Dataset GEPA Optimization (`union`, `k=3`, `gemini/gemini-helium` at `xhigh`)

Using the shipped default pipeline (`BAAI/bge-small-en-v1.5`, `er.blocking.strategy: union`, `er.blocking.k_clusters: 3`, student `openai/gpt-oss-120b-maas`, reflection teacher `gemini/gemini-helium` at `xhigh` reasoning effort, `seed=42`), GEPA trains on disjoint `train` blocks, selects on `35` `val` blocks, and scores once on **`1,405` untouched disjoint `holdout` blocks** across all seven datasets:

```bash
uv run serf train --dataset <dataset> --blocking-strategy union --k-clusters 3 \
  --max-metric-calls 320 --num-threads 8 --seed 42
```

| Dataset (`union`, `k=3`, 35-val, `gemini-helium` `xhigh`) | Train Blocks | Val Blocks | Holdout Blocks | Validation F1 (Written → GEPA) | Disjoint Holdout F1 (Written → GEPA) | Holdout Gain |
| :-------------------------------------------------------- | -----------: | ---------: | -------------: | :----------------------------: | :----------------------------------: | -----------: |
| **DBLP-ACM** (`320` calls)                                |          526 |         35 |            217 |       99.24% → **99.93%**      |           98.89% → 98.84%            |       -0.05% |
| **Abt-Buy** (`320` calls)                                 |          137 |         35 |            152 |       90.36% → **92.77%**      |         90.35% → **94.43%**          |   **+4.08%** |
| **Amazon-Google** (`480` calls)                           |          336 |         35 |            201 |         84.30% → 84.30%        |           84.76% → 84.76%            |        0.00% |
| **Walmart-Amazon** (`320` calls)                          |          750 |         35 |            200 |       93.79% → **96.89%**      |         90.49% → **91.83%**          |   **+1.35%** |
| **DBLP-Scholar** (`320` calls)                            |          519 |         35 |            204 |       66.23% → **70.48%**      |         67.54% → **71.09%**          |   **+3.55%** |
| **OpenSanctions Pairs** (`320` calls)                     |          544 |         35 |            216 |       96.72% → **97.13%**      |         97.95% → **98.29%**          |   **+0.34%** |
| **USORG-Bench** (`320` calls)¹                            |        1,058 |         35 |            215 |       90.65% → **95.72%**      |         91.29% → **94.70%**          |   **+3.42%** |
| **5-Dataset Mean (Leipzig / DeepMatcher)**                |              |            |            974 |     **86.78% → 88.88%**        |       **86.40% → 88.19%**            |   **+1.79%** |
| **7-Dataset Mean (All Benchmarks)**                       |              |            |          1,405 |     **88.76% → 91.03%**        |       **88.75% → 90.56%**            |   **+1.81%** |

*¹ Two of `215` `usorg-bench` holdout blocks hit the 60s Vertex student request timeout and scored `0.0`.*

### 3. Three-Iteration End-to-End Holdout Resolution on `opensanctions-pairs` and `usorg-bench`

Evaluating the full three-iteration blocking + matching + canonical merging loop on the disjoint `holdout` split (`serf benchmark --dataset <dataset> --eval-split holdout --max-iterations 3 --blocking-strategy union --k-clusters 3 --signature-mode per-dataset --trained-prompts --seed 42`):

| Dataset | Pipeline Configuration | Precision | Recall | Holdout `E2E` F1 | TP / FP / Gold (Predicted / Scored) | Records Conserved |
| :------ | :--------------------- | --------: | -----: | ---------------: | ----------------------------------: | ----------------: |
| **OpenSanctions Pairs** | Baseline (`name, k=1`, untrained) | 99.53% | 92.39% | 95.83% | 425 / 2 / 460 | 100.0000% |
| **OpenSanctions Pairs** | Contrastive blocker (`name, k=1`, untrained) | 99.77% | 93.04% | 96.29% | 428 / 1 / 460 | 100.0000% |
| **OpenSanctions Pairs** | **`union, k=3` + `union, k=3` GEPA prompt** | **99.55%** | **95.65%** | **97.56%** | **440 / 2 / 460** (442 / 442) | **100.0000%** |
| **USORG-Bench** | Baseline (`name, k=1`, untrained) | 97.59% | 75.70% | 85.26% | 243 / 6 / 321 | 100.0000% |
| **USORG-Bench** | Contrastive blocker (`name, k=1`) + prior GEPA | 99.19% | 76.32% | 86.27% | 245 / 2 / 321 | 100.0000% |
| **USORG-Bench** | **`union, k=3` + `union, k=3` GEPA prompt** | 93.58% | **95.33%** | **94.44%** | **306 / 21 / 321** (328 / 327) | **100.0000%** |

On `opensanctions-pairs`, `17` of the `460` holdout gold pairs are blank `"Company"` / `"Person"` annotation stubs with empty names, aliases, and identifiers; `440 / 443` represents **99.32% non-stub end-to-end holdout recall** with only `2` false positives. On `usorg-bench`, `union, k=3` + GEPA lifts end-to-end holdout recall by `+19.01` points (`76.32% → 95.33%`) and holdout F1 by `+8.17` points (`86.27% → 94.44%`).

### 4. Prior 5-Dataset Contrastive Blocker + GEPA Holdout Comparison (`name, k=1`)

Earlier GEPA runs used `name, k=1` blocking with per-dataset contrastive fine-tuned `BAAI/bge-small-en-v1.5` checkpoints (`serf fine-tune`, 2 epochs on CPU, `1:3` positive-to-negative pairs, lifting `amazon-google` `name, k=1` holdout blocking recall from `67.05%` to `90.62%`). Under `gemini/gemini-4-argon` (`reasoning_effort="medium"`), GEPA lifted 5-dataset mean holdout block-partition F1 to **94.92%**; `gemini/gemini-4-neon` (`large`) reached **94.74%**, `gemini/gemini-helium` (`large`) reached **93.45%**, and `gemini/gemini-helium` (`xhigh`, enforcing strict disjoint block partitions) reached **88.50%** on 5 datasets (**89.82%** on 7 datasets).

| Dataset (`name, k=1`, contrastive, `gemini-4-argon`) | Train Blocks | Val Blocks | Holdout Blocks | Validation F1 (Written → GEPA) | Disjoint Holdout F1 (Written → GEPA) | Holdout Gain | Published `E2E` SOTA (SC-Block) | Published `PC-full` SOTA (Fine-Tuned Pair Classifiers) |
| :--------------------------------------------------- | -----------: | ---------: | -------------: | :----------------------------: | :----------------------------------: | -----------: | ------------------------------: | -----------------------------------------------------: |
| **DBLP-ACM**                                         |           90 |         35 |             36 |       98.42% → **99.15%**      |         98.03% → **98.49%**          |   **+0.46%** |                   not published |                                   99.32% (EM-Join '25) |
| **DBLP-Scholar**                                     |          119 |         35 |             44 |       60.16% → **96.85%**      |         66.61% → **95.77%**          |  **+29.16%** |                   not published |                             98.51% (Jellyfish-13B '24) |
| **Walmart-Amazon**                                   |          140 |         35 |             42 |       87.45% → **94.71%**      |         87.85% → **95.33%**          |   **+7.48%** |                          86.00% |                            91.62% (Qwen3-4B LoRA '26) |
| **Abt-Buy**                                          |           22 |         25 |             25 |       87.91% → **97.61%**      |         91.52% → **95.17%**          |   **+3.65%** |                          92.90% |                            95.15% (Qwen3-8B LoRA '26) |
| **Amazon-Google**                                    |           66 |         35 |             35 |       82.53% → **92.36%**      |         82.13% → **89.82%**          |   **+7.69%** |                          80.30% |                              81.69% (Jellyfish-7B '24) |
| **5-Dataset Mean**                                   |              |            |            182 |     **83.29% → 96.13%**        |       **85.23% → 94.92%**            |   **+9.69%** |                               — |                                                 93.26% |

*Protocol note: SERF's holdout block-partition columns report macro-averaged block-partition F1 on the disjoint `holdout` split reserved by `sample_random_splits` (`seed=42`). Published `E2E` SOTA (SC-Block, CIKM 2023) scores full-table blocking + pairwise matching, and published `PC-full` SOTA scores supervised pair classification over the pre-built DeepMatcher test pair tables.*

### 5. Full-Table 3-Iteration End-to-End Resolution (`--eval-split all`, Untrained)

We also evaluate SERF across the **100% unsplit tables** (`--eval-split all --max-iterations 3`) across three rounds of blocking, whole-block matching, merging, and transitive closure. Along the way, SERF enforces **100.0000% identifier conservation**: every input record ID must exit the pipeline either as a canonical record or inside one's `source_uuids` lineage list.

```bash
uv run serf benchmark --dataset <dataset> --signature-mode per-dataset \
  --eval-split all --max-iterations 3
```

| Benchmark Dataset  | Full-Table Records | Gold Pairs | Untrained `gpt-oss-120b` Precision | Untrained `gpt-oss-120b` Recall | Untrained Full-Table `E2E` F1 | GEPA Disjoint Holdout Block F1 | Published `E2E` SOTA (SC-Block) | Records Conserved |
| :----------------- | -----------------: | ---------: | ---------------------------------: | ------------------------------: | ----------------------------: | -----------------------------: | ------------------------------: | ----------------: |
| **DBLP-ACM**       |              4,910 |      2,224 |                             97.12% |                          98.61% |                    **97.86%** |                     **98.49%** |                   not published |         100.0000% |
| **Abt-Buy**        |              2,173 |      1,097 |                             97.49% |                          88.61% |                    **92.84%** |                     **95.17%** |                          92.90% |         100.0000% |
| **DBLP-Scholar**   |             66,879 |      5,347 |                             83.90% |                          94.56% |                    **88.91%** |                     **95.77%** |                   not published |         100.0000% |
| **Walmart-Amazon** |             24,628 |        962 |                             70.98% |                          84.41% |                    **77.11%** |                     **95.33%** |                          86.00% |         100.0000% |
| **Amazon-Google**  |              4,589 |      1,300 |                             56.11% |                          75.92% |                    **64.53%** |                     **89.82%** |                          80.30% |         100.0000% |
| **5-Dataset Mean** |                    |            |                             81.12% |                          88.42% |                    **84.25%** |                     **94.92%** |                               — |     **100.0000%** |

**Key takeaways across both protocols:**

- **Even before training, `gpt-oss-120b` ties published full-table `E2E` SOTA on Abt-Buy (`92.84%` vs. `92.90%`) and reaches `97.86%` on DBLP-ACM.**
- **GEPA closes the precision gap on hard product and bibliographic benchmarks**: On the disjoint holdout splits, contrastive blocking + GEPA lifts `gpt-oss-120b` to **`95.33%`** on Walmart-Amazon, **`89.82%`** on Amazon-Google, and **`95.77%`** on DBLP-Scholar.
- **Why we keep the two protocols separate**: A full-table run (`--eval-split all`) includes 100% of the unlinked catalog records (`24,628` on Walmart-Amazon and `66,879` on DBLP-Scholar) and runs 3-round transitive closure, whereas the `holdout` split is a disjoint match-group sample (`750` to `2,101` records) because per-dataset GEPA training and contrastive blocking consume the `train` and `val` splits. Never mix numbers across splits or protocols.
- **100.0000% identifier conservation on every dataset**: On the full tables, the LLM omitted or double-claimed records in `3` to `18` blocks per dataset. SERF's partition recovery caught and repaired every single one.

For the complete lab notebooks, commands, seeds, and logs behind every number above:

- [experiments/gepa-tuning-results.md](experiments/gepa-tuning-results.md): 7-dataset GEPA prompt optimization across `union, k=3` (`90.56%` mean holdout F1 across `1,405` blocks, plus `97.56%` / `94.44%` end-to-end 3-iteration holdout F1) and prior `name, k=1` teacher comparisons (`Argon`, `Neon`, `Helium`).
- [experiments/blocking-multicentroid-slavic.md](experiments/blocking-multicentroid-slavic.md): Multi-centroid `k=3` scaled-`nlist` blocking, multi-strategy `union`/`rich` ablation (`99.41%` 7-dataset mean holdout PC), and Ukrainian/Russian Cyrillic firm normalization (`50% → 100%` recall).
- [experiments/embedding-contrastive-finetuning.md](experiments/embedding-contrastive-finetuning.md): Contrastive fine-tuning of `BAAI/bge-small-en-v1.5` (`+23.6%` `name, k=1` blocking recall on Amazon-Google).
- [experiments/split-sizing.md](experiments/split-sizing.md): Why 6-block validation sets saturate and how splits were resized to ~35 validation blocks.
- [experiments/full-scale-benchmark.md](experiments/full-scale-benchmark.md): Full-table 3-iteration end-to-end benchmark and why match-group samples overstate precision.
- [experiments/state-of-the-art.md](experiments/state-of-the-art.md): Literature audit separating `PC-full`, `PC-down`, and `E2E` protocols.
- [BENCHMARKS.md](BENCHMARKS.md): Attribute discriminativeness and dataset profiles.

---

## Configuration

All configuration is centralized in `config.yml` and accessed through `serf.config.config`:

```yaml
models:
  student: "openai/gpt-oss-120b-maas" # Fast open-weight task model
  teacher: "gemini/gemini-helium" # Reflection model for GEPA
  teacher_reasoning_effort: "xhigh"
  llm: "${models.student}"
  embedding: "BAAI/bge-small-en-v1.5" # Vector blocking model
  request_timeout_seconds: 60
  teacher_request_timeout_seconds: 480

optimize:
  auto: "light"
  num_threads: 16
  val_blocks: 35

er:
  max_iterations: 3 # Multi-round resolution rounds
  blocking:
    strategy: union # Slavic-normalized name + full-record JSON
    k_clusters: 3 # Nearest FAISS centroids per record (scales nlist by k)
    target_block_size: 30
    min_block_size: 2
    max_block_size: 100

merge:
  semantics:
    name:
      dedupe: fuzzy
      threshold: 0.80
    address:
      dedupe: fuzzy
      threshold: 0.80
    identifier:
      dedupe: exact
```

Access configuration in Python:

```python
from serf.config import config

model_name = config.get("models.llm")
max_iterations = config.get("er.max_iterations", 3)
```

---

## Project Structure

```text
src/serf/
├── cli/             # Click CLI commands and entry points
├── block/           # Vector embeddings, FAISS clustering, and blocking pipeline
├── match/           # LLM matching, UUID mapping, and partition building
├── merge/           # Canonical record creation, type-aware semantics, and lineage
├── schema/          # Schema parsing, YAML specification, and Pydantic model generation
├── edge/            # Knowledge graph edge resolution and deduplication
├── dspy/            # DSPy signatures, XML adapters, prompt optimization (GEPA)
├── eval/            # Evaluation metrics, dataset loaders, and benchmark splits
├── analyze/         # Spark SQL attribute profiling and field type detection
├── config.py        # Centralized YAML configuration loader
└── logs.py          # Structured logging
```

---

## Documentation

| Document                                             | What it covers                                                                |
| ---------------------------------------------------- | ----------------------------------------------------------------------------- |
| [docs/MISSION.md](docs/MISSION.md)                   | What SERF is proving, and what counts as state of the art                     |
| [docs/CODING_STANDARDS.md](docs/CODING_STANDARDS.md) | Simple, minimal, readable code — start here before contributing               |
| [docs/ID_INVARIANTS.md](docs/ID_INVARIANTS.md)       | The identifier-conservation contract for match/merge, and how to test it      |
| [docs/RESEARCH_LOOP.md](docs/RESEARCH_LOOP.md)       | Experiment registry, metrics, evaluation protocols, and reproducibility rules |
| [docs/QUICKSTART.md](docs/QUICKSTART.md)             | Getting started guide and practical walkthrough                               |
| [docs/SCALABILITY.md](docs/SCALABILITY.md)           | Vector engine options for blocking beyond RAM                                 |
| [docs/FINE_TUNING.md](docs/FINE_TUNING.md)           | Embedding fine-tuning with contrastive learning                               |

---

## Development

```bash
# Install dependencies
uv sync --extra dev

# Run the test suite
uv run pytest tests/

# Run linter and code formatter
uv run ruff check --fix src tests
uv run ruff format src tests

# Static type checking
uv run zuban check src tests

# Pre-commit hooks
pre-commit run --all-files
```

---

## References

1. Jurney, R. (2024). "[The Rise of Semantic Entity Resolution](https://towardsdatascience.com/the-rise-of-semantic-entity-resolution/)." _Towards Data Science_.
2. Khattab, O. et al. (2024). "DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines." _ICLR 2024_.
3. Li, Y. et al. (2021). "Ditto: A Simple and Efficient Entity Matching Framework." _VLDB 2021_.
4. Mudgal, S. et al. (2018). "Deep Learning for Entity Matching: A Design Space Exploration." _SIGMOD 2018_.
5. Papadakis, G. et al. (2020). "Blocking and Filtering Techniques for Entity Resolution: A Survey." _ACM Computing Surveys_.

---

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.
