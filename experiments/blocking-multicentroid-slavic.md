# Multi-Centroid (`k=3`), Multi-Strategy Blocking, and Slavic Firm Normalization

## Summary

Setting FAISS clustering to `k_clusters=3` with `nlist` scaled by `k_clusters`, switching the default blocking strategy from `name` to `union` (`normalized` name + `json`), and stripping Russian/Ukrainian corporate legal-form prefixes with East-Slavic Cyrillic-to-Latin transliteration lifts **7-dataset mean Round-1 holdout blocking recall from `0.8680` to `0.9941` (`+0.1261`)** under `BAAI/bge-small-en-v1.5`.

On `opensanctions-pairs` holdout (`1,200` records, `460` gold pairs, `443` non-stub pairs, `20` non-stub Cyrillic firm pairs, `seed=42`):

- **Ukrainian & Russian Cyrillic firm blocking recall** jumps from **`10/20` (`50.0%`)** (`name, k=1`) to **`17/20` (`85.0%`)** (`normalized, k=1`, zero extra LLM pairs) and **`20/20` (`100.0%`)** (`union, k=3`).
- **Non-stub holdout blocking recall** reaches **`443/443` (`100.0%`)** in Round 1 (`union, k=3`).
- **Overall holdout blocking recall** (including `17` nameless `"Company"`/`"Person"` annotation stubs) rises from `0.9217` (`424/460`) to `0.9826` (`452/460`).

## Why Ukrainian and Russian Firms Failed Under Raw `name` Blocking

Across `opensanctions-pairs` (`142` Cyrillic organization gold pairs total), spelled-out legal prefixes dominate WordPiece tokenization under `BAAI/bge-small-en-v1.5`:

- Russian: `ОБЩЕСТВО С ОГРАНИЧЕННОЙ ОТВЕТСТВЕННОСТЬЮ "СКС"` (36 of 41 tokens are legal-form boilerplate)
- Ukrainian: `Товариство з обмеженою відповідальністю "СКС"` (34 of 39 tokens are legal-form boilerplate)

Unrelated Russian LLCs cluster tightly with each other (`cos = 0.74–0.82`) and unrelated Ukrainian LLCs form a separate pure cluster (`cos = 0.82–0.83`). Stripping Russian/Ukrainian spelled-out and abbreviated legal forms, stripping quotation marks, and transliterating East-Slavic Cyrillic (folding Ukrainian `і/ї/є/ґ` and Russian `и/ы/е/ё/э/г` into shared ASCII Latin) aligns both cross-language Ukrainian–Russian pairs (`"sks" == "sks"`, `"geodar" == "geodar"`, `"moslegenda" == "moslegenda"`, `"kirasa" == "kirasa"`) and cross-script Cyrillic–Latin pairs (`"tpz-rondol"` vs `"TPZ-Rondol"`) while leaving non-Slavic English strings untouched.

## Holdout Blocking Results Across All 7 Datasets (`BAAI/bge-small-en-v1.5`, `seed=42`)

Split: disjoint `holdout` split drawn by `sample_random_splits` (`seed=42`, `target_block_size=30`, `max_block_size=100`). `PC` = Pair Completeness (blocking recall), `RR` = Reduction Ratio, `BF1` = `2 * PC * RR / (PC + RR)`.

| Dataset | Holdout Records | Gold Pairs | `name` `k=1` PC / BF1 / Pairs | `normalized` `k=1` PC / BF1 / Pairs | `union` `k=1` PC / BF1 / Pairs | `normalized` `k=3` (scaled `nlist`) PC / BF1 / Pairs | `union` `k=3` (scaled `nlist`) PC / BF1 / Pairs |
| --- | ---: | ---: | --- | --- | --- | --- | --- |
| `dblp-acm` | 1,100 | 517 | `0.9942` / `0.9746` / `26,735` | `0.9942` / `0.9746` / `26,735` | `0.9942` / `0.9555` / `48,547` | `0.9981` / `0.9304` / `77,816` | **`1.0000`** / `0.8719` / `137,238` |
| `dblp-scholar` | 2,101 | 528 | `0.9432` / `0.9610` / `45,368` | `0.9432` / `0.9610` / `45,368` | `0.9754` / `0.9666` / `92,612` | `0.9867` / `0.9606` / `141,777` | **`0.9962`** / `0.9329` / `270,990` |
| `abt-buy` | 750 | 380 | `0.8947` / `0.9200` / `14,940` | `0.8947` / `0.9200` / `14,940` | `0.9474` / `0.9368` / `20,673` | `0.9974` / `0.9362` / `33,135` | **`1.0000`** / `0.8954` / `53,190` |
| `amazon-google` | 1,100 | 352 | `0.6705` / `0.7905` / `22,397` | `0.6705` / `0.7905` / `22,397` | `0.8239` / `0.8751` / `40,397` | `0.9489` / `0.9126` / `73,095` | **`0.9858`** / `0.8808` / `123,327` |
| `walmart-amazon` | 1,700 | 108 | `0.9259` / `0.9502` / `35,091` | `0.9259` / `0.9502` / `35,091` | `0.9815` / `0.9704` / `58,400` | **`1.0000`** / `0.9674` / `91,160` | **`1.0000`** / `0.9421` / `158,026` |
| `opensanctions-pairs` | 1,200 | 460 | `0.9217` / `0.9437` / `23,859` | `0.9304` / `0.9478` / `24,538` | `0.9543` / `0.9468` / `43,622` | `0.9630` / `0.9281` / `75,128` | **`0.9826`** / `0.9083` / `111,966` |
| `usorg-bench` | 1,201 | 321 | `0.7259` / `0.8289` / `24,538` | `0.7165` / `0.8227` / `24,581` | `0.9470` / `0.9370` / `52,534` | `0.8972` / `0.8891` / `85,701` | **`0.9938`** / `0.8720` / `160,843` |
| **Mean (7 datasets)** | — | — | **`0.8680`** / `0.9098` / `27,561` | `0.8679` / `0.9095` / `27,664` | `0.9462` / **`0.9412`** / `50,969` | `0.9702` / `0.9320` / `82,545` | **`0.9941`** / `0.9005` / `145,083` |

### Why `nlist` Scales by `k_clusters`

With `k=3` and unscaled `nlist = n // target_block_size`, average block size triples from `30` to `~64–90`, triggering arbitrary slicing at `max_block_size=100` and inflating candidate pairs (`206,942` mean pairs, `mean_RR = 0.7400`, `mean_BF1 = 0.8474`). Scaling `nlist = min(n, max(1, (n * k_clusters) // target_block_size))` keeps average block size at `~28–29`, cuts candidate pairs by `30%` (`145,083` vs `206,942`), and raises `mean_BF1` by `+0.0531` (`0.8474 -> 0.9005`).

### Exact Identifier Blocks (`rich` strategy)

On `opensanctions-pairs` holdout (`seed=42`), exact matching on normalized high-specificity identifiers (`INN`, `OGRN`, `LEI`, `EIN`, `identifiers` tokens of length >= 5 containing a digit) produces `136` distinct pairs with `116/136` (`85.29%`) true-positive precision. Under `strategy="rich"`, only identifier blocks containing at least one pair not already co-blocked by semantic views are appended.

## CLI Verification Artifact (`seed=99`)

Command:

```bash
uv run serf blocking-sweep -d opensanctions-pairs -d usorg-bench \
  -m BAAI/bge-small-en-v1.5 \
  --prompt "Represent this sentence for searching relevant passages: " \
  --sample 1200 --seed 99 \
  -o /opt/cursor/artifacts/blocking-sweep-k3-all-strategies.json
```

Results (`1,200`-record sample, `seed=99`, `k=3`):

- `opensanctions-pairs` (`475` gold pairs): `name` `0.9537` (`BF1 0.9249`), `normalized` `0.9747` (`BF1 0.9305`), `json` `0.6653` (`BF1 0.7700`), `union` `0.9811` (`BF1 0.9031`), `rich` `0.9811` (`BF1 0.9031`).
- `usorg-bench` (`348` gold pairs): `name` `0.8649` (`BF1 0.8747`), `normalized` `0.8649` (`BF1 0.8747`), `json` `0.9655` (`BF1 0.9122`), `union` `0.9943` (`BF1 0.8684`), `rich` `0.9943` (`BF1 0.8684`).
