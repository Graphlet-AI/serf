"""Benchmark datasets for entity resolution evaluation."""

import gzip
import io
import json
import random
import urllib.request
import uuid as uuid_module
import zipfile
from collections.abc import Hashable
from pathlib import Path
from typing import Any

import pandas as pd

from serf.config import config
from serf.dspy.types import Entity
from serf.eval.metrics import connected_components, evaluate_resolution
from serf.logs import get_logger

logger = get_logger(__name__)

# Dataset registry with download URLs
# Leipzig format: tableA, tableB, perfectMapping CSV in a zip
DATASET_REGISTRY: dict[str, dict[str, str]] = {
    "dblp-acm": {
        "url": "https://dbs.uni-leipzig.de/files/datasets/DBLP-ACM.zip",
        "table_a_name": "DBLP2.csv",
        "table_b_name": "ACM.csv",
        "mapping_name": "DBLP-ACM_perfectMapping.csv",
        "mapping_col_a": "idDBLP",
        "mapping_col_b": "idACM",
        "domain": "bibliographic",
        "difficulty": "easy",
    },
    "dblp-scholar": {
        "url": "https://dbs.uni-leipzig.de/files/datasets/DBLP-Scholar.zip",
        "table_a_name": "DBLP1.csv",
        "table_b_name": "Scholar.csv",
        "mapping_name": "DBLP-Scholar_perfectMapping.csv",
        "mapping_col_a": "idDBLP",
        "mapping_col_b": "idScholar",
        "domain": "bibliographic",
        "difficulty": "medium",
    },
    "abt-buy": {
        "url": "https://dbs.uni-leipzig.de/files/datasets/Abt-Buy.zip",
        "table_a_name": "Abt.csv",
        "table_b_name": "Buy.csv",
        "mapping_name": "abt_buy_perfectMapping.csv",
        "mapping_col_a": "idAbt",
        "mapping_col_b": "idBuy",
        "domain": "products",
        "difficulty": "hard",
    },
    # DeepMatcher exp_data zips: tableA.csv, tableB.csv, train/valid/test.csv
    "walmart-amazon": {
        "url": (
            "https://pages.cs.wisc.edu/~anhai/data1/deepmatcher_data/"
            "Structured/Walmart-Amazon/walmart_amazon_exp_data.zip"
        ),
        "table_a_name": "tableA.csv",
        "table_b_name": "tableB.csv",
        "domain": "products",
        "difficulty": "hard",
    },
    "amazon-google": {
        "url": (
            "https://pages.cs.wisc.edu/~anhai/data1/deepmatcher_data/"
            "Structured/Amazon-Google/amazon_google_exp_data.zip"
        ),
        "table_a_name": "tableA.csv",
        "table_b_name": "tableB.csv",
        "domain": "products",
        "difficulty": "hard",
    },
    "opensanctions-pairs": {
        "url": "https://data.opensanctions.org/contrib/training/pairs-20251209.json.gz",
        "table_a_name": "tableA.csv",
        "table_b_name": "tableB.csv",
        "domain": "sanctions-osint",
        "difficulty": "hard",
    },
    "usorg-bench": {
        "url": (
            "https://huggingface.co/datasets/tensorust/usorg-bench/resolve/v1.0.1/fixture/pairs.csv"
        ),
        "records_url": (
            "https://huggingface.co/datasets/tensorust/usorg-bench/"
            "resolve/v1.0.1/fixture/records.csv"
        ),
        "table_a_name": "tableA.csv",
        "table_b_name": "tableB.csv",
        "domain": "organizations",
        "difficulty": "hard",
    },
}

# Candidate columns for entity name (first match wins)
NAME_CANDIDATES = ("title", "name", "product_name", "product_title", "book_title")

# Columns that must stay strings even when every cell looks numeric (e.g. 5-digit
# ZIP codes with leading zeros, 4-digit birth years, or numeric registration IDs).
_STRING_COLUMNS: dict[Hashable, Any] = {
    "zip5": str,
    "identifiers": str,
    "birth_date": str,
}

# OpenSanctions FollowTheMoney link schemas that are 100% auto-merge propagations
# rather than analyst-judged entity resolution decisions.
_OPENSANCTIONS_AUTO_MERGE_SCHEMAS = frozenset(
    {"Occupancy", "Succession", "Ownership", "Family", "Directorship", "UnknownLink"}
)

# Generic FollowTheMoney schema captions used when an entity lacks a primary name.
_OPENSANCTIONS_GENERIC_CAPTIONS = frozenset(
    {
        "person",
        "company",
        "organization",
        "legal entity",
        "legalentity",
        "position",
        "vessel",
        "security",
        "cryptowallet",
        "airplane",
        "publicbody",
        "public body",
    }
)

_OPENSANCTIONS_SAMPLE_PAIRS = 3000
_OPENSANCTIONS_SEED = 42

# Offset for right table IDs to avoid collisions with left table
RIGHT_ID_OFFSET = 100000

# Fixed namespace so a benchmark record's uuid is the same on every load, which
# is what lets two runs' lineage be compared.
_BENCHMARK_UUID_NAMESPACE = uuid_module.UUID("6f6b3f9a-3d7c-4a4e-9c2f-5b1f0a7d8e21")


def _load_csv(path: Path) -> pd.DataFrame:
    """Load CSV with encoding fallback (utf-8, then latin-1).

    Parameters
    ----------
    path : Path
        Path to the CSV file

    Returns
    -------
    pd.DataFrame
        Loaded DataFrame
    """
    for encoding in ("utf-8", "latin-1"):
        try:
            df: pd.DataFrame = pd.read_csv(path, encoding=encoding, dtype=_STRING_COLUMNS)
            return df
        except UnicodeDecodeError:
            continue
    df = pd.read_csv(path, encoding="latin-1", dtype=_STRING_COLUMNS)
    return df


def _load_csv_from_zip(zf: zipfile.ZipFile, name: str) -> pd.DataFrame:
    """Load a CSV file from inside a zip archive.

    Parameters
    ----------
    zf : zipfile.ZipFile
        Open zip file
    name : str
        Name of the CSV file within the zip

    Returns
    -------
    pd.DataFrame
        Loaded DataFrame
    """
    with zf.open(name) as f:
        raw = f.read()
    for encoding in ("utf-8", "latin-1"):
        try:
            text = raw.decode(encoding)
            df: pd.DataFrame = pd.read_csv(io.StringIO(text), dtype=_STRING_COLUMNS)
            return df
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue
    text = raw.decode("latin-1", errors="replace")
    df = pd.read_csv(io.StringIO(text), dtype=_STRING_COLUMNS)
    return df


def _find_zip_member(zf: zipfile.ZipFile, basename: str) -> str | None:
    """Find a zip member by basename, ignoring directory prefixes.

    Parameters
    ----------
    zf : zipfile.ZipFile
        Open zip file
    basename : str
        File name to match (e.g. ``tableA.csv``)

    Returns
    -------
    str | None
        Zip member path, or None if not found
    """
    matches: list[str] = []
    for name in zf.namelist():
        if name.endswith("/"):
            continue
        parts = name.replace("\\", "/").split("/")
        if parts[-1] == basename and "__MACOSX" not in parts:
            matches.append(name)
    if not matches:
        return None
    return min(matches, key=lambda n: n.count("/"))


def _row_id_map(df: pd.DataFrame) -> dict[str, int]:
    """Map source ``id`` values to zero-based row indices.

    Parameters
    ----------
    df : pd.DataFrame
        Table with an ``id`` column

    Returns
    -------
    dict[str, int]
        Stringified source id to row index
    """
    return {str(row["id"]): i for i, (_idx, row) in enumerate(df.iterrows())}


def _build_ground_truth_deepmatcher(
    source: Path | zipfile.ZipFile,
    table_a: pd.DataFrame,
    table_b: pd.DataFrame,
) -> set[tuple[int, int]]:
    """Build ground truth from DeepMatcher train/valid/test label files.

    Label files use source ``ltable_id`` / ``rtable_id`` values. Pairs are
    remapped to left row index and right row index + RIGHT_ID_OFFSET so they
    match ``BenchmarkDataset.to_entities``.

    Parameters
    ----------
    source : Path | zipfile.ZipFile
        Directory or zip containing train.csv, valid.csv, test.csv
    table_a : pd.DataFrame
        Left entity table
    table_b : pd.DataFrame
        Right entity table

    Returns
    -------
    set[tuple[int, int]]
        Set of (left_row_id, right_row_id + offset) match pairs
    """
    a_id_to_int = _row_id_map(table_a)
    b_id_to_int = _row_id_map(table_b)
    pairs: set[tuple[int, int]] = set()
    for fname in ("train.csv", "valid.csv", "test.csv"):
        if isinstance(source, zipfile.ZipFile):
            member = _find_zip_member(source, fname)
            if member is None:
                continue
            df = _load_csv_from_zip(source, member)
        else:
            path = source / fname
            if not path.exists():
                continue
            df = _load_csv(path)
        if "ltable_id" not in df.columns or "rtable_id" not in df.columns:
            continue
        if "label" not in df.columns:
            continue
        matches = df[df["label"] == 1]
        for _, row in matches.iterrows():
            a_key = str(row["ltable_id"])
            b_key = str(row["rtable_id"])
            if a_key in a_id_to_int and b_key in b_id_to_int:
                pairs.add((a_id_to_int[a_key], b_id_to_int[b_key] + RIGHT_ID_OFFSET))
    return pairs


def _download_bytes(url: str) -> bytes:
    """Download raw bytes from an HTTP(S) URL.

    Parameters
    ----------
    url : str
        Source URL

    Returns
    -------
    bytes
        Downloaded response body
    """
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as response:
        data: bytes = response.read()
        return data


def _dedupe_strings(
    items: list[Any],
    *,
    limit: int | None = None,
    exclude: str | None = None,
) -> list[str]:
    """Deduplicate non-empty strings while preserving order.

    Parameters
    ----------
    items : list[Any]
        Candidate values
    limit : int | None
        Maximum values to keep
    exclude : str | None
        Optional value to skip

    Returns
    -------
    list[str]
        Distinct stripped strings
    """
    seen: set[str] = set()
    if exclude:
        seen.add(exclude.strip())
    result: list[str] = []
    for raw in items:
        value = str(raw).strip()
        if not value or value in seen:
            continue
        seen.add(value)
        result.append(value)
        if limit is not None and len(result) >= limit:
            break
    return result


def _flatten_opensanctions_entity(entity: dict[str, Any]) -> dict[str, str]:
    """Flatten a FollowTheMoney entity dict into a tabular benchmark row.

    Parameters
    ----------
    entity : dict[str, Any]
        OpenSanctions FollowTheMoney entity object

    Returns
    -------
    dict[str, str]
        Flat column values for ``tableA.csv`` or ``tableB.csv``
    """
    props = entity.get("properties") or {}
    names = props.get("name") or []
    aliases_raw = (
        list(names)
        + (props.get("alias") or [])
        + (props.get("weakAlias") or [])
        + (props.get("previousName") or [])
    )
    caption = str(entity.get("caption") or "").strip()
    primary = ""
    if caption and caption.lower() not in _OPENSANCTIONS_GENERIC_CAPTIONS:
        primary = caption
    else:
        for candidate in aliases_raw:
            text = str(candidate).strip()
            if text and text.lower() not in _OPENSANCTIONS_GENERIC_CAPTIONS:
                primary = text
                break
        if not primary:
            primary = caption or str(entity.get("id") or "")

    aliases = "; ".join(_dedupe_strings(aliases_raw, limit=8, exclude=primary))
    dates = _dedupe_strings(
        (props.get("birthDate") or [])
        + (props.get("incorporationDate") or [])
        + (props.get("buildDate") or []),
        limit=4,
    )
    countries = _dedupe_strings(
        (props.get("country") or [])
        + (props.get("nationality") or [])
        + (props.get("citizenship") or [])
        + (props.get("jurisdiction") or [])
        + (props.get("birthCountry") or [])
        + (props.get("flag") or []),
        limit=6,
    )
    addresses = _dedupe_strings(
        (props.get("address") or []) + (props.get("birthPlace") or []),
        limit=3,
    )
    id_keys = (
        "idNumber",
        "passportNumber",
        "registrationNumber",
        "taxNumber",
        "innCode",
        "ogrnCode",
        "kppCode",
        "leiCode",
        "imoNumber",
        "mmsi",
        "isin",
        "swiftBic",
        "dunsCode",
        "bikCode",
        "ricCode",
        "npiCode",
        "permId",
        "wikidataId",
    )
    id_values: list[Any] = []
    for key in id_keys:
        id_values.extend(props.get(key) or [])
    identifiers = "; ".join(_dedupe_strings(id_values, limit=6))

    desc_values = (
        _dedupe_strings(props.get("gender") or [], limit=1)
        + _dedupe_strings(props.get("legalForm") or [], limit=1)
        + _dedupe_strings(props.get("position") or [], limit=2)
        + _dedupe_strings(props.get("topics") or [], limit=3)
        + _dedupe_strings(props.get("notes") or [], limit=1)
    )
    description = "; ".join(_dedupe_strings(desc_values, limit=6))[:240]

    return {
        "id": str(entity.get("id", "")),
        "name": primary,
        "aliases": aliases,
        "schema_type": str(entity.get("schema", "")),
        "birth_date": "; ".join(dates),
        "countries": "; ".join(countries),
        "addresses": "; ".join(addresses),
        "identifiers": identifiers,
        "description": description,
    }


def _build_opensanctions_zip(
    raw_gz: bytes,
    zip_path: Path,
    *,
    max_pairs: int = _OPENSANCTIONS_SAMPLE_PAIRS,
    seed: int = _OPENSANCTIONS_SEED,
) -> None:
    """Build a DeepMatcher-format zip from the OpenSanctions Pairs JSONL.gz corpus.

    Follows the ``entity_disjoint`` protocol from Smith et al. (NeurIPS 2026,
    arXiv:2603.11051): auto-merge link schemas are excluded, connected
    components over positive pairs define canonical entity clusters, and at most
    one pair is drawn per cluster so ``tableA.csv`` and ``tableB.csv`` share no
    entity and have no unlabelled cross-pair positive matches.

    Parameters
    ----------
    raw_gz : bytes
        Gzipped JSONL pair stream (or plain UTF-8 JSONL bytes)
    zip_path : Path
        Destination ``data.zip`` path
    max_pairs : int
        Target number of entity-disjoint pairs to sample
    seed : int
        RNG seed for deterministic selection
    """
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        root = node
        while parent[root] != root:
            root = parent[root]
        while parent[node] != root:
            parent[node], node = root, parent[node]
        return root

    def union(left_id: str, right_id: str) -> None:
        left_root, right_root = find(left_id), find(right_id)
        if left_root != right_root:
            parent[left_root] = right_root

    def _iter_lines() -> Any:
        if raw_gz[:2] == b"\x1f\x8b":
            return gzip.open(io.BytesIO(raw_gz), "rt", encoding="utf-8")
        return io.StringIO(raw_gz.decode("utf-8"))

    aj_metas: list[tuple[int, str, str, int]] = []
    with _iter_lines() as stream:
        for idx, line in enumerate(stream):
            stripped = line.strip()
            if not stripped:
                continue
            pair = json.loads(stripped)
            left, right = pair["left"], pair["right"]
            left_id, right_id = str(left["id"]), str(right["id"])
            label = 1 if pair.get("judgement") == "positive" else 0
            if label == 1:
                union(left_id, right_id)
            if (
                left.get("schema") not in _OPENSANCTIONS_AUTO_MERGE_SCHEMAS
                and right.get("schema") not in _OPENSANCTIONS_AUTO_MERGE_SCHEMAS
            ):
                aj_metas.append((idx, left_id, right_id, label))

    rng = random.Random(seed)
    aj_ratio = (sum(m[3] for m in aj_metas) / len(aj_metas)) if aj_metas else 0.5
    shuffled = list(aj_metas)
    rng.shuffle(shuffled)
    used_clusters: set[str] = set()
    pool: list[tuple[int, str, str, int]] = []
    for meta in shuffled:
        if meta[1] == meta[2]:
            continue
        cluster_l, cluster_r = find(meta[1]), find(meta[2])
        if cluster_l in used_clusters or cluster_r in used_clusters:
            continue
        if cluster_l == cluster_r and meta[3] == 0:
            continue
        used_clusters.add(cluster_l)
        used_clusters.add(cluster_r)
        pool.append(meta)

    positives = [m for m in pool if m[3] == 1]
    negatives = [m for m in pool if m[3] == 0]
    target = min(max_pairs, len(pool))
    n_pos = min(len(positives), round(target * aj_ratio))
    n_neg = min(len(negatives), target - n_pos)
    if n_pos + n_neg < target:
        n_pos = min(len(positives), target - n_neg)
    selected = rng.sample(positives, n_pos) + rng.sample(negatives, n_neg)
    order = {m[0]: i for i, m in enumerate(selected)}

    picked: list[tuple[int, dict[str, Any]]] = []
    with _iter_lines() as stream:
        for idx, line in enumerate(stream):
            if idx in order:
                picked.append((order[idx], json.loads(line)))
    picked.sort(key=lambda item: item[0])

    rows_a: list[dict[str, str]] = []
    rows_b: list[dict[str, str]] = []
    labels: list[dict[str, str | int]] = []
    for _, pair in picked:
        row_a = _flatten_opensanctions_entity(pair["left"])
        row_b = _flatten_opensanctions_entity(pair["right"])
        rows_a.append(row_a)
        rows_b.append(row_b)
        labels.append(
            {
                "ltable_id": row_a["id"],
                "rtable_id": row_b["id"],
                "label": 1 if pair.get("judgement") == "positive" else 0,
            }
        )

    total = len(labels)
    train_end = round(total * 0.6)
    valid_end = round(total * 0.8)
    empty_labels = pd.DataFrame({"ltable_id": [], "rtable_id": [], "label": []})
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("tableA.csv", pd.DataFrame(rows_a).to_csv(index=False))
        zf.writestr("tableB.csv", pd.DataFrame(rows_b).to_csv(index=False))
        zf.writestr(
            "train.csv",
            (pd.DataFrame(labels[:train_end]) if labels[:train_end] else empty_labels).to_csv(
                index=False
            ),
        )
        zf.writestr(
            "valid.csv",
            (
                pd.DataFrame(labels[train_end:valid_end])
                if labels[train_end:valid_end]
                else empty_labels
            ).to_csv(index=False),
        )
        zf.writestr(
            "test.csv",
            (pd.DataFrame(labels[valid_end:]) if labels[valid_end:] else empty_labels).to_csv(
                index=False
            ),
        )


def _build_usorg_bench_zip(
    pairs_csv_bytes: bytes,
    records_csv_bytes: bytes,
    zip_path: Path,
) -> None:
    """Build a DeepMatcher-format zip from USORG-Bench ``pairs.csv`` and ``records.csv``.

    Enforces the USORG-Bench leaderboard rule (retaining only ``id``, ``name``,
    ``address``, ``city``, ``state``, and ``zip5``) and keeps at most one pair
    per canonical ``entity_id`` so ``tableA.csv`` and ``tableB.csv`` share no
    record or organization identifier.

    Parameters
    ----------
    pairs_csv_bytes : bytes
        Raw UTF-8 CSV bytes for ``pairs.csv``
    records_csv_bytes : bytes
        Raw UTF-8 CSV bytes for ``records.csv``
    zip_path : Path
        Destination ``data.zip`` path
    """
    records_df = pd.read_csv(
        io.StringIO(records_csv_bytes.decode("utf-8")),
        dtype=str,
        keep_default_na=False,
    )
    pairs_df = pd.read_csv(
        io.StringIO(pairs_csv_bytes.decode("utf-8")),
        dtype=str,
        keep_default_na=False,
    )
    records_by_id: dict[str, dict[str, Any]] = {
        str(row["record_id"]): dict(row) for _, row in records_df.iterrows()
    }

    used_entities: set[str] = set()
    rows_a: list[dict[str, str]] = []
    rows_b: list[dict[str, str]] = []
    split_labels: dict[str, list[dict[str, str | int]]] = {
        "train": [],
        "dev": [],
        "test": [],
    }

    for _, row in pairs_df.iterrows():
        left_id = str(row["left_id"])
        right_id = str(row["right_id"])
        if left_id == right_id or left_id not in records_by_id or right_id not in records_by_id:
            continue
        left_rec = records_by_id[left_id]
        right_rec = records_by_id[right_id]
        left_ent = str(left_rec.get("entity_id") or left_id)
        right_ent = str(right_rec.get("entity_id") or right_id)
        if left_ent in used_entities or right_ent in used_entities:
            continue
        used_entities.add(left_ent)
        used_entities.add(right_ent)

        rows_a.append(
            {
                "id": left_id,
                "name": str(left_rec.get("name", "")),
                "address": str(left_rec.get("address", "")),
                "city": str(left_rec.get("city", "")),
                "state": str(left_rec.get("state", "")),
                "zip5": str(left_rec.get("zip5", "")),
            }
        )
        rows_b.append(
            {
                "id": right_id,
                "name": str(right_rec.get("name", "")),
                "address": str(right_rec.get("address", "")),
                "city": str(right_rec.get("city", "")),
                "state": str(right_rec.get("state", "")),
                "zip5": str(right_rec.get("zip5", "")),
            }
        )
        split_name = str(row.get("split", "train"))
        if split_name not in split_labels:
            split_name = "train"
        split_labels[split_name].append(
            {
                "ltable_id": left_id,
                "rtable_id": right_id,
                "label": int(row["label"]),
            }
        )

    empty_labels = pd.DataFrame({"ltable_id": [], "rtable_id": [], "label": []})
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("tableA.csv", pd.DataFrame(rows_a).to_csv(index=False))
        zf.writestr("tableB.csv", pd.DataFrame(rows_b).to_csv(index=False))
        for member_name, key in (
            ("train.csv", "train"),
            ("valid.csv", "dev"),
            ("test.csv", "test"),
        ):
            items = split_labels[key]
            zf.writestr(
                member_name,
                (pd.DataFrame(items) if items else empty_labels).to_csv(index=False),
            )


def _row_to_entity(
    row: pd.Series,
    entity_id: int,
    prefix: str,
    name_col: str | None,
    text_cols: list[str],
) -> Entity:
    """Convert a DataFrame row to an Entity.

    Parameters
    ----------
    row : pd.Series
        Row from a pandas DataFrame
    entity_id : int
        ID to assign to the entity
    prefix : str
        Prefix for attribute keys (e.g. "l_" or "r_")
    name_col : str | None
        Column to use as entity name
    text_cols : list[str]
        Columns to include in description

    Returns
    -------
    Entity
        Converted entity
    """
    attrs: dict[str, str] = {}
    for k, v in row.items():
        if pd.notna(v):
            attrs[f"{prefix}{k}"] = str(v)

    name = ""
    if name_col and name_col in row.index and pd.notna(row[name_col]):
        name = str(row[name_col])
    elif "id" in row.index and pd.notna(row["id"]):
        name = str(row["id"])

    desc_parts = []
    for col in text_cols:
        if col == name_col or col == "id":
            continue
        if col in row.index and pd.notna(row[col]) and isinstance(row[col], str):
            desc_parts.append(str(row[col]))
    description = " ".join(desc_parts) if desc_parts else ""

    # Identity is a uuid from birth, so lineage never has to be reconstructed
    # from an integer later. The integer stays as the source key the benchmark
    # gold standard is expressed over. Deriving the uuid from that key rather
    # than drawing a random one keeps a run reproducible: the same record gets
    # the same identity on every load, which is what makes two runs' lineage
    # comparable.
    return Entity(
        id=entity_id,
        uuid=str(uuid_module.uuid5(_BENCHMARK_UUID_NAMESPACE, f"{prefix}{entity_id}")),
        name=name or "unknown",
        description=description,
        entity_type="entity",
        attributes=attrs,
    )


def _detect_name_column(df: pd.DataFrame) -> str | None:
    """Detect best column for entity name.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to inspect

    Returns
    -------
    str | None
        Name of the detected column, or None
    """
    for candidate in NAME_CANDIDATES:
        for col in df.columns:
            if str(col).lower() == candidate.lower():
                return str(col)
    return None


def _get_text_columns(df: pd.DataFrame) -> list[str]:
    """Get columns that contain text data.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to inspect

    Returns
    -------
    list[str]
        Names of text columns
    """
    return [c for c in df.columns if df[c].dtype == "object" or str(df[c].dtype).startswith("str")]


class BenchmarkDataset:
    """Standard ER benchmark dataset.

    Supports two formats:
    1. Leipzig format: tableA.csv, tableB.csv, perfectMapping.csv
    2. DeepMatcher format: tableA.csv, tableB.csv, train/valid/test.csv with labels

    Parameters
    ----------
    name : str
        Dataset name
    table_a : pd.DataFrame
        Left entity table
    table_b : pd.DataFrame
        Right entity table
    ground_truth : set[tuple[int, int]]
        True matching pairs (left_id, right_id)
    metadata : dict[str, str]
        Extra metadata
    """

    def __init__(
        self,
        name: str,
        table_a: pd.DataFrame,
        table_b: pd.DataFrame,
        ground_truth: set[tuple[int, int]],
        metadata: dict[str, str],
    ) -> None:
        self.name = name
        self.table_a = table_a
        self.table_b = table_b
        self.ground_truth = ground_truth
        self.metadata = metadata

    @classmethod
    def available_datasets(cls) -> list[str]:
        """Return list of available dataset names.

        Returns
        -------
        list[str]
            Available dataset names
        """
        return list(DATASET_REGISTRY.keys())

    @classmethod
    def download(cls, name: str, output_dir: str | None = None) -> "BenchmarkDataset":
        """Download and prepare a benchmark dataset.

        Parameters
        ----------
        name : str
            Dataset name from DATASET_REGISTRY
        output_dir : str | None
            Directory to save data. Default from config.

        Returns
        -------
        BenchmarkDataset
            Loaded dataset instance
        """
        if name not in DATASET_REGISTRY:
            raise ValueError(f"Unknown dataset: {name}. Available: {cls.available_datasets()}")

        info = DATASET_REGISTRY[name]
        out = Path(output_dir or config.get("benchmarks.output_dir", "data/benchmarks"))
        out = out / name
        out.mkdir(parents=True, exist_ok=True)

        url = info["url"]
        zip_path = out / "data.zip"

        if not zip_path.exists():
            logger.info("Downloading %s to %s", url, zip_path)
            raw = _download_bytes(url)
            if zipfile.is_zipfile(io.BytesIO(raw)):
                zip_path.write_bytes(raw)
            elif name == "opensanctions-pairs":
                _build_opensanctions_zip(raw, zip_path)
            elif name == "usorg-bench":
                records_raw = _download_bytes(info["records_url"])
                _build_usorg_bench_zip(raw, records_raw, zip_path)
            else:
                zip_path.write_bytes(raw)
        else:
            logger.info("Using cached %s", zip_path)

        with zipfile.ZipFile(zip_path, "r") as zf:
            if "mapping_name" in info:
                table_a = _load_csv_from_zip(zf, info["table_a_name"])
                table_b = _load_csv_from_zip(zf, info["table_b_name"])
                mapping_df = _load_csv_from_zip(zf, info["mapping_name"])
                col_a = info["mapping_col_a"]
                col_b = info["mapping_col_b"]
                a_id_to_int = _row_id_map(table_a)
                b_id_to_int = _row_id_map(table_b)
                ground_truth: set[tuple[int, int]] = set()
                for _, row in mapping_df.iterrows():
                    a_key = str(row[col_a])
                    b_key = str(row[col_b])
                    if a_key in a_id_to_int and b_key in b_id_to_int:
                        ground_truth.add((a_id_to_int[a_key], b_id_to_int[b_key] + RIGHT_ID_OFFSET))
            else:
                table_a_member = _find_zip_member(zf, info["table_a_name"])
                table_b_member = _find_zip_member(zf, info["table_b_name"])
                if table_a_member is None or table_b_member is None:
                    raise FileNotFoundError(f"tableA/tableB CSV not found in {zip_path}")
                table_a = _load_csv_from_zip(zf, table_a_member)
                table_b = _load_csv_from_zip(zf, table_b_member)
                ground_truth = _build_ground_truth_deepmatcher(zf, table_a, table_b)

        metadata = {
            k: v
            for k, v in info.items()
            if k
            not in (
                "url",
                "records_url",
                "table_a_name",
                "table_b_name",
                "mapping_name",
                "mapping_col_a",
                "mapping_col_b",
            )
        }

        logger.info(
            "Loaded %s: %d left, %d right, %d ground truth pairs",
            name,
            len(table_a),
            len(table_b),
            len(ground_truth),
        )

        return cls(
            name=name,
            table_a=table_a,
            table_b=table_b,
            ground_truth=ground_truth,
            metadata=metadata,
        )

    @classmethod
    def load(cls, name: str, data_dir: str) -> "BenchmarkDataset":
        """Load a previously downloaded benchmark dataset from disk.

        Supports both DeepMatcher format (tableA/B + train/valid/test) and
        Leipzig format (source tables + perfectMapping).

        Parameters
        ----------
        name : str
            Dataset name
        data_dir : str
            Root directory containing the dataset CSVs

        Returns
        -------
        BenchmarkDataset
            Loaded dataset instance
        """
        root = Path(data_dir)
        if not root.exists():
            raise FileNotFoundError(f"Data directory not found: {data_dir}")

        # Check for Leipzig format first (zip file)
        zip_path = root / "data.zip"
        if zip_path.exists() and name in DATASET_REGISTRY:
            return cls.download(name, str(root.parent))

        # DeepMatcher format
        table_a_path = root / "tableA.csv"
        table_b_path = root / "tableB.csv"
        if table_a_path.exists() and table_b_path.exists():
            table_a = _load_csv(table_a_path)
            table_b = _load_csv(table_b_path)
            ground_truth = _build_ground_truth_deepmatcher(root, table_a, table_b)
            metadata = DATASET_REGISTRY.get(name, {}).copy()
            metadata.pop("url", None)
            return cls(
                name=name,
                table_a=table_a,
                table_b=table_b,
                ground_truth=ground_truth,
                metadata=metadata,
            )

        raise FileNotFoundError(
            f"Could not find benchmark data in {data_dir}. "
            "Expected tableA.csv/tableB.csv or data.zip."
        )

    def evaluate(self, predicted_pairs: set[tuple[int, int]]) -> dict[str, float | int]:
        """Evaluate predictions against ground truth.

        The pairs are first resolved into the clusters they imply, then scored
        over the cross-source pairs those clusters claim. Both steps matter.

        Resolving into clusters removes the matcher's choice of which pairs to
        write down. A block resolution reaches scoring as master-to-source pairs,
        so an entity covering two left and two right records arrives as three
        pairs rather than the six it asserts; scoring the pairs as given would
        charge the two missing cross-source ones as misses.

        Restricting to cross-source pairs matches what the gold standard can
        state. Ground truth is built as ``(a_id, b_id + RIGHT_ID_OFFSET)``, a
        bipartite matching between the two tables, so it never holds a left-left
        or right-right pair. Later ER iterations do assert same-source pairs,
        because merging two entities claims identity among every record involved.
        Those claims may well be right, but this ground truth does not say
        either way, so scoring them measures the gold standard's shape rather
        than the matcher. A same-source merge that is wrong is still paid for,
        in the cross-source pairs the enlarged cluster goes on to claim.

        Parameters
        ----------
        predicted_pairs : set[tuple[int, int]]
            Predicted matches as (left_id, right_id) pairs

        Returns
        -------
        dict[str, float | int]
            Metrics: precision, recall, f1_score, true_positives, false_positives
        """
        claimed: set[tuple[int, int]] = set()
        for cluster in connected_components(predicted_pairs):
            left = [i for i in cluster if i < RIGHT_ID_OFFSET]
            right = [i for i in cluster if i >= RIGHT_ID_OFFSET]
            claimed.update((a, b) for a in left for b in right)
        return evaluate_resolution(claimed, self.ground_truth)

    def to_entities(self) -> tuple[list[Entity], list[Entity]]:
        """Convert tables to Entity objects for the pipeline.

        Left entities use row index as ID, right entities use
        row index + RIGHT_ID_OFFSET.

        Returns
        -------
        tuple[list[Entity], list[Entity]]
            Left and right entity lists
        """
        name_col_a = _detect_name_column(self.table_a) or "id"
        name_col_b = _detect_name_column(self.table_b) or "id"
        text_cols_a = _get_text_columns(self.table_a)
        text_cols_b = _get_text_columns(self.table_b)

        left_entities: list[Entity] = []
        for i, (_idx, row) in enumerate(self.table_a.iterrows()):
            ent = _row_to_entity(row, i, "l_", name_col_a, text_cols_a)
            left_entities.append(ent)

        right_entities: list[Entity] = []
        for i, (_idx, row) in enumerate(self.table_b.iterrows()):
            ent = _row_to_entity(row, i + RIGHT_ID_OFFSET, "r_", name_col_b, text_cols_b)
            right_entities.append(ent)

        return (left_entities, right_entities)
