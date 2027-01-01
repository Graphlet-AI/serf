"""Tests for benchmark dataset loading and evaluation."""

import io
import os
import tempfile
import urllib.request
import zipfile
from unittest.mock import patch

import pandas as pd

from serf.dspy.types import Entity
from serf.eval.benchmarks import (
    DATASET_REGISTRY,
    RIGHT_ID_OFFSET,
    BenchmarkDataset,
    _detect_name_column,
    _find_zip_member,
    _get_text_columns,
)


def test_available_datasets_returns_expected_names() -> None:
    """Test that available datasets includes expected benchmark names."""
    names = BenchmarkDataset.available_datasets()
    assert set(names) == {
        "dblp-acm",
        "dblp-scholar",
        "abt-buy",
        "walmart-amazon",
        "amazon-google",
        "opensanctions-pairs",
        "usorg-bench",
    }


def test_benchmark_dataset_creation_with_mock_data() -> None:
    """Test creating a BenchmarkDataset with mock DataFrames."""
    table_a = pd.DataFrame({"id": [1, 2, 3], "title": ["Paper A", "Paper B", "Paper C"]})
    table_b = pd.DataFrame({"id": [1, 2, 3], "title": ["Paper A'", "Paper B'", "Paper D"]})
    ground_truth = {(1, 100001), (2, 100002)}

    ds = BenchmarkDataset(
        name="test",
        table_a=table_a,
        table_b=table_b,
        ground_truth=ground_truth,
        metadata={"domain": "test"},
    )
    assert ds.name == "test"
    assert len(ds.ground_truth) == 2


def test_evaluate_with_known_predictions() -> None:
    """Test evaluation against known ground truth."""
    table_a = pd.DataFrame({"id": [1, 2], "title": ["A", "B"]})
    table_b = pd.DataFrame({"id": [1, 2], "title": ["A", "B"]})
    ground_truth = {(1, 100001), (2, 100002)}

    ds = BenchmarkDataset("test", table_a, table_b, ground_truth, {})

    # Perfect predictions
    metrics = ds.evaluate({(1, 100001), (2, 100002)})
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1_score"] == 1.0

    # Partial predictions
    metrics = ds.evaluate({(1, 100001)})
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 0.5


def test_evaluate_scores_the_clustering_not_the_pair_log() -> None:
    """A group the matcher emitted as a star must be scored as the whole group.

    ``collect_pairs`` flattens a resolved entity into master-to-source pairs, so
    an entity covering left records 1 and 2 and right record 100001 reaches
    scoring as (1, 2) and (1, 100001). The pair (2, 100001) is never written
    down, yet the entity plainly claims it.
    """
    table_a = pd.DataFrame({"id": [1, 2], "title": ["A", "A"]})
    table_b = pd.DataFrame({"id": [1], "title": ["A"]})
    ground_truth = {(1, 100001), (2, 100001)}

    ds = BenchmarkDataset("test", table_a, table_b, ground_truth, {})

    metrics = ds.evaluate({(1, 2), (1, 100001)})
    assert metrics["true_positives"] == 2
    assert metrics["false_positives"] == 0
    assert metrics["recall"] == 1.0


def test_evaluate_does_not_penalize_a_correct_same_source_merge() -> None:
    """A same-source pair is outside what a bipartite gold standard can state.

    Ground truth is built as (a_id, b_id + RIGHT_ID_OFFSET), so it never holds a
    left-left or right-right pair. Later ER iterations assert same-source pairs
    by transitivity, and scoring them as pairs against this gold standard counts
    every one as wrong no matter how correct the merge was.
    """
    table_a = pd.DataFrame({"id": [1, 2], "title": ["A", "A"]})
    table_b = pd.DataFrame({"id": [1], "title": ["A"]})
    ground_truth = {(1, 100001), (2, 100001)}

    ds = BenchmarkDataset("test", table_a, table_b, ground_truth, {})

    metrics = ds.evaluate({(1, 100001), (2, 100001), (1, 2)})
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["false_positives"] == 0


def test_evaluate_counts_the_cross_source_cost_of_a_wrong_merge() -> None:
    """Not scoring same-source pairs must not let a bad merge through unseen.

    Welding two gold entities together by way of a same-source pair is paid for
    in the cross-source pairs the resulting cluster claims.
    """
    table_a = pd.DataFrame({"id": [1, 2], "title": ["A", "B"]})
    table_b = pd.DataFrame({"id": [1, 2], "title": ["A", "B"]})
    ground_truth = {(1, 100001), (2, 100002)}

    ds = BenchmarkDataset("test", table_a, table_b, ground_truth, {})

    metrics = ds.evaluate({(1, 100001), (2, 100002), (1, 2)})
    assert metrics["true_positives"] == 2
    assert metrics["false_positives"] == 2
    assert metrics["precision"] == 0.5


def test_evaluate_still_counts_cross_source_mistakes() -> None:
    """Dropping same-source pairs must not hide a real error."""
    table_a = pd.DataFrame({"id": [1, 2], "title": ["A", "B"]})
    table_b = pd.DataFrame({"id": [1, 2], "title": ["A", "B"]})
    ground_truth = {(1, 100001)}

    ds = BenchmarkDataset("test", table_a, table_b, ground_truth, {})

    metrics = ds.evaluate({(1, 100001), (2, 100001), (1, 2)})
    assert metrics["true_positives"] == 1
    assert metrics["false_positives"] == 1
    assert metrics["precision"] == 0.5


def test_to_entities_produces_valid_entities() -> None:
    """Test that to_entities creates proper Entity objects."""
    table_a = pd.DataFrame(
        {"id": ["a1", "a2"], "title": ["Paper One", "Paper Two"], "authors": ["Auth A", "Auth B"]}
    )
    table_b = pd.DataFrame(
        {
            "id": ["b1", "b2"],
            "title": ["Paper One'", "Paper Three"],
            "authors": ["Auth A'", "Auth C"],
        }
    )

    ds = BenchmarkDataset("test", table_a, table_b, set(), {})
    left, right = ds.to_entities()

    assert len(left) == 2
    assert len(right) == 2
    assert all(isinstance(e, Entity) for e in left)
    assert all(isinstance(e, Entity) for e in right)

    # Left entities use row index as ID
    assert left[0].id == 0
    assert left[1].id == 1
    # Right entities are offset
    assert right[0].id == RIGHT_ID_OFFSET
    assert right[1].id == RIGHT_ID_OFFSET + 1

    # Names should be from title column
    assert left[0].name == "Paper One"
    assert right[0].name == "Paper One'"


def test_detect_name_column() -> None:
    """Test name column detection."""
    df = pd.DataFrame({"id": [1], "title": ["Test"], "year": [2024]})
    assert _detect_name_column(df) == "title"

    df2 = pd.DataFrame({"id": [1], "name": ["Test"], "category": ["A"]})
    assert _detect_name_column(df2) == "name"

    df3 = pd.DataFrame({"id": [1], "year": [2024]})
    assert _detect_name_column(df3) is None


def test_get_text_columns() -> None:
    """Test text column detection."""
    df = pd.DataFrame(
        {"id": [1, 2], "title": ["Test", "Other"], "year": [2024, 2025], "authors": ["Auth", "B"]}
    )
    text_cols = _get_text_columns(df)
    assert "title" in text_cols
    assert "authors" in text_cols


def test_load_from_deepmatcher_format() -> None:
    """Test loading from DeepMatcher format directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create DeepMatcher format files
        pd.DataFrame({"id": [1, 2], "title": ["A", "B"]}).to_csv(
            os.path.join(tmpdir, "tableA.csv"), index=False
        )
        pd.DataFrame({"id": [1, 2], "title": ["A'", "C"]}).to_csv(
            os.path.join(tmpdir, "tableB.csv"), index=False
        )
        pd.DataFrame({"ltable_id": [1, 2], "rtable_id": [1, 2], "label": [1, 0]}).to_csv(
            os.path.join(tmpdir, "train.csv"), index=False
        )
        pd.DataFrame({"ltable_id": [1], "rtable_id": [1], "label": [1]}).to_csv(
            os.path.join(tmpdir, "valid.csv"), index=False
        )
        pd.DataFrame({"ltable_id": [], "rtable_id": [], "label": []}).to_csv(  # type: ignore[arg-type]
            os.path.join(tmpdir, "test.csv"), index=False
        )

        ds = BenchmarkDataset.load("test", tmpdir)
        assert len(ds.table_a) == 2
        assert len(ds.table_b) == 2
        assert ds.ground_truth == {(0, RIGHT_ID_OFFSET)}


def test_load_raises_when_directory_missing() -> None:
    """Test that load raises FileNotFoundError for missing directory."""
    import pytest

    with pytest.raises(FileNotFoundError):
        BenchmarkDataset.load("test", "/nonexistent/path")


def test_download_raises_for_unknown_dataset() -> None:
    """Test that download raises ValueError for unknown dataset name."""
    import pytest

    with pytest.raises(ValueError):
        BenchmarkDataset.download("nonexistent-dataset")


def test_find_zip_member_nested_exp_data() -> None:
    """DeepMatcher zips nest CSVs under exp_data/."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("exp_data/tableA.csv", "id\n1\n")
        zf.writestr("__MACOSX/tableA.csv", "skip\n")
        assert _find_zip_member(zf, "tableA.csv") == "exp_data/tableA.csv"
        assert _find_zip_member(zf, "missing.csv") is None


class _FakeUrlResponse:
    """Minimal urlopen context manager returning zip bytes."""

    def __init__(self, data: bytes) -> None:
        self._data = data

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> "_FakeUrlResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


def _deepmatcher_zip_bytes() -> bytes:
    """Build a nested DeepMatcher exp_data zip."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("exp_data/tableA.csv", "id,title\n10,Widget\n20,Gadget\n")
        zf.writestr("exp_data/tableB.csv", "id,title\n30,Widget\n40,Other\n")
        zf.writestr("exp_data/train.csv", "ltable_id,rtable_id,label\n10,30,1\n20,40,0\n")
        zf.writestr("exp_data/valid.csv", "ltable_id,rtable_id,label\n")
        zf.writestr("exp_data/test.csv", "ltable_id,rtable_id,label\n")
    return buf.getvalue()


def test_download_deepmatcher_nested_zip() -> None:
    """Download loads DeepMatcher tableA/tableB and labeled matches from a zip."""
    data = _deepmatcher_zip_bytes()
    with tempfile.TemporaryDirectory() as tmpdir:
        with patch.object(urllib.request, "urlopen", return_value=_FakeUrlResponse(data)):
            ds = BenchmarkDataset.download("walmart-amazon", tmpdir)
        assert len(ds.table_a) == 2
        assert len(ds.table_b) == 2
        assert ds.ground_truth == {(0, RIGHT_ID_OFFSET)}
        assert str(ds.table_a.iloc[0]["title"]) == "Widget"


def test_download_amazon_google_uses_deepmatcher_registry() -> None:
    """amazon-google is registered as DeepMatcher (no Leipzig mapping_name)."""
    assert "mapping_name" not in DATASET_REGISTRY["amazon-google"]
    assert "mapping_name" not in DATASET_REGISTRY["walmart-amazon"]
    assert "mapping_name" not in DATASET_REGISTRY["opensanctions-pairs"]
    assert "mapping_name" not in DATASET_REGISTRY["usorg-bench"]
    assert "mapping_name" in DATASET_REGISTRY["dblp-acm"]


def test_download_opensanctions_pairs_builds_entity_disjoint_zip() -> None:
    """opensanctions-pairs converts gzipped FollowTheMoney JSONL pairs into data.zip."""
    import gzip
    import json

    raw_lines = [
        {
            "left": {
                "id": "os-left-1",
                "caption": "Lomfen Teltelis",
                "schema": "Person",
                "properties": {
                    "name": ["Lomfen Teltelis"],
                    "birthDate": ["1974-08-16"],
                    "nationality": ["xb"],
                    "topics": ["sanction"],
                },
            },
            "right": {
                "id": "os-right-1",
                "caption": "Ломфен Телтелис",
                "schema": "Person",
                "properties": {
                    "name": ["Ломфен Телтелис"],
                    "alias": ["LOMFEN TELTELIS"],
                    "birthDate": ["1974-08-16"],
                    "nationality": ["xb"],
                },
            },
            "judgement": "positive",
        },
        {
            "left": {
                "id": "os-left-2",
                "caption": "Nearchi Investment PLC",
                "schema": "Security",
                "properties": {
                    "name": ["Nearchi Investment PLC"],
                    "country": ["cy"],
                    "isin": ["CY0106991314"],
                },
            },
            "right": {
                "id": "os-right-2",
                "caption": "Nearchi Investment PLC",
                "schema": "Security",
                "properties": {
                    "name": ["Nearchi Investment PLC"],
                    "country": ["cy"],
                    "isin": ["CY0147001313"],
                },
            },
            "judgement": "negative",
        },
    ]
    gz_bytes = gzip.compress(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in raw_lines).encode("utf-8")
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        with patch.object(urllib.request, "urlopen", return_value=_FakeUrlResponse(gz_bytes)):
            ds = BenchmarkDataset.download("opensanctions-pairs", tmpdir)
        assert len(ds.table_a) == 2
        assert len(ds.table_b) == 2
        assert len(ds.ground_truth) == 1
        assert list(ds.table_a.columns) == [
            "id",
            "name",
            "aliases",
            "schema_type",
            "birth_date",
            "countries",
            "addresses",
            "identifiers",
            "description",
        ]


def test_download_usorg_bench_enforces_leaderboard_columns_and_preserves_zip5() -> None:
    """usorg-bench strips non-allowed columns and preserves leading-zero 5-digit ZIPs."""
    pairs_csv = (
        b"pair_id,left_id,right_id,label,id_type,label_confidence,difficulty,"
        b"categories,name_sim,split\n"
        b"p1,r1,r2,1,uei,high,hard,rebrand,40.0,train\n"
        b"p2,r3,r4,0,state_filing,high,hard,state_differs,100.0,test\n"
    )
    records_csv = (
        b"record_id,source,name,name_kind,address,city,state,zip5,id_type,entity_id\n"
        b"r1,state_registry_ct,REAL Solutions CO LLC,legal,49 Catherine Street,"
        b"Stratford,CT,06615,state_filing,e1\n"
        b"r2,usaspending_recipients,REAL SOLUTIONS COMPANY LLC,legal,49 CATHERINE ST,"
        b"STRATFORD,CT,06615,uei,e1\n"
        b"r3,usaspending_recipients,ARLINGTON HOUSING AUTHORITY,legal,501 W SANFORD ST,"
        b"ARLINGTON,TX,76011,uei,e2\n"
        b"r4,usaspending_recipients,ARLINGTON HOUSING AUTHORITY,legal,4 WINSLOW ST STE 1,"
        b"ARLINGTON,MA,02474,uei,e3\n"
    )
    responses = [_FakeUrlResponse(pairs_csv), _FakeUrlResponse(records_csv)]
    with tempfile.TemporaryDirectory() as tmpdir:
        with patch.object(urllib.request, "urlopen", side_effect=responses):
            ds = BenchmarkDataset.download("usorg-bench", tmpdir)
        assert len(ds.table_a) == 2
        assert len(ds.table_b) == 2
        assert ds.ground_truth == {(0, RIGHT_ID_OFFSET)}
        assert list(ds.table_a.columns) == ["id", "name", "address", "city", "state", "zip5"]
        assert str(ds.table_a.iloc[0]["zip5"]) == "06615"
        assert str(ds.table_b.iloc[1]["zip5"]) == "02474"
