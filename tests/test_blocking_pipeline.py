"""Tests for the semantic blocking pipeline."""

from unittest.mock import patch

import numpy as np

from serf.block.pipeline import SemanticBlockingPipeline
from serf.block.subprocess_embed import cluster_in_subprocess
from serf.dspy.types import Entity


def _entities() -> list[Entity]:
    """Build two entities to block."""
    return [
        Entity(id=1, name="acme widget", entity_type="product"),
        Entity(id=2, name="globex gadget", entity_type="product"),
    ]


def test_pipeline_passes_prompt_to_the_embedder() -> None:
    """The configured instruction prefix reaches the embedding subprocess."""
    entities = _entities()

    with (
        patch(
            "serf.block.pipeline.embed_in_subprocess",
            return_value=np.zeros((2, 4), dtype=np.float32),
        ) as mock_embed,
        patch(
            "serf.block.pipeline.cluster_in_subprocess",
            return_value={"block_0": ["1", "2"]},
        ),
    ):
        pipeline = SemanticBlockingPipeline(
            model_name="test-model", embedding_prompt="query: ", auto_scale=False
        )
        pipeline.run(entities)

    assert mock_embed.call_args.kwargs["prompt"] == "query: "
    assert mock_embed.call_args.kwargs["model_name"] == "test-model"


def test_pipeline_prompt_defaults_to_config() -> None:
    """Omitting the prefix falls back to the config value rather than None."""
    pipeline = SemanticBlockingPipeline(model_name="test-model")
    assert isinstance(pipeline.embedding_prompt, str)


def test_clustering_handles_more_ids_than_argv_allows() -> None:
    """Entity ids go through a file, so the 128 KB argv cap does not bind."""
    count = 20000
    ids = [str(i) for i in range(count)]
    embeddings = np.random.randn(count, 8).astype(np.float32)

    blocks = cluster_in_subprocess(embeddings, ids, target_block_size=30, k_clusters=3)

    assert sum(len(members) for members in blocks.values()) == count * 3
    assert {eid for members in blocks.values() for eid in members} == set(ids)


def test_cluster_count_tracks_the_target_block_size() -> None:
    """Cluster count follows n * k / target so average block size stays near target."""
    count = 20000
    target = 30
    ids = [str(i) for i in range(count)]
    embeddings = np.random.randn(count, 8).astype(np.float32)

    blocks = cluster_in_subprocess(embeddings, ids, target_block_size=target, k_clusters=3)

    assert len(blocks) > count**0.5 * 2
    assert (count * 3) / len(blocks) < target * 2


def test_pipeline_embeds_names_only() -> None:
    """Blocking text is the bare entity name under strategy='name'."""
    entities = _entities()

    with (
        patch(
            "serf.block.pipeline.embed_in_subprocess",
            return_value=np.zeros((2, 4), dtype=np.float32),
        ) as mock_embed,
        patch(
            "serf.block.pipeline.cluster_in_subprocess",
            return_value={"block_0": ["1", "2"]},
        ),
    ):
        SemanticBlockingPipeline(
            model_name="test-model", auto_scale=False, blocking_strategy="name"
        ).run(entities)

    assert mock_embed.call_args.args[0] == ["acme widget", "globex gadget"]


def test_pipeline_normalized_strategy_aligns_slavic_firms() -> None:
    """The normalized strategy strips RU/UA legal prefixes and transliterates Cyrillic."""
    entities = [
        Entity(
            id=1,
            name='Товариство з обмеженою відповідальністю "Геодар"',
            entity_type="company",
        ),
        Entity(
            id=2,
            name='ОБЩЕСТВО С ОГРАНИЧЕННОЙ ОТВЕТСТВЕННОСТЬЮ "ГЕОДАР"',
            entity_type="company",
        ),
    ]

    with (
        patch(
            "serf.block.pipeline.embed_in_subprocess",
            return_value=np.zeros((2, 4), dtype=np.float32),
        ) as mock_embed,
        patch(
            "serf.block.pipeline.cluster_in_subprocess",
            return_value={"block_0": ["1", "2"]},
        ),
    ):
        SemanticBlockingPipeline(
            model_name="test-model", auto_scale=False, blocking_strategy="normalized"
        ).run(entities)

    assert mock_embed.call_args.args[0] == ["geodar", "geodar"]


def test_pipeline_rich_strategy_adds_non_redundant_identifier_blocks() -> None:
    """Rich strategy adds exact identifier blocks only for uncovered pairs."""
    entities = [
        Entity(
            id=1,
            name="Firm A",
            entity_type="company",
            attributes={"l_identifiers": "7714416857"},
        ),
        Entity(
            id=2,
            name="Firm B",
            entity_type="company",
            attributes={"r_identifiers": "7714416857"},
        ),
    ]
    clusters = iter([{"block_0": ["1"], "block_1": ["2"]}, {"block_0": ["1"], "block_1": ["2"]}])
    with (
        patch(
            "serf.block.pipeline.embed_in_subprocess",
            return_value=np.zeros((2, 4), dtype=np.float32),
        ),
        patch(
            "serf.block.pipeline.cluster_in_subprocess",
            side_effect=lambda *_args, **_kwargs: next(clusters),
        ),
    ):
        blocks, metrics = SemanticBlockingPipeline(
            model_name="test-model", auto_scale=False, blocking_strategy="rich"
        ).run(entities)

    id_blocks = [b for b in blocks if b.block_key_type == "identifier"]
    assert len(id_blocks) == 1
    assert id_blocks[0].block_key == "id_7714416857"
    assert [e.id for e in id_blocks[0].entities] == [1, 2]
    assert metrics.blocked_pairs == 1


def test_pipeline_json_strategy_embeds_every_field() -> None:
    """The json strategy sends the full record, not just the name."""
    entities = [
        Entity(
            id=1,
            name="acme widget",
            entity_type="product",
            attributes={"l_id": "7", "l_title": "acme widget", "l_brand": "acme"},
        )
    ]

    with (
        patch(
            "serf.block.pipeline.embed_in_subprocess",
            return_value=np.zeros((1, 4), dtype=np.float32),
        ) as mock_embed,
        patch(
            "serf.block.pipeline.cluster_in_subprocess",
            return_value={"block_0": ["1"]},
        ),
    ):
        SemanticBlockingPipeline(
            model_name="test-model", auto_scale=False, blocking_strategy="json"
        ).run(entities)

    assert mock_embed.call_args.args[0] == ['{"brand": "acme", "title": "acme widget"}']


def test_pipeline_strategy_defaults_to_config() -> None:
    """Omitting the strategy and k_clusters falls back to config defaults."""
    pipeline = SemanticBlockingPipeline(model_name="test-model")
    assert pipeline.blocking_strategy == "union"
    assert pipeline.k_clusters == 3


def test_pipeline_passes_trust_remote_code_to_the_embedder() -> None:
    """Models with custom architectures can opt into running their own code."""
    with (
        patch(
            "serf.block.pipeline.embed_in_subprocess",
            return_value=np.zeros((2, 4), dtype=np.float32),
        ) as mock_embed,
        patch(
            "serf.block.pipeline.cluster_in_subprocess",
            return_value={"block_0": ["1", "2"]},
        ),
    ):
        SemanticBlockingPipeline(
            model_name="test-model", auto_scale=False, embedding_trust_remote_code=True
        ).run(_entities())

    assert mock_embed.call_args.kwargs["trust_remote_code"] is True
