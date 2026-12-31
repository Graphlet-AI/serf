"""FAISS-based blocking for entity resolution.

Uses FAISS IndexIVFFlat to cluster entity embeddings into blocks
for efficient pairwise comparison.
"""

import faiss
import numpy as np
from numpy.typing import NDArray

from serf.config import config
from serf.logs import get_logger

logger = get_logger(__name__)


class FAISSBlocker:
    """Cluster entity embeddings into blocks using FAISS IVF.

    Parameters
    ----------
    target_block_size : int
        Target number of entities per block
    max_distance : float | None
        Maximum inner product distance for inclusion in a block
    iteration : int
        Current ER iteration (used for auto-scaling)
    auto_scale : bool
        Whether to auto-scale target_block_size by iteration
    k_clusters : int | None
        Number of nearest centroids each entity is assigned to. Defaults to
        config ``er.blocking.k_clusters``.
    """

    def __init__(
        self,
        target_block_size: int = 50,
        max_distance: float | None = None,
        iteration: int = 1,
        auto_scale: bool = True,
        k_clusters: int | None = None,
    ) -> None:
        self.target_block_size = target_block_size
        self.max_distance = max_distance
        self.iteration = iteration
        self.auto_scale = auto_scale
        self.k_clusters = (
            k_clusters if k_clusters is not None else int(config.get("er.blocking.k_clusters", 3))
        )
        if self.k_clusters < 1:
            raise ValueError(f"k_clusters must be >= 1, got {self.k_clusters}")

        # Auto-scale: tighter clusters in later rounds
        if auto_scale and iteration > 1:
            self.effective_target = max(10, target_block_size // iteration)
        else:
            self.effective_target = target_block_size

        logger.info(
            f"FAISSBlocker: target={target_block_size}, "
            f"effective={self.effective_target}, k_clusters={self.k_clusters}, "
            f"iteration={iteration}"
        )

    def block(
        self,
        embeddings: NDArray[np.float32],
        ids: list[str],
    ) -> dict[str, list[str]]:
        """Cluster embeddings into blocks.

        Parameters
        ----------
        embeddings : NDArray[np.float32]
            Embedding matrix of shape (n, dim)
        ids : list[str]
            Entity identifiers corresponding to each embedding row

        Returns
        -------
        dict[str, list[str]]
            Mapping from block_key to list of entity IDs in that block
        """
        n = len(ids)
        dim = embeddings.shape[1]

        if n == 0:
            return {}

        if n <= self.effective_target:
            # Everything fits in one block
            return {"block_0": list(ids)}

        # Scale nlist by k_clusters so average block size stays near
        # effective_target when each record is placed into k nearest clusters.
        nlist = max(1, (n * self.k_clusters) // self.effective_target)
        nlist = min(nlist, n)
        effective_k = min(self.k_clusters, nlist)

        logger.info(f"FAISS: n={n}, dim={dim}, nlist={nlist}, k={effective_k}")

        # Normalize embeddings for inner product
        faiss.normalize_L2(embeddings)

        # Build IVF index
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)

        # Train and add vectors
        # FAISS SWIG bindings lack proper type stubs — ignores are necessary
        index.train(embeddings)  # type: ignore[call-arg]
        index.add(embeddings)  # type: ignore[call-arg]

        # Assign each vector to its k nearest centroids
        _, assignments = index.quantizer.search(embeddings, effective_k)

        # Build blocks from assignments
        blocks: dict[str, list[str]] = {}
        for i, cluster_row in enumerate(assignments):
            for cluster_id in cluster_row:
                block_key = f"block_{int(cluster_id)}"
                if block_key not in blocks:
                    blocks[block_key] = []
                blocks[block_key].append(ids[i])

        total_members = sum(len(v) for v in blocks.values())
        logger.info(
            f"Created {len(blocks)} blocks (k={effective_k}), "
            f"sizes: min={min(len(v) for v in blocks.values())}, "
            f"max={max(len(v) for v in blocks.values())}, "
            f"avg={total_members / len(blocks):.1f}"
        )

        return blocks
