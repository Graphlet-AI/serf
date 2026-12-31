"""Subprocess-isolated embedding and FAISS clustering.

Runs PyTorch embedding and FAISS clustering in a separate subprocess
to avoid memory conflicts between PyTorch MPS and FAISS on macOS.
This is the pattern proven in the Abzu production system.

The main process communicates with the subprocess via temporary files
(numpy .npy for embeddings, JSON for block assignments).
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from serf.config import config
from serf.logs import get_logger

logger = get_logger(__name__)

# Inline Python script for embedding — runs in a fresh subprocess
EMBED_SCRIPT = """
import json
import sys
import numpy as np
def main():
    args = json.loads(sys.argv[1])
    texts_file = args["texts_file"]
    output_file = args["output_file"]
    model_name = args["model_name"]
    prompt = args["prompt"]
    trust_remote_code = args["trust_remote_code"]

    with open(texts_file) as f:
        texts = json.load(f)

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name, device="cpu", trust_remote_code=trust_remote_code)
    embeddings = model.encode(
        [prompt + t for t in texts] if prompt else texts,
        batch_size=64,
        show_progress_bar=len(texts) > 100,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    np.save(output_file, np.ascontiguousarray(embeddings, dtype=np.float32))

if __name__ == "__main__":
    main()
"""

# Inline Python script for FAISS clustering — runs in a fresh subprocess
FAISS_SCRIPT = """
import json
import sys
import numpy as np
def main():
    args = json.loads(sys.argv[1])
    embeddings_file = args["embeddings_file"]
    output_file = args["output_file"]
    ids_file = args["ids_file"]
    target_block_size = args["target_block_size"]
    k_clusters = int(args.get("k_clusters", 3))

    with open(ids_file) as f:
        ids = json.load(f)

    import faiss

    embeddings = np.load(embeddings_file)
    n, dim = embeddings.shape

    if n == 0:
        with open(output_file, "w") as f:
            json.dump({}, f)
        return

    if n <= target_block_size:
        with open(output_file, "w") as f:
            json.dump({"block_0": ids}, f)
        return

    # Scale nlist by k_clusters so average block size stays near
    # target_block_size when each entity is assigned to its k nearest centroids.
    nlist = min(n, max(1, (n * k_clusters) // target_block_size))
    effective_k = min(k_clusters, nlist)

    faiss.normalize_L2(embeddings)
    quantizer = faiss.IndexFlatIP(dim)
    index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
    index.train(embeddings)
    index.add(embeddings)

    _, assignments = index.quantizer.search(embeddings, effective_k)

    blocks = {}
    for i, cluster_row in enumerate(assignments):
        for cluster_id in cluster_row:
            block_key = f"block_{int(cluster_id)}"
            if block_key not in blocks:
                blocks[block_key] = []
            blocks[block_key].append(ids[i])

    with open(output_file, "w") as f:
        json.dump(blocks, f)

if __name__ == "__main__":
    main()
"""


def embed_in_subprocess(
    texts: list[str],
    model_name: str,
    prompt: str = "",
    trust_remote_code: bool = False,
) -> np.ndarray:
    """Compute embeddings in an isolated subprocess.

    Avoids PyTorch MPS / FAISS memory conflicts on macOS by running
    the sentence-transformer model in a separate process.

    Parameters
    ----------
    texts : list[str]
        Texts to embed
    model_name : str
        HuggingFace model name
    prompt : str
        Instruction prefix prepended to every text. Required by the e5 and
        bge families; empty for models trained without one.
    trust_remote_code : bool
        Execute the modelling code shipped in the model repository. Needed by
        models that define a custom architecture, and off by default because it
        runs third-party code.

    Returns
    -------
    np.ndarray
        Embeddings matrix (n, dim)
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        texts_file = str(Path(tmpdir) / "texts.json")
        output_file = str(Path(tmpdir) / "embeddings.npy")

        with open(texts_file, "w") as f:
            json.dump(texts, f)

        args = json.dumps(
            {
                "texts_file": texts_file,
                "output_file": output_file,
                "model_name": model_name,
                "prompt": prompt,
                "trust_remote_code": trust_remote_code,
            }
        )

        logger.info(
            f"Embedding {len(texts)} texts in subprocess (model={model_name}, prompt={prompt!r})"
        )
        result = subprocess.run(
            [sys.executable, "-c", EMBED_SCRIPT, args],
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            logger.error(f"Embedding subprocess failed:\n{result.stderr}")
            raise RuntimeError(f"Embedding subprocess failed: {result.stderr[:500]}")

        embeddings: np.ndarray = np.load(output_file)
        logger.info(f"Embeddings computed: shape={embeddings.shape}")
        return embeddings


def cluster_in_subprocess(
    embeddings: np.ndarray,
    ids: list[str],
    target_block_size: int = 30,
    k_clusters: int | None = None,
) -> dict[str, list[str]]:
    """Cluster embeddings using FAISS in an isolated subprocess.

    Avoids FAISS segfaults caused by MPS memory conflicts on macOS.

    Parameters
    ----------
    embeddings : np.ndarray
        Embedding matrix (n, dim)
    ids : list[str]
        Entity IDs corresponding to embedding rows
    target_block_size : int
        Target entities per cluster
    k_clusters : int | None
        Number of nearest centroids each entity is assigned to. Defaults to
        config ``er.blocking.k_clusters``.

    Returns
    -------
    dict[str, list[str]]
        Mapping from block_key to list of entity IDs
    """
    resolved_k = (
        k_clusters if k_clusters is not None else int(config.get("er.blocking.k_clusters", 3))
    )
    if resolved_k < 1:
        raise ValueError(f"k_clusters must be >= 1, got {resolved_k}")

    with tempfile.TemporaryDirectory() as tmpdir:
        embeddings_file = str(Path(tmpdir) / "embeddings.npy")
        ids_file = str(Path(tmpdir) / "ids.json")
        output_file = str(Path(tmpdir) / "blocks.json")

        np.save(embeddings_file, embeddings)

        # The ids go through a file rather than argv: a single argument is capped
        # at 128 KB on Linux, which one id list exceeds past ~13,000 entities.
        with open(ids_file, "w") as f:
            json.dump(ids, f)

        args = json.dumps(
            {
                "embeddings_file": embeddings_file,
                "output_file": output_file,
                "ids_file": ids_file,
                "target_block_size": target_block_size,
                "k_clusters": resolved_k,
            }
        )

        logger.info(
            f"Clustering {len(ids)} entities in subprocess "
            f"(target={target_block_size}, k={resolved_k})"
        )
        result = subprocess.run(
            [sys.executable, "-c", FAISS_SCRIPT, args],
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            logger.error(f"FAISS subprocess failed:\n{result.stderr}")
            raise RuntimeError(f"FAISS subprocess failed: {result.stderr[:500]}")

        with open(output_file) as f:
            blocks: dict[str, list[str]] = json.load(f)

        logger.info(f"Created {len(blocks)} blocks")
        return blocks
