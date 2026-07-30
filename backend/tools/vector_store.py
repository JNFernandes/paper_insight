"""
Vector store for Paper Insight.

Uses ChromaDB as the local vector database and Voyage AI for embeddings.
Voyage's voyage-3 model is optimised for scientific and technical text —
significantly better retrieval quality than general-purpose embeddings.

Chunks are embedded on their `embed_text` — for plain-text chunks that's
the chunk's own text, but for chunks carrying a table or figure it's an
AI-generated retrieval description (see tools/chunk_summarizer.py). The
raw table HTML and image bytes are stored separately (images on disk under
IMAGE_DIR, tables inline as metadata) and only reconstructed by the
specialist agents at generation time — retrieval matches on a description,
generation grounds on the real content.

Each paper gets its own Chroma collection keyed by paper_id.
This means you can have multiple papers loaded simultaneously
and query each one independently.

Usage:
    store = VectorStore()
    store.index_paper(chunks)                          # index once
    results = store.query(paper_id, "methodology")    # query many times
    store.delete_paper(paper_id)                       # cleanup
"""

import base64
import json
import os
import shutil
from pathlib import Path
from dotenv import load_dotenv
from tools.ingestion import Chunk

load_dotenv()

# ── Constants ──────────────────────────────────────────────────────────────────

CHROMA_DIR    = Path("data/chroma")
IMAGE_DIR     = Path("data/chroma_images")  # sibling to CHROMA_DIR — extracted figures live here
VOYAGE_MODEL  = "voyage-3"           # best for scientific text
DEFAULT_N     = 5                    # chunks to retrieve per query
BATCH_SIZE    = 96                   # Voyage API max batch size

# bumped whenever the Chroma collection metadata schema changes shape
# (e.g. adding multimodal fields) — a collection stamped with an older
# version is treated as "not indexed" by paper_exists(), so a stale
# --use-cache hit self-heals into a fresh re-index instead of crashing
# on missing metadata keys.
CURRENT_SCHEMA_VERSION = 2


# ── VectorStore ────────────────────────────────────────────────────────────────

class VectorStore:
    """
    Manages a ChromaDB instance with Voyage AI embeddings.

    One collection per paper, named by paper_id.
    Collections persist to disk at data/chroma/.
    """

    def __init__(self, persist_dir: str | Path = CHROMA_DIR):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._client     = None
        self._embedder   = None

    @property
    def client(self):
        if self._client is None:
            import chromadb
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        return self._client

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = _VoyageEmbedder()
        return self._embedder

    # ── Indexing ───────────────────────────────────────────────────────────────

    def index_paper(self, chunks: list[Chunk], overwrite: bool = True) -> int:
        """
        Embed and store all chunks for a paper.

        Args:
            chunks:    list of Chunk objects from ingestion pipeline
            overwrite: if True, delete any existing collection (regardless
                       of schema version) before indexing

        Returns:
            number of chunks indexed
        """
        if not chunks:
            return 0

        paper_id    = chunks[0].paper_id
        collection  = self._get_or_create_collection(paper_id, overwrite)

        # embed each chunk's embed_text — its own text for plain chunks,
        # an AI-generated table/figure description for media chunks
        texts      = [c.embed_text for c in chunks]
        ids        = [c.id         for c in chunks]

        print(f"  Embedding {len(chunks)} chunks via Voyage...")
        embeddings = self.embedder.embed(texts)

        metadatas = []
        for c in chunks:
            image_paths, image_media_types = self._write_images(paper_id, c.chunk_idx, c.images)
            metadatas.append({
                "title":             c.metadata.get("title", ""),
                "section":           c.section,
                "page":              c.page,
                "modality":          c.modality,
                "has_table":         bool(c.tables_html),
                "has_image":         bool(c.images),
                "raw_text":          c.text,
                "tables_html":       json.dumps(c.tables_html),
                "image_paths":       json.dumps(image_paths),
                "image_media_types": json.dumps(image_media_types),
            })

        # store in Chroma — documents holds embed_text (the retrieval target),
        # raw_text (the original content) lives in metadata
        collection.add(
            ids        = ids,
            embeddings = embeddings,
            documents  = texts,
            metadatas  = metadatas,
        )

        print(f"  Indexed {len(chunks)} chunks for paper: {paper_id}")
        return len(chunks)

    # ── Querying ──────────────────────────────────────────────────────────────

    def query(
        self,
        paper_id: str,
        query:    str,
        n:        int = DEFAULT_N,
        section:  str | None = None,
    ) -> list[dict]:
        """
        Retrieve the most relevant chunks for a query.

        Args:
            paper_id: which paper to query
            query:    natural language question
            n:        number of chunks to return
            section:  if provided, filter to only chunks from this section

        Returns:
            list of dicts with 'text' (raw content), 'embed_text' (what was
            matched), 'page', 'section', 'modality', 'tables_html',
            'image_paths', 'image_media_types', 'distance'
        """
        try:
            collection = self.client.get_collection(paper_id)
        except Exception:
            raise ValueError(
                f"Paper not indexed: {paper_id}. "
                f"Call index_paper() first."
            )

        # embed the query
        query_embedding = self.embedder.embed([query])[0]

        # build where filter
        where = {"section": section} if section else None

        results = collection.query(
            query_embeddings = [query_embedding],
            n_results        = min(n, collection.count()),
            where            = where,
            include          = ["documents", "metadatas", "distances"],
        )

        chunks = []
        for i, (doc, meta, dist) in enumerate(zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )):
            chunks.append({
                "text":              meta.get("raw_text", doc),
                "embed_text":        doc,
                "page":              meta.get("page", 0),
                "section":           meta.get("section", "unknown"),
                "modality":          meta.get("modality", "text"),
                "tables_html":       json.loads(meta.get("tables_html", "[]") or "[]"),
                "image_paths":       json.loads(meta.get("image_paths", "[]") or "[]"),
                "image_media_types": json.loads(meta.get("image_media_types", "[]") or "[]"),
                "distance":          round(dist, 4),
                "rank":              i + 1,
            })

        return chunks

    def query_multiple(
        self,
        paper_id: str,
        queries:  list[str],
        n_each:   int = 3,
    ) -> list[dict]:
        """
        Run multiple queries and return deduplicated results.
        Useful for agents that need context from several angles.

        Args:
            paper_id: which paper to query
            queries:  list of questions to ask
            n_each:   chunks per query before deduplication

        Returns:
            deduplicated list of chunks, sorted by minimum distance
        """
        seen  = {}
        for query in queries:
            for chunk in self.query(paper_id, query, n=n_each):
                text = chunk["text"]
                if text not in seen or chunk["distance"] < seen[text]["distance"]:
                    seen[text] = chunk

        # sort by distance (closest first)
        return sorted(seen.values(), key=lambda x: x["distance"])

    # ── Management ────────────────────────────────────────────────────────────

    def paper_exists(self, paper_id: str) -> bool:
        """Check if a paper is indexed under the current metadata schema."""
        try:
            collection = self.client.get_collection(paper_id)
        except Exception:
            return False
        return collection.metadata.get("schema_version") == CURRENT_SCHEMA_VERSION

    def delete_paper(self, paper_id: str) -> None:
        """Remove all chunks and extracted images for a paper."""
        try:
            self.client.delete_collection(paper_id)
            print(f"  Deleted collection: {paper_id}")
        except Exception:
            pass
        shutil.rmtree(IMAGE_DIR / paper_id, ignore_errors=True)

    def list_papers(self) -> list[str]:
        """List all indexed paper IDs."""
        return [c.name for c in self.client.list_collections()]

    def chunk_count(self, paper_id: str) -> int:
        """Number of chunks indexed for a paper."""
        try:
            return self.client.get_collection(paper_id).count()
        except Exception:
            return 0

    # ── Private ───────────────────────────────────────────────────────────────

    def _collection_exists(self, paper_id: str) -> bool:
        """Check if a Chroma collection exists for paper_id, regardless of schema version."""
        try:
            self.client.get_collection(paper_id)
            return True
        except Exception:
            return False

    def _get_or_create_collection(
        self,
        paper_id:  str,
        overwrite: bool,
    ):
        """Get or create a Chroma collection for a paper."""
        if overwrite and self._collection_exists(paper_id):
            self.client.delete_collection(paper_id)

        return self.client.get_or_create_collection(
            name     = paper_id,
            metadata = {"hnsw:space": "cosine", "schema_version": CURRENT_SCHEMA_VERSION},
        )

    def _write_images(
        self,
        paper_id:  str,
        chunk_idx: int,
        images:    list[dict],
    ) -> tuple[list[str], list[str]]:
        """
        Write a chunk's images to disk under IMAGE_DIR/paper_id/.

        Returns:
            (paths, media_types) — parallel lists, one entry per image
        """
        if not images:
            return [], []

        paper_dir = IMAGE_DIR / paper_id
        paper_dir.mkdir(parents=True, exist_ok=True)

        paths       = []
        media_types = []
        for i, img in enumerate(images):
            ext  = img["media_type"].split("/")[-1] or "png"
            path = paper_dir / f"{chunk_idx}_{i}.{ext}"
            path.write_bytes(base64.b64decode(img["base64"]))
            paths.append(str(path))
            media_types.append(img["media_type"])

        return paths, media_types


# ── Voyage embedder ────────────────────────────────────────────────────────────

class _VoyageEmbedder:
    """
    Wrapper around the Voyage AI embedding API.
    Handles batching automatically.
    """

    def __init__(self):
        api_key = os.getenv("VOYAGE_API_KEY")
        if not api_key:
            raise ValueError(
                "VOYAGE_API_KEY not set. "
                "Get a free key at https://dash.voyageai.com"
            )
        import voyageai
        self._client = voyageai.Client(api_key=api_key)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a list of texts using Voyage voyage-3.
        Automatically batches to respect API limits.

        Args:
            texts: list of strings to embed

        Returns:
            list of embedding vectors (one per text)
        """
        all_embeddings = []

        for i in range(0, len(texts), BATCH_SIZE):
            batch = texts[i:i + BATCH_SIZE]
            result = self._client.embed(
                batch,
                model     = VOYAGE_MODEL,
                input_type = "document",
            )
            all_embeddings.extend(result.embeddings)

        return all_embeddings

    def embed_query(self, query: str) -> list[float]:
        """
        Embed a single query string.
        Uses input_type='query' for better retrieval quality.
        """
        result = self._client.embed(
            [query],
            model      = VOYAGE_MODEL,
            input_type = "query",
        )
        return result.embeddings[0]
