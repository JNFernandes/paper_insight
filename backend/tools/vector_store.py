"""
Vector store for Paper Insight.

Uses ChromaDB as the local vector database and Voyage AI for embeddings.
Voyage's voyage-3 model is optimised for scientific and technical text —
significantly better retrieval quality than general-purpose embeddings.

Each paper gets its own Chroma collection keyed by paper_id.
This means you can have multiple papers loaded simultaneously
and query each one independently.

Usage:
    store = VectorStore()
    store.index_paper(chunks)                          # index once
    results = store.query(paper_id, "methodology")    # query many times
    store.delete_paper(paper_id)                       # cleanup
"""

import os
from pathlib import Path
from dotenv import load_dotenv
from tools.ingestion import Chunk

load_dotenv()

# ── Constants ──────────────────────────────────────────────────────────────────

CHROMA_DIR    = Path("data/chroma")
VOYAGE_MODEL  = "voyage-3"           # best for scientific text
DEFAULT_N     = 5                    # chunks to retrieve per query
BATCH_SIZE    = 96                   # Voyage API max batch size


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
            overwrite: if True, delete existing collection before indexing

        Returns:
            number of chunks indexed
        """
        if not chunks:
            return 0

        paper_id    = chunks[0].paper_id
        collection  = self._get_or_create_collection(paper_id, overwrite)

        # embed in batches (Voyage has a batch size limit)
        texts      = [c.text     for c in chunks]
        ids        = [c.id       for c in chunks]
        metadatas  = [c.metadata for c in chunks]

        print(f"  Embedding {len(chunks)} chunks via Voyage...")
        embeddings = self.embedder.embed(texts)

        # store in Chroma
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
            list of dicts with 'text', 'page', 'section', 'distance'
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
                "text":     doc,
                "page":     meta.get("page", 0),
                "section":  meta.get("section", "unknown"),
                "distance": round(dist, 4),
                "rank":     i + 1,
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
        """Check if a paper is already indexed."""
        try:
            self.client.get_collection(paper_id)
            return True
        except Exception:
            return False

    def delete_paper(self, paper_id: str) -> None:
        """Remove all chunks for a paper."""
        try:
            self.client.delete_collection(paper_id)
            print(f"  Deleted collection: {paper_id}")
        except Exception:
            pass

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

    def _get_or_create_collection(
        self,
        paper_id:  str,
        overwrite: bool,
    ):
        """Get or create a Chroma collection for a paper."""
        if overwrite and self.paper_exists(paper_id):
            self.client.delete_collection(paper_id)

        return self.client.get_or_create_collection(
            name     = paper_id,
            metadata = {"hnsw:space": "cosine"},
        )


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