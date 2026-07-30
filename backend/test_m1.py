import asyncio
from tools.ingestion import extract_pdf, chunk_paper
from tools.vector_store import VectorStore
from pathlib import Path

# extract and chunk
paper = extract_pdf(list(Path('data').glob('*.pdf'))[0])
chunks = asyncio.run(chunk_paper(paper))
print(f'Chunked: {len(chunks)} chunks')
print(f'Modalities: {[c.modality for c in chunks].count("text")} text, '
      f'{sum(1 for c in chunks if c.modality != "text")} with tables/figures')

# index
store = VectorStore()
store.index_paper(chunks)
print(f'Indexed: {store.chunk_count(paper.paper_id)} chunks in Chroma')
print(f'Paper ID: {paper.paper_id}')

# test retrieval
results = store.query(paper.paper_id, 'what is the model architecture?', n=3)
print()
print('Query: what is the model architecture?')
for r in results:
    print(f"  [{r['section']}] p{r['page']} dist={r['distance']}")
    print(f"  {r['text'][:120]}...")
    print()

# test a second query
results2 = store.query(paper.paper_id, 'what datasets were used for training?', n=3)
print('Query: what datasets were used for training?')
for r in results2:
    print(f"  [{r['section']}] p{r['page']} dist={r['distance']}")
    print(f"  {r['text'][:120]}...")
    print()

print('Milestone 1 complete.')