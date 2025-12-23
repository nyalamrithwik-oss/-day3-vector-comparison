# Day 5: Hybrid Search & Re-ranking

## What I Built
1. Hybrid Search RAG (vector + keyword)
2. Cohere Re-ranking implementation

## Key Learnings

### Hybrid Search
- **Problem:** Pure vector search can miss exact keywords
- **Solution:** Combine BM25 (keyword) + vector search
- **Result:** Best of both worlds

### Re-ranking
- **Problem:** Initial retrieval may not be perfectly ordered
- **Solution:** Use Cohere to re-score candidates
- **Result:** 10 candidates → top 3 most relevant

## Performance
- Hybrid search: 2 chunks retrieved
- Re-ranking scores: [1.000, 0.989] (excellent!)

## Next Steps
- Portfolio Project #1: Combine all techniques
- Add Streamlit UI
- Deploy to cloud