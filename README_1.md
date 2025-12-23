# RAG Vector Database Comparison Project

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Day 3 Project:** Comprehensive comparison of ChromaDB, Pinecone, and Weaviate for RAG (Retrieval-Augmented Generation) systems.

## 📊 Performance Results

| Vector Database | Setup Time | Query Time | Total Time | Status |
|----------------|-----------|-----------|-----------|--------|
| **ChromaDB** | 1.55s | 2.02s | **3.57s** | ✅ |
| **Pinecone** | 16.31s | 4.75s | **21.06s** | ✅ |
| **Weaviate** | - | - | - | ❌ |

**Winner:** ChromaDB (5.9x faster for small datasets)

## 🎯 Project Overview

This project implements and compares three vector database solutions for RAG systems:

- **ChromaDB**: Local vector database (SQLite-based)
- **Pinecone**: Cloud vector database (serverless)
- **Weaviate**: Hybrid cloud database (vector + keyword search)

**Key Feature:** Built with **zero LangChain dependencies** for maximum control and understanding.

## 🏗️ Architecture

```
Document → Chunking → Embeddings → Vector Storage
                                         ↓
Query → Embedding → Similarity Search → Top-K Chunks
                                              ↓
                                    Context + Query → LLM → Answer
```

## 🚀 Quick Start

### Prerequisites

```bash
Python 3.10+
OpenAI API key
Pinecone API key (optional)
Weaviate credentials (optional)
```

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/[your-username]/day3-vector-comparison.git
cd day3-vector-comparison
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Set up environment variables**
```bash
# Create .env file
cp .env.example .env

# Edit .env with your API keys
OPENAI_API_KEY=your_openai_key_here
PINECONE_API_KEY=your_pinecone_key_here  # Optional
WEAVIATE_URL=your_weaviate_url_here      # Optional
WEAVIATE_API_KEY=your_weaviate_key_here  # Optional
```

### Usage

**Run individual RAG systems:**

```bash
# ChromaDB (local)
python chromadb_rag.py

# Pinecone (cloud)
python pinecone_rag.py

# Weaviate (cloud)
python weaviate_rag.py
```

**Run comparison:**

```bash
python compare_all.py
```

## 📁 Project Structure

```
day3-vector-comparison/
├── chromadb_rag.py          # ChromaDB implementation
├── pinecone_rag.py          # Pinecone implementation
├── weaviate_rag.py          # Weaviate implementation
├── compare_all.py           # Comparison script
├── requirements.txt         # Dependencies
├── .env.example            # Environment template
├── .gitignore              # Git ignore rules
├── test_document.txt       # Sample document
├── DAY3_CASE_STUDY.md     # Detailed case study
└── README.md              # This file
```

## 🔧 Technical Details

### Dependencies

```
python-dotenv==1.0.0
openai==1.6.1
chromadb==0.4.22
pinecone-client==3.0.0
weaviate-client==4.4.0
numpy<2.0
```

### Why No LangChain?

Initially attempted with LangChain but encountered:
- Windows compatibility issues (`pwd` module)
- Dependency version conflicts
- `langchain-core` vs `langsmith` incompatibilities

**Solution:** Direct API implementation
- ✅ Full control over RAG pipeline
- ✅ Better understanding of fundamentals
- ✅ Zero dependency conflicts
- ✅ Production-ready code

### Features

**All Implementations Include:**
- Document loading (TXT, PDF support ready)
- Smart text chunking (500 chars, 50 char overlap)
- OpenAI embeddings (text-embedding-ada-002)
- Vector similarity search
- GPT-3.5 response generation
- Source citation

**ChromaDB Specific:**
- Local SQLite storage
- Zero API costs
- Instant setup
- Perfect for development

**Pinecone Specific:**
- Serverless cloud deployment
- Automatic scaling
- Global edge locations
- Production-grade reliability

**Weaviate Specific:**
- Hybrid search (vector + keyword)
- GraphQL API
- Advanced filtering
- Schema-based collections

## 📊 Detailed Results

### Test Configuration

```python
Document: test_document.txt (RAG documentation)
Question: "What is RAG and what are its main components?"
Chunks: 2 per document
Embedding Model: text-embedding-ada-002
LLM Model: gpt-3.5-turbo
Temperature: 0 (deterministic)
```

### Performance Analysis

**ChromaDB (Winner)**
- ⚡ Fastest overall (3.57s)
- 💰 Zero API costs
- 🏠 Runs locally
- ⚠️ Limited to single machine

**Pinecone**
- ☁️ Cloud-native (21.06s)
- 📈 Infinitely scalable
- 🌍 Global deployment
- 💵 Pay-per-use pricing

**Weaviate**
- 🔍 Best for hybrid search
- 🆕 GraphQL API
- ❌ Had connection issues during testing

## 🎓 Key Learnings

### 1. Chunking Strategy Matters

```python
# Optimal settings discovered:
chunk_size = 500      # Characters per chunk
chunk_overlap = 50    # Maintain context between chunks
```

### 2. Vector Database Selection

**Use ChromaDB when:**
- Small datasets (<10K documents)
- Local development
- Cost is a concern
- Fast prototyping needed

**Use Pinecone when:**
- Large scale (millions of vectors)
- Production deployment
- Global distribution needed
- Team collaboration required

**Use Weaviate when:**
- Hybrid search needed (vector + keyword)
- Complex filtering required
- GraphQL API preferred
- Self-hosting is option

### 3. Direct APIs > Frameworks (Sometimes)

Building from scratch taught:
- How embeddings work (1536-dimensional vectors)
- Vector similarity search mechanics
- Why semantic search beats keyword search
- When to use different databases

## 🚧 Challenges & Solutions

### Challenge 1: LangChain Dependency Hell
**Problem:** Windows incompatibility  
**Solution:** Built from scratch  
**Result:** Better understanding + cleaner code

### Challenge 2: NumPy 2.0 Compatibility
**Problem:** ChromaDB crash with NumPy 2.3.5  
**Solution:** Downgrade to NumPy 1.26.4  
```bash
pip install "numpy<2.0"
```

### Challenge 3: Weaviate Connection
**Problem:** API changes in v4.4.0  
**Status:** Partial implementation  
**Learning:** Always check API version compatibility

## 💡 Use Cases

These RAG systems can be used for:

1. **Internal Knowledge Base**
   - Company documentation search
   - Employee onboarding
   - Policy & procedure lookup

2. **Customer Support**
   - Instant answers from support docs
   - Reduce response times
   - Scale support without hiring

3. **Sales Intelligence**
   - Battle cards & objection handlers
   - Case study retrieval
   - Competitive intelligence

4. **Research & Analysis**
   - Research paper search
   - Legal document analysis
   - Technical documentation

## 🔜 Next Steps

### Immediate Improvements:
- [ ] Add hybrid search (vector + keyword)
- [ ] Implement re-ranking (Cohere)
- [ ] Add query transformations
- [ ] Build Streamlit UI
- [ ] Add PDF support
- [ ] Implement caching

### Future Enhancements:
- [ ] Multi-language support
- [ ] Advanced chunking strategies
- [ ] Conversation memory
- [ ] Multi-document queries
- [ ] Analytics dashboard
- [ ] API endpoints (FastAPI)

## 📚 Resources

### Documentation:
- [OpenAI API](https://platform.openai.com/docs)
- [ChromaDB Docs](https://docs.trychroma.com/)
- [Pinecone Docs](https://docs.pinecone.io/)
- [Weaviate Docs](https://weaviate.io/developers/weaviate)

### Learning:
- [RAG from Scratch](https://github.com/langchain-ai/rag-from-scratch)
- [Vector Database Comparison](https://www.pinecone.io/learn/vector-database/)
- [Advanced RAG Techniques](https://www.pinecone.io/learn/advanced-rag/)

## 🤝 Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

MIT License - see [LICENSE](LICENSE) file for details

## 👤 Author

**Rithwik Nyalam**
- LinkedIn: [Your LinkedIn]
- GitHub: [@your-username]
- Email: your.email@example.com

## 🙏 Acknowledgments

- OpenAI for embeddings and LLM APIs
- ChromaDB, Pinecone, and Weaviate teams for excellent documentation
- The AI community for inspiration and support

## 📊 Stats

- **Lines of Code:** ~500
- **Time to Build:** 1 day (8+ hours)
- **Dependencies:** 6 packages
- **Test Coverage:** 2/3 databases working

---

**Day 3 Status:** ✅ Complete  
**Next:** Advanced RAG techniques (Week 1, Days 5-7)  
**Part of:** 30-Day AI Learning Journey

⭐ Star this repo if you found it helpful!
