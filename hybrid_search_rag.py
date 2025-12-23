"""
Hybrid Search RAG Implementation
Combines vector search (semantic) + keyword search (BM25)
"""

import os
from dotenv import load_dotenv
from openai import OpenAI
import chromadb
from rank_bm25 import BM25Okapi
import numpy as np

load_dotenv()

class HybridSearchRAG:
    def __init__(self):
        self.openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.chroma_client = chromadb.Client()
        self.collection = None
        self.chunks = []
        self.bm25 = None
        
    def load_documents(self, file_paths):
        """Load documents from file paths"""
        documents = []
        for file_path in file_paths:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                    documents.append(content)
            except Exception as e:
                print(f"Error loading {file_path}: {e}")
        return documents
    
    def chunk_documents(self, documents):
        """Split documents into chunks"""
        chunks = []
        for doc in documents:
            sentences = doc.split('. ')
            current_chunk = ""
            
            for sentence in sentences:
                if len(current_chunk) + len(sentence) < 500:
                    current_chunk += sentence + ". "
                else:
                    if current_chunk:
                        chunks.append(current_chunk.strip())
                    current_chunk = sentence + ". "
            
            if current_chunk:
                chunks.append(current_chunk.strip())
        
        return chunks
    
    def create_embeddings(self, texts):
        """Create embeddings using OpenAI"""
        response = self.openai_client.embeddings.create(
            input=texts,
            model="text-embedding-ada-002"
        )
        return [item.embedding for item in response.data]
    
    def create_vectorstore(self, chunks):
        """Create both vector store and BM25 index"""
        self.chunks = chunks
        
        # Create ChromaDB vector store
        try:
            self.chroma_client.delete_collection("hybrid_rag")
        except:
            pass
        
        self.collection = self.chroma_client.create_collection(
            name="hybrid_rag",
            metadata={"hnsw:space": "cosine"}
        )
        
        # Create embeddings
        embeddings = self.create_embeddings(chunks)
        
        # Add to ChromaDB
        self.collection.add(
            documents=chunks,
            embeddings=embeddings,
            ids=[f"chunk_{i}" for i in range(len(chunks))]
        )
        
        # Create BM25 index for keyword search
        tokenized_chunks = [chunk.lower().split() for chunk in chunks]
        self.bm25 = BM25Okapi(tokenized_chunks)
        
        print(f"✅ Hybrid search system created with {len(chunks)} chunks")
        print(f"   📊 Vector search: ChromaDB")
        print(f"   📊 Keyword search: BM25")
    
    def vector_search(self, question, top_k=5):
        """Pure vector/semantic search"""
        question_embedding = self.create_embeddings([question])[0]
        
        results = self.collection.query(
            query_embeddings=[question_embedding],
            n_results=top_k
        )
        
        return results['documents'][0], results['ids'][0]
    
    def keyword_search(self, question, top_k=5):
        """Pure keyword search using BM25"""
        tokenized_query = question.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        
        # Get top k indices
        top_indices = np.argsort(scores)[-top_k:][::-1]
        
        return [self.chunks[i] for i in top_indices], [f"chunk_{i}" for i in top_indices]
    
    def hybrid_search(self, question, top_k=3, vector_weight=0.7):
        """
        Hybrid search combining vector + keyword search
        
        Args:
            question: Query string
            top_k: Number of results to return
            vector_weight: Weight for vector search (0-1), keyword gets (1-weight)
        """
        # Get results from both methods
        vector_docs, vector_ids = self.vector_search(question, top_k=5)
        keyword_docs, keyword_ids = self.keyword_search(question, top_k=5)
        
        # Score documents
        doc_scores = {}
        
        # Add vector search scores (higher rank = higher score)
        for i, doc_id in enumerate(vector_ids):
            score = (len(vector_ids) - i) * vector_weight
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + score
        
        # Add keyword search scores
        keyword_weight = 1 - vector_weight
        for i, doc_id in enumerate(keyword_ids):
            score = (len(keyword_ids) - i) * keyword_weight
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + score
        
        # Sort by combined score
        sorted_ids = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        
        # Get documents
        result_docs = []
        for doc_id, score in sorted_ids:
            chunk_idx = int(doc_id.split('_')[1])
            result_docs.append(self.chunks[chunk_idx])
        
        return result_docs
    
    def query(self, question, search_type="hybrid"):
        """
        Query the RAG system
        
        Args:
            question: Query string
            search_type: "vector", "keyword", or "hybrid"
        """
        if not self.collection or not self.bm25:
            raise ValueError("Search indices not initialized!")
        
        # Get relevant chunks based on search type
        if search_type == "vector":
            docs, _ = self.vector_search(question, top_k=3)
        elif search_type == "keyword":
            docs, _ = self.keyword_search(question, top_k=3)
        else:  # hybrid
            docs = self.hybrid_search(question, top_k=3)
        
        # Create context
        context = "\n\n".join(docs)
        
        # Generate answer
        prompt = f"""Use the following context to answer the question.

Context:
{context}

Question: {question}

Answer:"""
        
        response = self.openai_client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that answers questions based on the provided context."},
                {"role": "user", "content": prompt}
            ],
            temperature=0
        )
        
        answer = response.choices[0].message.content
        
        return {
            "answer": answer,
            "sources": docs,
            "search_type": search_type
        }

if __name__ == "__main__":
    print("🔍 Testing Hybrid Search RAG System...\n")
    
    rag = HybridSearchRAG()
    
    # Load and process documents
    print("📄 Loading documents...")
    docs = rag.load_documents(["test_document.txt"])
    
    print("✂️  Chunking documents...")
    chunks = rag.chunk_documents(docs)
    
    print("🗄️  Creating search indices...")
    rag.create_vectorstore(chunks)
    
    # Test all three search types
    question = "What are the main components of RAG?"
    
    print(f"\n{'='*70}")
    print(f"Question: {question}")
    print(f"{'='*70}\n")
    
    # Test 1: Vector Search
    print("1️⃣  VECTOR SEARCH (Semantic)")
    print("-" * 70)
    result_vector = rag.query(question, search_type="vector")
    print(f"Answer: {result_vector['answer']}\n")
    
    # Test 2: Keyword Search
    print("2️⃣  KEYWORD SEARCH (BM25)")
    print("-" * 70)
    result_keyword = rag.query(question, search_type="keyword")
    print(f"Answer: {result_keyword['answer']}\n")
    
    # Test 3: Hybrid Search
    print("3️⃣  HYBRID SEARCH (Combined)")
    print("-" * 70)
    result_hybrid = rag.query(question, search_type="hybrid")
    print(f"Answer: {result_hybrid['answer']}\n")
    
    print("="*70)
    print("✅ Hybrid Search RAG system tested successfully!")
    print(f"📊 Sources used: {len(result_hybrid['sources'])} chunks")