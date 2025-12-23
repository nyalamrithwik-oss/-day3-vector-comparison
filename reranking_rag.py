"""
RAG with Cohere Re-ranking
Improves retrieval accuracy by re-ranking search results
"""

import os
from dotenv import load_dotenv
from openai import OpenAI
import chromadb
import cohere

load_dotenv()

class RerankingRAG:
    def __init__(self):
        self.openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.cohere_client = cohere.Client(os.getenv("COHERE_API_KEY"))
        self.chroma_client = chromadb.Client()
        self.collection = None
        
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
        """Create ChromaDB vector store"""
        try:
            self.chroma_client.delete_collection("rerank_rag")
        except:
            pass
        
        self.collection = self.chroma_client.create_collection(
            name="rerank_rag",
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
        
        print(f"✅ Vector store created with {len(chunks)} chunks")
    
    def query_without_reranking(self, question, top_k=3):
        """Query without re-ranking (baseline)"""
        if not self.collection:
            raise ValueError("Vector store not initialized!")
        
        # Create embedding for question
        question_embedding = self.create_embeddings([question])[0]
        
        # Search ChromaDB
        results = self.collection.query(
            query_embeddings=[question_embedding],
            n_results=top_k
        )
        
        # Get context
        context = "\n\n".join(results['documents'][0])
        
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
            "sources": results['documents'][0],
            "method": "Without Re-ranking"
        }
    
    def query_with_reranking(self, question, initial_k=10, final_k=3):
        """
        Query with Cohere re-ranking
        
        Args:
            question: Query string
            initial_k: Number of initial candidates to retrieve
            final_k: Number of top results after re-ranking
        """
        if not self.collection:
            raise ValueError("Vector store not initialized!")
        
        # Step 1: Get initial candidates (more than we need)
        question_embedding = self.create_embeddings([question])[0]
        
        initial_results = self.collection.query(
            query_embeddings=[question_embedding],
            n_results=initial_k
        )
        
        candidate_docs = initial_results['documents'][0]
        
        print(f"   📊 Retrieved {len(candidate_docs)} initial candidates")
        
        # Step 2: Re-rank with Cohere
        try:
            rerank_response = self.cohere_client.rerank(
                model="rerank-english-v3.0",
                query=question,
                documents=candidate_docs,
                top_n=final_k
            )
            
            # Get top documents after re-ranking
            reranked_docs = [candidate_docs[result.index] for result in rerank_response.results]
            
            print(f"   ✨ Re-ranked to top {len(reranked_docs)} results")
            print(f"   📈 Relevance scores: {[f'{r.relevance_score:.3f}' for r in rerank_response.results]}")
            
        except Exception as e:
            print(f"   ⚠️  Re-ranking failed: {e}")
            print(f"   ↩️  Falling back to vector search results")
            reranked_docs = candidate_docs[:final_k]
        
        # Step 3: Generate answer with re-ranked context
        context = "\n\n".join(reranked_docs)
        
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
            "sources": reranked_docs,
            "method": "With Cohere Re-ranking"
        }

if __name__ == "__main__":
    print("🎯 Testing RAG with Cohere Re-ranking...\n")
    
    rag = RerankingRAG()
    
    # Load and process documents
    print("📄 Loading documents...")
    docs = rag.load_documents(["test_document.txt"])
    
    print("✂️  Chunking documents...")
    chunks = rag.chunk_documents(docs)
    
    print("🗄️  Creating vector store...")
    rag.create_vectorstore(chunks)
    
    # Test question
    question = "What are the key benefits of RAG systems?"
    
    print(f"\n{'='*70}")
    print(f"Question: {question}")
    print(f"{'='*70}\n")
    
    # Test 1: Without Re-ranking
    print("1️⃣  WITHOUT RE-RANKING (Baseline)")
    print("-" * 70)
    result_baseline = rag.query_without_reranking(question, top_k=3)
    print(f"Answer: {result_baseline['answer']}")
    print(f"Sources: {len(result_baseline['sources'])} chunks\n")
    
    # Test 2: With Re-ranking
    print("2️⃣  WITH COHERE RE-RANKING")
    print("-" * 70)
    result_reranked = rag.query_with_reranking(question, initial_k=10, final_k=3)
    print(f"Answer: {result_reranked['answer']}")
    print(f"Sources: {len(result_reranked['sources'])} chunks\n")
    
    print("="*70)
    print("✅ Re-ranking RAG system tested successfully!")
    print("\n💡 Key Insight:")
    print("   Re-ranking improves relevance by scoring initial candidates")
    print("   with a model specifically trained for relevance matching.")