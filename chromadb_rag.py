"""
ChromaDB RAG Implementation (No LangChain)
Pure implementation using ChromaDB + OpenAI
"""

import os
import time
import chromadb
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

class ChromaDBRAG:
    def __init__(self):
        self.openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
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
            # Simple sentence-based chunking
            sentences = doc.split('. ')
            current_chunk = ""
            
            for sentence in sentences:
                if len(current_chunk) + len(sentence) < 500:  # ~500 char chunks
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
        # Delete existing collection if it exists
        try:
            self.chroma_client.delete_collection("rag_docs")
        except:
            pass
        
        # Create new collection
        self.collection = self.chroma_client.create_collection(
            name="rag_docs",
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
    
    def query(self, question):
        """Query the RAG system"""
        if not self.collection:
            raise ValueError("Vector store not initialized!")
        
        # Create embedding for question
        question_embedding = self.create_embeddings([question])[0]
        
        # Search ChromaDB
        results = self.collection.query(
            query_embeddings=[question_embedding],
            n_results=3
        )
        
        # Get context
        context = "\n\n".join(results['documents'][0])
        
        # Generate answer with OpenAI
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
            "sources": results['documents'][0]
        }

if __name__ == "__main__":
    print("🔷 Testing ChromaDB RAG System...")
    
    rag = ChromaDBRAG()
    
    # Load and process documents
    docs = rag.load_documents(["test_document.txt"])
    chunks = rag.chunk_documents(docs)
    rag.create_vectorstore(chunks)
    
    # Test query
    question = "What is RAG?"
    result = rag.query(question)
    
    print(f"\n❓ Question: {question}")
    print(f"\n💬 Answer: {result['answer']}")
    print(f"\n📚 Sources: {len(result['sources'])} chunks used")