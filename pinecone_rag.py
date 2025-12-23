"""
Pinecone RAG Implementation (No LangChain)
Pure implementation using Pinecone + OpenAI
"""

import os
import time
from pinecone import Pinecone, ServerlessSpec
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

class PineconeRAG:
    def __init__(self):
        self.openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
        self.index_name = "rag-comparison"
        self.index = None
        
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
        """Create Pinecone vector store"""
        # Create index if doesn't exist
        if self.index_name not in self.pc.list_indexes().names():
            self.pc.create_index(
                name=self.index_name,
                dimension=1536,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1")
            )
            print("⏳ Waiting for index to be ready...")
            time.sleep(5)
        else:
            # Delete and recreate for fresh start
            self.pc.delete_index(self.index_name)
            self.pc.create_index(
                name=self.index_name,
                dimension=1536,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1")
            )
            time.sleep(5)
        
        self.index = self.pc.Index(self.index_name)
        
        # Create embeddings
        embeddings = self.create_embeddings(chunks)
        
        # Prepare vectors
        vectors = [
            {
                "id": f"chunk_{i}",
                "values": embeddings[i],
                "metadata": {"text": chunks[i]}
            }
            for i in range(len(chunks))
        ]
        
        # Upsert to Pinecone
        self.index.upsert(vectors=vectors)
        
        print(f"✅ Vector store created with {len(chunks)} chunks")
    
    def query(self, question):
        """Query the RAG system"""
        if not self.index:
            raise ValueError("Vector store not initialized!")
        
        # Create embedding for question
        question_embedding = self.create_embeddings([question])[0]
        
        # Search Pinecone
        results = self.index.query(
            vector=question_embedding,
            top_k=3,
            include_metadata=True
        )
        
        # Get context
        context = "\n\n".join([match['metadata']['text'] for match in results['matches']])
        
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
            "sources": [match['metadata']['text'] for match in results['matches']]
        }
    
    def cleanup(self):
        """Delete the Pinecone index"""
        if self.index_name in self.pc.list_indexes().names():
            self.pc.delete_index(self.index_name)
            print("🧹 Cleaned up Pinecone index")

if __name__ == "__main__":
    print("📌 Testing Pinecone RAG System...")
    
    rag = PineconeRAG()
    
    try:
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
    finally:
        rag.cleanup()