"""
Weaviate RAG Implementation (No LangChain)
Pure implementation using Weaviate + OpenAI
"""

import os
import time
import weaviate
from weaviate.classes.config import Property, DataType
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

class WeaviateRAG:
    def __init__(self):
        self.openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
        # Connect to Weaviate Cloud using v4 API
        self.weaviate_client = weaviate.connect_to_wcs(
            cluster_url=os.getenv("WEAVIATE_URL"),
            auth_credentials=weaviate.auth.AuthApiKey(os.getenv("WEAVIATE_API_KEY"))
        )
        self.collection_name = "RagDocument"
        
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
        """Create Weaviate vector store"""
        # Delete collection if exists
        if self.weaviate_client.collections.exists(self.collection_name):
            self.weaviate_client.collections.delete(self.collection_name)
        
        # Create collection
        collection = self.weaviate_client.collections.create(
            name=self.collection_name,
            properties=[
                Property(name="text", data_type=DataType.TEXT)
            ]
        )
        
        # Create embeddings
        embeddings = self.create_embeddings(chunks)
        
        # Add documents
        with collection.batch.dynamic() as batch:
            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
                batch.add_object(
                    properties={"text": chunk},
                    vector=embedding
                )
        
        print(f"✅ Vector store created with {len(chunks)} chunks")
    
    def query(self, question):
        """Query the RAG system"""
        # Create embedding for question
        question_embedding = self.create_embeddings([question])[0]
        
        # Search Weaviate
        collection = self.weaviate_client.collections.get(self.collection_name)
        results = collection.query.near_vector(
            near_vector=question_embedding,
            limit=3
        )
        
        # Get context
        context = "\n\n".join([obj.properties['text'] for obj in results.objects])
        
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
            "sources": [obj.properties['text'] for obj in results.objects]
        }
    
    def close(self):
        """Close Weaviate connection"""
        if self.weaviate_client.collections.exists(self.collection_name):
            self.weaviate_client.collections.delete(self.collection_name)
        self.weaviate_client.close()
        print("🧹 Cleaned up Weaviate collection")

if __name__ == "__main__":
    print("🔷 Testing Weaviate RAG System...")
    
    rag = WeaviateRAG()
    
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
        rag.close()