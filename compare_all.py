"""
Vector Database Comparison Script
Compares ChromaDB, Pinecone, and Weaviate for RAG performance
"""

import time
from chromadb_rag import ChromaDBRAG
from pinecone_rag import PineconeRAG
from weaviate_rag import WeaviateRAG

def print_header(title):
    """Print a formatted header"""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)

def test_rag_system(name, rag_instance, question):
    """Test a single RAG system"""
    print(f"\n🔹 Testing {name}...")
    results = {
        'name': name,
        'status': 'FAILED',
        'setup_time': 0,
        'query_time': 0,
        'answer': None
    }
    
    try:
        # Load documents
        start = time.time()
        docs = rag_instance.load_documents(["test_document.txt"])
        print(f"   📄 Loaded {len(docs)} document(s)")
        
        # Chunk documents
        chunks = rag_instance.chunk_documents(docs)
        print(f"   ✂️  Created {len(chunks)} chunks")
        
        # Create vector store
        rag_instance.create_vectorstore(chunks)
        setup_time = time.time() - start
        print(f"   ⏱️  Setup time: {setup_time:.2f}s")
        
        # Query
        query_start = time.time()
        result = rag_instance.query(question)
        query_time = time.time() - query_start
        print(f"   ⏱️  Query time: {query_time:.2f}s")
        print(f"   💬 Answer: {result['answer'][:100]}...")
        
        results.update({
            'status': 'SUCCESS',
            'setup_time': setup_time,
            'query_time': query_time,
            'answer': result['answer']
        })
            
    except Exception as e:
        print(f"   ❌ Error: {str(e)}")
        results['error'] = str(e)
    
    return results

def main():
    """Main comparison function"""
    print_header("🚀 RAG VECTOR DATABASE COMPARISON")
    
    # Test configuration
    test_question = "What is RAG and what are its main components?"
    
    print(f"\n📋 Test Question: {test_question}")
    
    # Results storage
    all_results = []
    
    # Test 1: ChromaDB
    print_header("1️⃣  CHROMADB (Local Vector Database)")
    chroma = ChromaDBRAG()
    chroma_results = test_rag_system("ChromaDB", chroma, test_question)
    all_results.append(chroma_results)
    
    # Test 2: Pinecone
    print_header("2️⃣  PINECONE (Cloud Vector Database)")
    pinecone = PineconeRAG()
    try:
        pinecone_results = test_rag_system("Pinecone", pinecone, test_question)
        all_results.append(pinecone_results)
    finally:
        pinecone.cleanup()
    
    # Test 3: Weaviate
    print_header("3️⃣  WEAVIATE (Cloud Vector Database)")
    weaviate = WeaviateRAG()
    try:
        weaviate_results = test_rag_system("Weaviate", weaviate, test_question)
        all_results.append(weaviate_results)
    finally:
        weaviate.close()
    
    # Print comparison summary
    print_header("📊 PERFORMANCE COMPARISON")
    
    print("\n{:<15} {:<12} {:<15} {:<15}".format(
        "Database", "Status", "Setup (s)", "Query (s)"
    ))
    print("-" * 60)
    
    for result in all_results:
        status_icon = "✅" if result['status'] == 'SUCCESS' else "❌"
        print("{:<15} {:<12} {:<15.2f} {:<15.2f}".format(
            result['name'],
            f"{status_icon} {result['status']}",
            result['setup_time'],
            result['query_time']
        ))
    
    # Winner analysis
    successful = [r for r in all_results if r['status'] == 'SUCCESS']
    
    if successful:
        print_header("🏆 WINNER ANALYSIS")
        
        fastest_setup = min(successful, key=lambda x: x['setup_time'])
        fastest_query = min(successful, key=lambda x: x['query_time'])
        
        print(f"\n⚡ Fastest Setup:  {fastest_setup['name']} ({fastest_setup['setup_time']:.2f}s)")
        print(f"⚡ Fastest Query:  {fastest_query['name']} ({fastest_query['query_time']:.2f}s)")
        
        # Overall recommendation
        print("\n💡 Recommendations:")
        print(f"   • Local Development: ChromaDB (no API costs, fast setup)")
        print(f"   • Production Scale: Pinecone (managed, highly scalable)")
        print(f"   • Hybrid Search: Weaviate (vector + keyword search)")
        
        # Calculate totals
        total_times = [(r['name'], r['setup_time'] + r['query_time']) for r in successful]
        fastest_total = min(total_times, key=lambda x: x[1])
        print(f"   • Overall Fastest: {fastest_total[0]} ({fastest_total[1]:.2f}s total)")
    else:
        print("\n⚠️  No successful tests to compare")
    
    print("\n" + "=" * 70)
    print("✅ Day 3 Complete! Vector database comparison finished.")
    print("=" * 70 + "\n")

if __name__ == "__main__":
    main()