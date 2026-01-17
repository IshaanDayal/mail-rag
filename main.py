"""
Main script demonstrating the RAG system.

This script shows how to:
1. Ingest emails from the emails/ directory
2. Chunk email bodies
3. Generate embeddings and build FAISS index
4. Answer queries using retrieval and generation
"""

from pathlib import Path
from ingestion import ingest_emails
from chunking import chunk_emails
from embedding import EmbeddingModel
from indexing import FAISSIndex
from retrieval import Retriever
from generation import AnswerGenerator
from config import get_gemini_api_key


def build_index(emails_dir: Path, index_path: Path, embedding_model_name: str = "all-MiniLM-L6-v2"):
    """
    Build the FAISS index from email files.
    
    Args:
        emails_dir: Directory containing email files
        index_path: Path to save the index
        embedding_model_name: Name of embedding model to use
    """
    print("=" * 60)
    print("Building RAG Index")
    print("=" * 60)
    
    # Step 1: Ingest emails
    print("\n[1/4] Ingesting emails...")
    emails = ingest_emails(emails_dir)
    print(f"   ✓ Parsed {len(emails)} emails")
    
    # Step 2: Chunk email bodies
    print("\n[2/4] Chunking email bodies...")
    chunks = chunk_emails(emails, max_tokens=350, overlap_tokens=50)
    print(f"   ✓ Created {len(chunks)} chunks")
    
    # Step 3: Generate embeddings
    print("\n[3/4] Generating embeddings...")
    embedding_model = EmbeddingModel(model_name=embedding_model_name)
    # Use searchable_text which includes metadata (sender, receivers, subject)
    # This makes person names searchable even if they only appear in metadata
    chunk_texts = [chunk.searchable_text for chunk in chunks]
    embeddings = embedding_model.embed_batch(chunk_texts)
    print(f"   ✓ Generated {len(embeddings)} embeddings (dimension: {embeddings.shape[1]})")
    
    # Step 4: Build and save index
    print("\n[4/4] Building FAISS index...")
    index = FAISSIndex(dimension=embedding_model.dimension)
    index.add_embeddings(embeddings, chunks)
    index.save(index_path)
    print(f"   ✓ Index saved to {index_path}")
    
    stats = index.get_stats()
    print(f"\n   Index Statistics:")
    print(f"   - Total chunks: {stats['num_chunks']}")
    print(f"   - Embedding dimension: {stats['dimension']}")
    
    return embedding_model, index


def load_index(index_path: Path, embedding_model_name: str = "all-MiniLM-L6-v2"):
    """
    Load an existing FAISS index.
    
    Args:
        index_path: Path to the saved index
        embedding_model_name: Name of embedding model (must match the one used to build)
        
    Returns:
        Tuple of (embedding_model, index)
    """
    embedding_model = EmbeddingModel(model_name=embedding_model_name)
    try:
        index = FAISSIndex(dimension=embedding_model.dimension, index_path=index_path)
        return embedding_model, index
    except (FileNotFoundError, ValueError) as e:
        print(f"Error loading index: {e}")
        print("Index may be corrupted or incomplete. Rebuilding...")
        return None, None


def answer_query(retriever: Retriever, generator: AnswerGenerator, query: str, k: int = 5):
    """
    Answer a query using retrieval and generation.
    
    Args:
        retriever: Retriever instance
        generator: AnswerGenerator instance
        query: User query
        k: Number of chunks to retrieve
    """
    print(f"\nQuery: {query}")
    print("-" * 60)
    
    # Retrieve relevant chunks
    print(f"\nRetrieving top-{k} chunks...")
    retrieved_chunks = retriever.retrieve(query, k=k)
    
    if not retrieved_chunks:
        print("No relevant chunks found.")
        print(f"  (Index has {len(retriever.index.chunks)} total chunks)")
        print("\n  Tip: Try more general queries or check if the index was built correctly.")
        return
    
    print(f"\nRetrieved chunks:")
    for i, (chunk, score) in enumerate(retrieved_chunks, 1):
        print(f"  [{i}] (similarity: {score:.4f})")
        print(f"      Email: {chunk.email_id} | Subject: {chunk.subject}")
        print(f"      Preview: {chunk.text[:100]}...")

    # write the retrieved chunks to a file
    with open("retrieved_chunks.txt", "w") as f:
        for chunk, score in retrieved_chunks:
            f.write(f"  [{i}] (similarity: {score:.4f}) {chunk.email_id}: {chunk.text}...\n")
    
    # Format context
    context = retriever.format_context(retrieved_chunks)
    
    # Generate answer
    print(f"\nGenerating answer...")
    answer = generator.generate(query, context)
    
    print(f"\nAnswer:")
    print("-" * 60)
    print(answer)
    print("=" * 60)


def main():
    """Main function demonstrating the RAG system."""
    # Configuration
    emails_dir = Path("emails")
    index_path = Path("email_index")
    embedding_model_name = "all-MiniLM-L6-v2"
    
    # Check if index exists
    if index_path.with_suffix('.index').exists():
        print("Loading existing index...")
        embedding_model, index = load_index(index_path, embedding_model_name)
        if index is None:
            # Failed to load, rebuild
            print("Building new index...")
            embedding_model, index = build_index(emails_dir, index_path, embedding_model_name)
    else:
        print("Building new index...")
        embedding_model, index = build_index(emails_dir, index_path, embedding_model_name)
    
    # Check index stats
    stats = index.get_stats()
    print(f"\nIndex Statistics:")
    print(f"  - Total chunks: {stats['num_chunks']}")
    print(f"  - Embedding dimension: {stats['dimension']}")
    print(f"  - Index size: {stats['index_size']}")
    
    if stats['num_chunks'] == 0:
        print("\n⚠️  WARNING: Index is empty! Rebuilding index...")
        embedding_model, index = build_index(emails_dir, index_path, embedding_model_name)
        stats = index.get_stats()
        print(f"\nRebuilt index with {stats['num_chunks']} chunks.")
    else:
        # Show sample chunks to verify they're loaded
        if len(index.chunks) > 0:
            print(f"\nSample chunks (first 3):")
            for i, chunk in enumerate(index.chunks[:3], 1):
                print(f"  [{i}] {chunk.email_id}: {chunk.text[:60]}...")
    
    # Initialize retriever
    retriever = Retriever(embedding_model, index)
    
    # Test retrieval with a simple query to verify it works
    print("\n" + "=" * 60)
    # print("Testing Retrieval System")
    # print("=" * 60)
    # test_query = "training"
    # test_results = retriever.retrieve(test_query, k=3)
    # if test_results:
    #     print(f"✓ Retrieval test successful: Found {len(test_results)} chunks for query 'training'")
    #     print(f"  Top result similarity: {test_results[0][1]:.4f}")
    #     print(f"  Sample chunk: {test_results[0][0].text[:80]}...")
    # else:
    #     print("⚠️  Retrieval test failed: No results found for test query")
    #     print("  This suggests the index may be corrupted. Try deleting index files and rebuilding.")
    #     print("  To rebuild: Delete email_index.index and email_index.chunks, then rerun.")
    
    # Check for API key (tries multiple sources: env var, .env file, config files)
    try:
        generator = AnswerGenerator()
    except ValueError as e:
        print(f"\n⚠️  Warning: {e}")
        print("\n   You can still test retrieval without generation.")
        generator = None
    
    # # Sample queries
    # sample_queries = [
    #     "What training opportunities are mentioned?",
    #     "Who requested budget approval?",
    #     "What are the team announcements?",
    #     "What emails discuss professional development?",
    # ]
    
    # print("\n" + "=" * 60)
    # print("RAG System Ready")
    # print("=" * 60)
    
    # # Answer queries
    # for query in sample_queries:
    #     if generator:
    #         answer_query(retriever, generator, query, k=5)
    #     else:
    #         # Just show retrieval if no generator
    #         print(f"\nQuery: {query}")
    #         print("-" * 60)
    #         retrieved_chunks = retriever.retrieve(query, k=5)
    #         print(f"\nRetrieved {len(retrieved_chunks)} chunks:")
    #         for i, (chunk, score) in enumerate(retrieved_chunks, 1):
    #             print(f"  [{i}] (similarity: {score:.4f}) {chunk.email_id}: {chunk.text[:80]}...")
    #         print("=" * 60)
    
    # Interactive mode
    print("\n" + "=" * 60)
    print("Interactive Mode (type 'exit' to quit)")
    print("=" * 60)
    
    if generator:
        while True:
            query = input("\nEnter your question: ").strip()
            if query.lower() in ['exit', 'quit', 'q']:
                break
            if query:
                answer_query(retriever, generator, query, k=5)
    else:
        print("\n(Generation disabled - set GEMINI_API_KEY to enable)")


if __name__ == "__main__":
    main()
