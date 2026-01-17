"""
Indexing module for storing embeddings in FAISS.

This module handles creating and managing a FAISS index for
efficient similarity search over email chunks.
"""

import faiss
import numpy as np
import pickle
from pathlib import Path
from typing import List, Optional
from chunking import Chunk


class FAISSIndex:
    """FAISS-based vector index for storing and searching embeddings."""
    
    def __init__(self, dimension: int, index_path: Optional[Path] = None):
        """
        Initialize or load a FAISS index.
        
        Args:
            dimension: Dimension of embedding vectors
            index_path: Optional path to load existing index
        """
        self.dimension = dimension
        self.index_path = index_path
        
        # Create FAISS index with cosine similarity (inner product on normalized vectors)
        # Since we normalize embeddings, inner product = cosine similarity
        self.index = faiss.IndexFlatIP(dimension)
        
        # Store chunks metadata (parallel to index)
        self.chunks: List[Chunk] = []
        
        # Load if path provided and index files exist
        if index_path:
            index_file = index_path.with_suffix('.index')
            if index_file.exists():
                try:
                    self.load(index_path)
                except Exception as e:
                    print(f"Warning: Failed to load index from {index_path}: {e}")
                    print("  Index will be empty. Rebuild by running the indexing process.")
    
    def add_embeddings(self, embeddings: np.ndarray, chunks: List[Chunk]):
        """
        Add embeddings and associated chunks to the index.
        
        Args:
            embeddings: numpy array of shape (n, dimension)
            chunks: List of Chunk objects corresponding to embeddings
        """
        if len(embeddings) != len(chunks):
            raise ValueError("Number of embeddings must match number of chunks")
        
        if embeddings.shape[1] != self.dimension:
            raise ValueError(f"Embedding dimension {embeddings.shape[1]} doesn't match index dimension {self.dimension}")
        
        # Add to FAISS index
        self.index.add(embeddings.astype('float32'))
        
        # Store chunks
        self.chunks.extend(chunks)
    
    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[tuple]:
        """
        Search for top-k most similar chunks.
        
        Args:
            query_embedding: Query embedding vector of shape (dimension,)
            k: Number of results to return
            
        Returns:
            List of tuples (chunk, similarity_score) sorted by similarity (descending)
        """
        if query_embedding.shape[0] != self.dimension:
            raise ValueError(f"Query embedding dimension {query_embedding.shape[0]} doesn't match index dimension {self.dimension}")
        
        # Handle empty index
        if len(self.chunks) == 0:
            return []
        
        # Ensure k is positive and doesn't exceed available chunks
        k = max(1, min(k, len(self.chunks)))
        
        # Reshape for FAISS (needs to be 2D)
        query_embedding = query_embedding.reshape(1, -1).astype('float32')
        
        # Search
        distances, indices = self.index.search(query_embedding, k)
        
        # Return results with chunks and scores
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            # FAISS returns -1 for invalid indices when k > available vectors
            # But we already limited k, so this shouldn't happen unless there's a bug
            if idx >= 0 and idx < len(self.chunks):
                results.append((self.chunks[idx], float(dist)))
            # Note: We don't filter by score threshold - return all results from FAISS
            # Negative scores are possible with cosine similarity (dissimilar vectors)
        
        return results
    
    def save(self, index_path: Path):
        """
        Save the index and chunks to disk.
        
        Args:
            index_path: Path to save index (will create .index and .chunks files)
        """
        # Save FAISS index
        faiss.write_index(self.index, str(index_path.with_suffix('.index')))
        
        # Save chunks metadata
        chunks_path = index_path.with_suffix('.chunks')
        with open(chunks_path, 'wb') as f:
            pickle.dump(self.chunks, f)
    
    def load(self, index_path: Path):
        """
        Load index and chunks from disk.
        
        Args:
            index_path: Path to load index from
            
        Raises:
            FileNotFoundError: If index files don't exist
            ValueError: If index and chunks are mismatched
        """
        # Load FAISS index
        index_file = index_path.with_suffix('.index')
        if not index_file.exists():
            raise FileNotFoundError(f"Index file not found: {index_file}")
        
        self.index = faiss.read_index(str(index_file))
        
        # Load chunks metadata
        chunks_path = index_path.with_suffix('.chunks')
        if not chunks_path.exists():
            raise FileNotFoundError(f"Chunks file not found: {chunks_path}")
        
        with open(chunks_path, 'rb') as f:
            self.chunks = pickle.load(f)
        
        # Validate consistency
        if self.index.ntotal != len(self.chunks):
            raise ValueError(
                f"Index-chunks mismatch: index has {self.index.ntotal} vectors, "
                f"but {len(self.chunks)} chunks loaded"
            )
        
        # Update dimension from loaded index
        self.dimension = self.index.d
    
    def get_stats(self) -> dict:
        """
        Get statistics about the index.
        
        Returns:
            Dictionary with index statistics
        """
        return {
            'num_chunks': len(self.chunks),
            'dimension': self.dimension,
            'index_size': self.index.ntotal
        }
