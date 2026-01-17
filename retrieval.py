"""
Retrieval module for querying the FAISS index.

This module handles query embedding and retrieval of relevant chunks.
"""

from typing import List, Tuple
import numpy as np
from embedding import EmbeddingModel
from indexing import FAISSIndex
from chunking import Chunk


class Retriever:
    """Retriever for finding relevant chunks given a query."""
    
    def __init__(self, embedding_model: EmbeddingModel, index: FAISSIndex):
        """
        Initialize the retriever.
        
        Args:
            embedding_model: EmbeddingModel instance for query encoding
            index: FAISSIndex instance containing indexed chunks
        """
        self.embedding_model = embedding_model
        self.index = index
    
    def retrieve(self, query: str, k: int = 5, min_score: float = -1.0) -> List[Tuple[Chunk, float]]:
        """
        Retrieve top-k most similar chunks for a query.
        
        Args:
            query: User query string
            k: Number of chunks to retrieve
            min_score: Minimum similarity score to include (default: -1.0, includes all)
                      For cosine similarity, scores range from -1 to 1.
                      Use 0.0 to filter out negative similarities.
            
        Returns:
            List of tuples (chunk, similarity_score) sorted by similarity (descending)
        """
        # Embed the query
        query_embedding = self.embedding_model.embed_text(query)
        
        # Search the index
        results = self.index.search(query_embedding, k=k)
        
        # Filter by minimum score if specified
        if min_score is not None:
            results = [(chunk, score) for chunk, score in results if score >= min_score]
        
        return results
    
    def format_context(self, chunks: List[Tuple[Chunk, float]], max_length: int = 10000) -> str:
        """
        Format retrieved chunks into a context string for the LLM.
        
        Args:
            chunks: List of (chunk, score) tuples
            max_length: Maximum character length for context (default: 10000)
            
        Returns:
            Formatted context string
        """
        context_parts = []
        current_length = 0
        
        for chunk, score in chunks:
            # Format chunk with metadata
            chunk_text = f"[Email: {chunk.email_id} | Subject: {chunk.subject} | Sender: {chunk.sender} | Receivers: {chunk.receivers} | Score: {score:.4f}]\n{chunk.text}"
            chunk_length = len(chunk_text) + 2  # +2 for newlines
            
            if current_length + chunk_length > max_length and context_parts:
                break
            
            context_parts.append(chunk_text)
            current_length += chunk_length
        
        return "\n\n".join(context_parts)
