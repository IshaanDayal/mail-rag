"""
Chunking module for splitting email bodies into overlapping chunks.

This module implements sentence-aware chunking with configurable
token limits and overlap to preserve semantic coherence.
"""

import re
import tiktoken
from typing import List, Dict, Any
from dataclasses import dataclass


@dataclass
class Chunk:
    """A chunk of text with associated metadata."""
    text: str  # Original chunk text (body only)
    searchable_text: str  # Text used for embedding (includes metadata)
    email_id: str
    subject: str
    sender: str
    receivers: List[str]  # List of receiver names
    chunk_index: int
    start_token_idx: int
    end_token_idx: int


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    """
    Count tokens in text using tiktoken.
    
    Args:
        text: Text to count tokens for
        encoding_name: Encoding to use (cl100k_base for GPT models)
        
    Returns:
        Number of tokens
    """
    encoding = tiktoken.get_encoding(encoding_name)
    return len(encoding.encode(text))


def split_into_sentences(text: str) -> List[str]:
    """
    Split text into sentences using simple heuristics.
    
    Args:
        text: Text to split
        
    Returns:
        List of sentences
    """
    if not text.strip():
        return []
    
    # Normalize whitespace but preserve sentence structure
    text = re.sub(r'\s+', ' ', text.strip())
    
    # Split on sentence endings (., !, ?) followed by space
    # Pattern: sentence ending punctuation followed by space or end of string
    pattern = r'([.!?]+)(?:\s+|$)'
    parts = re.split(pattern, text)
    
    # Recombine sentences with their punctuation
    sentences = []
    i = 0
    while i < len(parts):
        if i + 1 < len(parts):
            # Check if next part is punctuation
            if re.match(r'^[.!?]+$', parts[i + 1]):
                sentence = parts[i] + parts[i + 1]
                if sentence.strip():
                    sentences.append(sentence.strip())
                i += 2
            else:
                if parts[i].strip():
                    sentences.append(parts[i].strip())
                i += 1
        else:
            if parts[i].strip():
                sentences.append(parts[i].strip())
            i += 1
    
    # Filter out empty sentences
    return [s for s in sentences if s]


def chunk_email_body(
    body: str,
    email_id: str,
    subject: str,
    sender: str,
    receivers: List[str],
    max_tokens: int = 350,
    overlap_tokens: int = 50,
    encoding_name: str = "cl100k_base"
) -> List[Chunk]:
    """
    Chunk email body using sentence-aware splitting with token limits.
    Includes metadata (sender, receivers, subject) in searchable text for better retrieval.
    
    Args:
        body: Email body text to chunk
        email_id: ID of the email
        subject: Email subject
        sender: Email sender
        receivers: List of receiver names
        max_tokens: Maximum tokens per chunk
        overlap_tokens: Number of tokens to overlap between chunks
        encoding_name: Token encoding to use
        
    Returns:
        List of Chunk objects
    """
    if not body.strip():
        return []
    
    # Create metadata prefix for searchable text
    # This ensures person names in sender/receiver fields are searchable
    receivers_str = ", ".join(receivers) if receivers else ""
    metadata_prefix = f"Subject: {subject}. From: {sender}. To: {receivers_str}. "
    
    # Split into sentences
    sentences = split_into_sentences(body)
    
    if not sentences:
        return []
    
    chunks = []
    current_chunk_sentences = []
    current_tokens = 0
    chunk_index = 0
    start_token_idx = 0
    
    encoding = tiktoken.get_encoding(encoding_name)
    
    for sentence in sentences:
        sentence_tokens = len(encoding.encode(sentence))
        
        # If adding this sentence would exceed max_tokens
        if current_tokens + sentence_tokens > max_tokens and current_chunk_sentences:
            # Save current chunk
            chunk_text = ' '.join(current_chunk_sentences)
            end_token_idx = start_token_idx + current_tokens
            
            # Create searchable text with metadata prefix
            searchable_text = metadata_prefix + chunk_text
            
            chunks.append(Chunk(
                text=chunk_text,  # Original body text only
                searchable_text=searchable_text,  # Includes metadata for embedding
                email_id=email_id,
                subject=subject,
                sender=sender,
                receivers=receivers,
                chunk_index=chunk_index,
                start_token_idx=start_token_idx,
                end_token_idx=end_token_idx
            ))
            
            # Start new chunk with overlap
            # Find sentences that fit in overlap_tokens from the end
            overlap_sentences = []
            overlap_token_count = 0
            
            for s in reversed(current_chunk_sentences):
                s_tokens = len(encoding.encode(s))
                if overlap_token_count + s_tokens <= overlap_tokens:
                    overlap_sentences.insert(0, s)
                    overlap_token_count += s_tokens
                else:
                    break
            
            # Start new chunk with overlap
            current_chunk_sentences = overlap_sentences + [sentence]
            current_tokens = overlap_token_count + sentence_tokens
            start_token_idx = end_token_idx - overlap_token_count
            chunk_index += 1
        else:
            # Add sentence to current chunk
            current_chunk_sentences.append(sentence)
            current_tokens += sentence_tokens
    
    # Add final chunk if there's remaining content
    if current_chunk_sentences:
        chunk_text = ' '.join(current_chunk_sentences)
        end_token_idx = start_token_idx + current_tokens
        
        # Create searchable text with metadata prefix
        searchable_text = metadata_prefix + chunk_text
        
        chunks.append(Chunk(
            text=chunk_text,  # Original body text only
            searchable_text=searchable_text,  # Includes metadata for embedding
            email_id=email_id,
            subject=subject,
            sender=sender,
            receivers=receivers,
            chunk_index=chunk_index,
            start_token_idx=start_token_idx,
            end_token_idx=end_token_idx
        ))
    
    return chunks


def chunk_emails(emails: List[Any], max_tokens: int = 350, overlap_tokens: int = 50) -> List[Chunk]:
    """
    Chunk a list of emails into overlapping chunks.
    
    Args:
        emails: List of EmailMetadata objects
        max_tokens: Maximum tokens per chunk
        overlap_tokens: Number of tokens to overlap between chunks
        
    Returns:
        List of Chunk objects
    """
    all_chunks = []
    
    for email in emails:
        chunks = chunk_email_body(
            body=email.body,
            email_id=email.email_id,
            subject=email.subject,
            sender=email.sender,
            receivers=email.receivers,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens
        )
        all_chunks.extend(chunks)
    
    return all_chunks
