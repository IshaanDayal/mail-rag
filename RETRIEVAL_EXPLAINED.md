# How Top-K Retrieval Works in This RAG System

## Overview

When you ask a question like "anna" or "What did Kate Hughes write?", the system uses **semantic similarity search** to find the most relevant email chunks. Here's how it works step-by-step:

## Step-by-Step Process

### 1. **Query Embedding**
```
User Query: "anna"
    ↓
Embedding Model (sentence-transformers)
    ↓
384-dimensional vector: [0.12, -0.45, 0.78, ..., 0.23]
```

The query is converted into a numerical vector (embedding) that captures its semantic meaning. Similar queries will have similar vectors.

### 2. **Index Search (FAISS)**
```
Query Vector: [0.12, -0.45, 0.78, ...]
    ↓
FAISS Index (contains all chunk embeddings)
    ↓
Cosine Similarity Calculation
    ↓
Top-K Most Similar Chunks
```

FAISS (Facebook AI Similarity Search) efficiently searches through all chunk embeddings to find the most similar ones.

### 3. **Similarity Calculation**

For each chunk in the index:
- **Cosine Similarity** = `dot(query_vector, chunk_vector) / (||query_vector|| × ||chunk_vector||)`
- Since vectors are normalized, this equals the dot product
- Scores range from **-1.0** (completely different) to **1.0** (identical)

### 4. **Top-K Selection**

FAISS returns the **K** chunks with the highest similarity scores:
- K=5 means "give me the 5 most similar chunks"
- Results are sorted by similarity (highest first)
- Even if scores are low (e.g., 0.1), they're still returned if they're in the top-K

## Example

Let's say you search for "anna":

1. **Query embedding**: `[0.12, -0.45, 0.78, ...]`

2. **Chunk embeddings in index**:
   - Chunk 1 (email_001, To: Anna Wright): `[0.11, -0.44, 0.77, ...]` → Similarity: **0.95**
   - Chunk 2 (email_015, To: Anna Wright): `[0.10, -0.43, 0.76, ...]` → Similarity: **0.93**
   - Chunk 3 (email_042, Subject: Training): `[0.05, 0.20, -0.10, ...]` → Similarity: **0.12**
   - Chunk 4 (email_080, Budget): `[-0.10, 0.30, 0.15, ...]` → Similarity: **-0.05**

3. **Top-5 results** (K=5):
   - Chunk 1: 0.95 ✅
   - Chunk 2: 0.93 ✅
   - Chunk 3: 0.12 ✅
   - (More chunks with lower scores...)

## Why Person Names Now Work Better

### Before (Problem):
- Only email **body text** was embedded
- "Anna" in "To: Anna Wright" was **not** in the chunk text
- Searching for "anna" couldn't find emails where Anna is the receiver

### After (Fixed):
- **Metadata is included** in searchable text: `"Subject: X. From: Y. To: Anna Wright. [body text]"`
- "Anna" is now in the embedded text
- Searching for "anna" finds all emails where Anna is sender or receiver

## Understanding Similarity Scores

- **0.8 - 1.0**: Very similar (exact match or very close)
- **0.5 - 0.8**: Moderately relevant
- **0.0 - 0.5**: Somewhat relevant
- **Negative**: Dissimilar (but still returned if in top-K)

## Why Low Scores Still Matter

Even if similarity is 0.1, if it's in the top-K results, it means:
- It's more similar than 99% of other chunks
- The query might be vague or the dataset might not have exact matches
- The system is doing its best to find relevant content

## Parameters

- **K (top-k)**: Number of results to return (default: 5)
  - Higher K = more results, but may include less relevant ones
  - Lower K = fewer results, but only the most relevant

- **min_score**: Optional threshold to filter low scores
  - Default: -1.0 (return all top-K results)
  - Set to 0.0 to filter out negative similarities

## Visual Representation

```
Query: "anna"
    ↓
[Embedding: 384 numbers]
    ↓
    Compare with all chunks
    ↓
┌─────────────────────────┐
│ Chunk 1: 0.95 (Anna)    │ ← Most similar
│ Chunk 2: 0.93 (Anna)    │
│ Chunk 3: 0.12 (other)   │
│ Chunk 4: 0.08 (other)   │
│ Chunk 5: 0.05 (other)   │
└─────────────────────────┘
    ↓
Return Top-5 to user
```

## Key Takeaways

1. **Semantic search**: Finds meaning, not just keywords
2. **Top-K**: Returns K most similar, not all above a threshold
3. **Metadata inclusion**: Now searches sender/receiver names too
4. **Efficient**: FAISS makes searching millions of vectors fast
5. **Normalized**: All vectors are normalized for fair comparison
