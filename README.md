# Email RAG System

A Retrieval-Augmented Generation (RAG) system built from scratch to answer questions over a dataset of synthetic emails. This implementation avoids end-to-end RAG frameworks (no LangChain, no LlamaIndex) and keeps all components explicit and readable.

## Architecture

The system consists of seven main modules:

1. **`config.py`** - Manages API key loading from multiple sources (env vars, .env file, config files)
2. **`ingestion.py`** - Parses raw email files and extracts structured metadata (extensible for multiple file types)
3. **`chunking.py`** - Splits email bodies into overlapping chunks using sentence-aware splitting
4. **`embedding.py`** - Generates vector embeddings using sentence-transformers
5. **`indexing.py`** - Stores embeddings in FAISS for efficient similarity search
6. **`retrieval.py`** - Retrieves relevant chunks given a query
7. **`generation.py`** - Generates answers using Google's Gemini API grounded in retrieved context

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set your Gemini API key (for generation). You can use any of these methods:

**Option 1: Environment variable**
```bash
export GEMINI_API_KEY='your-api-key-here'
```

**Option 2: .env file** (recommended)
Create a `.env` file in the project root:
```
GEMINI_API_KEY=your-api-key-here
```

**Option 3: config.txt file**
Create a `config.txt` file:
```
GEMINI_API_KEY=your-api-key-here
```

**Option 4: api_key.txt file**
Create an `api_key.txt` file with just your API key (no formatting needed).

The system will try these methods in order and use the first one it finds.

## Usage

### Basic Usage

Run the main script to build the index and answer queries:

```bash
python main.py
```

The script will:
1. Ingest all emails from the `emails/` directory
2. Chunk email bodies (if index doesn't exist)
3. Generate embeddings and build FAISS index
4. Answer sample queries
5. Enter interactive mode for custom queries
