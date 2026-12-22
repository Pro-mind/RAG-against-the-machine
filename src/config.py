"""Project-wide constants."""
from pathlib import Path

DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_MAX_CHUNK_SIZE = 2000
HARD_MAX_CHUNK_SIZE = 2000

PYTHON_SUFFIXES = frozenset({".py"})
MARKDOWN_SUFFIXES = frozenset({".md", ".txt"})
IGNORED_DIRS = frozenset({".git", "__pycache__", "node_modules", ".venv"})

CHUNKS_FILE = "chunks.jsonl"
BM25_FILE = "bm25.pkl"
META_FILE = "meta.json"

# --- answer generation -----------------------------------------------------
DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_MAX_CONTEXT_CHARS = 6000
DEFAULT_MAX_CONTEXT_PASSAGES = 5
DEFAULT_MAX_NEW_TOKENS = 256
NO_CONTEXT_ANSWER = (
    "I could not find relevant information about this question in the "
    "indexed codebase."
)

# --- bonus: semantic / hybrid retrieval ------------------------------------
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDINGS_FILE = "embeddings.npy"
EMBEDDINGS_META_FILE = "embeddings_meta.json"
RETRIEVAL_MODES = ("bm25", "semantic", "hybrid")
DEFAULT_MODE = "bm25"
RRF_K = 60
HYBRID_POOL = 50
HYBRID_SEMANTIC_WEIGHT = 0.1

# --- bonus: incremental indexing -------------------------------------------
MANIFEST_FILE = "manifest.json"

# --- bonus: caching ---------------------------------------------------------
CACHE_DIRNAME = "cache"
QUERY_CACHE_FILE = "query_cache.json"
SNAPSHOT_FILE = "index_snapshot.pkl"
QUERY_CACHE_MAX_ENTRIES = 5000

# --- bonus: local HTTP API ---------------------------------------------------
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
MAX_REQUEST_BYTES = 1_000_000
