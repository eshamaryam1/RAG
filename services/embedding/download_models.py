"""Bake models into the image at build time so replicas start fast and never depend on
Hugging Face being reachable at runtime."""
import os

from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

cache = os.getenv("FASTEMBED_CACHE_PATH", "/models")
TextEmbedding(os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"), cache_dir=cache)
SparseTextEmbedding(os.getenv("SPARSE_MODEL", "Qdrant/bm25"), cache_dir=cache)
TextCrossEncoder(os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2"), cache_dir=cache)
print("models cached in", cache)
