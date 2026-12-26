"""Stage 2 policy retrieval for MediClaim.

The module exposes one small retrieval interface (:class:`PolicyRetriever`)
with three interchangeable implementations:

* :class:`LocalHybridPolicyRetriever` – BAAI/bge-m3 dense + learned-sparse
  retrieval fused with Reciprocal Rank Fusion (RRF).
* :class:`LocalLexicalFallbackRetriever` – zero-download TF-IDF/cosine and
  lexical-overlap retrieval for tests and low-RAM environments.
* :class:`ElasticsearchHybridRetriever` – skeleton adapter for Elasticsearch
  Cloud Serverless using BM25 + HNSW kNN + RRF.

Retrieval is deliberately non-generative: it ranks existing policy clauses and
returns provenance-preserving :class:`PolicyHit` objects for downstream rule
checking and citation verification.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from array import array
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from mediclaim_ml import config
from mediclaim_ml.schemas import DocChunk, PolicyHit, RetrievalFeatures

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------
DEFAULT_MODEL_NAME = "BAAI/bge-m3"
DEFAULT_MAX_LENGTH = 512
MAX_SUPPORTED_LENGTH = 8192
DEFAULT_BATCH_SIZE = 12
DEFAULT_RRF_K = 60
DEFAULT_TOP_K = 5

ELASTICSEARCH_DEFAULT_INDEX = "mediclaim_policies"
ELASTICSEARCH_HNSW_M = 16
ELASTICSEARCH_HNSW_EF_CONSTRUCTION = 256
ELASTICSEARCH_DENSE_SIMILARITY = "cosine"
ELASTICSEARCH_DEFAULT_DENSE_DIM = 1024
ELASTICSEARCH_DEFAULT_NUM_CANDIDATES = 100

_TOKEN_RE = re.compile(r"[a-z0-9]+")


# ---------------------------------------------------------------------------
# Errors and validation helpers
# ---------------------------------------------------------------------------
class RetrievalError(RuntimeError):
    """Raised when a retriever cannot be configured, indexed, or queried."""


def _validate_top_k(top_k: int) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")
    return top_k


def _validate_rrf_k(rrf_k: int) -> int:
    if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k <= 0:
        raise ValueError("rrf_k must be a positive integer.")
    return rrf_k


def _validate_max_length(max_length: int) -> int:
    if isinstance(max_length, bool) or not isinstance(max_length, int):
        raise ValueError("max_length must be an integer.")
    if not 1 <= max_length <= MAX_SUPPORTED_LENGTH:
        raise ValueError(
            f"max_length must be between 1 and {MAX_SUPPORTED_LENGTH} tokens."
        )
    return max_length


def _finite_float(value: Any, *, label: str = "score") -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise RetrievalError(f"{label} is not numeric: {value!r}") from exc
    if not math.isfinite(number):
        raise RetrievalError(f"{label} must be finite, got {number!r}")
    return number


# ---------------------------------------------------------------------------
# Retriever interface
# ---------------------------------------------------------------------------
class PolicyRetriever(ABC):
    """Common interface for local and Elasticsearch policy retrievers."""

    @abstractmethod
    def index(self, chunks: Sequence[DocChunk]) -> None:
        """Build/refresh the searchable index from policy chunks."""

    @abstractmethod
    def search(
        self, query: str, top_k: int = DEFAULT_TOP_K, rrf_k: int = DEFAULT_RRF_K
    ) -> tuple[list[PolicyHit], RetrievalFeatures]:
        """Return top-k fused policy hits plus document-level retrieval features."""


# ---------------------------------------------------------------------------
# RRF fusion and feature calculation
# ---------------------------------------------------------------------------
def _rank_indices(scores: Sequence[float]) -> list[int]:
    """Rank candidate indices by score descending, breaking ties by index."""

    return sorted(range(len(scores)), key=lambda idx: (-scores[idx], idx))


def _fuse_with_rrf(
    chunks: Sequence[DocChunk],
    dense_scores: Sequence[float],
    sparse_scores: Sequence[float],
    *,
    top_k: int,
    rrf_k: int,
) -> tuple[list[PolicyHit], RetrievalFeatures]:
    """Fuse dense and sparse rankings with RRF and build output contracts."""

    if len(chunks) != len(dense_scores) or len(chunks) != len(sparse_scores):
        raise RetrievalError("Chunk, dense-score, and sparse-score counts differ.")

    n_candidates = len(chunks)
    if n_candidates == 0:
        return [], RetrievalFeatures(
            policy_top_dense_score=0.0,
            policy_top_sparse_score=0.0,
            policy_top1_rrf_margin=0.0,
        )

    dense_values = [
        _finite_float(score, label="dense_score") for score in dense_scores
    ]
    sparse_values = [
        _finite_float(score, label="sparse_score") for score in sparse_scores
    ]

    dense_order = _rank_indices(dense_values)
    sparse_order = _rank_indices(sparse_values)
    dense_rank = {idx: rank for rank, idx in enumerate(dense_order, start=1)}
    sparse_rank = {idx: rank for rank, idx in enumerate(sparse_order, start=1)}

    rrf_scores = [
        1.0 / (rrf_k + dense_rank[idx]) + 1.0 / (rrf_k + sparse_rank[idx])
        for idx in range(n_candidates)
    ]
    fused_order = sorted(
        range(n_candidates), key=lambda idx: (-rrf_scores[idx], idx)
    )

    hits: list[PolicyHit] = []
    for idx in fused_order[: min(top_k, n_candidates)]:
        chunk = chunks[idx]
        hits.append(
            PolicyHit(
                chunk_id=chunk.chunk_id,
                page_no=chunk.page_no,
                text=chunk.text,
                dense_score=dense_values[idx],
                sparse_score=sparse_values[idx],
                rrf_score=rrf_scores[idx],
            )
        )

    top_dense = max(dense_values)
    top_sparse = max(sparse_values)
    if n_candidates >= 2:
        margin = rrf_scores[fused_order[0]] - rrf_scores[fused_order[1]]
    else:
        margin = 0.0
    margin = max(0.0, margin)

    features = RetrievalFeatures(
        policy_top_dense_score=top_dense,
        policy_top_sparse_score=top_sparse,
        policy_top1_rrf_margin=margin,
    )
    return hits, features


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]], *, rrf_k: int = DEFAULT_RRF_K
) -> dict[int, float]:
    """Return RRF scores for arbitrary 1-based ranked candidate lists.

    ``rankings`` is a sequence of ranked candidate-index lists (best first).
    Each candidate receives ``sum(1 / (rrf_k + rank_r))`` across all lists
    in which it appears.
    """

    rrf_k = _validate_rrf_k(rrf_k)
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        seen: set[int] = set()
        for rank, candidate in enumerate(ranking, start=1):
            if candidate in seen:
                continue
            seen.add(candidate)
            scores[candidate] += 1.0 / (rrf_k + rank)
    return dict(scores)


# ---------------------------------------------------------------------------
# Dense / sparse encoding helpers
# ---------------------------------------------------------------------------
def _normalize_dense_vector(raw_vector: Any) -> tuple[float, ...]:
    if hasattr(raw_vector, "tolist"):
        raw_vector = raw_vector.tolist()
    try:
        values = [_finite_float(value, label="dense vector element") for value in raw_vector]
    except TypeError as exc:
        raise RetrievalError("Dense vector is not a sequence of numbers.") from exc
    if not values:
        raise RetrievalError("Dense vector must not be empty.")

    norm = math.sqrt(math.fsum(value * value for value in values))
    if norm == 0.0:
        return tuple(0.0 for _ in values)
    normalized = [value / norm for value in values]
    # Store values at float32 precision without requiring NumPy at import time.
    try:
        return tuple(array("f", normalized))
    except (OverflowError, ValueError) as exc:
        raise RetrievalError("Dense vector cannot be represented as float32.") from exc


def _normalize_lexical_weights(raw_weights: Any) -> dict[Any, float]:
    if raw_weights is None:
        return {}
    if hasattr(raw_weights, "items"):
        items = raw_weights.items()
    else:
        try:
            items = dict(raw_weights).items()
        except (TypeError, ValueError) as exc:
            raise RetrievalError("Lexical weights must be a mapping.") from exc

    weights: dict[Any, float] = {}
    for token, weight in items:
        number = _finite_float(weight, label="lexical weight")
        if number > 0.0:
            weights[token] = number
    return weights


def _to_list(values: Any, *, label: str) -> list[Any]:
    if hasattr(values, "tolist"):
        values = values.tolist()
    try:
        return list(values)
    except TypeError as exc:
        raise RetrievalError(f"{label} is not iterable.") from exc


def _load_bge_m3_model(model_name: str, use_fp16: bool) -> Any:
    try:
        from FlagEmbedding import BGEM3FlagModel  # type: ignore[import-not-found]
    except Exception as exc:
        raise RetrievalError(
            "FlagEmbedding is required for LocalHybridPolicyRetriever; install "
            "'FlagEmbedding' or use LocalLexicalFallbackRetriever."
        ) from exc

    try:
        return BGEM3FlagModel(model_name, use_fp16=use_fp16)
    except Exception as exc:
        raise RetrievalError(
            f"Could not load BGE-M3 model {model_name!r}: {exc}"
        ) from exc


def _encode_dense_only(
    model: Any,
    texts: Sequence[str],
    *,
    max_length: int,
    batch_size: int,
) -> list[tuple[float, ...]]:
    if not texts:
        return []
    encode = getattr(model, "encode", None)
    if not callable(encode):
        raise RetrievalError("Embedding model does not expose an encode() method.")
    try:
        output = encode(
            list(texts),
            batch_size=batch_size,
            max_length=max_length,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
    except RetrievalError:
        raise
    except Exception as exc:
        raise RetrievalError(f"BGE-M3 dense encoding failed: {exc}") from exc
    if not isinstance(output, Mapping):
        raise RetrievalError("BGE-M3 encode() must return a mapping.")
    dense_raw = output.get("dense_vecs")
    if dense_raw is None:
        dense_raw = output.get("dense")
    dense_rows = _to_list(dense_raw, label="dense_vecs")
    if len(dense_rows) != len(texts):
        raise RetrievalError(
            "BGE-M3 returned a different number of dense vectors than inputs."
        )
    return [_normalize_dense_vector(row) for row in dense_rows]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise RetrievalError(
            f"Dense vector dimension mismatch: {len(a)} != {len(b)}."
        )
    return math.fsum(x * y for x, y in zip(a, b))


# ---------------------------------------------------------------------------
# BGE-M3 local hybrid retriever
# ---------------------------------------------------------------------------
class LocalHybridPolicyRetriever(PolicyRetriever):
    """In-memory BGE-M3 dense + sparse retriever with RRF fusion."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        *,
        use_fp16: bool | None = None,
        max_length: int = DEFAULT_MAX_LENGTH,
        batch_size: int = DEFAULT_BATCH_SIZE,
        model: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.use_fp16 = bool(config.USE_FP16 if use_fp16 is None else use_fp16)
        self.max_length = _validate_max_length(max_length)
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        self.batch_size = batch_size

        self._model = model
        self._chunks: list[DocChunk] = []
        self._dense_vectors: list[tuple[float, ...]] = []
        self._lexical_weights: list[dict[Any, float]] = []

    @property
    def model(self) -> Any:
        if self._model is None:
            self._model = _load_bge_m3_model(self.model_name, self.use_fp16)
        return self._model

    @property
    def chunks(self) -> tuple[DocChunk, ...]:
        return tuple(self._chunks)

    def _encode_texts(
        self, texts: Sequence[str]
    ) -> tuple[list[tuple[float, ...]], list[dict[Any, float]]]:
        if not texts:
            return [], []
        encode = getattr(self.model, "encode", None)
        if not callable(encode):
            raise RetrievalError("Embedding model does not expose an encode() method.")
        try:
            output = encode(
                list(texts),
                batch_size=self.batch_size,
                max_length=self.max_length,
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=False,
            )
        except RetrievalError:
            raise
        except Exception as exc:
            raise RetrievalError(f"BGE-M3 encoding failed: {exc}") from exc
        if not isinstance(output, Mapping):
            raise RetrievalError("BGE-M3 encode() must return a mapping.")

        dense_raw = output.get("dense_vecs")
        if dense_raw is None:
            dense_raw = output.get("dense")
        dense_rows = _to_list(dense_raw, label="dense_vecs")
        if len(dense_rows) != len(texts):
            raise RetrievalError(
                "BGE-M3 returned a different number of dense vectors than inputs."
            )
        dense_vectors = [_normalize_dense_vector(row) for row in dense_rows]

        lexical_raw = output.get("lexical_weights")
        if lexical_raw is None:
            raise RetrievalError("BGE-M3 encode() did not return lexical_weights.")
        if isinstance(lexical_raw, Mapping) and len(texts) == 1:
            lexical_rows: list[Any] = [lexical_raw]
        else:
            lexical_rows = _to_list(lexical_raw, label="lexical_weights")
        if len(lexical_rows) != len(texts):
            raise RetrievalError(
                "BGE-M3 returned a different number of lexical weight maps than inputs."
            )
        lexical_weights = [_normalize_lexical_weights(row) for row in lexical_rows]
        return dense_vectors, lexical_weights

    def index(self, chunks: Sequence[DocChunk]) -> None:
        chunk_list = list(chunks)
        if not chunk_list:
            self._chunks = []
            self._dense_vectors = []
            self._lexical_weights = []
            return

        dense_vectors, lexical_weights = self._encode_texts(
            [chunk.text for chunk in chunk_list]
        )
        self._chunks = chunk_list
        self._dense_vectors = dense_vectors
        self._lexical_weights = lexical_weights

    def _sparse_score(
        self, query_weights: Mapping[Any, float], document_weights: Mapping[Any, float]
    ) -> float:
        scorer = getattr(self.model, "compute_lexical_matching_score", None)
        if not callable(scorer):
            raise RetrievalError(
                "BGE-M3 model does not expose compute_lexical_matching_score()."
            )
        try:
            raw_score = scorer(query_weights, document_weights)
        except Exception as exc:
            raise RetrievalError(f"BGE-M3 sparse scoring failed: {exc}") from exc
        return _finite_float(raw_score, label="sparse score")

    def search(
        self, query: str, top_k: int = DEFAULT_TOP_K, rrf_k: int = DEFAULT_RRF_K
    ) -> tuple[list[PolicyHit], RetrievalFeatures]:
        top_k = _validate_top_k(top_k)
        rrf_k = _validate_rrf_k(rrf_k)
        if not self._chunks:
            return _fuse_with_rrf([], [], [], top_k=top_k, rrf_k=rrf_k)
        if not isinstance(query, str) or not query.strip():
            return _fuse_with_rrf(
                self._chunks,
                [0.0] * len(self._chunks),
                [0.0] * len(self._chunks),
                top_k=top_k,
                rrf_k=rrf_k,
            )

        query_dense_list, query_lexical_list = self._encode_texts([query])
        query_dense = query_dense_list[0]
        query_lexical = query_lexical_list[0]

        dense_scores = [
            _dot(query_dense, document_dense)
            for document_dense in self._dense_vectors
        ]
        sparse_scores = [
            self._sparse_score(query_lexical, document_lexical)
            for document_lexical in self._lexical_weights
        ]
        return _fuse_with_rrf(
            self._chunks,
            dense_scores,
            sparse_scores,
            top_k=top_k,
            rrf_k=rrf_k,
        )


# ---------------------------------------------------------------------------
# Lightweight TF-IDF + cosine fallback retriever
# ---------------------------------------------------------------------------
def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class LocalLexicalFallbackRetriever(PolicyRetriever):
    """No-download TF-IDF/cosine retriever with lexical-overlap sparse channel."""

    def __init__(self) -> None:
        self._chunks: list[DocChunk] = []
        self._idf: dict[str, float] = {}
        self._dense_doc_vectors: list[dict[str, float]] = []
        self._sparse_doc_vectors: list[dict[str, float]] = []

    @property
    def chunks(self) -> tuple[DocChunk, ...]:
        return tuple(self._chunks)

    @staticmethod
    def _term_frequency_weight(count: int) -> float:
        return 1.0 + math.log(count)

    @staticmethod
    def _unit_normalize(weights: Mapping[str, float]) -> dict[str, float]:
        norm = math.sqrt(math.fsum(weight * weight for weight in weights.values()))
        if norm == 0.0:
            return {}
        return {term: weight / norm for term, weight in weights.items()}

    def index(self, chunks: Sequence[DocChunk]) -> None:
        chunk_list = list(chunks)
        self._chunks = chunk_list
        if not chunk_list:
            self._idf = {}
            self._dense_doc_vectors = []
            self._sparse_doc_vectors = []
            return

        tokenized_docs = [_tokenize(chunk.text) for chunk in chunk_list]
        document_frequency: Counter[str] = Counter()
        for tokens in tokenized_docs:
            document_frequency.update(set(tokens))

        n_docs = len(chunk_list)
        self._idf = {
            term: math.log((1.0 + n_docs) / (1.0 + frequency)) + 1.0
            for term, frequency in document_frequency.items()
        }

        dense_vectors: list[dict[str, float]] = []
        sparse_vectors: list[dict[str, float]] = []
        for tokens in tokenized_docs:
            counts = Counter(tokens)
            tfidf_weights = {
                term: self._term_frequency_weight(count) * self._idf[term]
                for term, count in counts.items()
            }
            dense_vectors.append(self._unit_normalize(tfidf_weights))
            sparse_vectors.append(
                {
                    term: self._term_frequency_weight(count)
                    for term, count in counts.items()
                }
            )

        self._dense_doc_vectors = dense_vectors
        self._sparse_doc_vectors = sparse_vectors

    def _query_vectors(
        self, query: str
    ) -> tuple[dict[str, float], dict[str, float]]:
        counts = Counter(_tokenize(query))
        query_tfidf = {
            term: self._term_frequency_weight(count) * self._idf[term]
            for term, count in counts.items()
            if term in self._idf
        }
        query_sparse = {
            term: self._term_frequency_weight(count) * self._idf[term]
            for term, count in counts.items()
            if term in self._idf
        }
        return self._unit_normalize(query_tfidf), query_sparse

    def search(
        self, query: str, top_k: int = DEFAULT_TOP_K, rrf_k: int = DEFAULT_RRF_K
    ) -> tuple[list[PolicyHit], RetrievalFeatures]:
        top_k = _validate_top_k(top_k)
        rrf_k = _validate_rrf_k(rrf_k)
        if not self._chunks:
            return _fuse_with_rrf([], [], [], top_k=top_k, rrf_k=rrf_k)

        if not isinstance(query, str) or not query.strip():
            dense_scores = [0.0] * len(self._chunks)
            sparse_scores = [0.0] * len(self._chunks)
        else:
            query_dense, query_sparse = self._query_vectors(query)
            dense_scores = [
                math.fsum(
                    query_weight * doc_vector.get(term, 0.0)
                    for term, query_weight in query_dense.items()
                )
                for doc_vector in self._dense_doc_vectors
            ]
            sparse_scores = [
                math.fsum(
                    query_weight * doc_vector.get(term, 0.0)
                    for term, query_weight in query_sparse.items()
                )
                for doc_vector in self._sparse_doc_vectors
            ]

        return _fuse_with_rrf(
            self._chunks,
            dense_scores,
            sparse_scores,
            top_k=top_k,
            rrf_k=rrf_k,
        )


# ---------------------------------------------------------------------------
# Elasticsearch Cloud Serverless skeleton adapter
# ---------------------------------------------------------------------------
class ElasticsearchHybridRetriever(PolicyRetriever):
    """Adapter for Elasticsearch BM25 + HNSW kNN + RRF.

    Connection settings can be passed explicitly or supplied through
    ``ELASTICSEARCH_ENDPOINT`` / ``ELASTICSEARCH_API_KEY`` /
    ``ELASTICSEARCH_INDEX`` (with ``ES_*`` aliases). The BGE-M3 model is loaded
    lazily so constructing import/inspection tools does not download weights.
    """

    def __init__(
        self,
        endpoint: str | None = None,
        api_key: str | None = None,
        index_name: str | None = None,
        *,
        model_name: str = DEFAULT_MODEL_NAME,
        use_fp16: bool | None = None,
        max_length: int = DEFAULT_MAX_LENGTH,
        batch_size: int = DEFAULT_BATCH_SIZE,
        dense_dim: int = ELASTICSEARCH_DEFAULT_DENSE_DIM,
        timeout: float = 30.0,
        model: Any | None = None,
        create_index: bool = True,
    ) -> None:
        resolved_endpoint = (
            endpoint
            or os.getenv("ELASTICSEARCH_ENDPOINT")
            or os.getenv("ELASTICSEARCH_URL")
            or os.getenv("ES_ENDPOINT")
            or os.getenv("ES_URL")
            or ""
        )
        resolved_api_key = (
            api_key
            or os.getenv("ELASTICSEARCH_API_KEY")
            or os.getenv("ES_API_KEY")
        )
        resolved_index = (
            index_name
            or os.getenv("ELASTICSEARCH_INDEX")
            or os.getenv("ES_INDEX")
            or ELASTICSEARCH_DEFAULT_INDEX
        )

        self.endpoint = resolved_endpoint.strip().rstrip("/")
        self.api_key = resolved_api_key.strip() if resolved_api_key else None
        self.index_name = resolved_index.strip()
        if not self.index_name:
            raise ValueError("index_name must not be empty.")

        self.model_name = model_name
        self.use_fp16 = bool(config.USE_FP16 if use_fp16 is None else use_fp16)
        self.max_length = _validate_max_length(max_length)
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        if isinstance(dense_dim, bool) or not isinstance(dense_dim, int) or dense_dim <= 0:
            raise ValueError("dense_dim must be a positive integer.")
        self.batch_size = batch_size
        self.dense_dim = dense_dim
        self.timeout = float(timeout)
        self.create_index = bool(create_index)

        self._model = model
        self._chunks: list[DocChunk] = []

    @property
    def model(self) -> Any:
        if self._model is None:
            self._model = _load_bge_m3_model(self.model_name, self.use_fp16)
        return self._model

    @staticmethod
    def build_index_mapping(
        dense_dim: int = ELASTICSEARCH_DEFAULT_DENSE_DIM,
    ) -> dict[str, Any]:
        """Return the Elasticsearch index body with HNSW cosine mapping."""

        if isinstance(dense_dim, bool) or not isinstance(dense_dim, int) or dense_dim <= 0:
            raise ValueError("dense_dim must be a positive integer.")
        return {
            "mappings": {
                "properties": {
                    "chunk_id": {"type": "keyword"},
                    "page_no": {"type": "integer"},
                    "text": {"type": "text"},
                    "sha256": {"type": "keyword"},
                    "dense_vector": {
                        "type": "dense_vector",
                        "dims": dense_dim,
                        "index": True,
                        "similarity": ELASTICSEARCH_DENSE_SIMILARITY,
                        "index_options": {
                            "type": "hnsw",
                            "m": ELASTICSEARCH_HNSW_M,
                            "ef_construction": ELASTICSEARCH_HNSW_EF_CONSTRUCTION,
                        },
                    },
                }
            }
        }

    @staticmethod
    def build_bm25_query(query: str) -> dict[str, Any]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        return {"match": {"text": {"query": query}}}

    @staticmethod
    def build_knn_query(
        query_vector: Sequence[float],
        *,
        top_k: int = DEFAULT_TOP_K,
        num_candidates: int | None = None,
    ) -> dict[str, Any]:
        top_k = _validate_top_k(top_k)
        if not query_vector:
            raise ValueError("query_vector must not be empty.")
        vector = [_finite_float(value, label="query vector element") for value in query_vector]
        candidates = (
            max(ELASTICSEARCH_DEFAULT_NUM_CANDIDATES, top_k * 10)
            if num_candidates is None
            else int(num_candidates)
        )
        if candidates < top_k:
            candidates = top_k
        return {
            "field": "dense_vector",
            "query_vector": vector,
            "k": top_k,
            "num_candidates": candidates,
        }

    @classmethod
    def build_query(
        cls,
        query: str,
        query_vector: Sequence[float],
        *,
        top_k: int = DEFAULT_TOP_K,
        rrf_k: int = DEFAULT_RRF_K,
        num_candidates: int | None = None,
    ) -> dict[str, Any]:
        """Build an Elasticsearch RRF retriever query (BM25 + kNN HNSW)."""

        top_k = _validate_top_k(top_k)
        rrf_k = _validate_rrf_k(rrf_k)
        candidates = (
            max(ELASTICSEARCH_DEFAULT_NUM_CANDIDATES, top_k * 10)
            if num_candidates is None
            else int(num_candidates)
        )
        rank_window_size = max(50, min(candidates, max(50, top_k * 10)))
        body = {
            "size": top_k,
            "_source": ["chunk_id", "page_no", "text", "sha256"],
            "retriever": {
                "rrf": {
                    "retrievers": [
                        {"standard": {"query": cls.build_bm25_query(query)}},
                        {
                            "knn": cls.build_knn_query(
                                query_vector,
                                top_k=top_k,
                                num_candidates=candidates,
                            )
                        },
                    ],
                    "rank_window_size": rank_window_size,
                    "rank_constant": rrf_k,
                }
            },
        }
        return body

    def _require_endpoint(self) -> None:
        if not self.endpoint:
            raise RetrievalError(
                "Elasticsearch endpoint is not configured; pass endpoint or set "
                "ELASTICSEARCH_ENDPOINT."
            )

    def _request(
        self,
        method: str,
        path: str,
        *,
        body: Any | None = None,
        ndjson: bool = False,
    ) -> dict[str, Any]:
        self._require_endpoint()
        url = f"{self.endpoint}/{path.lstrip('/')}"
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"ApiKey {self.api_key}"

        data: bytes | None
        if body is None:
            data = None
        elif ndjson:
            headers["Content-Type"] = "application/x-ndjson"
            text = body if isinstance(body, str) else "\n".join(
                json.dumps(item, separators=(",", ":")) for item in body
            )
            if not text.endswith("\n"):
                text += "\n"
            data = text.encode("utf-8")
        else:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode("utf-8")

        request = urllib.request.Request(
            url, data=data, headers=headers, method=method.upper()
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RetrievalError(
                f"Elasticsearch {method.upper()} {url} failed with HTTP "
                f"{exc.code}: {detail}"
            ) from exc
        except Exception as exc:
            raise RetrievalError(
                f"Elasticsearch {method.upper()} {url} failed: {exc}"
            ) from exc

        if not raw:
            return {}
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise RetrievalError("Elasticsearch returned invalid JSON.") from exc
        if isinstance(parsed, dict):
            return parsed
        return {"response": parsed}

    def _ensure_index(self) -> None:
        if not self.create_index:
            return
        try:
            self._request(
                "PUT",
                f"/{self.index_name}",
                body=self.build_index_mapping(self.dense_dim),
            )
        except RetrievalError as exc:
            message = str(exc).lower()
            if "resource_already_exists_exception" not in message:
                raise

    def index(self, chunks: Sequence[DocChunk]) -> None:
        chunk_list = list(chunks)
        self._chunks = chunk_list
        if not chunk_list:
            return

        self._require_endpoint()
        vectors = _encode_dense_only(
            self.model,
            [chunk.text for chunk in chunk_list],
            max_length=self.max_length,
            batch_size=self.batch_size,
        )
        self._ensure_index()

        actions: list[dict[str, Any]] = []
        for chunk, vector in zip(chunk_list, vectors):
            actions.append(
                {"index": {"_index": self.index_name, "_id": chunk.chunk_id}}
            )
            actions.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "page_no": chunk.page_no,
                    "text": chunk.text,
                    "sha256": chunk.sha256,
                    "dense_vector": list(vector),
                }
            )

        response = self._request(
            "POST",
            f"/{self.index_name}/_bulk?refresh=true",
            body=actions,
            ndjson=True,
        )
        if response.get("errors"):
            raise RetrievalError(
                f"Elasticsearch bulk indexing reported errors: {response.get('items')}"
            )

    @staticmethod
    def _hit_from_es(raw_hit: Mapping[str, Any]) -> PolicyHit:
        source = raw_hit.get("_source") or {}
        chunk_id = str(source.get("chunk_id", raw_hit.get("_id", "")))
        rrf_score = _finite_float(raw_hit.get("_score") or 0.0, label="rrf_score")
        dense_score = _finite_float(
            raw_hit.get("_dense_score", source.get("dense_score", 0.0)),
            label="dense_score",
        )
        sparse_score = _finite_float(
            raw_hit.get("_sparse_score", source.get("sparse_score", 0.0)),
            label="sparse_score",
        )
        return PolicyHit(
            chunk_id=chunk_id,
            page_no=int(source.get("page_no", 0)),
            text=str(source.get("text", "")),
            dense_score=dense_score,
            sparse_score=sparse_score,
            rrf_score=rrf_score,
        )

    def search(
        self, query: str, top_k: int = DEFAULT_TOP_K, rrf_k: int = DEFAULT_RRF_K
    ) -> tuple[list[PolicyHit], RetrievalFeatures]:
        top_k = _validate_top_k(top_k)
        rrf_k = _validate_rrf_k(rrf_k)
        if not isinstance(query, str) or not query.strip():
            return _fuse_with_rrf([], [], [], top_k=top_k, rrf_k=rrf_k)

        self._require_endpoint()
        query_vector = _encode_dense_only(
            self.model,
            [query],
            max_length=self.max_length,
            batch_size=self.batch_size,
        )[0]
        body = self.build_query(
            query,
            query_vector,
            top_k=top_k,
            rrf_k=rrf_k,
        )
        response = self._request(
            "POST", f"/{self.index_name}/_search", body=body
        )
        hits_block = response.get("hits") or {}
        raw_hits = hits_block.get("hits") or []
        if not isinstance(raw_hits, list):
            raise RetrievalError("Elasticsearch response 'hits.hits' is not a list.")

        hits = [self._hit_from_es(raw_hit) for raw_hit in raw_hits]
        top_dense = max((hit.dense_score for hit in hits), default=0.0)
        top_sparse = max((hit.sparse_score for hit in hits), default=0.0)
        margin = (
            hits[0].rrf_score - hits[1].rrf_score if len(hits) >= 2 else 0.0
        )
        features = RetrievalFeatures(
            policy_top_dense_score=top_dense,
            policy_top_sparse_score=top_sparse,
            policy_top1_rrf_margin=max(0.0, margin),
        )
        return hits, features


# ---------------------------------------------------------------------------
# Retrieval evaluation
# ---------------------------------------------------------------------------
def _normalize_evaluation_inputs(
    queries_with_gold_ids: (
        Mapping[str, Iterable[str]] | Sequence[tuple[str, Iterable[str]]]
    ),
) -> list[tuple[str, list[str]]]:
    if isinstance(queries_with_gold_ids, Mapping):
        raw_items = list(queries_with_gold_ids.items())
    else:
        raw_items = []
        for entry in queries_with_gold_ids:
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                raise ValueError(
                    "queries_with_gold_ids must be a mapping or sequence of "
                    "(query, gold_ids) pairs."
                )
            raw_items.append((entry[0], entry[1]))

    normalized: list[tuple[str, list[str]]] = []
    for query, raw_gold in raw_items:
        if not isinstance(query, str):
            raise ValueError("Evaluation query must be a string.")
        if isinstance(raw_gold, str):
            gold_ids = [raw_gold]
        else:
            gold_ids = list(raw_gold)
        normalized.append((query, gold_ids))
    return normalized


def evaluate_retrieval(
    retriever: PolicyRetriever,
    queries_with_gold_ids: (
        Mapping[str, Iterable[str]] | Sequence[tuple[str, Iterable[str]]]
    ),
    k: int = 5,
) -> dict[str, float]:
    """Compute macro Recall@k, MRR, and NDCG@k over labelled queries.

    ``queries_with_gold_ids`` may be a ``{query: [gold_chunk_id, ...]}`` mapping
    or a sequence of ``(query, gold_chunk_ids)`` pairs. Queries with no gold IDs
    are skipped.
    """

    _validate_top_k(k)
    items = _normalize_evaluation_inputs(queries_with_gold_ids)
    recall_sum = 0.0
    rr_sum = 0.0
    ndcg_sum = 0.0
    evaluated = 0

    for query, gold_ids in items:
        gold_set = set(gold_ids)
        if not gold_set:
            continue
        hits, _ = retriever.search(query, top_k=k)
        ranked_ids = [hit.chunk_id for hit in hits[:k]]

        retrieved_relevant = len(gold_set.intersection(ranked_ids))
        recall = retrieved_relevant / len(gold_set)

        reciprocal_rank = 0.0
        for rank, chunk_id in enumerate(ranked_ids, start=1):
            if chunk_id in gold_set:
                reciprocal_rank = 1.0 / rank
                break

        dcg = math.fsum(
            1.0 / math.log2(rank + 1)
            for rank, chunk_id in enumerate(ranked_ids, start=1)
            if chunk_id in gold_set
        )
        ideal_count = min(k, len(gold_set))
        idcg = math.fsum(
            1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1)
        )
        ndcg = dcg / idcg if idcg > 0.0 else 0.0

        recall_sum += recall
        rr_sum += reciprocal_rank
        ndcg_sum += ndcg
        evaluated += 1

    if evaluated == 0:
        return {"recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}
    return {
        "recall_at_k": recall_sum / evaluated,
        "mrr": rr_sum / evaluated,
        "ndcg_at_k": ndcg_sum / evaluated,
    }


# ---------------------------------------------------------------------------
# Cross-encoder reranker for policy exclusions / sub-limits / waiting periods
# ---------------------------------------------------------------------------
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_RERANK_CANDIDATE_K = 20
_EXCLUSION_KEYWORDS = (
    "exclusion",
    "excluded",
    "sub-limit",
    "sublimit",
    "waiting period",
    "not covered",
    "co-pay",
    "copay",
    "deductible",
    "pre-existing",
)


def _load_cross_encoder(model_name: str = DEFAULT_RERANKER_MODEL) -> Any:
    try:
        from sentence_transformers import CrossEncoder  # type: ignore[import-not-found]
    except Exception as exc:
        raise RetrievalError(
            "Cross-encoder reranking requires 'sentence-transformers' (see requirements-prod.txt)."
        ) from exc
    return CrossEncoder(model_name)


def rerank_policy_hits(
    query: str,
    hits: Sequence[PolicyHit],
    *,
    top_n: int = DEFAULT_TOP_K,
    candidate_k: int = DEFAULT_RERANK_CANDIDATE_K,
    model_name: str = DEFAULT_RERANKER_MODEL,
    reranker: Any | None = None,
    use_neural: bool | None = None,
) -> list[PolicyHit]:
    """Rerank top-20 policy hits prioritizing exclusions, sub-limits & waiting periods.

    When ``use_neural=True`` (or ``MEDICLAIM_ENABLE_NEURAL_RETRIEVAL=true``) and
    no ``reranker`` is injected, loads a CrossEncoder and fails loudly if
    unavailable. Otherwise applies a deterministic lexical exclusion-clause boost
    so CPU demo mode stays dependency-free.
    """

    candidates = list(hits)[: max(1, int(candidate_k))]
    if not candidates:
        return []

    if use_neural is None:
        use_neural = os.getenv("MEDICLAIM_ENABLE_NEURAL_RETRIEVAL", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }

    if reranker is not None or use_neural:
        active = reranker if reranker is not None else _load_cross_encoder(model_name)
        pairs = [(query, hit.text) for hit in candidates]
        scores = active.predict(pairs)
        ranked = sorted(
            zip(candidates, scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )
        return [hit for hit, _ in ranked[: max(1, int(top_n))]]

    # Lightweight CPU fallback: boost exclusion / sub-limit / waiting-period clauses
    def _lexical_priority(hit: PolicyHit) -> float:
        text_lower = hit.text.lower()
        keyword_hits = sum(1 for kw in _EXCLUSION_KEYWORDS if kw in text_lower)
        return float(hit.rrf_score) + 0.05 * keyword_hits

    ranked_hits = sorted(candidates, key=_lexical_priority, reverse=True)
    return ranked_hits[: max(1, int(top_n))]


__all__ = [
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_MAX_LENGTH",
    "DEFAULT_MODEL_NAME",
    "DEFAULT_RERANKER_MODEL",
    "DEFAULT_RERANK_CANDIDATE_K",
    "DEFAULT_RRF_K",
    "DEFAULT_TOP_K",
    "ELASTICSEARCH_DEFAULT_DENSE_DIM",
    "ELASTICSEARCH_DEFAULT_INDEX",
    "ELASTICSEARCH_DENSE_SIMILARITY",
    "ELASTICSEARCH_HNSW_EF_CONSTRUCTION",
    "ELASTICSEARCH_HNSW_M",
    "MAX_SUPPORTED_LENGTH",
    "ElasticsearchHybridRetriever",
    "LocalHybridPolicyRetriever",
    "LocalLexicalFallbackRetriever",
    "PolicyRetriever",
    "RetrievalError",
    "evaluate_retrieval",
    "reciprocal_rank_fusion",
    "rerank_policy_hits",
]
