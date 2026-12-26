"""Stage 2 verification tests for hybrid retrieval, RRF, and IR evaluation."""

from __future__ import annotations

import hashlib
import math
import sys
import types
from typing import Any

import pytest

import mediclaim_ml.embeddings as embeddings
from mediclaim_ml.schemas import DocChunk, PolicyHit, RetrievalFeatures

POLICY_FIXTURE = [
    (
        "WAIT-001",
        1,
        "Section 3.1 Waiting Period\n"
        "A 30-day waiting period applies from policy inception for "
        "non-emergency hospitalization.",
    ),
    (
        "ROOM-001",
        2,
        "Section 4.2 Room Rent Cap\n"
        "Room rent is capped at 1% of the sum insured per day; proportionate "
        "deductions apply on excess room rent.",
    ),
    (
        "CARDIAC-001",
        3,
        "Section 5.3 Cardiac Exclusion\n"
        "Pre-existing cardiac conditions and cardiac surgery are excluded "
        "during the first 24 months.",
    ),
    (
        "CATARACT-001",
        4,
        "Section 6.1 Cataract Sub-limit\n"
        "Cataract surgery is subject to a sub-limit of INR 50,000 or "
        "USD 1,000 per eye.",
    ),
    (
        "PREHOSP-001",
        5,
        "Section 7.4 Pre-hospitalization\n"
        "Pre-hospitalization medical expenses are covered up to 30 days "
        "before admission.",
    ),
    (
        "DAYCARE-001",
        6,
        "Section 8.2 Day-care Procedure\n"
        "Day-care procedures not requiring 24-hour hospitalization are "
        "covered under the policy.",
    ),
]

GOLD_QUERIES = [
    ("30 day waiting period non-emergency", "WAIT-001"),
    ("room rent cap 1% sum insured proportionate deduction", "ROOM-001"),
    ("pre-existing cardiac surgery excluded 24 months", "CARDIAC-001"),
    ("cataract surgery sub-limit INR 50,000 per eye", "CATARACT-001"),
    ("pre-hospitalization expenses before admission", "PREHOSP-001"),
    ("day-care procedure 24-hour hospitalization", "DAYCARE-001"),
]


def _make_chunk(chunk_id: str, page_no: int, text: str, start: int) -> DocChunk:
    return DocChunk(
        chunk_id=chunk_id,
        page_no=page_no,
        text=text,
        char_start=start,
        char_end=start + len(text),
        bbox={"x0": 0.0, "top": 0.0, "x1": 612.0, "bottom": 792.0},
        sha256=hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
    )


def _policy_chunks() -> list[DocChunk]:
    chunks: list[DocChunk] = []
    cursor = 0
    for chunk_id, page_no, text in POLICY_FIXTURE:
        chunks.append(_make_chunk(chunk_id, page_no, text, cursor))
        cursor += len(text) + 2
    return chunks


class FakeBGEM3Model:
    """Deterministic model double exposing the BGEM3FlagModel methods we use."""

    def __init__(
        self,
        dense_by_text: dict[str, list[float]],
        lexical_by_text: dict[str, dict[str, float]],
    ) -> None:
        self.dense_by_text = dense_by_text
        self.lexical_by_text = lexical_by_text
        self.encode_calls: list[tuple[list[str], dict[str, Any]]] = []
        self.sparse_calls: list[tuple[dict[str, float], dict[str, float]]] = []

    def encode(self, texts, **kwargs):
        text_list = list(texts)
        self.encode_calls.append((text_list, dict(kwargs)))
        return {
            "dense_vecs": [list(self.dense_by_text[text]) for text in text_list],
            "lexical_weights": [
                dict(self.lexical_by_text[text]) for text in text_list
            ],
        }

    def compute_lexical_matching_score(self, query_weights, document_weights):
        self.sparse_calls.append((dict(query_weights), dict(document_weights)))
        return sum(
            weight * document_weights.get(token, 0.0)
            for token, weight in query_weights.items()
            if token in document_weights
        )


class StubRetriever(embeddings.PolicyRetriever):
    def __init__(self, ranked_by_query: dict[str, list[str]]) -> None:
        self.ranked_by_query = ranked_by_query
        self.calls: list[tuple[str, int, int]] = []

    def index(self, chunks) -> None:
        return None

    def search(
        self, query: str, top_k: int = 5, rrf_k: int = 60
    ) -> tuple[list[PolicyHit], RetrievalFeatures]:
        self.calls.append((query, top_k, rrf_k))
        ranked_ids = self.ranked_by_query[query][:top_k]
        hits = [
            PolicyHit(
                chunk_id=chunk_id,
                page_no=1,
                text=chunk_id,
                dense_score=1.0 / rank,
                sparse_score=1.0 / rank,
                rrf_score=1.0 / (rrf_k + rank),
            )
            for rank, chunk_id in enumerate(ranked_ids, start=1)
        ]
        margin = (
            hits[0].rrf_score - hits[1].rrf_score if len(hits) >= 2 else 0.0
        )
        features = RetrievalFeatures(
            policy_top_dense_score=hits[0].dense_score if hits else 0.0,
            policy_top_sparse_score=hits[0].sparse_score if hits else 0.0,
            policy_top1_rrf_margin=margin,
        )
        return hits, features


def test_policy_retriever_interface_is_abstract_and_swappable():
    with pytest.raises(TypeError):
        embeddings.PolicyRetriever()  # type: ignore[abstract]

    assert issubclass(
        embeddings.LocalHybridPolicyRetriever, embeddings.PolicyRetriever
    )
    assert issubclass(
        embeddings.LocalLexicalFallbackRetriever, embeddings.PolicyRetriever
    )
    assert issubclass(
        embeddings.ElasticsearchHybridRetriever, embeddings.PolicyRetriever
    )


def test_rrf_score_calculation_and_features_on_hybrid_retriever():
    chunks = [
        _make_chunk("D1", 1, "D1", 0),
        _make_chunk("D2", 2, "D2", 10),
        _make_chunk("D3", 3, "D3", 20),
    ]
    fake_model = FakeBGEM3Model(
        dense_by_text={
            "D1": [2.0, 0.0],
            "D2": [0.0, 3.0],
            "D3": [0.6, 0.8],
            "Q": [5.0, 0.0],
        },
        lexical_by_text={
            "D1": {"a": 1.0},
            "D2": {"b": 2.0},
            "D3": {"a": 0.2, "b": 0.2},
            "Q": {"a": 1.0, "b": 1.0},
        },
    )
    retriever = embeddings.LocalHybridPolicyRetriever(model=fake_model)
    retriever.index(chunks)

    hits, features = retriever.search("Q", top_k=3, rrf_k=60)

    # Dense scores: D1=1.0, D3=0.6, D2=0.0 -> ranks 1, 2, 3.
    # Sparse scores: D2=2.0, D1=1.0, D3=0.4 -> ranks 1, 2, 3.
    expected_rrf = {
        "D1": 1.0 / 61 + 1.0 / 62,
        "D2": 1.0 / 63 + 1.0 / 61,
        "D3": 1.0 / 62 + 1.0 / 63,
    }
    assert [hit.chunk_id for hit in hits] == ["D1", "D2", "D3"]

    assert hits[0].dense_score == pytest.approx(1.0)
    assert hits[0].sparse_score == pytest.approx(1.0)
    assert hits[0].rrf_score == pytest.approx(expected_rrf["D1"])

    assert hits[1].dense_score == pytest.approx(0.0)
    assert hits[1].sparse_score == pytest.approx(2.0)
    assert hits[1].rrf_score == pytest.approx(expected_rrf["D2"])

    assert hits[2].dense_score == pytest.approx(0.6, rel=1e-5)
    assert hits[2].sparse_score == pytest.approx(0.4)
    assert hits[2].rrf_score == pytest.approx(expected_rrf["D3"])

    assert features.policy_top_dense_score == pytest.approx(1.0)
    assert features.policy_top_sparse_score == pytest.approx(2.0)
    assert features.policy_top1_rrf_margin == pytest.approx(
        expected_rrf["D1"] - expected_rrf["D2"]
    )

    # The model was asked to return both dense and learned-sparse encodings.
    encode_kwargs = fake_model.encode_calls[0][1]
    assert encode_kwargs["return_dense"] is True
    assert encode_kwargs["return_sparse"] is True
    assert encode_kwargs["return_colbert_vecs"] is False
    assert encode_kwargs["max_length"] == 512
    assert len(fake_model.sparse_calls) == 3

    # Margin is still top1-top2 over all indexed chunks even when top_k=1.
    one_hit, one_hit_features = retriever.search("Q", top_k=1, rrf_k=60)
    assert [hit.chunk_id for hit in one_hit] == ["D1"]
    assert one_hit_features.policy_top1_rrf_margin == pytest.approx(
        expected_rrf["D1"] - expected_rrf["D2"]
    )
    assert one_hit_features.policy_top_sparse_score == pytest.approx(2.0)


def test_reciprocal_rank_fusion_helper_matches_formula():
    fused = embeddings.reciprocal_rank_fusion(
        [[0, 1, 2], [1, 0, 2]], rrf_k=60
    )
    assert fused[0] == pytest.approx(1.0 / 61 + 1.0 / 62)
    assert fused[1] == pytest.approx(1.0 / 62 + 1.0 / 61)
    assert fused[2] == pytest.approx(1.0 / 63 + 1.0 / 63)


def test_features_margin_is_zero_for_fewer_than_two_chunks():
    fallback = embeddings.LocalLexicalFallbackRetriever()
    empty_hits, empty_features = fallback.search("waiting period")
    assert empty_hits == []
    assert empty_features.policy_top_dense_score == 0.0
    assert empty_features.policy_top_sparse_score == 0.0
    assert empty_features.policy_top1_rrf_margin == 0.0

    fallback.index([_policy_chunks()[0]])
    hits, features = fallback.search("waiting period")
    assert len(hits) == 1
    assert features.policy_top1_rrf_margin == 0.0


def test_local_hybrid_passes_config_fp16_and_supports_long_clauses(monkeypatch):
    captured: dict[str, Any] = {}

    class FakeFlagEmbeddingModel:
        def __init__(self, model_name, use_fp16=False):
            captured["model_name"] = model_name
            captured["use_fp16"] = use_fp16

        def encode(self, texts, **kwargs):
            captured["encode_kwargs"] = dict(kwargs)
            return {
                "dense_vecs": [[1.0, 0.0] for _ in texts],
                "lexical_weights": [{"a": 1.0} for _ in texts],
            }

        def compute_lexical_matching_score(self, query_weights, document_weights):
            return 1.0

    fake_module = types.ModuleType("FlagEmbedding")
    fake_module.BGEM3FlagModel = FakeFlagEmbeddingModel
    monkeypatch.setitem(sys.modules, "FlagEmbedding", fake_module)
    monkeypatch.setattr(embeddings.config, "USE_FP16", True)

    retriever = embeddings.LocalHybridPolicyRetriever(
        max_length=8192, batch_size=4
    )
    retriever.index([_policy_chunks()[0]])
    hits, _ = retriever.search("waiting period")

    assert captured["model_name"] == "BAAI/bge-m3"
    assert captured["use_fp16"] is True
    assert captured["encode_kwargs"]["max_length"] == 8192
    assert captured["encode_kwargs"]["batch_size"] == 4
    assert captured["encode_kwargs"]["return_dense"] is True
    assert captured["encode_kwargs"]["return_sparse"] is True
    assert captured["encode_kwargs"]["return_colbert_vecs"] is False
    assert len(hits) == 1

    for invalid_length in (0, -1, 8193, True):
        with pytest.raises(ValueError):
            embeddings.LocalHybridPolicyRetriever(max_length=invalid_length)


def test_local_lexical_fallback_rrf_and_six_clause_policy_fixture():
    chunks = _policy_chunks()
    retriever = embeddings.LocalLexicalFallbackRetriever()
    retriever.index(chunks)
    id_to_position = {chunk.chunk_id: idx for idx, chunk in enumerate(chunks)}

    for query, gold_id in GOLD_QUERIES:
        hits, features = retriever.search(query, top_k=3, rrf_k=60)
        assert hits[0].chunk_id == gold_id, f"query={query!r}"
        assert all(isinstance(hit, PolicyHit) for hit in hits)
        assert features.policy_top_dense_score >= hits[0].dense_score
        assert features.policy_top_sparse_score >= hits[0].sparse_score

    # Retrieve all six clauses and verify each RRF score from the two rankings.
    query = "room rent cap 1% sum insured proportionate deduction"
    all_hits, features = retriever.search(query, top_k=6, rrf_k=60)
    assert len(all_hits) == 6

    dense_order = sorted(
        all_hits,
        key=lambda hit: (
            -hit.dense_score,
            id_to_position[hit.chunk_id],
        ),
    )
    sparse_order = sorted(
        all_hits,
        key=lambda hit: (
            -hit.sparse_score,
            id_to_position[hit.chunk_id],
        ),
    )
    dense_rank = {hit.chunk_id: rank for rank, hit in enumerate(dense_order, 1)}
    sparse_rank = {hit.chunk_id: rank for rank, hit in enumerate(sparse_order, 1)}

    for hit in all_hits:
        expected_rrf = 1.0 / (60 + dense_rank[hit.chunk_id]) + 1.0 / (
            60 + sparse_rank[hit.chunk_id]
        )
        assert hit.rrf_score == pytest.approx(expected_rrf)

    assert [hit.rrf_score for hit in all_hits] == sorted(
        (hit.rrf_score for hit in all_hits), reverse=True
    )
    assert features.policy_top_dense_score == pytest.approx(
        max(hit.dense_score for hit in all_hits)
    )
    assert features.policy_top_sparse_score == pytest.approx(
        max(hit.sparse_score for hit in all_hits)
    )
    assert features.policy_top1_rrf_margin == pytest.approx(
        all_hits[0].rrf_score - all_hits[1].rrf_score
    )


def test_evaluate_retrieval_recall_mrr_ndcg_math():
    retriever = StubRetriever(
        {
            "q1": ["A", "X", "Y"],
            "q2": ["X", "B", "C"],
        }
    )
    metrics = embeddings.evaluate_retrieval(
        retriever,
        {"q1": ["A"], "q2": ["B", "D"]},
        k=3,
    )

    q1_recall = 1.0
    q1_rr = 1.0
    q1_ndcg = 1.0

    q2_recall = 0.5
    q2_rr = 0.5
    q2_dcg = 1.0 / math.log2(3)  # B at rank 2
    q2_idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)  # two gold clauses
    q2_ndcg = q2_dcg / q2_idcg

    assert metrics["recall_at_k"] == pytest.approx((q1_recall + q2_recall) / 2)
    assert metrics["mrr"] == pytest.approx((q1_rr + q2_rr) / 2)
    assert metrics["ndcg_at_k"] == pytest.approx((q1_ndcg + q2_ndcg) / 2)
    assert retriever.calls == [("q1", 3, 60), ("q2", 3, 60)]

    from_pairs = embeddings.evaluate_retrieval(
        retriever,
        [("q1", ["A"]), ("q2", ["B", "D"])],
        k=3,
    )
    assert from_pairs == pytest.approx(metrics)

    with pytest.raises(ValueError):
        embeddings.evaluate_retrieval(retriever, {"q1": ["A"]}, k=0)


def test_evaluate_retrieval_on_policy_fixture():
    retriever = embeddings.LocalLexicalFallbackRetriever()
    retriever.index(_policy_chunks())
    gold = {query: [gold_id] for query, gold_id in GOLD_QUERIES}

    metrics = embeddings.evaluate_retrieval(retriever, gold, k=3)

    assert metrics["recall_at_k"] == pytest.approx(1.0)
    assert metrics["mrr"] == pytest.approx(1.0)
    assert metrics["ndcg_at_k"] == pytest.approx(1.0)


def test_elasticsearch_adapter_builds_hnsw_mapping_and_rrf_query():
    retriever = embeddings.ElasticsearchHybridRetriever(
        endpoint="https://cluster.example.es.cloud:443/",
        api_key="api-key-value",
        index_name="policy_chunks",
    )
    assert retriever.endpoint == "https://cluster.example.es.cloud:443"
    assert retriever.api_key == "api-key-value"
    assert retriever.index_name == "policy_chunks"

    mapping = retriever.build_index_mapping()
    dense = mapping["mappings"]["properties"]["dense_vector"]
    assert dense["type"] == "dense_vector"
    assert dense["dims"] == 1024
    assert dense["similarity"] == "cosine"
    assert dense["index_options"]["type"] == "hnsw"
    assert dense["index_options"]["m"] == 16
    assert dense["index_options"]["ef_construction"] == 256

    body = retriever.build_query(
        "room rent cap", [0.1, 0.2, 0.3], top_k=5, rrf_k=60
    )
    assert body["size"] == 5
    assert body["_source"] == ["chunk_id", "page_no", "text", "sha256"]

    rrf = body["retriever"]["rrf"]
    assert rrf["rank_constant"] == 60
    assert rrf["rank_window_size"] >= 50
    retrievers = rrf["retrievers"]
    assert retrievers[0]["standard"]["query"] == {
        "match": {"text": {"query": "room rent cap"}}
    }
    knn = retrievers[1]["knn"]
    assert knn["field"] == "dense_vector"
    assert knn["query_vector"] == pytest.approx([0.1, 0.2, 0.3])
    assert knn["k"] == 5
    assert knn["num_candidates"] >= 100

    with pytest.raises(ValueError):
        retriever.build_query("", [0.1, 0.2], top_k=5)
    with pytest.raises(ValueError):
        retriever.build_query("room rent", [], top_k=5)


def test_elasticsearch_adapter_indexes_chunks_with_hnsw_mapping_and_bulk(monkeypatch):
    class FakeDenseModel:
        def encode(self, texts, **kwargs):
            return {"dense_vecs": [[3.0, 4.0] for _ in texts]}

    retriever = embeddings.ElasticsearchHybridRetriever(
        endpoint="https://cluster.example.es.cloud",
        api_key="secret",
        index_name="policy_chunks",
        model=FakeDenseModel(),
    )
    calls: list[tuple[str, str, Any, bool]] = []

    def fake_request(method, path, *, body=None, ndjson=False):
        calls.append((method, path, body, ndjson))
        if method == "POST":
            return {"errors": False, "items": []}
        return {"acknowledged": True}

    monkeypatch.setattr(retriever, "_request", fake_request)
    chunks = _policy_chunks()[:2]
    retriever.index(chunks)

    assert len(calls) == 2
    put_method, put_path, put_body, _ = calls[0]
    assert (put_method, put_path) == ("PUT", "/policy_chunks")
    assert put_body["mappings"]["properties"]["dense_vector"]["similarity"] == "cosine"

    bulk_method, bulk_path, bulk_body, bulk_ndjson = calls[1]
    assert bulk_method == "POST"
    assert bulk_path == "/policy_chunks/_bulk?refresh=true"
    assert bulk_ndjson is True
    assert bulk_body[0] == {
        "index": {"_index": "policy_chunks", "_id": chunks[0].chunk_id}
    }
    assert bulk_body[1]["chunk_id"] == chunks[0].chunk_id
    assert bulk_body[1]["dense_vector"] == pytest.approx([0.6, 0.8])
    assert len(bulk_body) == 4


def test_elasticsearch_adapter_reads_env_and_parses_search_response(monkeypatch):
    monkeypatch.setenv("ELASTICSEARCH_ENDPOINT", "https://env.es.cloud/")
    monkeypatch.setenv("ELASTICSEARCH_API_KEY", "env-secret")
    monkeypatch.setenv("ELASTICSEARCH_INDEX", "env_policies")

    class FakeDenseModel:
        def encode(self, texts, **kwargs):
            return {"dense_vecs": [[1.0, 0.0] for _ in texts]}

    retriever = embeddings.ElasticsearchHybridRetriever(model=FakeDenseModel())
    assert retriever.endpoint == "https://env.es.cloud"
    assert retriever.api_key == "env-secret"
    assert retriever.index_name == "env_policies"

    calls: list[tuple[str, str, Any, bool]] = []

    def fake_request(method, path, *, body=None, ndjson=False):
        calls.append((method, path, body, ndjson))
        return {
            "hits": {
                "hits": [
                    {
                        "_id": "ROOM-001",
                        "_score": 0.0325,
                        "_source": {
                            "chunk_id": "ROOM-001",
                            "page_no": 2,
                            "text": "Room rent is capped at 1% of sum insured.",
                            "sha256": "a" * 16,
                        },
                    },
                    {
                        "_id": "WAIT-001",
                        "_score": 0.0319,
                        "_source": {
                            "chunk_id": "WAIT-001",
                            "page_no": 1,
                            "text": "A 30-day waiting period applies.",
                            "sha256": "b" * 16,
                        },
                    },
                ]
            }
        }

    monkeypatch.setattr(retriever, "_request", fake_request)
    hits, features = retriever.search("room rent cap", top_k=2, rrf_k=60)

    assert len(calls) == 1
    method, path, body, ndjson = calls[0]
    assert method == "POST"
    assert path == "/env_policies/_search"
    assert ndjson is False
    assert body["retriever"]["rrf"]["rank_constant"] == 60
    assert [hit.chunk_id for hit in hits] == ["ROOM-001", "WAIT-001"]
    assert hits[0].rrf_score == pytest.approx(0.0325)
    assert features.policy_top1_rrf_margin == pytest.approx(0.0325 - 0.0319)

    with pytest.raises(embeddings.RetrievalError):
        embeddings.ElasticsearchHybridRetriever(
            endpoint="", index_name="x"
        ).search("room rent")
