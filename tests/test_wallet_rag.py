import json
import socket
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from wallet_rag.api import create_app
from wallet_rag.config import Settings
from wallet_rag.corpus import Chunk, load_sources, split_sources
from wallet_rag.generation import GeneratedAnswer, Statement, validate_citations
from wallet_rag.retrieval import BM25, Hit


CORPUS = Path(__file__).resolve().parents[1] / "data" / "sources.jsonl"


@pytest.fixture(scope="module")
def corpus():
    sources = load_sources(CORPUS)
    return sources, split_sources(sources)


@pytest.fixture
def offline_client(monkeypatch):
    def block_network(*_args, **_kwargs):
        pytest.fail("The offline app should never attempt a network connection")

    monkeypatch.setattr(socket, "getaddrinfo", block_network)
    monkeypatch.setattr(socket, "create_connection", block_network)
    settings = Settings(sources_path=CORPUS, gemini_api_key="", enable_dense=False)
    with TestClient(create_app(settings)) as client:
        yield client


@pytest.fixture
def source_record():
    return {
        "source_id": "sample-support",
        "title": "Tra cứu hỗ trợ",
        "url": "https://www.momo.vn/hoi-dap/sample-support",
        "category": "support",
        "retrieved_at": "2026-12-02",
        "sections": [{"heading": "Gửi yêu cầu", "text": "Mở trung tâm trợ giúp trên ứng dụng."}],
    }


def write_sources(path, *records):
    path.write_text("\n".join(json.dumps(record, ensure_ascii=False) for record in records), encoding="utf-8")


@pytest.mark.parametrize("url", ["http://www.momo.vn/hoi-dap/sample", "https://www.momo.vn.evil.invalid/",
                                 "https://www.momo.vn@evil.invalid/", "javascript:alert(1)"])
def test_ingest_rejects_unofficial_url(tmp_path, source_record, url):
    path = tmp_path / "sources.jsonl"
    write_sources(path, {**source_record, "url": url})
    with pytest.raises(ValueError, match=r"Invalid source at .*:1"):
        load_sources(path)


@pytest.mark.parametrize("override", [
    {"url": "https://www.momo.vn/hoi-dap/different"},
    {"source_id": "different-id", "url": "https://momo.vn/hoi-dap/sample-support/?ref=sample"},
])
def test_ingest_rejects_duplicate_id_or_canonical_url(tmp_path, source_record, override):
    path = tmp_path / "sources.jsonl"
    write_sources(path, source_record, {**source_record, **override})
    with pytest.raises(ValueError, match=r"Duplicate source ID or URL at .*:2"):
        load_sources(path)


@pytest.mark.parametrize("question", [
    "Chuyển khoản nhầm tài khoản MoMo",
    "Chuyen khoan nham tai khoan MoMo",
    "ck nham tk MoMo",
])
def test_bm25_retrieves_vietnamese_variants(corpus, question):
    _, chunks = corpus
    index = BM25(chunks)
    [hit] = index.search(question, limit=1)
    assert hit.chunk.source_id == "wallet-transfer-mistake"
    coverage, matched = index.evidence(question, hit)
    assert matched >= 3
    assert 0 < coverage <= 1


def test_offline_answer_is_traceable_to_retrieved_corpus(offline_client, corpus):
    _, chunks = corpus
    response = offline_client.post("/api/ask", json={"question": "Chuyến Grab bị hủy nhưng vẫn bị giữ tiền"})
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "answered"
    assert result["generation_mode"] == "extractive"
    assert result["retrieval_mode"] == "bm25"
    [citation] = result["citations"]
    chunk = next(chunk for chunk in chunks if chunk.chunk_id == citation["chunk_id"])
    assert citation["source_id"] == chunk.source_id == "ride-payment-hold"
    assert citation["url"] == chunk.url == "https://www.momo.vn/dat-xe-cong-nghe"
    assert citation["excerpt"] == chunk.text
    assert result["answer"] == f"{chunk.text} [1]"


@pytest.mark.parametrize(("question", "reason"), [
    ("Tốc độ quay của thiên hà Andromeda?", "insufficient_evidence"),
    ("Tôi bị trừ tiền rồi, giờ sao?", "clarification"),
    ("Mã giao dịch 123456789 còn chờ xử lý không?", "outside_scope"),
    ("ZaloPay hoàn tiền cho chuyến Grab bị hủy không?", "outside_scope"),
])
def test_offline_abstains_without_supported_evidence(offline_client, question, reason):
    response = offline_client.post("/api/ask", json={"question": question})
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "abstained"
    assert result["reason"] == reason
    assert result["answer"]
    assert result["citations"] == []
    assert "123456789" not in result["answer"]


def test_health_reports_only_offline_features(offline_client, corpus):
    sources, chunks = corpus
    response = offline_client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "document_count": len(sources),
        "chunk_count": len(chunks),
        "retrieval_modes": ["bm25"],
        "default_retrieval": "bm25",
        "generation_mode": "extractive",
    }


@pytest.mark.parametrize("payload", [
    {"question": "Tôi muốn xem hóa đơn", "mode": "dense"},
    {"question": "Tôi muốn xem hóa đơn", "mode": "unknown-mode"},
    {"question": "   "},
    {"question": "Tôi muốn xem hóa đơn", "unrecognized_option": True},
])
def test_api_validates_questions_and_retrieval_modes(offline_client, payload):
    assert offline_client.post("/api/ask", json=payload).status_code == 422


def test_model_citations_must_belong_to_passages_given_to_model(corpus):
    _, chunks = corpus
    shown: Chunk = chunks[0]
    other: Chunk = next(chunk for chunk in chunks if chunk.source_id != shown.source_id)
    hits = [Hit(shown, score=1.0)]
    supported = GeneratedAnswer(status="answered", statements=[Statement(text="Có nguồn.", chunk_ids=[shown.chunk_id])])
    assert validate_citations(supported, hits) == supported
    for unprovided_id in (other.chunk_id, "invented-chunk:1:1"):
        unsupported = GeneratedAnswer(status="answered", statements=[
            Statement(text="Có một nguồn chưa được truy xuất.", chunk_ids=[shown.chunk_id, unprovided_id]),
        ])
        with pytest.raises(ValueError, match="without retrieved citations"):
            validate_citations(unsupported, hits)
