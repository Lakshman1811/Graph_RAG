import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import global_search  # noqa: E402
import local_search  # noqa: E402


def quota_body(quota_id, retry_delay=None):
    details = [{"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [{"quotaId": quota_id}]}]
    if retry_delay:
        details.append({"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay})
    return json.dumps({"error": {"code": 429, "details": details}})


def test_classify_error_daily_vs_per_minute():
    daily = local_search.classify_error(429, quota_body("EmbedContentRequestsPerDayPerUserPerProjectPerModel-FreeTier"))
    assert isinstance(daily, local_search.DailyQuotaExhausted)
    minute = local_search.classify_error(429, quota_body("EmbedContentTokensPerMinutePerProjectPerModel-FreeTier", "33s"))
    assert isinstance(minute, local_search.RateLimited) and minute.retry_after == 34.0
    assert isinstance(local_search.classify_error(503, ""), local_search.RateLimited)
    assert isinstance(local_search.classify_error(400, "bad"), RuntimeError)


def fake_chunks(n):
    return [{"chunk_id": f"chunk_{i:03d}", "text": f"text {i}"} for i in range(n)]


def fake_vector(text):
    rng = np.random.default_rng(abs(hash(text)) % (2 ** 32))
    return rng.normal(size=local_search.EMBEDDING_DIMS).tolist()


def test_build_index_resumes_across_runs_and_keys(tmp_path, monkeypatch):
    chunks = fake_chunks(10)
    calls = {"k1": 0, "k2": 0}

    def quota_after_two(texts, key, task_type, **kw):
        calls[key] += 1
        if calls[key] > 2 or key == "k2":
            raise local_search.DailyQuotaExhausted("PerDay")
        return [fake_vector(t) for t in texts]

    monkeypatch.setattr(local_search, "embed_batch", quota_after_two)
    assert not local_search.build_index(chunks, ["k1", "k2"], str(tmp_path), batch_size=2)
    parts = [p for p in os.listdir(tmp_path) if p.startswith("parts-")]
    assert len(os.listdir(tmp_path / parts[0])) == 2
    assert not (tmp_path / "chunks.index").exists()

    # Next day / new key: only the 3 missing batches are embedded, then the index is written
    embedded = []

    def ok(texts, key, task_type, **kw):
        embedded.extend(texts)
        return [fake_vector(t) for t in texts]

    monkeypatch.setattr(local_search, "embed_batch", ok)
    assert local_search.build_index(chunks, ["k3"], str(tmp_path), batch_size=2)
    assert len(embedded) == 6
    meta = json.loads((tmp_path / "chunks_meta.json").read_text())
    assert meta["chunk_ids"] == [c["chunk_id"] for c in chunks]
    assert meta["embedding_model"] == local_search.EMBEDDING_MODEL


def test_build_index_allow_partial(tmp_path, monkeypatch):
    chunks = fake_chunks(6)
    state = {"n": 0}

    def one_batch_then_quota(texts, key, task_type, **kw):
        state["n"] += 1
        if state["n"] > 1:
            raise local_search.DailyQuotaExhausted("PerDay")
        return [fake_vector(t) for t in texts]

    monkeypatch.setattr(local_search, "embed_batch", one_batch_then_quota)
    assert not local_search.build_index(chunks, ["k1"], str(tmp_path), batch_size=2, allow_partial=True)
    meta = json.loads((tmp_path / "chunks_meta.json").read_text())
    assert meta["num_chunks"] == 2


def test_rate_limit_waits_then_retries_same_batch(tmp_path, monkeypatch):
    chunks = fake_chunks(2)
    state = {"n": 0}

    def limited_once(texts, key, task_type, **kw):
        state["n"] += 1
        if state["n"] == 1:
            raise local_search.RateLimited("PerMinute", 0.0)
        return [fake_vector(t) for t in texts]

    monkeypatch.setattr(local_search, "embed_batch", limited_once)
    assert local_search.build_index(chunks, ["k1"], str(tmp_path), batch_size=2)
    assert state["n"] == 2


def test_pack_batches_respects_budget_and_covers_all():
    reports = [
        {"community_id": f"c1_{i}", "title": "T" * 10, "summary": "S" * 400, "size": 100 - i}
        for i in range(20)
    ]
    batches = global_search.pack_batches(reports, max_chars=1500)
    assert sorted(r["community_id"] for b in batches for r in b) == sorted(r["community_id"] for r in reports)
    assert all(sum(len(r["title"]) + len(r["summary"]) + 40 for r in b) <= 1500 for b in batches)
    # Largest communities first
    assert batches[0][0]["community_id"] == "c1_0"


def test_global_search_map_reduce(tmp_path, monkeypatch):
    summaries = {"C1": [
        {"community_id": f"c1_{i}", "title": f"Topic {i}", "summary": "About bees." * 50, "size": 10, "entities": []}
        for i in range(6)
    ]}
    path = tmp_path / "summaries.json"
    path.write_text(json.dumps(summaries))
    prompts = []

    def fake_generator(backend, key, model, base_url, schema):
        def generate(prompt):
            prompts.append(prompt)
            if "KEY POINTS" in prompt:
                assert "(score 90)" in prompt and "(score 0)" not in prompt
                return json.dumps({"answer": "Final [c1_0]"})
            return json.dumps({"points": [
                {"description": "Useful point [c1_0]", "score": 90},
                {"description": "Irrelevant", "score": 0},
            ]})
        return generate

    monkeypatch.setattr(global_search, "make_generator", fake_generator)
    searcher = global_search.GlobalSearch(["k1", "k2"], summaries_path=str(path), delay_per_key=0)
    result = searcher.search("What about bees?", level="C1", batch_chars=1500)
    assert result["answer"] == "Final [c1_0]"
    assert result["map_batches"] > 1
    assert result["llm_calls"] == result["map_batches"] + 1
    assert result["points_found"] == result["map_batches"]  # zero-score points dropped
    assert sum("KEY POINTS" in p for p in prompts) == 1


def test_global_search_no_relevant_points_skips_reduce(tmp_path, monkeypatch):
    path = tmp_path / "summaries.json"
    path.write_text(json.dumps({"C0": [{"community_id": "c0_1", "title": "T", "summary": "S", "size": 1}]}))
    monkeypatch.setattr(global_search, "make_generator",
                        lambda *a: (lambda prompt: json.dumps({"points": []})))
    result = global_search.GlobalSearch(["k1"], summaries_path=str(path), delay_per_key=0).search("Q", level="C0")
    assert result["llm_calls"] == 1
    assert "do not contain" in result["answer"]


def test_unknown_level_is_rejected(tmp_path):
    path = tmp_path / "summaries.json"
    path.write_text(json.dumps({"C0": []}))
    with pytest.raises(ValueError):
        global_search.load_reports(str(path), "C9")


def test_network_errors_become_retryable(monkeypatch):
    import urllib.error

    def offline(*args, **kwargs):
        raise urllib.error.URLError("Name or service not known")

    monkeypatch.setattr(local_search.urllib.request, "urlopen", offline)
    with pytest.raises(local_search.RateLimited) as info:
        local_search.embed_batch(["text"], "key", "RETRIEVAL_DOCUMENT")
    assert info.value.retry_after > 0
