"""Regression tests for the evaluation-harness fixes (see EVAL_HARNESS_CHANGES.md).

None of these need ragas, an LLM or network: ragas is replaced by a recording fake.
"""
import asyncio
import importlib.util
import inspect
import json
import math
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from evals import metrics, pipeline, run_eval

GOLD = "REFERENCE-CONTEXT-MUST-NEVER-BE-SCORED"
ROOT = os.path.dirname(os.path.dirname(__file__))



class FakeResp:
    def __init__(self, data, status=200):
        self._data, self.status_code = data, status

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.exceptions.HTTPError(f"{self.status_code}")

    def json(self):
        return self._data


def make_fake_ragas(calls: dict, fail: set | None = None, value: float = 0.5):
    """Recording stand-ins for the five ragas metrics. ``calls[name]`` collects every input dict."""
    fail = fail or set()

    def metric(name):
        class M:
            def __init__(self, **kw):
                pass

            async def abatch_score(self, inputs):
                calls.setdefault(name, []).extend(inputs)
                if name in fail:
                    raise RuntimeError("judge exploded")
                return [SimpleNamespace(value=value) for _ in inputs]
        return M

    return SimpleNamespace(
        Faithfulness=metric("faithfulness"), AnswerRelevancy=metric("answer_relevancy"),
        ContextPrecision=metric("context_precision"), ContextRecall=metric("context_recall"),
        AnswerCorrectness=metric("answer_correctness"),
        llm_factory=lambda **k: object(), HuggingFaceEmbeddings=lambda **k: object())


@pytest.fixture
def fake_ragas(monkeypatch):
    calls: dict = {}

    def install(**kw):
        calls.clear()
        monkeypatch.setattr(metrics, "_load_ragas", lambda: make_fake_ragas(calls, **kw))
        monkeypatch.setattr(metrics, "_build_judge", lambda ragas=None: (object(), object()))
        return calls
    return install


def sample(i=1, **over):
    s = {"id": i, "question": f"question {i}", "reference": "ref", "relevant_contexts": [GOLD],
         "expected_tools": ["retrieve_documents"], "actual_status": "ok", "actual_response": f"answer {i}",
         "actual_contexts": [f"retrieved chunk {i}"], "actual_tools_called": ["retrieve_documents"]}
    s.update(over)
    return s


def run_metrics(samples):
    return asyncio.run(metrics.run_all_metrics({"rag_samples": samples}))



def test_split_source_strips_prefix_and_keeps_source_name():
    assert pipeline.split_source("[Source: oom.txt]\nBody text") == ("oom.txt", "Body text")
    assert pipeline.split_source("no prefix here") == ("", "no prefix here")
    assert pipeline.split_source("") == ("", "")


def test_pipeline_keeps_full_answer_and_actual_context_text(monkeypatch):
    """Bug: answers were cut to 300 chars and contexts kept the '[Source: x]' prefix."""
    long_answer = "A" * 2500
    data = {"answer": long_answer, "sources": [f"[Source: a.txt]\n{'B' * 1800}", "[Source: b.txt]\nsecond"],
            "citations": ["a.txt", "b.txt"], "tools_used": ["parse_logs"],
            "thought_process": ["Intent: Technical", "Search Term: x"], "cache": "miss", "latency_ms": 12, "steps": 2}
    monkeypatch.setattr(pipeline.requests, "post", lambda *a, **k: FakeResp(data))
    monkeypatch.setattr(pipeline, "DELAY_BETWEEN_CALLS", 0)
    out = pipeline.run_pipeline({"rag_samples": [{"question": "q", "relevant_contexts": [GOLD]}]})["rag_samples"][0]
    assert out["actual_response"] == long_answer
    assert out["actual_contexts"] == ["B" * 1800, "second"]
    assert out["actual_sources"] == ["a.txt", "b.txt"]
    assert out["actual_status"] == "ok" and out["actual_cache"] == "miss" and out["actual_latency_ms"] == 12
    assert GOLD not in json.dumps(out["actual_contexts"])


@pytest.mark.parametrize("failure", ["connection", "http500"])
def test_failed_calls_are_marked_and_never_inherit_reference_contexts(monkeypatch, failure):
    import requests

    def post(*a, **k):
        if failure == "connection":
            raise requests.exceptions.ConnectionError()
        return FakeResp({}, status=500)

    monkeypatch.setattr(pipeline.requests, "post", post)
    monkeypatch.setattr(pipeline, "DELAY_BETWEEN_CALLS", 0)
    out = pipeline.run_pipeline({"rag_samples": [{"question": "q", "relevant_contexts": [GOLD]}]})["rag_samples"][0]
    assert out["actual_status"].startswith("error")
    assert out["actual_contexts"] == [] and out["actual_response"] == "" and out["actual_tools_called"] == ["unknown"]


def test_detect_tools_reports_real_tools_not_just_the_route():
    data = {"thought_process": ["Intent: Technical", "Search Term: x"], "tools_used": ["parse_logs", "cidr_overlap", "parse_logs"]}
    assert pipeline.detect_tools(data) == ["retrieve_documents", "parse_logs", "cidr_overlap"]
    assert pipeline.detect_tools({"thought_process": ["Intent: Guardrails Fired"]}) == ["guardrails"]
    assert pipeline.detect_tools({}) == ["unknown"]



def test_prepare_samples_never_falls_back_to_reference_contexts():
    """Bug: `actual_contexts or relevant_contexts` scored an answer with no retrieval against the gold contexts."""
    valid, skipped = metrics.prepare_samples({"rag_samples": [sample(actual_contexts=[])]})
    assert valid[0]["actual_contexts"] == [] and skipped == []
    valid, _ = metrics.prepare_samples({"rag_samples": [{k: v for k, v in sample().items() if k != "actual_contexts"}]})
    assert valid[0]["actual_contexts"] == []


def test_ragas_receives_actual_retrieved_contexts_for_every_context_metric(fake_ragas):
    calls = fake_ragas()
    run_metrics([sample(1, actual_contexts=["alpha", "beta"]), sample(2, actual_contexts=["gamma"])])
    for name in ("faithfulness", "context_precision", "context_recall"):
        assert [c["retrieved_contexts"] for c in calls[name]] == [["alpha", "beta"], ["gamma"]], name
    assert GOLD not in json.dumps(calls)


def test_sample_with_answer_but_no_contexts_is_scored_honestly(fake_ragas):
    calls = fake_ragas()
    res = run_metrics([sample(1), sample(2, actual_contexts=[])])
    assert len(calls["faithfulness"]) == 1 and len(calls["context_precision"]) == 1 and len(calls["context_recall"]) == 1
    assert res["context_precision"]["context_precision"].tolist() == [0.5, 0.0]
    assert res["context_recall"]["context_recall"].tolist() == [0.5, 0.0]
    assert math.isnan(res["faithfulness"]["faithfulness"].iloc[1])
    assert len(calls["answer_relevancy"]) == 2 and len(calls["answer_correctness"]) == 2
    assert res["faithfulness"]["faithfulness"].mean() == 0.5



def test_nothing_is_truncated_by_default(fake_ragas):
    calls = fake_ragas()
    ctxs = [f"{i}" * 2000 for i in range(6)]
    run_metrics([sample(1, actual_response="R" * 5000, actual_contexts=ctxs)])
    sent = calls["faithfulness"][0]
    assert sent["response"] == "R" * 5000 and sent["retrieved_contexts"] == ctxs


def test_truncation_only_when_requested_and_it_is_reported(fake_ragas, monkeypatch):
    calls = fake_ragas()
    monkeypatch.setattr(metrics, "CONTEXT_TRUNCATE", 10)
    monkeypatch.setattr(metrics, "CONTEXT_LIMIT", 2)
    monkeypatch.setattr(metrics, "RESPONSE_TRUNCATE", 7)
    ds = {"rag_samples": [sample(1, actual_response="R" * 50, actual_contexts=["x" * 100, "y" * 100, "z" * 100])]}
    res = asyncio.run(metrics.run_all_metrics(ds))
    assert calls["faithfulness"][0]["retrieved_contexts"] == ["x" * 10, "y" * 10]
    assert calls["faithfulness"][0]["response"] == "R" * 7
    summary = metrics.summarize(res, ds)
    assert summary["truncation"] == {"context_chars": 10, "max_contexts": 2, "response_chars": 7}
    assert any("Truncation was applied" in w for w in summary["warnings"])



def test_failed_and_empty_samples_are_reported_not_silently_dropped(fake_ragas):
    fake_ragas()
    ds = {"rag_samples": [sample(1), sample(2, actual_status="error: connection", actual_response=""),
                          sample(3, actual_response="  ")]}
    res = asyncio.run(metrics.run_all_metrics(ds))
    summary = metrics.summarize(res, ds)
    assert summary["samples"]["total"] == 3 and summary["samples"]["scored"] == 1
    assert {s["id"]: s["reason"] for s in summary["samples"]["skipped"]} == {2: "error: connection", 3: "no response"}
    assert any("2/3 samples were not scored" in w for w in summary["warnings"])


def test_all_samples_failed_raises_clear_error(fake_ragas):
    fake_ragas()
    with pytest.raises(ValueError, match="No scorable samples"):
        run_metrics([sample(1, actual_status="error: connection", actual_response="")])


def test_judge_failure_yields_nan_not_a_crash(fake_ragas):
    fake_ragas(fail={"faithfulness"})
    res = run_metrics([sample(1), sample(2)])
    assert res["faithfulness"]["faithfulness"].isna().all()
    assert res["answer_relevancy"]["answer_relevancy"].tolist() == [0.5, 0.5]
    s = metrics.summarize(res, {"rag_samples": [sample(1), sample(2)]})
    assert s["metrics"]["faithfulness"] == {"mean": None, "n_scored": 0, "n_nan": 2}


def test_summary_flags_cache_hits(fake_ragas):
    fake_ragas()
    ds = {"rag_samples": [sample(1, actual_cache="exact"), sample(2, actual_cache="miss")]}
    s = metrics.summarize(asyncio.run(metrics.run_all_metrics(ds)), ds)
    assert s["samples"]["cache_hits"] == 1 and any("answer cache" in w for w in s["warnings"])



def test_tool_correctness_can_now_fail():
    """Bug: expected was always ['retrieve_documents'] and detection always returned it, so the score was a constant 1.0."""
    assert metrics.tool_scores(["retrieve_documents"], ["retrieve_documents", "parse_logs"])["tool_correctness"] == 0.5
    assert metrics.tool_scores(["retrieve_documents", "parse_logs", "port_info"], ["retrieve_documents", "parse_logs"]) == {
        "tool_correctness": 0.667, "tool_precision": 0.667, "tool_recall": 1.0, "tool_exact": 0.0}
    assert metrics.tool_scores(["guardrails"], ["retrieve_documents"])["tool_correctness"] == 0.0
    assert metrics.tool_scores(["unknown"], ["retrieve_documents"])["tool_correctness"] == 0.0
    assert metrics.tool_scores(["a", "b"], ["b", "a"])["tool_exact"] == 1.0


def test_tool_metric_skips_samples_without_expectations(fake_ragas):
    fake_ragas()
    res = run_metrics([sample(1, actual_tools_called=["retrieve_documents", "parse_logs"],
                              expected_tools=["retrieve_documents", "parse_logs", "cidr_overlap"]),
                       sample(2, expected_tools=[])])
    df = res["tool_correctness"]
    assert len(df) == 1 and df["tool_correctness"].iloc[0] == 0.667 and df["tool_recall"].iloc[0] == 0.667



def test_metrics_module_imports_without_importing_ragas():
    code = "import sys, evals.metrics, evals.run_eval; assert 'ragas' not in sys.modules, 'ragas imported at module level'"
    subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {ROOT!r}); {code}"], check=True, cwd=ROOT)


@pytest.mark.skipif(importlib.util.find_spec("ragas") is None, reason="needs requirements-eval.txt environment")
def test_real_ragas_loads_and_matches_the_arguments_we_pass():
    r = metrics._load_ragas()
    assert "model" in inspect.signature(r.HuggingFaceEmbeddings.__init__).parameters
    for cls in (r.Faithfulness, r.AnswerRelevancy, r.ContextPrecision, r.ContextRecall, r.AnswerCorrectness):
        assert "inputs" in inspect.signature(cls.abatch_score).parameters



def test_run_eval_rescoring_writes_report_with_run_metadata(fake_ragas, tmp_path):
    fake_ragas()
    saved = tmp_path / "saved.json"
    saved.write_text(json.dumps({"rag_samples": [sample(1), sample(2, actual_status="error: connection", actual_response="")]}))
    assert run_eval.main(["--from-responses", str(saved), "--out", str(tmp_path), "--label", "t"]) == 0
    report = json.loads(next(tmp_path.glob("t_*_report.json")).read_text())
    assert report["summary"]["samples"]["scored"] == 1 and report["summary"]["samples"]["total"] == 2
    assert report["run"]["dataset_sha256"] and report["run"]["python"]
    assert set(report["per_sample"]) >= {"faithfulness", "tool_correctness"}
