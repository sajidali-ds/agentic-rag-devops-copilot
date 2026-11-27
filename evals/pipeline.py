import copy
import json
import os
import re
import time

import logfire
import requests

API_URL = os.getenv("RAG_API_URL", "http://localhost:8000/query")
API_KEY = os.getenv("API_KEY")
HEADERS = {"X-API-Key": API_KEY} if API_KEY else {}
DELAY_BETWEEN_CALLS = int(os.getenv("EVAL_DELAY_SECONDS", "10"))
REQUEST_TIMEOUT = 300

_SOURCE_PREFIX = re.compile(r"^\[Source: ([^\]\n]*)\]\n?")


def split_source(chunk: str) -> tuple[str, str]:
    """Split an API 'sources' entry into (source_name, chunk_text). Source is '' if no prefix."""
    chunk = chunk or ""
    m = _SOURCE_PREFIX.match(chunk)
    if not m:
        return "", chunk.strip()
    return m.group(1), chunk[m.end():].strip()


def detect_tool(thought_process: list) -> str:
    """Coarse *route* label from the agent trace: guardrails / retrieve_documents / direct_answer / unknown."""
    joined = " ".join(thought_process).lower()
    if "guardrails fired" in joined:
        return "guardrails"
    if "intent: technical" in joined or "search term:" in joined or "context retrieved" in joined:
        return "retrieve_documents"
    if "conversational" in joined or "memory" in joined:
        return "direct_answer"
    return "unknown"


def detect_tools(data: dict) -> list[str]:
    """Everything the agent actually did for one request: its route plus every real tool it called.

    The route comes from the trace (see :func:`detect_tool`); real tools (parse_logs, cidr_overlap, …)
    come from the API's structured ``tools_used`` field, so tool selection can be measured per tool
    instead of collapsing every technical request into "retrieve_documents".
    """
    route = detect_tool(data.get("thought_process") or [])
    tools = [route] if route != "unknown" else []
    for t in data.get("tools_used") or []:
        if t not in tools:
            tools.append(t)
    return tools or ["unknown"]


def _mark_failed(sample: dict, reason: str) -> None:
    """A failed call must never inherit the reference contexts — it simply has no evidence."""
    sample["actual_response"] = ""
    sample["actual_contexts"] = []
    sample["actual_sources"] = []
    sample["actual_citations"] = []
    sample["actual_tools_called"] = ["unknown"]
    sample["actual_status"] = f"error: {reason}"


def run_pipeline(golden_dataset: dict, progress_callback=None) -> dict:
    """
    Enriches each rag_sample in golden_dataset with live API results.
    Returns a deep copy with these fields filled per sample (nothing is truncated here):
      actual_response, actual_contexts (chunk text the LLM saw), actual_sources, actual_citations,
      actual_tools_called (route + real tools), actual_status ("ok" | "error: …"),
      actual_cache, actual_latency_ms, actual_steps, actual_grounded.
    progress_callback(i, total, question, stage, response="") is called per step.
    """
    dataset = copy.deepcopy(golden_dataset)
    samples = dataset["rag_samples"]
    n = len(samples)

    with logfire.span("🚀 Eval Phase 1 — Live Pipeline", total_samples=n):
        for i, sample in enumerate(samples):
            question = sample["question"]

            if progress_callback:
                progress_callback(i, n, question, "calling")

            with logfire.span(
                f"📤 Live Query {i + 1}/{n}",
                question=question[:80],
                domain=sample.get("domain", ""),
            ):
                try:
                    resp = requests.post(
                        API_URL,
                        json={"q": question, "thread_id": f"eval_run_{i}"},
                        headers=HEADERS,
                        timeout=REQUEST_TIMEOUT,
                    )
                    resp.raise_for_status()
                    data = resp.json()

                    parsed = [split_source(s) for s in (data.get("sources") or [])]
                    sample["actual_response"] = data.get("answer") or ""
                    sample["actual_contexts"] = [text for _, text in parsed if text]
                    sample["actual_sources"] = [src for src, text in parsed if text]
                    sample["actual_citations"] = data.get("citations") or []
                    sample["actual_tools_called"] = detect_tools(data)
                    sample["actual_status"] = "ok"
                    sample["actual_cache"] = data.get("cache")
                    sample["actual_latency_ms"] = data.get("latency_ms")
                    sample["actual_steps"] = data.get("steps")
                    sample["actual_grounded"] = data.get("grounded")

                    logfire.info(
                        "✅ Response captured",
                        tools=sample["actual_tools_called"],
                        response_chars=len(sample["actual_response"]),
                        context_chunks=len(sample["actual_contexts"]),
                    )

                except requests.exceptions.ConnectionError:
                    logfire.error("❌ Cannot reach FastAPI — is the app running on :8000?")
                    _mark_failed(sample, "connection")

                except Exception as e:  # noqa: BLE001
                    logfire.error(f"❌ Query failed: {e}")
                    _mark_failed(sample, type(e).__name__)

            if progress_callback:
                progress_callback(i, n, question, "done", sample["actual_response"])

            if i < n - 1:
                time.sleep(DELAY_BETWEEN_CALLS)

    return dataset


def save_results(dataset: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)


def load_golden_dataset(path: str | None = None) -> dict:
    golden_path = path or os.path.join(os.path.dirname(__file__), "golden_dataset.json")
    with open(golden_path, 'r', encoding='utf-8') as f:
        return json.load(f)
