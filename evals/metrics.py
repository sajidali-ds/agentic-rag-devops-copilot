"""RAGAS + tool-selection metrics over a dataset enriched by :mod:`evals.pipeline`.

Design rules (see EVAL_HARNESS_CHANGES.md):
  * Metrics are computed ONLY from what the live system actually returned. ``relevant_contexts``
    (the reference) is never used as a stand-in for retrieved contexts.
  * Nothing is truncated unless the operator asks for it (EVAL_*_LIMIT env vars); any truncation is
    reported in the summary.
  * Samples that cannot be scored are reported, never silently dropped or silently scored.
  * ragas / openai are imported lazily so this module (and its tests) import without them.
"""
import math
import os
from types import SimpleNamespace

import logfire
import pandas as pd

JUDGE_MODEL = "openai/gpt-oss-120b"
COOLDOWN_STANDARD = 62
COOLDOWN_MINI = 40
GENERAL_BATCH_SIZE = 1

CONTEXT_TRUNCATE = int(os.getenv("EVAL_CONTEXT_CHAR_LIMIT", "0"))
CONTEXT_LIMIT = int(os.getenv("EVAL_MAX_CONTEXTS", "0"))
RESPONSE_TRUNCATE = int(os.getenv("EVAL_RESPONSE_CHAR_LIMIT", "0"))

RAGAS_METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness"]



def _load_ragas() -> SimpleNamespace:
    """Import ragas on demand. Tests replace this with fakes."""
    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerCorrectness,
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )

    return SimpleNamespace(
        HuggingFaceEmbeddings=HuggingFaceEmbeddings, llm_factory=llm_factory, Faithfulness=Faithfulness,
        AnswerRelevancy=AnswerRelevancy, ContextPrecision=ContextPrecision, ContextRecall=ContextRecall,
        AnswerCorrectness=AnswerCorrectness,
    )


def _build_judge(ragas=None):
    from dotenv import load_dotenv
    from openai import AsyncOpenAI
    from portkey_ai import PORTKEY_GATEWAY_URL

    ragas = ragas or _load_ragas()
    load_dotenv()

    portkey_key = os.environ["PORTKEY_API_KEY"]
    slug = os.getenv("GROQ_SLUG", "my-groq")
    model_name = os.getenv("JUDGE_MODEL", JUDGE_MODEL)
    judge_model = f"@{slug}/{model_name}"

    client = AsyncOpenAI(
        api_key=portkey_key,
        base_url=PORTKEY_GATEWAY_URL,
        default_headers={
            "x-portkey-api-key": portkey_key,
            "x-portkey-metadata": '{"feature":"rag-evals","environment":"dev"}',
        },
    )
    judge_llm = ragas.llm_factory(model=judge_model, client=client)
    ragas_embeddings = ragas.HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")
    return judge_llm, ragas_embeddings



def _clip(text: str, limit: int) -> str:
    return text[:limit] if limit and limit > 0 else text


def prepare_samples(golden_dataset: dict) -> tuple[list[dict], list[dict]]:
    """Return (scorable_samples, skipped) where skipped = [{"id", "question", "reason"}].

    A sample is scorable when the live call succeeded and produced an answer. Contexts come from
    ``actual_contexts`` ONLY. A sample with an answer but no retrieved contexts stays scorable with
    an empty context list (see :func:`run_all_metrics` for how each metric treats that).
    """
    valid, skipped = [], []
    for s in golden_dataset["rag_samples"]:
        status = s.get("actual_status", "ok")
        response = (s.get("actual_response") or "").strip()
        if status != "ok":
            skipped.append({"id": s.get("id"), "question": s["question"][:65], "reason": status})
            continue
        if not response:
            skipped.append({"id": s.get("id"), "question": s["question"][:65], "reason": "no response"})
            continue

        contexts = list(s.get("actual_contexts") or [])
        if CONTEXT_LIMIT and CONTEXT_LIMIT > 0:
            contexts = contexts[:CONTEXT_LIMIT]
        contexts = [_clip(c, CONTEXT_TRUNCATE) for c in contexts]

        valid.append({**s, "actual_response": _clip(response, RESPONSE_TRUNCATE), "actual_contexts": contexts})
    return valid, skipped


def _prep_samples(golden_dataset: dict) -> list:
    """Backward-compatible wrapper: scorable samples only."""
    return prepare_samples(golden_dataset)[0]



def _value(result) -> float:
    """MetricResult / number / None -> float (NaN when the judge produced nothing usable)."""
    v = getattr(result, "value", result)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return math.nan
    return f


def _score_df(metric_key: str, samples: list, scores) -> pd.DataFrame:
    return pd.DataFrame([
        {"question": s["question"][:65], metric_key: (None if _isnan(_value(r)) else round(_value(r), 3))}
        for s, r in zip(samples, scores)
    ]).astype({metric_key: "float64"})


def _isnan(x: float) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


async def _batched_score(metric, inputs: list, samples: list, status_cb=None, label: str = "") -> list:
    """Run metric scoring in batches of GENERAL_BATCH_SIZE. A failed batch yields None (-> NaN), not a crash."""
    all_scores: list = []
    batches = [inputs[i:i + GENERAL_BATCH_SIZE] for i in range(0, len(inputs), GENERAL_BATCH_SIZE)]
    for b_idx, batch in enumerate(batches):
        if status_cb:
            status_cb(f"🧪 {label} — batch {b_idx + 1}/{len(batches)}...")
        try:
            all_scores.extend(await metric.abatch_score(batch))
        except Exception as e:  # noqa: BLE001
            logfire.error(f"{label}: scoring batch {b_idx + 1} failed: {type(e).__name__}: {e}")
            all_scores.extend([None] * len(batch))
    return all_scores


async def _score_subset(metric, samples: list, make_input, eligible, status_cb, label: str) -> list:
    """Score only ``eligible`` samples; others get None. Result is aligned with ``samples``."""
    idx = [i for i, s in enumerate(samples) if eligible(s)]
    scored = await _batched_score(metric, [make_input(samples[i]) for i in idx], [samples[i] for i in idx], status_cb, label)
    out: list = [None] * len(samples)
    for i, r in zip(idx, scored):
        out[i] = r
    return out



def tool_scores(called, expected) -> dict | None:
    """Set-based tool selection scores, or None when the sample declares no expected tools.

    ``called`` / ``expected`` hold route labels (retrieve_documents, direct_answer, guardrails) and real
    tool names (parse_logs, cidr_overlap, …) as produced by :func:`evals.pipeline.detect_tools`.
    """
    called, expected = set(called or []), set(expected or [])
    if not expected:
        return None
    inter = len(called & expected)
    return {
        "tool_correctness": round(inter / len(called | expected), 3),
        "tool_precision": round(inter / len(called), 3) if called else 0.0,
        "tool_recall": round(inter / len(expected), 3),
        "tool_exact": float(called == expected),
    }



async def run_all_metrics(golden_dataset: dict, status_cb=None) -> dict:
    """Run all 6 experiments. Returns ``{metric_name: DataFrame}`` (one row per scorable sample).

    Handling of samples with an answer but *no retrieved contexts*:
      * context_precision / context_recall = 0.0 (nothing was retrieved — a retrieval failure, no judge needed)
      * faithfulness = NaN (an answer with no evidence to check against is undefined, so it is excluded
        from the mean rather than invented)
    """
    samples, skipped = prepare_samples(golden_dataset)
    if not samples:
        raise ValueError("No scorable samples (every call failed or returned no answer). Run the live pipeline first.")
    if skipped:
        logfire.warning(f"{len(skipped)} sample(s) skipped from scoring: {[s['id'] for s in skipped]}")

    ragas = _load_ragas()
    judge_llm, ragas_embeddings = _build_judge(ragas)
    has_ctx = lambda s: bool(s["actual_contexts"])  # noqa: E731
    always = lambda s: True  # noqa: E731
    results: dict = {}

    def note(msg):
        if status_cb:
            status_cb(msg)

    with logfire.span("🧪 Eval Phase 2 — All Metrics", total_samples=len(samples)):
        note(f"🧪 Exp 1/6 — Faithfulness ({len(samples)} samples)...")
        scores = await _score_subset(
            ragas.Faithfulness(llm=judge_llm), samples,
            lambda s: {"user_input": s["question"], "response": s["actual_response"], "retrieved_contexts": s["actual_contexts"]},
            has_ctx, status_cb, "Faithfulness")
        results["faithfulness"] = _score_df("faithfulness", samples, scores)

        note(f"🧪 Exp 2/6 — Answer Relevancy ({len(samples)} samples)...")
        scores = await _score_subset(
            ragas.AnswerRelevancy(llm=judge_llm, embeddings=ragas_embeddings), samples,
            lambda s: {"user_input": s["question"], "response": s["actual_response"]},
            always, status_cb, "Answer Relevancy")
        results["answer_relevancy"] = _score_df("answer_relevancy", samples, scores)

        for key, cls, label, n in (("context_precision", ragas.ContextPrecision, "Context Precision", 3),
                                   ("context_recall", ragas.ContextRecall, "Context Recall", 4)):
            note(f"🧪 Exp {n}/6 — {label} ({len(samples)} samples)...")
            scores = await _score_subset(
                cls(llm=judge_llm), samples,
                lambda s: {"user_input": s["question"], "reference": s["reference"], "retrieved_contexts": s["actual_contexts"]},
                has_ctx, status_cb, label)
            scores = [0.0 if not has_ctx(s) else r for s, r in zip(samples, scores)]
            results[key] = _score_df(key, samples, scores)

        note(f"🧪 Exp 5/6 — Answer Correctness ({len(samples)} samples)...")
        scores = await _score_subset(
            ragas.AnswerCorrectness(llm=judge_llm, embeddings=ragas_embeddings), samples,
            lambda s: {"user_input": s["question"], "response": s["actual_response"], "reference": s["reference"]},
            always, status_cb, "Answer Correctness")
        results["answer_correctness"] = _score_df("answer_correctness", samples, scores)

        note("⚡ Exp 6/6 — Tool Correctness (zero LLM calls)...")
        rows = []
        for s in samples:
            sc = tool_scores(s.get("actual_tools_called"), s.get("expected_tools"))
            if sc is not None:
                rows.append({"question": s["question"][:65], **sc})
        results["tool_correctness"] = pd.DataFrame(
            rows, columns=["question", "tool_correctness", "tool_precision", "tool_recall", "tool_exact"])
        note("✅ All 6 experiments complete!")

    return results


def summarize(results: dict, golden_dataset: dict) -> dict:
    """Machine-readable summary: means over scored rows + coverage, so no number is shown without its n."""
    samples, skipped = prepare_samples(golden_dataset)
    total = len(golden_dataset["rag_samples"])
    metrics = {}
    for key, df in results.items():
        col = df[key] if key in df else df["tool_correctness"]
        valid = col.dropna()
        metrics[key] = {"mean": round(float(valid.mean()), 3) if len(valid) else None,
                        "n_scored": int(len(valid)), "n_nan": int(col.isna().sum())}
    all_samples = golden_dataset["rag_samples"]
    warnings = []
    if skipped:
        warnings.append(f"{len(skipped)}/{total} samples were not scored ({sorted({s['reason'] for s in skipped})}); "
                        "means cover scored samples only.")
    n_no_ctx = sum(1 for s in samples if not s["actual_contexts"])
    if n_no_ctx:
        warnings.append(f"{n_no_ctx} scored sample(s) retrieved no contexts (precision/recall=0.0, faithfulness excluded).")
    n_cache = sum(1 for s in all_samples if s.get("actual_cache") in ("exact", "semantic"))
    if n_cache:
        warnings.append(f"{n_cache} response(s) came from the answer cache; run with CACHE_ENABLED=false for retrieval evals.")
    if CONTEXT_TRUNCATE or CONTEXT_LIMIT or RESPONSE_TRUNCATE:
        warnings.append("Truncation was applied (see 'truncation'); scores are not comparable with untruncated runs.")
    return {
        "samples": {"total": total, "scored": len(samples), "skipped": skipped, "no_context": n_no_ctx, "cache_hits": n_cache},
        "metrics": metrics,
        "truncation": {"context_chars": CONTEXT_TRUNCATE or None, "max_contexts": CONTEXT_LIMIT or None,
                       "response_chars": RESPONSE_TRUNCATE or None},
        "warnings": warnings,
    }
