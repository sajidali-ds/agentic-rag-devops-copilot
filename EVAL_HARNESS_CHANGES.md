# Evaluation harness fixes (pre-Phase 2)

Scope of this change: **the evaluation harness only.** No retrieval, agent, API, ingestion or guardrail code was touched. The golden dataset, synthetic runbooks and the DevOps/SRE domain text are *not* part of this step (they come next, after you approve this one).

## 1. Bugs fixed

| ID | Bug (from the Phase 1 audit) | Fix | Regression tests (`tests/test_eval_harness.py`) |
|---|---|---|---|
| F-E1 | `evals.metrics` failed to import: ragas 0.3.x imports `langchain_community.chat_models.vertexai`, removed in langchain-community 0.4. Reproduced on **Python 3.11** (and 3.13). | ragas moved to **`requirements-eval.txt`** (`ragas~=0.4.4`, imports cleanly). Separate virtualenv because ragas 0.4.4 → `instructor` → `jiter<0.15`, while the app pins `openai~=3.36.1` (needs `jiter>=0.16`). ragas/openai imports in `metrics.py` are now **lazy**. ragas 0.4 renamed `HuggingFaceEmbeddings(model_name=)` → `model=`; fixed. | `test_metrics_module_imports_without_importing_ragas`, `test_real_ragas_loads_and_matches_the_arguments_we_pass` (guards the `model=` rename and `abatch_score(inputs)`; runs only where ragas is installed) |
| F-E2 | Answers cut to 300 chars; max 2 contexts, each cut to 300 chars, before scoring. | Nothing truncated by default. Optional cost caps via `EVAL_CONTEXT_CHAR_LIMIT`, `EVAL_MAX_CONTEXTS`, `EVAL_RESPONSE_CHAR_LIMIT`; if used they are written into the report's `truncation` block with a warning. The pipeline also strips the API's `[Source: x]` prefix so judges see chunk text only. | `test_pipeline_keeps_full_answer_and_actual_context_text`, `test_nothing_is_truncated_by_default`, `test_truncation_only_when_requested_and_it_is_reported` |
| F-E5 | `actual_contexts or relevant_contexts` scored an answer that retrieved nothing against the *reference* contexts. | Reference contexts are never used as a fallback. No-context samples: context precision/recall = **0.0** (nothing retrieved; no judge call), faithfulness = **NaN** (undefined; excluded from the mean, not invented). | `test_prepare_samples_never_falls_back_to_reference_contexts`, `test_ragas_receives_actual_retrieved_contexts_for_every_context_metric`, `test_sample_with_answer_but_no_contexts_is_scored_honestly`, `test_failed_calls_are_marked_and_never_inherit_reference_contexts` |
| F-E3 | Tool Correctness was a constant 1.0 (expected always `retrieve_documents`; detection always returned it). | Pipeline now records the route **plus the API's real `tools_used`** (`parse_logs`, `cidr_overlap`, …). Metric = set Jaccard (`tool_correctness`, original name) plus `tool_precision`, `tool_recall`, `tool_exact`. Samples without `expected_tools` are skipped rather than scored 0 or 1. | `test_detect_tools_reports_real_tools_not_just_the_route`, `test_tool_correctness_can_now_fail`, `test_tool_metric_skips_samples_without_expectations` |
| (new) | Failed/empty samples were silently dropped from averages; judge errors would crash a run; no record of what a run used. | Samples carry `actual_status`; `prepare_samples` returns skipped samples with reasons; `summarize()` reports scored/total/skipped/no-context/cache-hits/NaN counts and warnings; a failed judge batch becomes NaN, not a crash. Cache hits are flagged (run with `CACHE_ENABLED=false`). | `test_failed_and_empty_samples_are_reported_not_silently_dropped`, `test_all_samples_failed_raises_clear_error`, `test_judge_failure_yields_nan_not_a_crash`, `test_summary_flags_cache_hits` |

## 2. Files changed

| File | Change |
|---|---|
| `evals/pipeline.py` | Full answers; real chunk text; `actual_sources/citations/status/cache/latency_ms/steps/grounded`; `detect_tools`; failures marked explicitly. `detect_tool`, `run_pipeline`, `save_results`, `load_golden_dataset` keep their names/signatures. |
| `evals/metrics.py` | **Substantially rewritten** (net −200 lines: the five near-identical experiment blocks were collapsed into one helper). Public API kept: `run_all_metrics(dataset, status_cb)` still returns `{metric: DataFrame}` with the same metric column names the UI reads; `_prep_samples` kept as a wrapper. Added `prepare_samples`, `tool_scores`, `summarize`. I rewrote rather than patched because the truncation, fallback, import and tool fixes all sit in this one file; the old behaviour is covered by the tests above. |
| `evals/run_eval.py` (new) | CLI: live run or `--from-responses` re-scoring; saves raw responses *before* judging; writes `<label>_<ts>_report.json` with git SHA, Python/ragas versions, dataset SHA-256, judge model, truncation, summary, per-sample scores. |
| `evals/app.py` | Two cosmetic edits: removed the "truncated to 300 chars" caption; table shows all tools called. |
| `requirements.txt` | Removed `ragas~=0.3.1` (comment points to the new file). |
| `requirements-eval.txt` (new) | Eval-only dependencies, tested on Python 3.11 (resolved: ragas 0.4.4, openai 3.3.0, instructor 1.17.0). |
| `.github/workflows/ci.yml` | New job `eval-harness-env` (installs `requirements-eval.txt`, loads ragas, runs the harness tests) so the import break cannot return unnoticed. Not executed here (no Actions runner); the same commands were run locally. |
| `README.md` | Install/run lines for the eval environment. |
| `tests/test_eval_harness.py` (new) | 19 tests, no network/LLM; ragas replaced by a recording fake. |

## 3. Design decisions

- **Separate eval environment** rather than loosening the app's `openai` pin: the app's runtime dependencies stay exactly as they were. The harness only talks to the API over HTTP.
- **"Evidence the LLM actually saw" = the API's `sources`** (the merged evidence pool), not a re-query of Qdrant, so metrics describe the real answer path.
- **No silent zero-filling or dropping.** Unscorable = reported; undefined = NaN; "retrieved nothing" = 0.0 for the two metrics where that is well-defined.
- **Tool names are compared as sets** of route + real tools. Note the planner auto-runs `parse_logs` for any input of 4+ lines, so datasets must list it in `expected_tools` for such questions (the new dataset will).
- **Raw responses are persisted first**, so a rate-limited judge never costs you the live answers.

## 4. Verification (measured, Python 3.11.18)

| Check | Result |
|---|---|
| Main env (`requirements.txt`, no ragas): full suite | **164 passed, 1 skipped** (the skip is the real-ragas guard, which needs the eval env) |
| …of which the original baseline (everything except the new file) | **146 passed** — unchanged |
| Eval env (`requirements-eval.txt`): harness + pipeline tests | **21 passed**, including the real-ragas API guard |
| `ruff check app tests evals ui` | clean |
| `import evals.metrics` in eval env | OK (previously `ModuleNotFoundError`) |
| `llm_factory(...)` with `AsyncOpenAI` client, `Faithfulness(llm=…)` | construct OK (dummy key, no calls made) |

**Wiring run (offline, real HTTP, fake judge).** I ran the real `run_pipeline` against a local stub of `/query` (4 golden questions: normal answer with a 1,800-char answer, answer with zero sources, HTTP 500, normal answer) and the real `run_all_metrics` with a recording fake in place of ragas. Observed:

- the 1,800-char answer reached the judge intact (old behaviour: 300);
- judge `retrieved_contexts` were exactly the chunk text the stub served (`SERVED-A-0…`), with the `[Source:]` prefix removed;
- **the reference-context text appeared in none of the judge inputs** (`False`);
- the no-source sample got precision/recall 0.0 and faithfulness NaN, and its reference contexts were not substituted;
- the HTTP-500 sample was reported as skipped (`error: HTTPError`), not dropped silently;
- tool correctness was 0.5 for the sample where `parse_logs` ran but the dataset only expected `retrieve_documents` — i.e. the metric can now fail.

The scores in that run came from a fake judge and are **not** evaluation results; I report no quality numbers.

## 5. Remaining limitations

1. **No real evaluation has been run.** I had no LLM/Portkey keys or Qdrant. Judge construction was verified up to the network boundary only.
2. **`HuggingFaceEmbeddings(model=…)` was not exercised end-to-end**: the sandbox blocks huggingface.co, so I verified the signature (the old keyword raises `TypeError`, the new one proceeds to model loading) but not an actual embedding call.
3. **The current golden dataset still cannot be answered from `DATA/`** (Jobs/CronJobs/HPA questions vs. 9 runbooks), and all its samples expect only `retrieve_documents`. A live run today would validate wiring, not system quality. Replacing it is the next step.
4. The judge (`gpt-oss-120b` via Groq) at `GENERAL_BATCH_SIZE=1` with 5 LLM-judged metrics will be slow and rate-limit-bound on 100+ questions; no timing was measured.
5. The CI job `eval-harness-env` is untested on GitHub's runners. `requirements-eval.txt` uses `openai>=3,<4`, so a future `instructor` release could shift the resolved version.
6. Not done by design (later phases): Recall@K/MRR/NDCG, cost per query, P95 latency aggregation, agent recovery rate. Latency/steps/cache fields are already captured per sample for them.

## 6. Running the live evaluation yourself

**A. Start the stack** (from the repo root, with your `.env` containing the keys the app already needs, e.g. `PORTKEY_API_KEY`, and `API_KEY` if you use one):

```bash
docker compose up --build -d
docker compose run --rm api python -m app.ingestion.processor DATA/runbooks --wipe
```

For retrieval evaluation, disable caching on the API so every question really hits retrieval — add `CACHE_ENABLED=false` and `SEMANTIC_CACHE_ENABLED=false` to `.env`, then `docker compose up -d --force-recreate api`. (The report warns if any answer came from cache.)

**B. Create the eval environment** (separate from the app's):

```bash
python3.11 -m venv .venv-eval
.venv-eval/bin/pip install -r requirements-eval.txt
```

**C. Environment for the harness** (shell or `.env`):

```bash
export PORTKEY_API_KEY=...            # judge LLM via Portkey
export GROQ_SLUG=my-groq              # your Portkey virtual-key slug (default: my-groq)
export JUDGE_MODEL=openai/gpt-oss-120b   # optional override
export RAG_API_URL=http://localhost:8000/query
export API_KEY=...                    # only if the API requires one
export EVAL_DELAY_SECONDS=10          # pause between live calls (rate limits)
# Optional judge-cost caps; leaving these unset means NOTHING is truncated:
# export EVAL_MAX_CONTEXTS=5  EVAL_CONTEXT_CHAR_LIMIT=1500
```

**D. Run**

```bash
# 1) smoke test on 3 questions
.venv-eval/bin/python -m evals.run_eval --label smoke --limit 3

# 2) full run; files go to evals/results/
.venv-eval/bin/python -m evals.run_eval --label baseline

# 3) re-score saved responses (no live calls) after a judge failure or config change
.venv-eval/bin/python -m evals.run_eval --label baseline-rescore \
    --from-responses evals/results/baseline_<timestamp>_responses.json

# UI alternative
.venv-eval/bin/streamlit run evals/app.py
```

**E. What to check in `*_report.json` before trusting a run:** `summary.samples` (scored vs total; skipped reasons), `summary.warnings` (cache hits, no-context samples, truncation), per-metric `n_scored` / `n_nan`, and `run` (git SHA, dataset SHA-256, judge model). Keep the `*_responses.json` next to the report; it is the raw evidence.
