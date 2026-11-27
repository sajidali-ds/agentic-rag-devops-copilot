"""Live evaluation runner (no Streamlit needed).

    python -m evals.run_eval --label baseline                       # live API + RAGAS judge
    python -m evals.run_eval --label baseline --limit 5             # smoke test on 5 questions
    python -m evals.run_eval --from-responses evals/results/X_responses.json   # re-score saved responses

Writes two files to --out (default evals/results/):
  <label>_<UTC timestamp>_responses.json   raw enriched dataset (saved BEFORE judging so a judge failure never loses live answers)
  <label>_<UTC timestamp>_report.json      run metadata + summary + per-sample scores

Nothing in the report is estimated: every number comes from the live API and the judge LLM.
"""
import argparse
import asyncio
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata

from evals import metrics, pipeline


def _git_sha() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return None


def _version(pkg: str) -> str | None:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def run_metadata(dataset_path: str, dataset_bytes: bytes | None) -> dict:
    return {
        "git_sha": _git_sha(),
        "python": platform.python_version(),
        "ragas": _version("ragas"),
        "dataset": dataset_path,
        "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest() if dataset_bytes else None,
        "api_url": pipeline.API_URL,
        "judge_model": os.getenv("JUDGE_MODEL", metrics.JUDGE_MODEL),
        "eval_delay_seconds": pipeline.DELAY_BETWEEN_CALLS,
    }


def build_report(label: str, meta: dict, results: dict, dataset: dict) -> dict:
    per_sample = {k: json.loads(df.to_json(orient="records")) for k, df in results.items()}
    return {"label": label, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "run": meta,
            "summary": metrics.summarize(results, dataset), "per_sample": per_sample}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=os.path.join(os.path.dirname(__file__), "golden_dataset.json"))
    ap.add_argument("--label", default="run")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results"))
    ap.add_argument("--limit", type=int, default=0, help="only the first N rag_samples (0 = all)")
    ap.add_argument("--from-responses", help="skip the live API calls and score a saved *_responses.json")
    ap.add_argument("--skip-metrics", action="store_true", help="collect responses only")
    args = ap.parse_args(argv)

    import logfire
    logfire.configure(send_to_logfire="if-token-present", console=False)

    os.makedirs(args.out, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = os.path.join(args.out, f"{args.label}_{stamp}")

    if args.from_responses:
        path = args.from_responses
        raw = open(path, "rb").read()
        dataset = json.loads(raw)
    else:
        path = args.dataset
        raw = open(path, "rb").read()
        dataset = json.loads(raw)
        if args.limit:
            dataset["rag_samples"] = dataset["rag_samples"][: args.limit]
        dataset = pipeline.run_pipeline(
            dataset, progress_callback=lambda i, n, q, stage, r="": print(f"[{i + 1}/{n}] {stage}: {q[:70]}", flush=True) if stage == "calling" else None)
        pipeline.save_results(dataset, f"{base}_responses.json")
        print(f"responses saved -> {base}_responses.json")

    if args.skip_metrics:
        return 0

    results = asyncio.run(metrics.run_all_metrics(dataset, status_cb=lambda m: print(m, flush=True)))
    report = build_report(args.label, run_metadata(path, raw), results, dataset)
    with open(f"{base}_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    s = report["summary"]
    print(f"\nscored {s['samples']['scored']}/{s['samples']['total']} samples")
    for k, v in s["metrics"].items():
        print(f"  {k:<20} mean={v['mean']}  n={v['n_scored']}  nan={v['n_nan']}")
    for w in s["warnings"]:
        print(f"  WARNING: {w}")
    print(f"report saved -> {base}_report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
