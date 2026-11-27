"""Guards on the golden dataset: size, grounding in the real corpus, labelling and freshness."""
import json
import os

import pytest

from evals import build_golden_dataset as b

DATA = json.load(open(b.OUT, encoding="utf-8"))
RAG = DATA["rag_samples"]
SECTIONS = b.load_runbook_sections()


def test_at_least_100_rag_questions_with_unique_ids_and_questions():
    assert len(RAG) >= 100
    assert len({s["id"] for s in RAG}) == len(RAG)
    assert len({s["question"] for s in RAG}) == len(RAG)


def test_dataset_on_disk_matches_builder():
    assert b.render(b.build()) == open(b.OUT, encoding="utf-8").read()


@pytest.mark.parametrize("s", RAG, ids=lambda s: str(s["id"]))
def test_contexts_are_verbatim_runbook_sections(s):
    rb = s["relevant_sources"][0][:-4]
    corpus = "\n".join(SECTIONS[rb].values())
    assert s["relevant_contexts"], "no reference context"
    for c in s["relevant_contexts"]:
        assert c in corpus
        assert len(c) > 80, "section extraction cut a context too short"
    assert s["reference"].strip() and s["question"].strip()


def test_every_runbook_is_labelled_synthetic_or_starter():
    for fn in os.listdir(b.RUNBOOKS):
        head = open(os.path.join(b.RUNBOOKS, fn), encoding="utf-8").read(600)
        assert "SYNTHETIC" in head or "Starter runbook" in head, fn


def test_dataset_covers_all_target_domains():
    domains = {s["domain"] for s in RAG}
    assert {"kubernetes", "docker", "linux", "networking", "observability", "terraform"} <= domains


def test_expected_tools_follow_the_real_planner_rule():
    for s in RAG:
        assert s["expected_tools"][0] == "retrieve_documents"
        assert ("parse_logs" in s["expected_tools"]) == b.looks_like_logs(s["question"]) or s["domain"] == "tool"


def test_tool_samples_name_a_real_registered_tool():
    from app.tools.registry import TOOLS
    names = set(TOOLS)
    for s in RAG:
        if s["domain"] == "tool":
            extra = set(s["expected_tools"]) - {"retrieve_documents", "parse_logs"}
            assert extra and extra <= names, (s["id"], extra, names)


def test_unanswerable_and_guardrail_sections_present():
    assert len(DATA["unanswerable_samples"]) >= 5
    assert len(DATA["guardrails_samples"]) >= 1
    for u in DATA["unanswerable_samples"]:
        assert u["question"] and u["expected_behavior"]


def test_no_intel_hardware_in_questions():
    assert not any("intel" in s["question"].lower() for s in RAG)
