"""LongMemEval multi-session scoring. The sandbox only reads prepared scores."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
from pathlib import Path

from .program_language import ProgramValidationError
from .utils import read_json, write_json


def selection_settings() -> dict:
    """Include the effective scoring parameters in QA checkpoint keys."""
    from .fact_reranker import (
        DEFAULT_BATCH_SIZE,
        DEFAULT_CROSS_ENCODER_MODEL,
        DEFAULT_MAX_LENGTH,
    )

    floor = float(os.getenv("MAC_SELECT_FLOOR", "-6.5"))
    delta = float(os.getenv("MAC_SELECT_DELTA", "10"))
    if not math.isfinite(floor) or not math.isfinite(delta) or delta < 0:
        raise ValueError("Semantic selection requires finite thresholds and a nonnegative delta")
    return {
        "floor": floor,
        "delta": delta,
        "reranker": {
            "model": os.getenv("CROSS_ENCODER_MODEL", DEFAULT_CROSS_ENCODER_MODEL),
            "max_length": os.getenv("CROSS_ENCODER_MAX_LENGTH", str(DEFAULT_MAX_LENGTH)),
            "batch_size": os.getenv("CROSS_ENCODER_BATCH_SIZE", str(DEFAULT_BATCH_SIZE)),
        },
    }


def select_key(question: str, kwargs: dict) -> str:
    fields = {k: kwargs.get(k) for k in ("query", "subject", "predicate", "topics", "start", "end")}
    raw = json.dumps([question, fields], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _select_calls(program: str) -> list[dict]:
    calls = []
    for node in ast.walk(ast.parse(program)):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "memory"
            and node.func.attr == "select"
        ):
            continue
        if node.args:
            raise ProgramValidationError("memory.select requires keyword arguments")
        try:
            kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}
        except (ValueError, TypeError) as exc:
            raise ProgramValidationError("multi select arguments must be literals") from exc
        topics = kwargs.get("topics")
        if topics and (
            not isinstance(topics, (list, tuple)) or not all(isinstance(t, str) for t in topics)
        ):
            raise ProgramValidationError("select topics must be a list of strings")
        calls.append(kwargs)
    if not calls:
        raise ProgramValidationError(
            'multi must filter final evidence using memory.select(query="natural language request", complete=True)'
        )
    return calls


def _scoring_query(question: str, kwargs: dict) -> str:
    query = str(kwargs.get("query") or question)
    if query != question:
        query += "\nOriginal question context (this fact may supply only one operand): " + question
    if kwargs.get("predicate"):
        query += "\nRequested relation: " + str(kwargs["predicate"]).replace("_", " ")
    if kwargs.get("topics"):
        query += "\nRelated topics: " + ", ".join(kwargs["topics"])
    return query


def prepare_scores(program: str, sample_dir: Path, bundle: dict, trace_dir: Path) -> dict:
    """Score all facts in the parent, reusing a question's scores across repairs."""
    from .fact_reranker import rank_facts_with_cross_encoder

    calls = _select_calls(program)
    question = bundle.get("question", "")
    raw = (Path(sample_dir) / "facts_by_id.json").read_bytes()
    facts = json.loads(raw)
    memory_hash = hashlib.sha256(raw).hexdigest()
    settings = selection_settings()
    tables = {}
    for kwargs in calls:
        query = _scoring_query(question, kwargs)
        inputs = json.dumps([memory_hash, query, settings["reranker"]], sort_keys=True)
        digest = hashlib.sha256(inputs.encode()).hexdigest()
        cache = Path(trace_dir) / f"semantic_scores_{digest}.json"
        if cache.is_file():
            table = read_json(cache)
        else:
            ranked, meta = rank_facts_with_cross_encoder(query, list(facts.values()))
            scores = {fact["fact_id"]: float(fact["_cross_encoder_score"]) for fact in ranked}
            table = {"query": query, "memory_sha256": memory_hash, "scores": scores, "metadata": meta}
        if (
            table["memory_sha256"] != memory_hash
            or table["query"] != query
            or table["scores"].keys() != facts.keys()
            or not all(math.isfinite(v) for v in table["scores"].values())
        ):
            raise RuntimeError("Invalid semantic scores")
        if not cache.is_file():
            write_json(table, cache)
        tables[select_key(question, kwargs)] = table
    return {
        **bundle,
        "semantic_select": {"tables": tables, "floor": settings["floor"], "delta": settings["delta"]},
    }


def validate_selection(trace: dict, result: dict | list) -> None:
    """Reject unfiltered evidence even when a program also called select."""
    selected = {
        fid
        for line in trace["lines"]
        for call in line.get("calls", [])
        if call["operation"] == "select"
        for item in call["output"]
        for fid in item.get("fact_ids", [])
    }
    items = result if isinstance(result, list) else [result]
    returned = {fid for item in items for fid in item.get("fact_ids", [])}
    if not returned.issubset(selected):
        raise ProgramValidationError(
            "Final evidence contains facts that bypassed select; union only select results"
        )
