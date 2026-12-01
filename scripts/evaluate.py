"""Run a labelled retrieval and answer evaluation for Ví Giải Đáp."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from time import perf_counter


MODE_NAMES = ("bm25", "dense", "hybrid", "rerank")
OUTCOMES = {"answer", "abstain", "clarify"}
DEFAULT_CASES = Path(__file__).resolve().parents[1] / "data" / "evaluation.jsonl"


@dataclass(frozen=True)
class Case:
    id: str
    split: str
    question: str
    expected: str
    tags: tuple[str, ...]
    source_groups: tuple[tuple[str, ...], ...]
    reference: str
    keypoint_groups: tuple[tuple[str, ...], ...]
    clarification_terms: tuple[str, ...]


def normalize(value: str) -> str:
    lowered = unicodedata.normalize("NFD", value.casefold().replace("đ", "d"))
    folded = "".join(ch for ch in lowered if unicodedata.category(ch) != "Mn")
    return " ".join(re.findall(r"[a-z0-9]+", folded))


def load_cases(path: Path) -> list[Case]:
    cases = []
    seen_ids = set()
    seen_questions = set()
    with path.open(encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                case = Case(
                    id=raw["id"], split=raw["split"], question=raw["question"],
                    expected=raw["expected"], tags=tuple(raw["tags"]),
                    source_groups=tuple(tuple(group) for group in raw.get("source_groups", [])),
                    reference=raw["reference"],
                    keypoint_groups=tuple(tuple(group) for group in raw.get("keypoint_groups", [])),
                    clarification_terms=tuple(raw.get("clarification_terms", [])),
                )
                question_key = normalize(case.question)
                if not case.id or not question_key or not case.reference or not case.tags:
                    raise ValueError("id, question, reference and tags must be populated")
                if case.id in seen_ids or question_key in seen_questions:
                    raise ValueError("duplicate ID or normalized question")
                if case.split not in {"dev", "test"} or case.expected not in OUTCOMES:
                    raise ValueError("unknown split or outcome")
                if case.expected == "answer" and (not case.source_groups or not case.keypoint_groups):
                    raise ValueError("answer cases need source_groups and keypoint_groups")
                if case.expected != "answer" and (case.source_groups or case.keypoint_groups):
                    raise ValueError("non-answer cases may not supply answer evidence")
                if (case.expected == "clarify") != bool(case.clarification_terms):
                    raise ValueError("only clarify cases should provide clarification_terms")
                if any(not group or any(not value.strip() for value in group)
                       for group in case.source_groups + case.keypoint_groups):
                    raise ValueError("expected groups may not be empty")
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            seen_ids.add(case.id)
            seen_questions.add(question_key)
            cases.append(case)
    if not cases:
        raise ValueError(f"No evaluation cases in {path}")
    return cases


def hit_groups(values: set[str], groups: tuple[tuple[str, ...], ...]) -> float:
    return sum(not values.isdisjoint(group) for group in groups) / len(groups)


def retrieval_metrics(case: Case, ranked_sources: list[str], k: int) -> dict[str, float]:
    top = ranked_sources[:k]
    acceptable = {source for group in case.source_groups for source in group}
    recall = hit_groups(set(top), case.source_groups)
    first = next((rank for rank, source in enumerate(top, 1) if source in acceptable), None)
    return {"recall": recall, "complete_evidence": float(recall == 1), "reciprocal_rank": 1 / first if first else 0.0}


def contains_phrase(text: str, phrase: str) -> bool:
    return f" {normalize(phrase)} " in f" {text} "


def answer_metrics(case: Case, status: str, answer: str, cited_sources: set[str]) -> dict[str, float]:
    if case.expected == "abstain":
        return {"correct_abstention": float(status == "abstained")}

    normalized = normalize(answer)
    if case.expected == "clarify":
        explicit_question = "?" in answer or any(
            contains_phrase(normalized, phrase) for phrase in ("cho biết", "cho mình biết", "bạn có thể nói rõ")
        )
        covers_missing_detail = any(contains_phrase(normalized, term) for term in case.clarification_terms)
        return {"correct_clarification_proxy": float(status == "abstained" and explicit_question and covers_missing_detail)}

    acceptable = {source for group in case.source_groups for source in group}
    keypoints = sum(any(contains_phrase(normalized, alias) for alias in group) for group in case.keypoint_groups)
    answered = status == "answered"
    return {
        "answered": float(answered),
        "citation_recall": hit_groups(cited_sources, case.source_groups) if answered else 0.0,
        "citation_precision": (len(acceptable & cited_sources) / len(cited_sources)) if answered and cited_sources else 0.0,
        "keypoint_proxy": (keypoints / len(case.keypoint_groups)) if answered else 0.0,
    }


def p95(samples: list[float]) -> float | None:
    if not samples:
        return None
    ranked = sorted(samples)
    return round(ranked[math.ceil(len(ranked) * 0.95) - 1], 3)


def summarize(rows: list[dict]) -> dict:
    metrics = {
        key: round(fmean([row["metrics"][key] for row in rows if key in row["metrics"]]), 4)
        for key in sorted({key for row in rows for key in row["metrics"]})
    }
    return {
        "cases": len(rows),
        "outcomes": dict(Counter(row["expected"] for row in rows)),
        "metrics": metrics,
        "p95_retrieval_ms": p95([row["retrieval_ms"] for row in rows]),
        "p95_end_to_end_ms": p95([row["total_ms"] for row in rows if "total_ms" in row]),
        "generation_modes": dict(Counter(row["generation_mode"] for row in rows if "generation_mode" in row)),
    }


def evaluate(engine, cases: list[Case], mode: str, k: int, with_answers: bool) -> dict:
    # Warm retrieval once per configuration so lazy model/index startup is outside p95.
    engine.retrieve(cases[0].question, mode, top_k=k)
    rows = []
    for case in cases:
        start = perf_counter()
        hits = engine.retrieve(case.question, mode, top_k=k)
        retrieval_ms = (perf_counter() - start) * 1_000
        ranked = [hit.chunk.source_id for hit in hits]
        metrics = retrieval_metrics(case, ranked, k) if case.expected == "answer" else {}
        row = {
            "id": case.id, "question": case.question, "expected": case.expected,
            "reference": case.reference, "tags": list(case.tags),
            "source_groups": case.source_groups, "ranked_sources": ranked,
            "ranked_chunks": [hit.chunk.chunk_id for hit in hits],
            "retrieval_ms": round(retrieval_ms, 3), "metrics": metrics,
        }
        if with_answers:
            result = engine.ask(case.question, mode)
            cited = {citation.source_id for citation in result.citations}
            metrics.update(answer_metrics(case, result.status, result.answer, cited))
            if case.expected != "answer":
                metrics["nonanswer_answered_rate"] = float(result.status == "answered")
            row.update(
                status=result.status, answer=result.answer, cited_sources=sorted(cited),
                reason=result.reason, generation_mode=result.generation_mode, total_ms=result.timings_ms.total,
            )
        rows.append(row)

    result = summarize(rows)
    result["by_tag"] = {
        tag: summarize([row for row in rows if tag in row["tags"]])
        for tag in sorted({tag for row in rows for tag in row["tags"]})
    }
    result["examples"] = rows
    return result


def markdown_report(report: dict) -> str:
    columns = [
        (f"Recall@{report['k']}", "recall"),
        (f"All evidence@{report['k']}", "complete_evidence"),
        (f"MRR@{report['k']}", "reciprocal_rank"),
        ("Citation recall", "citation_recall"),
        ("Citation precision", "citation_precision"),
        ("Keypoint proxy", "keypoint_proxy"),
        ("Abstention", "correct_abstention"),
        ("Clarification proxy", "correct_clarification_proxy"),
        ("Non-answer answered", "nonanswer_answered_rate"),
    ]
    if not report["with_answers"]:
        columns = columns[:3]
    header = ["Mode", "Cases", *(label for label, _ in columns), "Retrieval p95 (ms)"]
    if report["with_answers"]:
        header.append("End-to-end p95 (ms)")
        header.append("Generation modes")
    rows = [
        "# Ví Giải Đáp evaluation", "", f"- Split `{report['split']}`",
        f"- Cases {report['cases']}", f"- Generated {report['generated_at']} (UTC)", "",
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for mode, summary in report["modes"].items():
        values = [mode, str(summary["cases"])]
        for _, key in columns:
            value = summary["metrics"].get(key)
            values.append(f"{value:.1%}" if value is not None else "—")
        values.append(f"{summary['p95_retrieval_ms']:.2f}")
        if report["with_answers"]:
            values.append(f"{summary['p95_end_to_end_ms']:.2f}")
            values.append(", ".join(f"{name} ({count})" for name, count in summary["generation_modes"].items()))
        rows.append("| " + " | ".join(values) + " |")
    rows.extend(["", "Keypoint and clarification scores are text heuristics. See `docs/EVALUATION.md`.", ""])
    return "\n".join(rows)


def write_report(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--split", choices=("dev", "test", "all"), default="test")
    parser.add_argument("--modes", nargs="+", choices=MODE_NAMES, help="Default: all enabled modes")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--json", type=Path, help="Save configuration, aggregate and per-case results")
    parser.add_argument("--markdown", type=Path, help="Save the summary table")
    args = parser.parse_args()
    if not 1 <= args.top_k <= 20:
        parser.error("--top-k must be between 1 and 20")

    from wallet_rag.config import Settings
    from wallet_rag.engine import build_engine

    settings = Settings.from_env()
    cases = [case for case in load_cases(args.data) if args.split in {case.split, "all"}]
    if not cases:
        parser.error(f"No cases for split {args.split!r}")
    with_answers = not args.retrieval_only
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": args.split, "k": args.top_k, "with_answers": with_answers,
        "cases": len(cases), "modes": {},
        "reproducibility": {
            "cases_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
            "sources_sha256": hashlib.sha256(settings.sources_path.read_bytes()).hexdigest(),
            "python": platform.python_version(), "platform": platform.platform(),
            "onnx_threads": settings.onnx_threads,
            "gemini_configured": bool(settings.gemini_api_key),
            "gemini_model": settings.gemini_model if settings.gemini_api_key else None,
        },
    }
    engine = build_engine(settings)
    try:
        available = engine.retriever.available_modes
        modes = tuple(dict.fromkeys(args.modes or available))
        if unavailable := set(modes) - set(available):
            parser.error(f"Modes not enabled: {', '.join(sorted(unavailable))}. Available: {', '.join(available)}")
        expected_sources = {source for case in cases for group in case.source_groups for source in group}
        if missing := expected_sources - {source.source_id for source in engine.sources}:
            parser.error(f"Labelled sources missing from the corpus: {', '.join(sorted(missing))}")
        for mode in modes:
            report["modes"][mode] = evaluate(engine, cases, mode, args.top_k, with_answers)
    finally:
        engine.close()
    summary = markdown_report(report)
    print(summary)
    if args.json:
        write_report(args.json, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if args.markdown:
        write_report(args.markdown, summary)


if __name__ == "__main__":
    main()
