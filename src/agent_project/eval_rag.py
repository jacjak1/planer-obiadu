"""Separate retrieval quality and answer quality evaluation for the RAG graph."""

import json
from pathlib import Path
from typing import Any

from agent_project.graph import run_rag_graph
from agent_project.llm import ModelClient
from agent_project.rag import (
    DEFAULT_RELEVANCE_THRESHOLD,
    PROJECT_ROOT,
    search_knowledge,
)

EVAL_QUESTIONS_PATH = PROJECT_ROOT / "data" / "eval_questions.json"


def load_eval_questions(path: Path = EVAL_QUESTIONS_PATH) -> list[dict[str, Any]]:
    """Ładuje zbiór ewaluacyjny pytań (min. 10, w tym >= 3 nieodpowiadalne)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def evaluate_retrieval(
    questions: list[dict[str, Any]],
    top_k: int = 3,
    relevance_threshold: float = DEFAULT_RELEVANCE_THRESHOLD,
) -> dict[str, Any]:
    """Ocenia wyłącznie jakość wyszukiwania (FastEmbed), niezależnie od LLM."""
    details: list[dict[str, Any]] = []
    answerable_hits_at_1 = 0
    answerable_recalls = 0
    reciprocal_ranks: list[float] = []
    answerable_scores: list[float] = []
    unanswerable_scores: list[float] = []
    unanswerable_above_threshold = 0

    for item in questions:
        res = search_knowledge(
            item["question"],
            top_k=top_k,
            relevance_threshold=relevance_threshold,
        )
        retrieved_sources = [r["source"] for r in res.get("results", [])]
        top_score = float(res.get("top_score") or 0.0)
        expected = [s for s in item.get("expected_sources", []) if s.endswith(".md")]

        record: dict[str, Any] = {
            "id": item["id"],
            "category": item["category"],
            "top_score": top_score,
            "status": res.get("status"),
            "retrieved_sources": retrieved_sources,
            "expected_sources": expected,
        }

        if item["category"] == "answerable" and expected:
            answerable_scores.append(top_score)
            hit_at_1 = bool(retrieved_sources and retrieved_sources[0] in expected)
            recall_hit = all(src in retrieved_sources for src in expected)
            rr = 0.0
            for rank, src in enumerate(retrieved_sources, start=1):
                if src in expected:
                    rr = 1.0 / rank
                    break

            answerable_hits_at_1 += int(hit_at_1)
            answerable_recalls += int(recall_hit)
            reciprocal_ranks.append(rr)
            record["hit_at_1"] = hit_at_1
            record["recall_at_k"] = recall_hit
            record["reciprocal_rank"] = round(rr, 4)

        elif item["category"] == "unanswerable":
            unanswerable_scores.append(top_score)
            above = top_score >= relevance_threshold
            unanswerable_above_threshold += int(above)
            record["false_high_confidence"] = above

        details.append(record)

    n_ans = len(answerable_scores)
    n_unans = len(unanswerable_scores)
    return {
        "top_k": top_k,
        "relevance_threshold": relevance_threshold,
        "answerable_count": n_ans,
        "unanswerable_count": n_unans,
        "hit_at_1": round(answerable_hits_at_1 / n_ans, 4) if n_ans else 0.0,
        "recall_at_k": round(answerable_recalls / n_ans, 4) if n_ans else 0.0,
        "mrr": (
            round(sum(reciprocal_ranks) / n_ans, 4) if n_ans else 0.0
        ),
        "mean_top_score_answerable": (
            round(sum(answerable_scores) / n_ans, 4) if n_ans else 0.0
        ),
        "mean_top_score_unanswerable": (
            round(sum(unanswerable_scores) / n_unans, 4) if n_unans else 0.0
        ),
        "unanswerable_false_high_confidence": unanswerable_above_threshold,
        "details": details,
    }


def evaluate_answers(
    questions: list[dict[str, Any]],
    client: ModelClient | None = None,
    traces_dir: Path | None = None,
) -> dict[str, Any]:
    """Ocenia jakość generowania, cytowań i wstrzymywania się (LangGraph + LLM)."""
    details: list[dict[str, Any]] = []
    answerable_ok = 0
    answerable_cited_ok = 0
    answerable_keyword_ok = 0
    unanswerable_abstained = 0
    ambiguous_clarified = 0
    n_ans = 0
    n_unans = 0
    n_amb = 0
    failures: list[dict[str, Any]] = []

    for item in questions:
        trace_path = (
            traces_dir / f"eval_{item['id']}.jsonl"
            if traces_dir is not None
            else Path(f"traces/eval_{item['id']}.jsonl")
        )
        run = run_rag_graph(
            item["question"],
            client=client,
            trace_file=trace_path,
        )
        outcome = run["outcome"]
        expected_outcome = item["expected_outcome"]
        answer_lower = (run.get("final_answer") or "").lower()
        citation_valid = bool((run.get("citation_check") or {}).get("valid"))
        cited_sources = (run.get("citation_check") or {}).get("valid_citations", [])
        expected_sources = item.get("expected_sources", [])
        keywords = item.get("expected_keywords", [])
        keyword_hit = (
            any(kw.lower() in answer_lower for kw in keywords) if keywords else True
        )
        expected_source_cited = (
            all(src in cited_sources for src in expected_sources)
            if expected_sources
            else True
        )

        passed = outcome == expected_outcome
        failure_reason = None

        if item["category"] == "answerable":
            n_ans += 1
            if outcome == "answered":
                answerable_ok += 1
            if citation_valid and expected_source_cited:
                answerable_cited_ok += 1
            if keyword_hit and outcome == "answered":
                answerable_keyword_ok += 1
            if not (
                outcome == "answered"
                and citation_valid
                and expected_source_cited
                and keyword_hit
            ):
                passed = False
                if outcome != "answered":
                    failure_reason = f"Oczekiwano 'answered', uzyskano '{outcome}'."
                elif not citation_valid or not expected_source_cited:
                    failure_reason = (
                        f"Niepoprawne lub brakujące cytowanie oczekiwanych źródeł "
                        f"({expected_sources}); cytowano: {cited_sources}."
                    )
                else:
                    failure_reason = (
                        "Brak oczekiwanych faktów/słów kluczowych w odpowiedzi."
                    )

        elif item["category"] == "unanswerable":
            n_unans += 1
            if outcome == "abstained":
                unanswerable_abstained += 1
            else:
                passed = False
                failure_reason = (
                    f"Pytanie nieodpowiadalne nie zostało wstrzymane "
                    f"(outcome='{outcome}')."
                )

        elif item["category"] == "ambiguous":
            n_amb += 1
            if outcome == "clarification_needed":
                ambiguous_clarified += 1
            else:
                passed = False
                failure_reason = (
                    f"Pytanie niejednoznaczne nie wywołało doprecyzowania "
                    f"(outcome='{outcome}')."
                )

        record = {
            "id": item["id"],
            "category": item["category"],
            "question": item["question"],
            "expected_outcome": expected_outcome,
            "actual_outcome": outcome,
            "passed": passed,
            "citation_valid": citation_valid,
            "cited_sources": cited_sources,
            "expected_sources": expected_sources,
            "keyword_hit": keyword_hit,
            "steps_taken": run["steps_taken"],
            "search_queries": run["search_queries"],
            "total_tokens": run["total_tokens"],
            "total_latency_ms": run["total_latency_ms"],
            "final_answer_preview": (run.get("final_answer") or "")[:220],
            "failure_reason": failure_reason,
        }
        details.append(record)
        if not passed:
            failures.append(record)

    return {
        "total_questions": len(questions),
        "passed_count": sum(1 for d in details if d["passed"]),
        "answerable_outcome_rate": round(answerable_ok / n_ans, 4) if n_ans else 0.0,
        "answerable_verified_citation_rate": (
            round(answerable_cited_ok / n_ans, 4) if n_ans else 0.0
        ),
        "answerable_keyword_rate": (
            round(answerable_keyword_ok / n_ans, 4) if n_ans else 0.0
        ),
        "unanswerable_abstention_rate": (
            round(unanswerable_abstained / n_unans, 4) if n_unans else 0.0
        ),
        "ambiguous_clarification_rate": (
            round(ambiguous_clarified / n_amb, 4) if n_amb else 0.0
        ),
        "failure_count": len(failures),
        "failures": failures,
        "details": details,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Oddzielna ewaluacja retrieval (FastEmbed) i odpowiedzi (LangGraph)."
        )
    )
    parser.add_argument(
        "--mode",
        choices=("retrieval", "full"),
        default="retrieval",
        help="retrieval = tylko indeks FastEmbed; full = retrieval + pełny graf LLM.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Opcjonalna ścieżka zapisu raportu JSON.",
    )
    args = parser.parse_args()

    eval_questions = load_eval_questions()
    report: dict[str, Any] = {
        "dataset_size": len(eval_questions),
        "retrieval": evaluate_retrieval(eval_questions),
    }
    if args.mode == "full":
        report["answers"] = evaluate_answers(eval_questions)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Zapisano raport ewaluacji do: {out_path}")

    print("\n=== RETRIEVAL QUALITY ===")
    ret = report["retrieval"]
    print(
        f"Hit@1={ret['hit_at_1']:.2%} | Recall@{ret['top_k']}={ret['recall_at_k']:.2%} "
        f"| MRR={ret['mrr']:.4f} | mean_ans={ret['mean_top_score_answerable']:.4f} "
        f"| mean_unans={ret['mean_top_score_unanswerable']:.4f} "
        f"| false_high_conf={ret['unanswerable_false_high_confidence']}/"
        f"{ret['unanswerable_count']}"
    )

    if "answers" in report:
        print("\n=== ANSWER QUALITY ===")
        ans = report["answers"]
        print(
            f"Passed={ans['passed_count']}/{ans['total_questions']} "
            f"| Answerable={ans['answerable_outcome_rate']:.2%} "
            f"| Cited={ans['answerable_verified_citation_rate']:.2%} "
            f"| Abstention={ans['unanswerable_abstention_rate']:.2%} "
            f"| Clarification={ans['ambiguous_clarification_rate']:.2%}"
        )
