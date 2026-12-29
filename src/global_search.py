#!/usr/bin/env python3
"""
GraphRAG Phase 5a: Global Search (map-reduce over community summaries).

Answers broad, corpus-wide questions ("What are the main themes in ...?") from the
Phase 4 community reports instead of individual chunks:
1. Map: the reports of one hierarchy level are packed into batches; for each batch
   the LLM extracts the key points relevant to the question, each with a
   helpfulness score from 0 to 100.
2. Reduce: the highest-scoring points across all batches are combined by the LLM
   into one final answer that cites community ids.

Usage:
    python src/global_search.py "What are the main challenges in sustainable agriculture?"
    python src/global_search.py "..." --level C0     # 38 reports: fastest, least detailed
"""

import os
import sys
import json
import time
import argparse
import concurrent.futures
from typing import Any, Dict, List

from pydantic import BaseModel, Field

from extraction import (
    generate_with_retry,
    is_fatal_error,
    load_backend_keys,
    load_dotenv,
    make_generator,
    response_json_schema,
)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_SCRIPT_DIR)
DEFAULT_SUMMARIES = os.path.join(REPO_ROOT, "data", "community_summaries.json")


class KeyPoint(BaseModel):
    description: str = Field(description="A key point that helps answer the question, citing community ids in square brackets")
    score: int = Field(description="How helpful this point is for answering the question, from 0 (not at all) to 100 (essential)")


class MapResult(BaseModel):
    points: List[KeyPoint]


class Answer(BaseModel):
    answer: str = Field(description="The final answer in Markdown, citing community ids in square brackets")


MAP_PROMPT = """You are an expert in agriculture helping answer a question from summaries of communities
in a knowledge graph built from agriculture documents.

Using only the community reports below, list the key points that help answer the question.
- Each point should be a self-contained statement with concrete facts and named entities.
- Cite the community ids each point comes from in square brackets, e.g. [c1_23].
- Give each point a helpfulness score from 0 to 100.
- If the reports contain nothing relevant, return an empty list of points.

QUESTION: {question}

COMMUNITY REPORTS:
{reports}
"""

REDUCE_PROMPT = """You are an expert in agriculture answering a question for a reader.

Below are key points gathered from many community reports of a knowledge graph built from
agriculture documents, ordered from most to least helpful. Write a comprehensive, well-organized
answer to the question that synthesizes these points.
- Use Markdown with short sections or bullet points where they help.
- Keep the community id citations (e.g. [c1_23]) from the points you use.
- Use only the information in the points; if they do not answer the question, say so.

QUESTION: {question}

KEY POINTS:
{points}
"""


def load_reports(path: str, level: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run `python src/community.py` first.")
    with open(path, "r", encoding="utf-8") as f:
        summaries = json.load(f)
    if level not in summaries:
        raise ValueError(f"Level {level} not in {path}; available: {', '.join(summaries)}")
    return summaries[level]


def pack_batches(reports: List[Dict[str, Any]], max_chars: int) -> List[List[Dict[str, Any]]]:
    """Packs reports (largest communities first) into batches under a character budget."""
    batches: List[List[Dict[str, Any]]] = [[]]
    used = 0
    for report in sorted(reports, key=lambda r: (-r["size"], r["community_id"])):
        length = len(report["title"]) + len(report["summary"]) + 40
        if batches[-1] and used + length > max_chars:
            batches.append([])
            used = 0
        batches[-1].append(report)
        used += length
    return batches


def format_reports(batch: List[Dict[str, Any]]) -> str:
    return "\n\n".join(
        f"[{r['community_id']}] {r['title']} ({r['size']} entities)\n{r['summary']}" for r in batch
    )


class GlobalSearch:
    def __init__(
        self,
        keys: List[str],
        backend: str = "gemini",
        model: str = "gemini-3.5-flash-lite",
        base_url: str = "",
        summaries_path: str = DEFAULT_SUMMARIES,
        delay_per_key: float = 4.0,
    ):
        self.keys = keys
        self.backend, self.model, self.base_url = backend, model, base_url
        self.summaries_path = summaries_path
        self.delay_per_key = delay_per_key
        closed = backend == "openai"
        self.map_schema = response_json_schema(MapResult, closed)
        self.answer_schema = response_json_schema(Answer, closed)

    def _map(self, question: str, batches: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """Runs the map step, one worker thread per key, and returns all scored points."""

        def worker(thread_id: int, key: str, items: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
            generate = make_generator(self.backend, key, self.model, self.base_url, self.map_schema)
            points = []
            for batch in items:
                prompt = MAP_PROMPT.format(question=question, reports=format_reports(batch))
                try:
                    data = json.loads(generate_with_retry(generate, prompt, thread_id), strict=False)
                except Exception as e:
                    if is_fatal_error(e):
                        print(f"[Thread-{thread_id}] Fatal API error, stopping this worker: {e}", file=sys.stderr)
                        break
                    print(f"[Thread-{thread_id}] Map batch failed: {e}", file=sys.stderr)
                    continue
                for p in data.get("points") or []:
                    try:
                        score = max(0, min(100, int(p.get("score", 0))))
                    except (TypeError, ValueError):
                        score = 0
                    text = str(p.get("description") or "").strip()
                    if text and score > 0:
                        points.append({"description": text, "score": score})
                time.sleep(self.delay_per_key)
            return points

        slices = [batches[i::len(self.keys)] for i in range(len(self.keys))]
        points: List[Dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(self.keys)) as executor:
            futures = [executor.submit(worker, i, k, s) for i, (k, s) in enumerate(zip(self.keys, slices)) if s]
            for future in concurrent.futures.as_completed(futures):
                points.extend(future.result())
        return points

    def search(
        self,
        question: str,
        level: str = "C1",
        batch_chars: int = 30000,
        reduce_chars: int = 30000,
    ) -> Dict[str, Any]:
        reports = load_reports(self.summaries_path, level)
        batches = pack_batches(reports, batch_chars)
        start = time.time()
        points = sorted(self._map(question, batches), key=lambda p: -p["score"])

        selected, used = [], 0
        for p in points:
            line = f"- (score {p['score']}) {p['description']}"
            if selected and used + len(line) > reduce_chars:
                break
            selected.append(line)
            used += len(line) + 1

        if selected:
            generate = make_generator(self.backend, self.keys[0], self.model, self.base_url, self.answer_schema)
            prompt = REDUCE_PROMPT.format(question=question, points="\n".join(selected))
            answer = json.loads(generate_with_retry(generate, prompt, thread_id=0), strict=False)["answer"]
        else:
            answer = "The community reports do not contain information relevant to this question."

        return {
            "question": question,
            "method": "global",
            "level": level,
            "answer": answer,
            "reports_considered": len(reports),
            "map_batches": len(batches),
            "points_found": len(points),
            "points_used": len(selected),
            "llm_calls": len(batches) + (1 if selected else 0),
            "seconds": round(time.time() - start, 1),
        }


def main():
    parser = argparse.ArgumentParser(description="GraphRAG Phase 5a: Global search over community summaries.")
    parser.add_argument("question", help="Question to answer")
    parser.add_argument("--level", default="C1", choices=["C0", "C1", "C2"],
                        help="Community level: C0 (38, fastest), C1 (248, default), C2 (347, most detailed)")
    parser.add_argument("--batch-chars", type=int, default=30000, help="Character budget per map batch (default: 30000)")
    parser.add_argument("--json", action="store_true", help="Print the full result as JSON")
    parser.add_argument("--summaries", default=DEFAULT_SUMMARIES, help="Community summaries JSON")
    parser.add_argument("--backend", choices=["gemini", "openai"], default="gemini", help="LLM backend")
    parser.add_argument("--base-url", default="http://localhost:11434/v1", help="Base URL for --backend openai")
    parser.add_argument("--model", default=None, help="Model (default: gemini-3.5-flash-lite / qwen2.5:7b-instruct)")
    parser.add_argument("--api-keys", default=None, help="Comma-separated API keys (default: from .env)")
    parser.add_argument("--delay-per-key", type=float, default=None, help="Seconds between requests per key (default: 4.0 gemini, 0 openai)")
    args = parser.parse_args()

    load_dotenv()
    if args.model is None:
        args.model = "gemini-3.5-flash-lite" if args.backend == "gemini" else "qwen2.5:7b-instruct"
    if args.delay_per_key is None:
        args.delay_per_key = 4.0 if args.backend == "gemini" else 0.0

    searcher = GlobalSearch(
        load_backend_keys(args.backend, args.api_keys), args.backend, args.model, args.base_url,
        summaries_path=args.summaries, delay_per_key=args.delay_per_key,
    )
    result = searcher.search(args.question, level=args.level, batch_chars=args.batch_chars)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(result["answer"])
        print(f"\n[{result['level']}: {result['reports_considered']} reports in {result['map_batches']} batches, "
              f"{result['points_used']}/{result['points_found']} points used, {result['llm_calls']} LLM calls, "
              f"{result['seconds']}s]")


if __name__ == "__main__":
    main()
