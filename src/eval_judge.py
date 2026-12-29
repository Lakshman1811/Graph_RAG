#!/usr/bin/env python3
"""
GraphRAG Phase 6: Evaluation of global search, local search and plain RAG.

Questions: the UltraDomain agriculture benchmark questions whose source document is
inside the indexed chunks (89 of 100).

Methods:
- naive_rag  dense chunk retrieval (flat index), chunks only
- local      PPR re-ranking + HNSW, chunks + graph context with PathRAG paths
- global     map-reduce over the C1 community summaries

Each pair of methods is judged blind by an LLM on the GraphRAG paper's criteria
(comprehensiveness, diversity, empowerment, directness) plus an overall verdict, in both
presentation orders to cancel position bias. Every LLM call is cached under data/eval/,
so an interrupted run resumes where it stopped.

Usage:
    python src/eval_judge.py
"""

import os
import sys
import json
import time
import argparse
import itertools
from typing import Any, Dict, List

import numpy as np
from pydantic import BaseModel, Field

import evaluate as ev
import global_search as gs
import local_search as ls
from extraction import load_api_keys, load_dotenv

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_SCRIPT_DIR)
RAW_FILE = os.path.join(REPO_ROOT, "data", "raw", "agriculture.jsonl")
EVAL_DIR = ev.EVAL_DIR

METHODS = ["naive_rag", "local", "global"]
CRITERIA = ["comprehensiveness", "diversity", "empowerment", "directness", "overall"]


class PairJudgment(BaseModel):
    comprehensiveness: ev.Verdict = Field(description="Which answer provides more detail covering all aspects of the question")
    diversity: ev.Verdict = Field(description="Which answer is more varied and rich in perspectives and insights")
    empowerment: ev.Verdict = Field(description="Which answer better helps the reader understand the topic and make informed judgments")
    directness: ev.Verdict = Field(description="Which answer addresses the question more specifically and clearly")
    overall: ev.Verdict = Field(description="Which answer is better overall, considering all four criteria")


JUDGE_PROMPT = """You are an impartial judge comparing two answers to the same question about agriculture.

Evaluate the answers on these criteria, choosing "A", "B" or "tie" for each:
- comprehensiveness: How much detail does the answer provide to cover all aspects and details of the question?
- diversity: How varied and rich is the answer in providing different perspectives and insights on the question?
- empowerment: How well does the answer help the reader understand and make informed judgments about the topic?
- directness: How specifically and clearly does the answer address the question?
- overall: Which answer is better overall, considering the four criteria above?

Judge the content, not the formatting. Ignore citation markers such as [chunk_123] or [c1_45].

QUESTION: {question}

ANSWER A:
{answer_a}

ANSWER B:
{answer_b}
"""


def load_benchmark_questions(searcher: "ls.LocalSearch") -> List[Dict[str, Any]]:
    """UltraDomain questions whose source document has chunks in the index."""
    indexed_docs = {searcher.chunks[c]["source_doc"].split("#")[1] for c in searcher.chunk_ids}
    questions = []
    with open(RAW_FILE, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if str(record["context_id"]) in indexed_docs and str(record.get("input", "")).strip():
                questions.append({
                    "id": f"ud:{record['_id']}",
                    "question": record["input"].strip(),
                    "reference_answer": str(record.get("answers", "")),
                })
    return sorted(questions, key=lambda q: q["id"])


def run_answers(searcher, questions, vectors, keys, args) -> Dict[str, Dict[str, Any]]:
    """Answers per (method, question): local and naive via cached parallel calls, global via map-reduce."""
    answers: Dict[str, Dict[str, Any]] = {}

    prompts, stats = {}, {}
    for q in questions:
        qv = vectors[q["id"]]
        hits, _ = searcher.retrieve_vector(qv, q["question"], args.k, "dense", "flat")
        retrieved = [{"chunk_id": c, "score": s, "text": searcher.chunks[c]["text"]} for c, s in hits]
        prompts[f"naive_rag|{q['id']}"], _, stats[f"naive_rag|{q['id']}"] = searcher.build_prompt(q["question"], retrieved, use_graph=False)

        hits, ppr = searcher.retrieve_vector(qv, q["question"], args.k, "ppr", "hnsw")
        retrieved = [{"chunk_id": c, "score": s, "text": searcher.chunks[c]["text"]} for c, s in hits]
        prompts[f"local|{q['id']}"], _, stats[f"local|{q['id']}"] = searcher.build_prompt(
            q["question"], retrieved, use_graph=True, graph_mode="pathrag", ppr=ppr)
    generated = ev.map_llm(prompts, keys, ls.Answer, os.path.join(EVAL_DIR, "phase6_local_answers.json"), args, "naive+local answers")
    for key, result in generated.items():
        answers[key] = {"answer": result["answer"], "prompt_tokens": stats[key]["prompt_tokens"]}

    cache_path = os.path.join(EVAL_DIR, "phase6_global_answers.json")
    cache = ev.load_json(cache_path, {})
    searcher_g = gs.GlobalSearch(keys, model=args.model, delay_per_key=args.delay_per_key)
    todo = [q for q in questions if q["id"] not in cache]
    print(f"global answers: {len(questions) - len(todo)} cached, {len(todo)} to run")
    for i, q in enumerate(todo, 1):
        try:
            result = searcher_g.search(q["question"], level=args.global_level)
        except Exception as e:
            ev.save_json(cache_path, cache)
            raise SystemExit(f"global search stopped at {q['id']} ({e}); re-run to resume.")
        cache[q["id"]] = {k: result[k] for k in ("answer", "llm_calls", "points_used", "seconds")}
        ev.save_json(cache_path, cache)
        if i % 10 == 0 or i == len(todo):
            print(f"  global answers: {i}/{len(todo)}")
    for q in questions:
        answers[f"global|{q['id']}"] = cache[q["id"]]
    return answers


def run_judgments(questions, answers, keys, args) -> Dict[str, Dict[str, Any]]:
    prompts = {}
    for q in questions:
        for m1, m2 in itertools.combinations(METHODS, 2):
            a1, a2 = answers[f"{m1}|{q['id']}"]["answer"], answers[f"{m2}|{q['id']}"]["answer"]
            prompts[f"{m1}>{m2}|A|{q['id']}"] = JUDGE_PROMPT.format(question=q["question"], answer_a=a1, answer_b=a2)
            prompts[f"{m1}>{m2}|B|{q['id']}"] = JUDGE_PROMPT.format(question=q["question"], answer_a=a2, answer_b=a1)
    return ev.map_llm(prompts, keys, PairJudgment, os.path.join(EVAL_DIR, "phase6_judgments.json"), args, "judgments")


def tally(judgments: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Per pair and criterion: wins for each method and ties, over both presentation orders."""
    results: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for jid, verdict in judgments.items():
        pair, order, _ = jid.split("|", 2)
        m1, m2 = pair.split(">")
        first = m1 if order == "A" else m2  # the method shown as answer A
        second = m2 if order == "A" else m1
        for c in CRITERIA:
            cell = results.setdefault(pair, {}).setdefault(c, {m1: 0, m2: 0, "tie": 0})
            choice = str(verdict.get(c, "tie"))
            cell["tie" if choice == "tie" else (first if choice == "A" else second)] += 1
    for pair, by_criterion in results.items():
        m1, m2 = pair.split(">")
        for cell in by_criterion.values():
            n = cell[m1] + cell[m2] + cell["tie"]
            cell["n"] = n
            cell[f"{m1}_win_rate"] = round((cell[m1] + 0.5 * cell["tie"]) / n, 4)
    return results


def write_report(questions, answers, results, args) -> None:
    lengths = {m: int(np.mean([len(ls._TOKENIZER.encode(answers[f"{m}|{q['id']}"]["answer"])) for q in questions])) for m in METHODS}
    global_calls = np.mean([answers[f"global|{q['id']}"]["llm_calls"] for q in questions])
    lines = [
        "# Phase 6: global vs local vs plain RAG", "",
        f"{len(questions)} UltraDomain agriculture benchmark questions (those whose source document is in the index). "
        f"Answers and judge: {args.backend}:{args.model}. Each pair is judged blind in both answer orders "
        f"({2 * len(questions)} judgments per pair); a tie counts as half a win.", "",
        "| Method | What it uses | LLM calls / question | Avg answer length (tokens) |",
        "| :--- | :--- | :---: | :---: |",
        f"| naive_rag | top-{args.k} chunks by embedding similarity | 1 | {lengths['naive_rag']} |",
        f"| local | PPR + HNSW top-{args.k} chunks, entities, PathRAG paths, community reports | 1 | {lengths['local']} |",
        f"| global | map-reduce over {args.global_level} community summaries | {global_calls:.1f} | {lengths['global']} |",
    ]
    for pair, by_criterion in results.items():
        m1, m2 = pair.split(">")
        lines += ["", f"## {m1} vs {m2}", "",
                  f"| Criterion | {m1} wins | {m2} wins | Ties | {m1} win rate |",
                  "| :--- | :---: | :---: | :---: | :---: |"]
        for c in CRITERIA:
            cell = by_criterion[c]
            lines.append(f"| {c} | {cell[m1]} | {cell[m2]} | {cell['tie']} | {cell[f'{m1}_win_rate']:.1%} |")
    lines += ["", "LLM judges tend to prefer longer answers; compare with the answer lengths above."]
    with open(os.path.join(EVAL_DIR, "phase6_results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="GraphRAG Phase 6: LLM-as-judge comparison of global, local and plain RAG.")
    parser.add_argument("--k", type=int, default=8, help="Chunks per answer for naive and local (default: 8)")
    parser.add_argument("--global-level", default="C1", choices=["C0", "C1", "C2"], help="Community level for global search")
    parser.add_argument("--max-questions", type=int, default=None, help="Use only the first N questions (for a quick trial)")
    parser.add_argument("--backend", choices=["gemini", "openai"], default="gemini")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--delay-per-key", type=float, default=4.0)
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    load_dotenv()
    os.makedirs(EVAL_DIR, exist_ok=True)

    keys = load_api_keys()
    searcher = ls.LocalSearch(keys, model=args.model)
    tuned = ev.load_json(os.path.join(EVAL_DIR, "results.json"), {})
    if "retrieval" in tuned:
        searcher.ppr_beta = tuned["retrieval"]["ppr_beta"]
    if "context" in tuned:
        searcher.path_theta = tuned["context"]["path_theta"]
    print(f"Local search settings: ppr_beta={searcher.ppr_beta}, path_theta={searcher.path_theta}")

    questions = load_benchmark_questions(searcher)[:args.max_questions]
    print(f"{len(questions)} benchmark questions")
    vectors = ev.embed_questions(questions, keys)
    answers = run_answers(searcher, questions, vectors, keys, args)
    judgments = run_judgments(questions, answers, keys, args)
    results = tally(judgments)

    for pair, by_criterion in results.items():
        m1, m2 = pair.split(">")
        print(f"\n{m1} vs {m2}")
        for c in CRITERIA:
            cell = by_criterion[c]
            print(f"  {c:17} {m1} {cell[m1]:>3} | {m2} {cell[m2]:>3} | tie {cell['tie']:>3} -> {m1} win rate {cell[f'{m1}_win_rate']:.1%}")
    ev.save_json(os.path.join(EVAL_DIR, "phase6_results.json"), {"n_questions": len(questions), "pairs": results})
    write_report(questions, answers, results, args)
    print(f"\nWrote {os.path.join(EVAL_DIR, 'phase6_results.md')}")


if __name__ == "__main__":
    main()
