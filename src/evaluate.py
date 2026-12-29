#!/usr/bin/env python3
"""
Evaluation of local search retrieval and context building.

Steps (each cached under data/eval/, so the run resumes after interruptions):
1. questions  Labelled questions generated from the indexed chunks:
              - single-hop: answerable from one chunk (gold = that chunk)
              - multi-hop:  needs two chunks that share an entity (gold = both chunks)
              split 30% dev / 70% test. Parameters are chosen on dev; numbers are reported on test.
2. embed      Question embeddings (one API call per question, reused by every configuration).
3. retrieval  Recall@10, MRR and search latency for flat vs HNSW and dense vs PPR re-ranking.
4. context    Graph-context size, redundancy (share of relationship facts that only repeat
              already-retrieved chunks) and gold-fact precision, 'relations' vs PathRAG paths.
5. answers    Answer quality, 'relations' vs PathRAG context, judged pairwise and blind by an
              LLM in both presentation orders against the gold passages.

Usage:
    python src/evaluate.py            # all steps
    python src/evaluate.py --steps retrieval,context
"""

import os
import sys
import json
import time
import enum
import random
import hashlib
import argparse
import threading
import concurrent.futures
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field

from extraction import generate_with_retry, is_fatal_error, load_api_keys, load_dotenv, make_generator, response_json_schema
import local_search as ls

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_SCRIPT_DIR)
EVAL_DIR = os.path.join(REPO_ROOT, "data", "eval")


# ---------------------------------------------------------------------------
# Schemas and prompts
# ---------------------------------------------------------------------------

class GeneratedQuestion(BaseModel):
    valid: bool = Field(description="False if no good question of the requested kind can be written from these passages")
    question: str = Field(description="The question")
    answer: str = Field(description="A short reference answer")


class Verdict(str, enum.Enum):
    A = "A"
    B = "B"
    tie = "tie"


CRITERIA = ["correctness", "comprehensiveness", "diversity", "empowerment", "directness", "overall"]


class Judgment(BaseModel):
    correctness: Verdict = Field(description="Which answer is more consistent with the reference passages, without unsupported claims")
    comprehensiveness: Verdict = Field(description="Which answer covers more of what the question asks")
    diversity: Verdict = Field(description="Which answer offers more varied, relevant perspectives and insights")
    empowerment: Verdict = Field(description="Which answer better helps the reader understand the topic and make judgments")
    directness: Verdict = Field(description="Which answer addresses the question more specifically and clearly")
    overall: Verdict = Field(description="Which answer is better overall")


SINGLE_PROMPT = """Below is a passage from an agriculture document.

Write ONE question that:
- can be answered from this passage alone, and needs this passage specifically;
- names the concrete entities, practices or facts involved;
- does not refer to "the passage", "the text", "the author" or "this document".
Also give a short reference answer. Set valid to false if the passage has no substantive content
(e.g. it is only a bibliography, index or table of contents).

PASSAGE:
{text}
"""

MULTI_PROMPT = """Below are two passages from agriculture documents. Both mention {entity}.

Write ONE question whose answer needs information from BOTH passages, for example by connecting
a fact from passage 1 with a fact from passage 2 through {entity}.
- Name the concrete entities involved.
- Do not refer to "the passages", "the text" or "the author".
Also give a short reference answer that uses both passages. Set valid to false if the passages
cannot be meaningfully combined into one question.

PASSAGE 1:
{text_a}

PASSAGE 2:
{text_b}
"""

JUDGE_PROMPT = """You are an impartial judge comparing two answers to the same question about agriculture.
Reference passages that contain the correct information are provided. For each criterion, decide
which answer is better ("A" or "B"), or "tie" if they are equally good. Judge content, not length:
a longer answer is only better if the extra content is correct and relevant.

QUESTION: {question}

REFERENCE PASSAGES:
{references}

ANSWER A:
{answer_a}

ANSWER B:
{answer_b}
"""


# ---------------------------------------------------------------------------
# Cached, parallel LLM calls
# ---------------------------------------------------------------------------

def load_json(path: str, default: Any) -> Any:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


def save_json(path: str, data: Any) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def map_llm(
    prompts: Dict[str, str],
    keys: List[str],
    schema_model: type,
    cache_path: str,
    args: argparse.Namespace,
    label: str,
) -> Dict[str, Dict[str, Any]]:
    """Runs prompts (id -> text) with one worker per key; results are cached by id and reused on re-runs."""
    cache: Dict[str, Dict[str, Any]] = load_json(cache_path, {})
    todo = [(i, p) for i, p in prompts.items() if i not in cache]
    print(f"{label}: {len(prompts) - len(todo)} cached, {len(todo)} to run")
    if not todo:
        return {i: cache[i] for i in prompts}
    schema = response_json_schema(schema_model, args.backend == "openai")
    lock = threading.Lock()
    done = [0]

    def worker(thread_id: int, key: str, items: List[Tuple[str, str]]) -> None:
        generate = make_generator(args.backend, key, args.model, args.base_url, schema)
        for item_id, prompt in items:
            try:
                result = json.loads(generate_with_retry(generate, prompt, thread_id), strict=False)
            except Exception as e:
                if is_fatal_error(e):
                    print(f"  [key {thread_id + 1}] fatal API error, stopping: {e}", file=sys.stderr)
                    return
                print(f"  [key {thread_id + 1}] {item_id} failed: {e}", file=sys.stderr)
                continue
            with lock:
                cache[item_id] = result
                done[0] += 1
                if done[0] % 10 == 0 or done[0] == len(todo):
                    save_json(cache_path, cache)
                    print(f"  {label}: {done[0]}/{len(todo)}")
            time.sleep(args.delay_per_key)

    slices = [todo[i::len(keys)] for i in range(len(keys))]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(keys)) as executor:
        for f in [executor.submit(worker, i, k, s) for i, (k, s) in enumerate(zip(keys, slices)) if s]:
            f.result()
    save_json(cache_path, cache)
    missing = [i for i in prompts if i not in cache]
    if missing:
        raise SystemExit(f"{label}: {len(missing)} call(s) did not complete; re-run the same command to resume.")
    return {i: cache[i] for i in prompts}


# ---------------------------------------------------------------------------
# Step 1: questions
# ---------------------------------------------------------------------------

def substantive(text: str, n_entities: int) -> bool:
    letters = sum(ch.isalpha() for ch in text)
    return len(text) > 1500 and letters / max(1, len(text)) > 0.7 and n_entities >= 5


def make_questions(searcher: "ls.LocalSearch", keys: List[str], args: argparse.Namespace) -> List[Dict[str, Any]]:
    rng = random.Random(args.seed)
    ids = searcher.chunk_ids
    good = [c for c in ids if substantive(searcher.chunks[c]["text"], len(searcher.entities_by_chunk.get(c, [])))]

    # Single-hop: one chunk each
    single = rng.sample(good, args.n_single)

    # Multi-hop: two non-overlapping chunks sharing a specific entity with a real relationship
    good_set = set(good)
    chunks_of: Dict[str, List[str]] = defaultdict(list)
    for c in good:
        for e in searcher.entities_by_chunk.get(c, []):
            chunks_of[e].append(c)
    has_info = {n for edge in searcher.egraph.informative for n in edge}
    bridge_entities = sorted(e for e, cs in chunks_of.items() if 3 <= len(cs) <= 30 and e in has_info)
    rng.shuffle(bridge_entities)
    pairs, used = [], set()
    for e in bridge_entities:
        cs = sorted(chunks_of[e], key=lambda c: searcher.chunk_pos[c])
        options = [(a, b) for i, a in enumerate(cs) for b in cs[i + 1:]
                   if abs(searcher.chunk_pos[a] - searcher.chunk_pos[b]) >= 3 and a not in used and b not in used]
        if options:
            a, b = rng.choice(options)
            pairs.append((e, a, b))
            used.update((a, b))
        if len(pairs) >= args.n_multi:
            break

    prompts = {f"single:{c}": SINGLE_PROMPT.format(text=searcher.chunks[c]["text"]) for c in single}
    prompts.update({
        f"multi:{a}+{b}": MULTI_PROMPT.format(entity=e, text_a=searcher.chunks[a]["text"], text_b=searcher.chunks[b]["text"])
        for e, a, b in pairs
    })
    bridge = {f"multi:{a}+{b}": e for e, a, b in pairs}
    generated = map_llm(prompts, keys, GeneratedQuestion, os.path.join(EVAL_DIR, "llm_questions.json"), args, "questions")

    questions = []
    for qid, g in generated.items():
        if not g.get("valid") or not str(g.get("question", "")).strip():
            continue
        kind, chunk_part = qid.split(":", 1)
        questions.append({
            "id": qid,
            "type": kind,
            "question": g["question"].strip(),
            "reference_answer": str(g.get("answer", "")).strip(),
            "gold_chunks": chunk_part.split("+"),
            "bridge_entity": bridge.get(qid),
        })
    # Stratified dev/test split
    for kind in ("single", "multi"):
        group = sorted((q for q in questions if q["type"] == kind), key=lambda q: q["id"])
        random.Random(args.seed).shuffle(group)
        cut = round(len(group) * args.dev_fraction)
        for i, q in enumerate(group):
            q["split"] = "dev" if i < cut else "test"
    questions.sort(key=lambda q: q["id"])
    save_json(os.path.join(EVAL_DIR, "questions.json"), questions)
    print(f"Questions: {sum(q['type'] == 'single' for q in questions)} single-hop, "
          f"{sum(q['type'] == 'multi' for q in questions)} multi-hop "
          f"({sum(q['split'] == 'dev' for q in questions)} dev / {sum(q['split'] == 'test' for q in questions)} test)")
    return questions


# ---------------------------------------------------------------------------
# Step 2: embeddings
# ---------------------------------------------------------------------------

def embed_questions(questions: List[Dict[str, Any]], keys: List[str]) -> Dict[str, np.ndarray]:
    path = os.path.join(EVAL_DIR, "query_vectors.npz")
    cache = dict(np.load(path)) if os.path.exists(path) else {}
    key_of = {q["id"]: hashlib.sha1(q["question"].encode()).hexdigest() for q in questions}
    todo = [q for q in questions if key_of[q["id"]] not in cache]
    print(f"embeddings: {len(questions) - len(todo)} cached, {len(todo)} to embed")
    for i, q in enumerate(todo, 1):
        cache[key_of[q["id"]]] = ls.embed_query(q["question"], keys)
        if i % 20 == 0 or i == len(todo):
            np.savez(path, **cache)
            print(f"  embedded {i}/{len(todo)}")
    return {q["id"]: cache[key_of[q["id"]]] for q in questions}


# ---------------------------------------------------------------------------
# Step 3: retrieval
# ---------------------------------------------------------------------------

RETRIEVAL_CONFIGS = [("dense", "flat"), ("dense", "hnsw"), ("ppr", "flat"), ("ppr", "hnsw")]


def retrieval_metrics(searcher, questions, vectors, retrieval, index, k=10, repeats=3) -> Dict[str, Any]:
    recalls, rr, latencies = [], [], []
    by_type = defaultdict(list)
    for q in questions:
        times = []
        for _ in range(repeats):
            t = time.perf_counter()
            hits, _ = searcher.retrieve_vector(vectors[q["id"]], q["question"], k, retrieval, index)
            times.append(1000 * (time.perf_counter() - t))
        latencies.append(min(times))
        ranked = [c for c, _ in hits]
        gold = set(q["gold_chunks"])
        recall = len(gold & set(ranked[:k])) / len(gold)
        recalls.append(recall)
        by_type[q["type"]].append(recall)
        rr.append(next((1.0 / (i + 1) for i, c in enumerate(ranked) if c in gold), 0.0))
    return {
        "recall@10": round(float(np.mean(recalls)), 4),
        "recall@10_single": round(float(np.mean(by_type["single"])), 4) if by_type["single"] else None,
        "recall@10_multi": round(float(np.mean(by_type["multi"])), 4) if by_type["multi"] else None,
        "mrr": round(float(np.mean(rr)), 4),
        "latency_ms_median": round(float(np.median(latencies)), 3),
        "latency_ms_p95": round(float(np.percentile(latencies, 95)), 3),
        "n": len(questions),
    }


def run_retrieval(searcher, questions, vectors, args) -> Dict[str, Any]:
    dev = [q for q in questions if q["split"] == "dev"]
    test = [q for q in questions if q["split"] == "test"]

    # Tune the PPR mixing weight on dev only
    tuning = {}
    for beta in (0.1, 0.2, 0.3, 0.4, 0.5):
        searcher.ppr_beta = beta
        tuning[beta] = retrieval_metrics(searcher, dev, vectors, "ppr", "hnsw", repeats=1)["recall@10"]
    best_beta = max(tuning, key=lambda b: (tuning[b], -b))
    searcher.ppr_beta = best_beta
    print(f"PPR beta on dev: {tuning} -> {best_beta}")

    # Warm-up so first-call effects do not distort latency
    for retrieval, index in RETRIEVAL_CONFIGS:
        retrieval_metrics(searcher, test[:5], vectors, retrieval, index, repeats=1)
    results = {f"{r}/{i}": retrieval_metrics(searcher, test, vectors, r, i, repeats=args.latency_repeats)
               for r, i in RETRIEVAL_CONFIGS}
    for name, m in results.items():
        print(f"  {name:11} recall@10={m['recall@10']:.3f} (single {m['recall@10_single']}, multi {m['recall@10_multi']}) "
              f"mrr={m['mrr']:.3f} latency={m['latency_ms_median']} ms")
    return {"ppr_beta_dev_tuning": tuning, "ppr_beta": best_beta, "test": results}


# ---------------------------------------------------------------------------
# Step 4: context
# ---------------------------------------------------------------------------

def context_metrics(searcher, questions, vectors, mode, k) -> Dict[str, Any]:
    rows = []
    for q in questions:
        hits, ppr = searcher.retrieve_vector(vectors[q["id"]], q["question"], k, "ppr", "hnsw")
        retrieved = [{"chunk_id": c, "score": s, "text": searcher.chunks[c]["text"]} for c, s in hits]
        _, context, stats = searcher.build_prompt(q["question"], retrieved, True, mode, ppr)
        gold = set(q["gold_chunks"])
        gold_facts = sum(
            1 for _, _, d in context["relationships"]
            if gold & set(filter(None, str(d.get("source_chunks", "")).split(",")))
        )
        stats["gold_fact_precision"] = gold_facts / len(context["relationships"]) if context["relationships"] else 0.0
        rows.append(stats)
    avg = lambda key: round(float(np.mean([r[key] for r in rows])), 4)
    return {
        "relation_tokens": avg("relation_tokens"),
        "graph_context_tokens": avg("graph_context_tokens"),
        "prompt_tokens": avg("prompt_tokens"),
        "relationship_facts": avg("relationship_facts"),
        "redundancy": avg("redundancy"),
        "gold_fact_precision": avg("gold_fact_precision"),
        "n": len(rows),
    }


def run_context(searcher, questions, vectors, args) -> Dict[str, Any]:
    dev = [q for q in questions if q["split"] == "dev"]
    test = [q for q in questions if q["split"] == "test"]
    tuning = {}
    for theta in (0.02, 0.01, 0.005):
        searcher.path_theta = theta
        tuning[theta] = context_metrics(searcher, dev, vectors, "pathrag", args.k)["gold_fact_precision"]
    best_theta = max(tuning, key=lambda t: (tuning[t], t))
    searcher.path_theta = best_theta
    print(f"PathRAG theta on dev (gold-fact precision): {tuning} -> {best_theta}")
    results = {mode: context_metrics(searcher, test, vectors, mode, args.k) for mode in ("relations", "pathrag")}
    for mode, m in results.items():
        print(f"  {mode:9} relation_tokens={m['relation_tokens']} redundancy={m['redundancy']:.3f} "
              f"gold_fact_precision={m['gold_fact_precision']:.3f} facts={m['relationship_facts']}")
    return {"theta_dev_tuning": tuning, "path_theta": best_theta, "test": results}


# ---------------------------------------------------------------------------
# Step 5: answers
# ---------------------------------------------------------------------------

def run_answers(searcher, questions, vectors, keys, args) -> Dict[str, Any]:
    rng = random.Random(args.seed)
    test = [q for q in questions if q["split"] == "test"]
    half = args.n_answers // 2
    chosen = sorted(
        rng.sample([q for q in test if q["type"] == "single"], min(half, sum(q["type"] == "single" for q in test)))
        + rng.sample([q for q in test if q["type"] == "multi"], min(half, sum(q["type"] == "multi" for q in test))),
        key=lambda q: q["id"],
    )
    modes = ("relations", "pathrag")
    prompts = {}
    for q in chosen:
        hits, ppr = searcher.retrieve_vector(vectors[q["id"]], q["question"], args.k, "ppr", "hnsw")
        retrieved = [{"chunk_id": c, "score": s, "text": searcher.chunks[c]["text"]} for c, s in hits]
        for mode in modes:
            prompts[f"{mode}|{q['id']}"] = searcher.build_prompt(q["question"], retrieved, True, mode, ppr)[0]
    answers = map_llm(prompts, keys, ls.Answer, os.path.join(EVAL_DIR, "llm_answers.json"), args, "answers")

    judge_prompts = {}
    for q in chosen:
        refs = "\n\n".join(f"[{c}]\n{searcher.chunks[c]['text']}" for c in q["gold_chunks"])
        a_rel = answers[f"relations|{q['id']}"]["answer"]
        a_path = answers[f"pathrag|{q['id']}"]["answer"]
        # Both presentation orders, to cancel position bias
        judge_prompts[f"pathA|{q['id']}"] = JUDGE_PROMPT.format(question=q["question"], references=refs, answer_a=a_path, answer_b=a_rel)
        judge_prompts[f"pathB|{q['id']}"] = JUDGE_PROMPT.format(question=q["question"], references=refs, answer_a=a_rel, answer_b=a_path)
    verdicts = map_llm(judge_prompts, keys, Judgment, os.path.join(EVAL_DIR, "llm_judgments.json"), args, "judgments")

    tally = {c: {"pathrag": 0, "relations": 0, "tie": 0} for c in CRITERIA}
    for jid, v in verdicts.items():
        path_is = "A" if jid.startswith("pathA") else "B"
        for c in CRITERIA:
            choice = str(v.get(c, "tie"))
            winner = "tie" if choice == "tie" else ("pathrag" if choice == path_is else "relations")
            tally[c][winner] += 1
    results = {}
    for c, t in tally.items():
        n = sum(t.values())
        results[c] = {**t, "n": n, "pathrag_win_rate": round((t["pathrag"] + 0.5 * t["tie"]) / n, 4) if n else None}
        print(f"  {c:17} pathrag {t['pathrag']:>3} | relations {t['relations']:>3} | tie {t['tie']:>3} "
              f"-> PathRAG win rate {results[c]['pathrag_win_rate']:.1%}")
    return {"n_questions": len(chosen), "judgments": len(verdicts), "criteria": results}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def write_report(results: Dict[str, Any]) -> None:
    lines = ["# Local search evaluation", ""]
    meta = results.get("meta", {})
    lines.append(f"Questions: {meta.get('n_single')} single-hop + {meta.get('n_multi')} multi-hop, "
                 f"{meta.get('n_dev')} dev / {meta.get('n_test')} test. Model: {meta.get('model')}, "
                 f"embeddings: {ls.EMBEDDING_MODEL}. All numbers are on the test split.")
    if "retrieval" in results:
        r = results["retrieval"]
        lines += ["", "## Retrieval", "",
                  f"PPR mixing weight beta = {r['ppr_beta']} (chosen on dev from {r['ppr_beta_dev_tuning']}).", "",
                  "| Config | Recall@10 | single-hop | multi-hop | MRR | Latency median (ms) | p95 (ms) |",
                  "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"]
        for name, m in r["test"].items():
            lines.append(f"| {name} | {m['recall@10']:.3f} | {m['recall@10_single']:.3f} | {m['recall@10_multi']:.3f} | "
                         f"{m['mrr']:.3f} | {m['latency_ms_median']} | {m['latency_ms_p95']} |")
        lines.append("\nLatency is search time only (question embedding excluded; it is one identical API call for every config).")
    if "context" in results:
        c = results["context"]
        lines += ["", "## Graph context (retrieval: ppr/hnsw, k = 8)", "",
                  f"PathRAG threshold theta = {c['path_theta']} (chosen on dev from {c['theta_dev_tuning']}).", "",
                  "| Mode | Relationship tokens | Graph-context tokens | Facts | Redundancy | Gold-fact precision |",
                  "| :--- | :---: | :---: | :---: | :---: | :---: |"]
        for mode, m in c["test"].items():
            lines.append(f"| {mode} | {m['relation_tokens']} | {m['graph_context_tokens']} | {m['relationship_facts']} | "
                         f"{m['redundancy']:.3f} | {m['gold_fact_precision']:.3f} |")
        lines.append("\nRedundancy: share of relationship facts whose source chunks are all already in the retrieved chunks. "
                     "Gold-fact precision: share of relationship facts that come from a gold chunk.")
    if "answers" in results:
        a = results["answers"]
        lines += ["", f"## Answer quality: PathRAG vs relations ({a['n_questions']} questions x 2 orders = {a['judgments']} judgments)", "",
                  "| Criterion | PathRAG wins | Relations wins | Ties | PathRAG win rate |",
                  "| :--- | :---: | :---: | :---: | :---: |"]
        for crit, m in a["criteria"].items():
            lines.append(f"| {crit} | {m['pathrag']} | {m['relations']} | {m['tie']} | {m['pathrag_win_rate']:.1%} |")
        lines.append("\nWin rate counts a tie as half a win; 50% means no difference. Judge: same LLM, blind, both answer orders.")
    with open(os.path.join(EVAL_DIR, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Evaluate local search: retrieval, graph context and answer quality.")
    parser.add_argument("--steps", default="questions,embed,retrieval,context,answers",
                        help="Comma-separated steps to run (default: all)")
    parser.add_argument("--n-single", type=int, default=60, help="Single-hop questions to generate (default: 60)")
    parser.add_argument("--n-multi", type=int, default=60, help="Multi-hop questions to generate (default: 60)")
    parser.add_argument("--dev-fraction", type=float, default=0.3, help="Share of questions used for tuning (default: 0.3)")
    parser.add_argument("--n-answers", type=int, default=40, help="Test questions for answer judging (default: 40)")
    parser.add_argument("--k", type=int, default=8, help="Chunks in the answer context (default: 8)")
    parser.add_argument("--latency-repeats", type=int, default=5, help="Timing repeats per query (default: 5)")
    parser.add_argument("--seed", type=int, default=7, help="Random seed (default: 7)")
    parser.add_argument("--backend", choices=["gemini", "openai"], default="gemini")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--delay-per-key", type=float, default=4.0)
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    load_dotenv()
    os.makedirs(EVAL_DIR, exist_ok=True)
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]

    keys = load_api_keys()
    searcher = ls.LocalSearch(keys, model=args.model)
    questions_path = os.path.join(EVAL_DIR, "questions.json")
    questions = make_questions(searcher, keys, args) if "questions" in steps or not os.path.exists(questions_path) \
        else load_json(questions_path, [])
    results_path = os.path.join(EVAL_DIR, "results.json")
    results = load_json(results_path, {})
    results["meta"] = {
        "n_single": sum(q["type"] == "single" for q in questions),
        "n_multi": sum(q["type"] == "multi" for q in questions),
        "n_dev": sum(q["split"] == "dev" for q in questions),
        "n_test": sum(q["split"] == "test" for q in questions),
        "model": f"{args.backend}:{args.model}",
        "seed": args.seed,
    }
    vectors = embed_questions(questions, keys)

    if "retrieval" in steps:
        results["retrieval"] = run_retrieval(searcher, questions, vectors, args)
    elif "retrieval" in results:
        searcher.ppr_beta = results["retrieval"]["ppr_beta"]
    if "context" in steps:
        results["context"] = run_context(searcher, questions, vectors, args)
    elif "context" in results:
        searcher.path_theta = results["context"]["path_theta"]
    if "answers" in steps:
        results["answers"] = run_answers(searcher, questions, vectors, keys, args)

    save_json(results_path, results)
    write_report(results)
    print(f"\nWrote {results_path} and {os.path.join(EVAL_DIR, 'results.md')}")


if __name__ == "__main__":
    main()
