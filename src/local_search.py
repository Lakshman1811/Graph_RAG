#!/usr/bin/env python3
"""
GraphRAG Phase 5b: Local Search.

Answers specific questions from the most relevant source chunks:
1. Chunks are embedded once (Gemini embeddings, resumable across days / keys) into a
   FAISS inner-product index over L2-normalized vectors, i.e. cosine similarity.
2. A question is embedded, the top-k chunks are retrieved, and - unless
   --no-graph-context is given - the context is enriched from the knowledge graph:
   entities mentioned in those chunks, the relationships between them, and the
   reports of the communities they belong to.
3. The LLM answers from that context, citing chunk ids.

Retrieval options:
- --index flat | hnsw     exact inner-product search, or a FAISS HNSW graph index
- --retrieval dense | ppr chunks by embedding similarity, or re-ranked by Personalized
                          PageRank over the entity graph (see graph_retrieval.py)
- --graph-mode relations | pathrag
                          relationships among the retrieved chunks' entities, or the most
                          reliable relational paths between key entities (PathRAG pruning)

With --no-graph-context this is plain vector RAG, the baseline for Phase 6 evaluation.

Usage:
    python src/local_search.py --build-index
    python src/local_search.py "How do varroa mites affect honey bee colonies?"
"""

import os
import sys
import json
import time
import argparse
import queue
import threading
import urllib.error
import urllib.request
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import faiss
import networkx as nx
import numpy as np
import scipy.sparse as sp
import tiktoken
from pydantic import BaseModel, Field

from graph_retrieval import EntityGraph, path_edges

from extraction import (
    generate_with_retry,
    load_backend_keys,
    load_dotenv,
    make_generator,
    response_json_schema,
)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_SCRIPT_DIR)
DATA_DIR = os.path.join(REPO_ROOT, "data")
DEFAULT_CHUNKS = os.path.join(DATA_DIR, "chunked_files", "chunked_agriculture.json")
DEFAULT_INDEX_DIR = os.path.join(DATA_DIR, "faiss")
DEFAULT_GRAPH = os.path.join(DATA_DIR, "graph_denoised.json")
DEFAULT_SUMMARIES = os.path.join(DATA_DIR, "community_summaries.json")
DEFAULT_ASSIGNMENTS = os.path.join(DATA_DIR, "community_assignments.json")

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMS = 768
# Small batches stay under the free tier's per-minute token limit (each text also counts
# separately against the 1,000/day/project quota)
EMBED_BATCH_SIZE = 20
# Only the first 5,000 chunks were extracted into the graph; index the same set
DEFAULT_MAX_CHUNKS = 5000
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"


class Answer(BaseModel):
    answer: str = Field(description="The answer in Markdown, citing sources in square brackets")


LOCAL_PROMPT = """You are an expert in agriculture answering a question from retrieved source material.

Answer the question using only the context below. Be specific: name entities, practices and facts.
Cite the source chunks you rely on in square brackets, e.g. [chunk_1234].
If the context does not contain the answer, say so plainly instead of guessing.
{graph_context}
SOURCE CHUNKS:
{chunks}

QUESTION: {question}
"""

GRAPH_CONTEXT = """
KNOWLEDGE GRAPH ENTITIES (name [type]: description):
{entities}

{relations_heading}:
{relationships}

COMMUNITY REPORTS FOR THESE ENTITIES:
{communities}
"""

RELATIONS_HEADING = "RELATIONSHIPS BETWEEN THESE ENTITIES"
# PathRAG orders paths by ascending reliability so the most reliable sit closest to the question
PATHS_HEADING = "RELATIONAL PATHS BETWEEN KEY ENTITIES (least to most reliable)"
_TOKENIZER = tiktoken.get_encoding("cl100k_base")


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

class DailyQuotaExhausted(Exception):
    """This key's project has used its daily embedding quota for the model."""


class RateLimited(Exception):
    """Per-minute limit or transient server error; retry after `retry_after` seconds."""

    def __init__(self, message: str, retry_after: float):
        super().__init__(message)
        self.retry_after = retry_after


def classify_error(code: int, body: str) -> Exception:
    """Maps a Gemini HTTP error onto daily-quota / retryable / fatal."""
    if code in (500, 502, 503, 504):
        return RateLimited(f"HTTP {code}", 15.0)
    if code != 429:
        return RuntimeError(f"Embedding request failed ({code}): {body[:300]}")
    try:
        details = json.loads(body).get("error", {}).get("details", [])
    except ValueError:
        details = []
    quota_ids = [v.get("quotaId", "") for d in details for v in d.get("violations", [])]
    if any("PerDay" in q for q in quota_ids):
        return DailyQuotaExhausted(", ".join(quota_ids))
    retry_after = 60.0
    for d in details:
        delay = str(d.get("retryDelay", ""))
        if delay.endswith("s"):
            try:
                retry_after = float(delay[:-1]) + 1.0
            except ValueError:
                pass
    return RateLimited(", ".join(quota_ids) or "HTTP 429", retry_after)


def embed_batch(
    texts: List[str],
    key: str,
    task_type: str,
    model: str = EMBEDDING_MODEL,
    dims: int = EMBEDDING_DIMS,
) -> List[List[float]]:
    """One batchEmbedContents request (at most 100 texts)."""
    body = json.dumps({"requests": [
        {
            "model": f"models/{model}",
            "content": {"parts": [{"text": t}]},
            "taskType": task_type,
            "outputDimensionality": dims,
        }
        for t in texts
    ]}).encode("utf-8")
    request = urllib.request.Request(
        f"{GEMINI_API_BASE}/models/{model}:batchEmbedContents",
        data=body,
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as e:
        raise classify_error(e.code, e.read().decode("utf-8", "replace")) from e
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        # Network drop or laptop sleep: wait and retry rather than losing the worker
        raise RateLimited(f"network error: {e}", 30.0) from e
    return [e["values"] for e in payload["embeddings"]]


def normalized(vectors: List[List[float]]) -> np.ndarray:
    matrix = np.asarray(vectors, dtype="float32")
    faiss.normalize_L2(matrix)
    return matrix


def embed_query(question: str, keys: List[str], max_waits: int = 3) -> np.ndarray:
    """Embeds one question, falling through keys whose daily quota is used up."""
    for key in keys:
        for _ in range(max_waits):
            try:
                return normalized(embed_batch([question], key, task_type="RETRIEVAL_QUERY"))
            except RateLimited as e:
                time.sleep(e.retry_after)
            except DailyQuotaExhausted:
                break
    raise RuntimeError("Could not embed the question: every key is rate limited or out of daily embedding quota.")


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------

def load_chunks(path: str, max_chunks: Optional[int]) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run `python src/chunking.py` first.")
    with open(path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    return chunks[:max_chunks] if max_chunks else chunks


def build_index(
    chunks: List[Dict[str, Any]],
    keys: List[str],
    index_dir: str,
    batch_size: int = EMBED_BATCH_SIZE,
    allow_partial: bool = False,
) -> bool:
    """
    Resumable embedding + FAISS build. Each finished batch is saved under
    <index_dir>/parts-<model>-<dims>/, so re-runs (e.g. the next day, or with more
    keys in .env) only embed what is missing. One worker thread per key; a key whose
    daily quota runs out stops and leaves its batch for the others.
    Returns True once every chunk is embedded and the index is written.
    """
    parts_dir = os.path.join(index_dir, f"parts-{EMBEDDING_MODEL}-{EMBEDDING_DIMS}")
    os.makedirs(parts_dir, exist_ok=True)
    batches = [(i, chunks[i:i + batch_size]) for i in range(0, len(chunks), batch_size)]
    part_path = lambda start: os.path.join(parts_dir, f"{start:06d}.npz")
    todo = [b for b in batches if not os.path.exists(part_path(b[0]))]
    done_before = len(batches) - len(todo)
    print(f"Embedding {len(chunks):,} chunks with {EMBEDDING_MODEL} ({EMBEDDING_DIMS} dims): "
          f"{done_before}/{len(batches)} batches already done, {len(todo)} to go, {len(keys)} key(s).")

    pending: "queue.Queue[Tuple[int, List[Dict[str, Any]]]]" = queue.Queue()
    for b in todo:
        pending.put(b)
    lock = threading.Lock()
    progress = {"done": done_before}
    exhausted: List[int] = []

    def worker(thread_id: int, key: str) -> None:
        while True:
            try:
                start, batch = pending.get_nowait()
            except queue.Empty:
                return
            while True:
                try:
                    vectors = embed_batch([c["text"] for c in batch], key, task_type="RETRIEVAL_DOCUMENT")
                    np.savez(part_path(start), vectors=normalized(vectors),
                             chunk_ids=np.array([c["chunk_id"] for c in batch]))
                    with lock:
                        progress["done"] += 1
                        if progress["done"] % 10 == 0 or progress["done"] == len(batches):
                            print(f"  [{progress['done'] * batch_size:,}/{len(chunks):,} chunks embedded]")
                    break
                except RateLimited as e:
                    print(f"  [key {thread_id + 1}] rate limited ({e}); waiting {e.retry_after:.0f}s", file=sys.stderr)
                    time.sleep(e.retry_after)
                except DailyQuotaExhausted:
                    pending.put((start, batch))
                    print(f"  [key {thread_id + 1}] daily embedding quota used up; stopping this key.", file=sys.stderr)
                    with lock:
                        exhausted.append(thread_id)
                    return

    started = time.time()
    threads = [threading.Thread(target=worker, args=(i, k)) for i, k in enumerate(keys)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    missing = [b for b in batches if not os.path.exists(part_path(b[0]))]
    if missing and allow_partial and len(missing) < len(batches):
        print(f"\n--allow-partial: indexing only the {len(batches) - len(missing)}/{len(batches)} batches embedded so far "
              f"(for testing; retrieval will miss the rest).")
        batches = [b for b in batches if os.path.exists(part_path(b[0]))]
        missing = []
    if missing:
        embedded = (len(batches) - len(missing)) * batch_size
        print(f"\nEmbedded {min(embedded, len(chunks)):,}/{len(chunks):,} chunks so far "
              f"({time.time() - started:.0f}s this run). "
              f"{len(exhausted)}/{len(keys)} key(s) are out of daily quota.\n"
              f"Progress is saved in {parts_dir}. Re-run `python src/local_search.py --build-index` "
              f"tomorrow, or after adding keys from other Google projects to .env, to continue.")
        return False

    vectors, chunk_ids = [], []
    for start, batch in batches:
        part = np.load(part_path(start))
        if list(part["chunk_ids"]) != [c["chunk_id"] for c in batch]:
            raise RuntimeError(f"{part_path(start)} does not match the current chunks; delete {parts_dir} and rebuild.")
        vectors.append(part["vectors"])
        chunk_ids.extend(str(c) for c in part["chunk_ids"])
    matrix = np.vstack(vectors).astype("float32")
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    faiss.write_index(index, os.path.join(index_dir, "chunks.index"))
    build_hnsw(index_dir, matrix)
    meta = {
        "embedding_model": EMBEDDING_MODEL,
        "dims": EMBEDDING_DIMS,
        "num_chunks": len(chunk_ids),
        "chunk_ids": chunk_ids,
    }
    with open(os.path.join(index_dir, "chunks_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    print(f"Wrote FAISS index with {index.ntotal:,} vectors to {index_dir}.")
    return len(chunk_ids) == len(chunks)


HNSW_M = 32
HNSW_EF_CONSTRUCTION = 200
HNSW_EF_SEARCH = 64


def build_hnsw(index_dir: str, vectors: Optional[np.ndarray] = None) -> None:
    """HNSW graph index over the same normalized vectors (inner product = cosine). No re-embedding."""
    if vectors is None:
        flat = faiss.read_index(os.path.join(index_dir, "chunks.index"))
        vectors = flat.reconstruct_n(0, flat.ntotal)
    index = faiss.IndexHNSWFlat(vectors.shape[1], HNSW_M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
    index.add(np.ascontiguousarray(vectors, dtype="float32"))
    faiss.write_index(index, os.path.join(index_dir, "chunks_hnsw.index"))
    print(f"Wrote HNSW index (M={HNSW_M}, efConstruction={HNSW_EF_CONSTRUCTION}) with {index.ntotal:,} vectors.")


def minmax(values: np.ndarray) -> np.ndarray:
    lo, hi = float(values.min()), float(values.max())
    return np.zeros_like(values) if hi - lo < 1e-12 else (values - lo) / (hi - lo)


class LocalSearch:
    """Loads the FAISS index, chunks and graph artifacts once; answers many questions."""

    def __init__(
        self,
        keys: List[str],
        backend: str = "gemini",
        model: str = "gemini-3.5-flash-lite",
        base_url: str = "",
        index_dir: str = DEFAULT_INDEX_DIR,
        chunks_path: str = DEFAULT_CHUNKS,
        graph_path: str = DEFAULT_GRAPH,
        summaries_path: str = DEFAULT_SUMMARIES,
        assignments_path: str = DEFAULT_ASSIGNMENTS,
        embedding_keys: Optional[List[str]] = None,
    ):
        index_file = os.path.join(index_dir, "chunks.index")
        if not os.path.exists(index_file):
            raise FileNotFoundError(f"{index_file} not found. Run `python src/local_search.py --build-index` first.")
        self.index = faiss.read_index(index_file)
        with open(os.path.join(index_dir, "chunks_meta.json"), "r", encoding="utf-8") as f:
            self.meta = json.load(f)
        if self.meta.get("embedding_model") != EMBEDDING_MODEL or self.meta.get("dims") != EMBEDDING_DIMS:
            raise RuntimeError(
                f"Index was built with {self.meta.get('embedding_model')} ({self.meta.get('dims')} dims) but queries use "
                f"{EMBEDDING_MODEL} ({EMBEDDING_DIMS} dims); rebuild with --build-index."
            )
        self.chunk_ids: List[str] = self.meta["chunk_ids"]
        self.chunk_pos = {c: i for i, c in enumerate(self.chunk_ids)}
        self.vectors = self.index.reconstruct_n(0, self.index.ntotal)
        hnsw_file = os.path.join(index_dir, "chunks_hnsw.index")
        if not os.path.exists(hnsw_file):
            build_hnsw(index_dir, self.vectors)
        self.hnsw = faiss.read_index(hnsw_file)
        self.hnsw.hnsw.efSearch = HNSW_EF_SEARCH
        wanted = set(self.chunk_ids)
        self.chunks = {c["chunk_id"]: c for c in load_chunks(chunks_path, None) if c["chunk_id"] in wanted}

        with open(graph_path, "r", encoding="utf-8") as f:
            self.graph = nx.node_link_graph(json.load(f), edges="links")
        self.entities_by_chunk: Dict[str, List[str]] = {}
        for node, data in self.graph.nodes(data=True):
            for chunk_id in filter(None, str(data.get("source_chunks", "")).split(",")):
                self.entities_by_chunk.setdefault(chunk_id, []).append(node)
        self.egraph = EntityGraph(self.graph)
        # Chunk x entity incidence, for scoring chunks by the PPR mass of their entities
        rows, cols = [], []
        for chunk_id, entities in self.entities_by_chunk.items():
            if chunk_id in self.chunk_pos:
                for e in entities:
                    rows.append(self.chunk_pos[chunk_id])
                    cols.append(self.egraph.index[e])
        self.chunk_entity = sp.csr_matrix(
            (np.ones(len(rows)), (rows, cols)), shape=(len(self.chunk_ids), len(self.egraph.nodes))
        )
        # Node specificity (HippoRAG): entities found in fewer chunks are stronger seeds
        chunk_counts = np.asarray(self.chunk_entity.sum(axis=0)).ravel()
        self.specificity = 1.0 / np.log(2.0 + chunk_counts)

        # Retrieval parameters (chosen on the dev split by src/evaluate.py)
        self.ppr_candidates = 50
        self.ppr_seed_chunks = 10
        self.ppr_beta = 0.3
        self.ppr_damping = 0.5
        self.path_key_entities = 10
        self.path_alpha = 0.8
        self.path_theta = 0.01
        self.path_max_hops = 3
        self.max_paths = 15

        with open(summaries_path, "r", encoding="utf-8") as f:
            summaries = json.load(f)
        self.reports = {c["community_id"]: c for level in summaries.values() for c in level}
        with open(assignments_path, "r", encoding="utf-8") as f:
            self.assignments = json.load(f)["assignments"]

        # Embeddings always go to Gemini; answers go to `backend` with `keys`
        self.embedding_keys = embedding_keys or keys
        self.backend, self.model, self.base_url = backend, model, base_url
        self.generate = make_generator(backend, keys[0], model, base_url, response_json_schema(Answer, backend == "openai"))

    def ann_search(self, query: np.ndarray, k: int, index: str = "flat") -> Tuple[np.ndarray, np.ndarray]:
        searcher = self.hnsw if index == "hnsw" else self.index
        scores, ids = searcher.search(query, k)
        keep = ids[0] >= 0
        return scores[0][keep], ids[0][keep]

    def ppr_scores(self, question: str, seed_ids: np.ndarray, seed_scores: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        """Seeds = entities of the top dense chunks (weighted by similarity x specificity) + entities named in the question."""
        seeds: Dict[str, float] = {}
        for i, score in zip(seed_ids[:self.ppr_seed_chunks], seed_scores[:self.ppr_seed_chunks]):
            for e in self.entities_by_chunk.get(self.chunk_ids[i], []):
                seeds[e] = seeds.get(e, 0.0) + max(float(score), 0.0) * self.specificity[self.egraph.index[e]]
        boost = max(seeds.values(), default=1.0)
        for e in self.egraph.match_question_entities(question):
            seeds[e] = seeds.get(e, 0.0) + boost
        return self.egraph.personalized_pagerank(seeds, damping=self.ppr_damping), seeds

    def retrieve_vector(
        self,
        query: np.ndarray,
        question: str,
        k: int,
        retrieval: str = "dense",
        index: str = "flat",
    ) -> Tuple[List[Tuple[str, float]], Optional[np.ndarray]]:
        """
        Top-k (chunk_id, score) for an already-embedded query, plus the PPR vector when used.
        'ppr' re-ranks the union of the ANN candidates and the chunks with the most PPR mass:
        score = (1 - beta) * minmax(cosine) + beta * minmax(sum of PPR over the chunk's entities).
        """
        if retrieval == "dense":
            scores, ids = self.ann_search(query, k, index)
            return [(self.chunk_ids[i], float(s)) for s, i in zip(scores, ids)], None

        scores, ids = self.ann_search(query, self.ppr_candidates, index)
        ppr, _ = self.ppr_scores(question, ids, scores)
        chunk_mass = self.chunk_entity @ ppr
        graph_ids = np.argsort(-chunk_mass)[:self.ppr_candidates]
        candidates = np.unique(np.concatenate([ids, graph_ids]))
        cosine = self.vectors[candidates] @ query[0]
        final = (1 - self.ppr_beta) * minmax(cosine) + self.ppr_beta * minmax(chunk_mass[candidates])
        order = np.argsort(-final)[:k]
        return [(self.chunk_ids[candidates[i]], float(final[i])) for i in order], ppr

    def retrieve(self, question: str, k: int, retrieval: str = "dense", index: str = "flat") -> List[Dict[str, Any]]:
        query = embed_query(question, self.embedding_keys)
        hits, _ = self.retrieve_vector(query, question, k, retrieval, index)
        return [{"chunk_id": c, "score": s, "text": self.chunks[c]["text"]} for c, s in hits]

    def graph_context(
        self,
        retrieved: List[Dict[str, Any]],
        mode: str = "relations",
        ppr: Optional[np.ndarray] = None,
        max_entities: int = 20,
        max_relationships: int = 20,
        max_communities: int = 3,
        community_level: str = "C2",
    ) -> Dict[str, Any]:
        """
        Entities mentioned in the retrieved chunks and their community reports, plus either
        - 'relations': the strongest relationships among those entities, or
        - 'pathrag':   the most reliable relational paths between key entities (flow pruning).
        Key entities are the top PPR entities when PPR ran, else the most mentioned ones.
        """
        mentions = Counter(n for r in retrieved for n in self.entities_by_chunk.get(r["chunk_id"], []))
        entities = sorted(mentions, key=lambda n: (-mentions[n], -self.graph.degree(n, weight="weight"), n))[:max_entities]

        paths: List[Tuple[List[str], float]] = []
        if mode == "pathrag":
            keys = self.egraph.top_entities(ppr, self.path_key_entities) if ppr is not None else entities[:self.path_key_entities]
            paths = self.egraph.flow_paths(
                keys, alpha=self.path_alpha, theta=self.path_theta,
                max_hops=self.path_max_hops, max_paths=self.max_paths,
            )
            edges = [(u, v, self.graph.edges[u, v]) for u, v in path_edges(p for p, _ in paths)]
        else:
            edges = sorted(
                self.graph.subgraph(entities).edges(data=True),
                key=lambda e: (-e[2].get("weight", 1.0), e[0], e[1])
            )[:max_relationships]

        community_votes = Counter(
            self.assignments[n][community_level] for n in entities if n in self.assignments
        )
        communities = [self.reports[c] for c, _ in community_votes.most_common(max_communities)]
        return {"entities": entities, "relationships": edges, "paths": paths, "communities": communities}

    def redundancy(self, edges: List[Tuple[str, str, Dict[str, Any]]], retrieved_ids: List[str]) -> float:
        """Share of relationship facts in the graph context that come only from chunks already retrieved."""
        if not edges:
            return 0.0
        retrieved = set(retrieved_ids)
        redundant = sum(
            1 for _, _, d in edges
            if set(filter(None, str(d.get("source_chunks", "")).split(","))) <= retrieved
        )
        return redundant / len(edges)

    def build_prompt(
        self,
        question: str,
        retrieved: List[Dict[str, Any]],
        use_graph: bool = True,
        graph_mode: str = "relations",
        ppr: Optional[np.ndarray] = None,
    ) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
        """Prompt text, the graph context used, and context statistics."""
        chunk_text = "\n\n".join(f"[{r['chunk_id']}]\n{r['text']}" for r in retrieved)
        context: Dict[str, Any] = {"entities": [], "relationships": [], "paths": [], "communities": []}
        graph_text = ""
        if use_graph:
            context = self.graph_context(retrieved, mode=graph_mode, ppr=ppr)
            entity_lines = [
                f"- {n} [{self.graph.nodes[n].get('type', 'CONCEPT')}]: "
                f"{str(self.graph.nodes[n].get('description', '')).split(' | ')[0][:300]}"
                for n in context["entities"]
            ]
            if graph_mode == "pathrag":
                heading = PATHS_HEADING
                relation_lines = [
                    f"- (reliability {score:.3f}) {self.egraph.path_text(path)}"
                    for path, score in reversed(context["paths"])
                ]
            else:
                heading = RELATIONS_HEADING
                relation_lines = [f"- {str(d.get('description', ''))[:300]}" for _, _, d in context["relationships"]]
            community_lines = [f"[{c['community_id']}] {c['title']}\n{c['summary']}" for c in context["communities"]]
            graph_text = GRAPH_CONTEXT.format(
                entities="\n".join(entity_lines) or "(none)",
                relations_heading=heading,
                relationships="\n".join(relation_lines) or "(none)",
                communities="\n\n".join(community_lines) or "(none)",
            )
            relation_text = "\n".join(relation_lines)
        else:
            relation_text = ""

        prompt = LOCAL_PROMPT.format(question=question, graph_context=graph_text, chunks=chunk_text)
        stats = {
            "prompt_tokens": len(_TOKENIZER.encode(prompt)),
            "graph_context_tokens": len(_TOKENIZER.encode(graph_text)),
            "relation_tokens": len(_TOKENIZER.encode(relation_text)),
            "relationship_facts": len(context["relationships"]),
            "redundancy": round(self.redundancy(context["relationships"], [r["chunk_id"] for r in retrieved]), 4),
        }
        return prompt, context, stats

    def search(
        self,
        question: str,
        k: int = 8,
        use_graph: bool = True,
        retrieval: str = "dense",
        index: str = "flat",
        graph_mode: str = "relations",
        query: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Retrieve, build the context and answer. `query` lets callers reuse a cached question embedding."""
        if query is None:
            query = embed_query(question, self.embedding_keys)
        started = time.perf_counter()
        hits, ppr = self.retrieve_vector(query, question, k, retrieval, index)
        retrieved = [{"chunk_id": c, "score": s, "text": self.chunks[c]["text"]} for c, s in hits]
        prompt, context, stats = self.build_prompt(question, retrieved, use_graph, graph_mode, ppr)
        stats["retrieval_ms"] = round(1000 * (time.perf_counter() - started), 2)

        answer = json.loads(generate_with_retry(self.generate, prompt, thread_id=0), strict=False)["answer"]
        method = "naive_rag" if not use_graph else f"local:{retrieval}:{index}:{graph_mode}"
        return {
            "question": question,
            "method": method,
            "answer": answer,
            "chunks": [{"chunk_id": r["chunk_id"], "score": round(r["score"], 4)} for r in retrieved],
            "entities": context["entities"],
            "paths": [{"path": p, "reliability": round(sc, 4)} for p, sc in context["paths"]],
            "communities": [c["community_id"] for c in context["communities"]],
            "stats": stats,
        }


def main():
    parser = argparse.ArgumentParser(description="GraphRAG Phase 5b: Local search over a FAISS chunk index.")
    parser.add_argument("question", nargs="?", help="Question to answer")
    parser.add_argument("--build-index", action="store_true", help="Embed the chunks and (re)build the FAISS index")
    parser.add_argument("--allow-partial", action="store_true",
                        help="With --build-index: if quota runs out, still write an index of the chunks embedded so far (testing only)")
    parser.add_argument("--max-chunks", type=int, default=DEFAULT_MAX_CHUNKS,
                        help="Chunks to index (default: 5000, the chunks extracted into the graph)")
    parser.add_argument("--k", type=int, default=8, help="Chunks to retrieve (default: 8)")
    parser.add_argument("--no-graph-context", action="store_true", help="Plain vector RAG: chunks only, no graph context")
    parser.add_argument("--retrieval", choices=["dense", "ppr"], default="ppr",
                        help="dense: embedding similarity; ppr: re-ranked with Personalized PageRank (default)")
    parser.add_argument("--index", choices=["flat", "hnsw"], default="hnsw", help="FAISS index type (default: hnsw)")
    parser.add_argument("--graph-mode", choices=["relations", "pathrag"], default="pathrag",
                        help="Graph context: relationships among retrieved entities, or PathRAG paths (default)")
    parser.add_argument("--build-hnsw", action="store_true", help="(Re)build the HNSW index from the saved vectors, no API calls")
    parser.add_argument("--json", action="store_true", help="Print the full result as JSON")
    parser.add_argument("--index-dir", default=DEFAULT_INDEX_DIR, help="FAISS index directory (default: data/faiss)")
    parser.add_argument("--backend", choices=["gemini", "openai"], default="gemini", help="LLM backend for answering")
    parser.add_argument("--base-url", default="http://localhost:11434/v1", help="Base URL for --backend openai")
    parser.add_argument("--model", default=None, help="Answer model (default: gemini-3.5-flash-lite / qwen2.5:7b-instruct)")
    parser.add_argument("--api-keys", default=None, help="Comma-separated Gemini keys (default: from .env)")
    args = parser.parse_args()

    load_dotenv()
    if args.model is None:
        args.model = "gemini-3.5-flash-lite" if args.backend == "gemini" else "qwen2.5:7b-instruct"
    # Embeddings always use Gemini keys, whatever backend answers
    gemini_keys = load_backend_keys("gemini", args.api_keys if args.backend == "gemini" else None)

    if args.build_hnsw:
        build_hnsw(args.index_dir)
        if not args.question and not args.build_index:
            return
    if args.build_index:
        complete = build_index(load_chunks(DEFAULT_CHUNKS, args.max_chunks), gemini_keys, args.index_dir,
                               allow_partial=args.allow_partial)
        if not complete and not args.allow_partial:
            sys.exit(2)
        if not args.question:
            return
    if not args.question:
        parser.error("give a question, or --build-index")

    answer_keys = gemini_keys if args.backend == "gemini" else load_backend_keys(args.backend, args.api_keys)
    searcher = LocalSearch(answer_keys, args.backend, args.model, args.base_url,
                           index_dir=args.index_dir, embedding_keys=gemini_keys)
    result = searcher.search(args.question, k=args.k, use_graph=not args.no_graph_context,
                             retrieval=args.retrieval, index=args.index, graph_mode=args.graph_mode)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(result["answer"])
        print(f"\nSources: {', '.join(c['chunk_id'] for c in result['chunks'])}")
        if result["communities"]:
            print(f"Communities: {', '.join(result['communities'])}")
        st = result["stats"]
        print(f"[{result['method']}: retrieval {st['retrieval_ms']} ms, prompt {st['prompt_tokens']} tokens, "
              f"{st['relationship_facts']} relationship facts, redundancy {st['redundancy']:.0%}]")


if __name__ == "__main__":
    main()
