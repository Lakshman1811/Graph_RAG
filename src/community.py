#!/usr/bin/env python3
"""
GraphRAG Phase 4: Hierarchical Community Detection & Summarization.

Clusters the knowledge graph from Phase 3 (data/graph_denoised.json) into a
C0 -> C1 -> C2 hierarchy with the Leiden algorithm, then writes an LLM summary
for every community bottom-up:
- Leaf communities are summarized from their member entities and relationships.
- Parent communities are rolled up from their children's summaries, never from raw entities.

Every level is a complete partition of the clustered nodes: a community that is
not split further is carried down unchanged to the next level and reuses its summary.

Outputs:
- data/community_summaries.json   (C0/C1/C2 reports, consumed by global search)
- data/community_assignments.json (entity -> community id per level, plus run metadata)
"""

import os
import sys
import json
import time
import hashlib
import argparse
import concurrent.futures
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import igraph as ig
import leidenalg as la
import networkx as nx
from pydantic import BaseModel, Field

from extraction import (
    GenerateFn,
    generate_with_retry,
    is_fatal_error,
    load_api_keys,
    load_dotenv,
    make_gemini_generator,
    make_openai_generator,
    response_json_schema,
)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_SCRIPT_DIR)
DATA_DIR = os.path.join(REPO_ROOT, "data")
DEFAULT_GRAPH = os.path.join(DATA_DIR, "graph_denoised.json")
DEFAULT_OUTPUT = os.path.join(DATA_DIR, "community_summaries.json")
DEFAULT_ASSIGNMENTS = os.path.join(DATA_DIR, "community_assignments.json")
DEFAULT_CACHE_DIR = os.path.join(DATA_DIR, "community_cache")


class CommunityReport(BaseModel):
    title: str = Field(description="Short, specific title naming the community's main theme (at most 8 words)")
    summary: str = Field(description="One or two paragraphs summarizing the community, naming its key entities and how they relate")


LEAF_PROMPT = """You are an expert analyst of agricultural knowledge graphs.
Below are the entities and relationships of one community detected in a knowledge graph
built from agriculture documents (beekeeping, crops, livestock, soil, sustainable farming).

Write a report for this community:
- title: a short, specific title naming its main theme (at most 8 words).
- summary: one or two paragraphs explaining what the community is about. Name its most
  important entities and explain how they relate. Include concrete facts from the data.
  Use only the information given below; do not invent facts.

ENTITIES (name [type]: description):
{entities}

RELATIONSHIPS (source -> target: description):
{relationships}
"""

ROLLUP_PROMPT = """You are an expert analyst of agricultural knowledge graphs.
Below are reports on the sub-communities that make up one larger community in a knowledge graph
built from agriculture documents.

Write a report for the larger community:
- title: a short, specific title naming its overarching theme (at most 8 words).
- summary: one or two paragraphs synthesizing the sub-community reports into a cohesive picture.
  Name the most important entities and themes, and explain how the sub-communities connect.
  Use only the information given below; do not invent facts.

MOST CONNECTED ENTITIES: {top_entities}

SUB-COMMUNITY REPORTS:
{children}
"""


@dataclass
class Community:
    community_id: str
    level: int
    members: List[str]
    parent: Optional[str] = None
    children: List[str] = field(default_factory=list)
    title: str = ""
    summary: str = ""
    summary_source: str = ""  # llm | template | copy

    @property
    def is_split(self) -> bool:
        return len(self.children) > 1


def load_graph(path: str) -> nx.Graph:
    with open(path, "r", encoding="utf-8") as f:
        return nx.node_link_graph(json.load(f), edges="links")


def leiden_partition(G: nx.Graph, nodes: List[str], resolution: float, seed: int) -> List[List[str]]:
    """Weighted Leiden (RB configuration model) on the subgraph induced by `nodes`."""
    H = G.subgraph(nodes)
    names = sorted(H.nodes())
    index = {n: i for i, n in enumerate(names)}
    g = ig.Graph(n=len(names), edges=[(index[u], index[v]) for u, v in H.edges()])
    weights = [float(d.get("weight", 1.0)) for _, _, d in H.edges(data=True)]
    partition = la.find_partition(
        g, la.RBConfigurationVertexPartition,
        weights=weights, resolution_parameter=resolution, seed=seed
    )
    parts = [sorted(names[i] for i in part) for part in partition]
    # Deterministic order: largest first, then alphabetical
    return sorted(parts, key=lambda p: (-len(p), p[0]))


def build_hierarchy(
    G: nx.Graph,
    nodes: List[str],
    extra_components: List[List[str]],
    levels: int = 3,
    top_resolution: float = 0.5,
    resolution: float = 1.0,
    max_cluster_size: int = 80,
    seed: int = 42
) -> List[List[Community]]:
    """
    Level 0 partitions `nodes` (plus each extra component as its own community).
    Each further level re-clusters communities larger than `max_cluster_size`;
    smaller or unsplittable ones are carried down unchanged.
    """
    top_parts = leiden_partition(G, nodes, top_resolution, seed) + [sorted(c) for c in extra_components]
    hierarchy = [[Community(f"c0_{i}", 0, part) for i, part in enumerate(top_parts, 1)]]

    for level in range(1, levels):
        current: List[Community] = []
        for parent in hierarchy[-1]:
            parts = [parent.members]
            if len(parent.members) > max_cluster_size:
                split = leiden_partition(G, parent.members, resolution, seed)
                if len(split) > 1:
                    parts = split
            for part in parts:
                child = Community(f"c{level}_{len(current) + 1}", level, part, parent=parent.community_id)
                parent.children.append(child.community_id)
                current.append(child)
        hierarchy.append(current)
    return hierarchy


def rank_members(G: nx.Graph, members: List[str]) -> List[str]:
    """Members ordered by weighted degree inside the community (most central first)."""
    H = G.subgraph(members)
    strength = dict(H.degree(weight="weight"))
    return sorted(members, key=lambda n: (-strength.get(n, 0.0), n))


def truncate(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def leaf_prompt(G: nx.Graph, community: Community, max_chars: int) -> str:
    """Entities and internal relationships, most central first, within a character budget."""
    ranked = rank_members(G, community.members)
    entity_budget = int(max_chars * 0.4)
    entity_lines, used = [], 0
    for n in ranked:
        d = G.nodes[n]
        line = f"- {n} [{d.get('type', 'CONCEPT')}]: {truncate(d.get('description', ''), 300)}"
        if used + len(line) > entity_budget and entity_lines:
            break
        entity_lines.append(line)
        used += len(line) + 1

    edges = sorted(
        G.subgraph(community.members).edges(data=True),
        key=lambda e: (-e[2].get("weight", 1.0), e[0], e[1])
    )
    relationship_lines, used = [], 0
    for u, v, d in edges:
        line = f"- {truncate(d.get('description', f'{u} -> {v}'), 300)} (supported by {int(d.get('weight', 1))} chunk(s))"
        if used + len(line) > max_chars - entity_budget and relationship_lines:
            break
        relationship_lines.append(line)
        used += len(line) + 1

    return LEAF_PROMPT.format(
        entities="\n".join(entity_lines),
        relationships="\n".join(relationship_lines) or "(none)"
    )


def rollup_prompt(G: nx.Graph, community: Community, by_id: Dict[str, Community]) -> str:
    children = sorted((by_id[c] for c in community.children), key=lambda c: -len(c.members))
    child_text = "\n\n".join(
        f"[{c.community_id}, {len(c.members)} entities] {c.title}\n{c.summary}" for c in children
    )
    top = ", ".join(rank_members(G, community.members)[:15])
    return ROLLUP_PROMPT.format(top_entities=top, children=child_text)


def template_report(G: nx.Graph, community: Community) -> Tuple[str, str]:
    """Summary for very small communities, assembled from entity descriptions without an LLM call."""
    ranked = rank_members(G, community.members)
    title = " / ".join(n.title() for n in ranked[:3])
    parts = []
    for n in ranked:
        d = G.nodes[n]
        first = str(d.get("description", "")).split(" | ")[0]
        parts.append(f"{n} ({d.get('type', 'CONCEPT')}): {truncate(first, 200)}")
    return title, f"Small community of {len(ranked)} entities. " + " ".join(p.rstrip(".") + "." for p in parts)


def cache_path(cache_dir: str, prompt: str) -> str:
    # Keyed by prompt content: if a child summary changes, the parent prompt and key change too
    return os.path.join(cache_dir, hashlib.sha1(prompt.encode("utf-8")).hexdigest() + ".json")


def load_cached(cache_dir: str, prompt: str) -> Optional[Dict[str, str]]:
    path = cache_path(cache_dir, prompt)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_report(text: str) -> Dict[str, str]:
    data = json.loads(text, strict=False)
    title = " ".join(str(data.get("title") or "").split())
    summary = str(data.get("summary") or "").strip()
    if not title or not summary:
        raise ValueError("Report is missing a title or summary.")
    return {"title": title, "summary": summary}


def run_llm_tasks(
    tasks: List[Tuple[Community, str]],
    keys: List[str],
    args: argparse.Namespace
) -> Dict[str, Dict[str, str]]:
    """Generates reports for (community, prompt) tasks, one worker thread per key, caching each result."""
    schema_closed = args.backend == "openai"
    schema = response_json_schema(CommunityReport, closed_objects=schema_closed)

    def worker(thread_id: int, key: str, items: List[Tuple[Community, str]]) -> Dict[str, Dict[str, str]]:
        if args.backend == "gemini":
            generate: GenerateFn = make_gemini_generator(key, args.model, schema=schema)
        else:
            generate = make_openai_generator(key, args.model, args.base_url, schema=schema)
        results = {}
        for community, prompt in items:
            try:
                report = parse_report(generate_with_retry(generate, prompt, thread_id))
            except Exception as e:
                if is_fatal_error(e):
                    print(f"[Thread-{thread_id}] Fatal API error, stopping this worker: {e}", file=sys.stderr)
                    break
                print(f"[Thread-{thread_id}] [{community.community_id}] Failed: {e}", file=sys.stderr)
                continue
            report["model"] = f"{args.backend}:{args.model}"
            with open(cache_path(args.cache_dir, prompt), "w", encoding="utf-8") as f:
                json.dump({"community_id": community.community_id, **report}, f, indent=2, ensure_ascii=False)
            results[community.community_id] = report
            print(f"[Thread-{thread_id}] [{community.community_id}] {report['title']}")
            time.sleep(args.delay_per_key)
        return results

    slices = [tasks[i::len(keys)] for i in range(len(keys))]
    results: Dict[str, Dict[str, str]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(keys)) as executor:
        futures = [executor.submit(worker, i, key, items) for i, (key, items) in enumerate(zip(keys, slices)) if items]
        for future in concurrent.futures.as_completed(futures):
            results.update(future.result())
    return results


def summarize_hierarchy(
    G: nx.Graph,
    hierarchy: List[List[Community]],
    keys: List[str],
    args: argparse.Namespace
) -> bool:
    """Fills in title/summary for every community, deepest level first. Returns False if incomplete."""
    by_id = {c.community_id: c for level in hierarchy for c in level}
    os.makedirs(args.cache_dir, exist_ok=True)

    for level in reversed(hierarchy):
        tasks: List[Tuple[Community, str]] = []
        for c in level:
            if c.children and not c.is_split:
                child = by_id[c.children[0]]
                c.title, c.summary, c.summary_source = child.title, child.summary, "copy"
                continue
            if not c.children and len(c.members) < args.min_llm_size:
                c.title, c.summary = template_report(G, c)
                c.summary_source = "template"
                continue
            prompt = rollup_prompt(G, c, by_id) if c.children else leaf_prompt(G, c, args.max_context_chars)
            cached = load_cached(args.cache_dir, prompt)
            if cached:
                c.title, c.summary, c.summary_source = cached["title"], cached["summary"], "llm"
            else:
                tasks.append((c, prompt))

        level_name = f"C{level[0].level}"
        print(f"\n{level_name}: {len(level)} communities, {len(tasks)} need an LLM call "
              f"({sum(c.summary_source == 'llm' for c in level)} cached)")
        if tasks:
            results = run_llm_tasks(tasks, keys, args)
            for c, _ in tasks:
                if c.community_id in results:
                    c.title = results[c.community_id]["title"]
                    c.summary = results[c.community_id]["summary"]
                    c.summary_source = "llm"
            missing = [c.community_id for c, _ in tasks if c.community_id not in results]
            if missing:
                print(f"\n{len(missing)} {level_name} report(s) could not be generated (e.g. {missing[:5]}). "
                      f"Completed reports are cached in {args.cache_dir}; re-run the same command to resume.",
                      file=sys.stderr)
                return False
    return True


def export(
    G: nx.Graph,
    hierarchy: List[List[Community]],
    args: argparse.Namespace,
    excluded_nodes: int
) -> None:
    summaries = {}
    for level in hierarchy:
        summaries[f"C{level[0].level}"] = [
            {
                "community_id": c.community_id,
                "level": c.level,
                "title": c.title,
                "summary": c.summary,
                "size": len(c.members),
                "entities": rank_members(G, c.members),
                "parent": c.parent,
                "children": c.children,
            }
            for c in level
        ]
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)

    assignments: Dict[str, Dict[str, str]] = {}
    for level in hierarchy:
        for c in level:
            for n in c.members:
                assignments.setdefault(n, {})[f"C{c.level}"] = c.community_id
    metadata = {
        "graph": os.path.relpath(args.graph, REPO_ROOT),
        "levels": len(hierarchy),
        "communities_per_level": {f"C{l[0].level}": len(l) for l in hierarchy},
        "nodes_clustered": len(assignments),
        "nodes_excluded": excluded_nodes,
        "algorithm": "leiden (RBConfigurationVertexPartition, weighted)",
        "top_resolution": args.top_resolution,
        "resolution": args.resolution,
        "max_cluster_size": args.max_cluster_size,
        "min_llm_size": args.min_llm_size,
        "seed": args.seed,
        "model": f"{args.backend}:{args.model}",
    }
    with open(args.assignments, "w", encoding="utf-8") as f:
        json.dump({"metadata": metadata, "assignments": assignments}, f, indent=2, ensure_ascii=False)
    print(f"\nWrote {args.output}\nWrote {args.assignments}")


def main():
    parser = argparse.ArgumentParser(description="GraphRAG Phase 4: Hierarchical Leiden community detection & summarization.")
    parser.add_argument("--graph", default=DEFAULT_GRAPH, help="Node-link graph JSON (default: data/graph_denoised.json)")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Community summaries JSON (default: data/community_summaries.json)")
    parser.add_argument("--assignments", default=DEFAULT_ASSIGNMENTS, help="Entity -> community mapping JSON")
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR, help="Per-report cache used to resume interrupted runs")
    parser.add_argument("--levels", type=int, default=3, help="Number of hierarchy levels C0..C{n-1} (default: 3)")
    parser.add_argument("--top-resolution", type=float, default=0.5, help="Leiden resolution for C0 (default: 0.5, ~34 communities)")
    parser.add_argument("--resolution", type=float, default=1.0, help="Leiden resolution when re-clustering at lower levels (default: 1.0)")
    parser.add_argument("--max-cluster-size", type=int, default=80, help="Re-cluster communities larger than this at the next level (default: 80)")
    parser.add_argument("--min-llm-size", type=int, default=5, help="Leaf communities smaller than this get a template summary, no LLM call (default: 5)")
    parser.add_argument("--max-context-chars", type=int, default=20000, help="Character budget for a leaf community prompt (default: 20000)")
    parser.add_argument("--seed", type=int, default=42, help="Leiden random seed (default: 42)")
    parser.add_argument("--all-components", action="store_true",
                        help="Also cluster the small disconnected components (each becomes its own C0 community). "
                             "Default: largest connected component only")
    parser.add_argument("--dry-run", action="store_true", help="Build the hierarchy and report LLM calls needed, without calling the LLM")
    parser.add_argument("--backend", choices=["gemini", "openai"], default="gemini", help="LLM backend (see extraction.py)")
    parser.add_argument("--base-url", default="http://localhost:11434/v1", help="Base URL for --backend openai")
    parser.add_argument("--model", default=None, help="Model (default: gemini-3.5-flash-lite for gemini, qwen2.5:7b-instruct for openai)")
    parser.add_argument("--api-keys", default=None, help="Comma-separated API keys (default: from .env)")
    parser.add_argument("--delay-per-key", type=float, default=None, help="Seconds between requests per key (default: 4.0 gemini, 0 openai)")
    args = parser.parse_args()

    sys.stdout.reconfigure(line_buffering=True)
    load_dotenv()
    if args.model is None:
        args.model = "gemini-3.5-flash-lite" if args.backend == "gemini" else "qwen2.5:7b-instruct"
    if args.delay_per_key is None:
        args.delay_per_key = 4.0 if args.backend == "gemini" else 0.0

    print(f"[Phase 4] Loading graph {args.graph}...")
    G = load_graph(args.graph)
    components = sorted(nx.connected_components(G), key=len, reverse=True)
    main_nodes = sorted(components[0])
    extra = [sorted(c) for c in components[1:]] if args.all_components else []
    excluded = 0 if args.all_components else G.number_of_nodes() - len(main_nodes)
    print(f"Graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges; clustering "
          f"{len(main_nodes) + sum(map(len, extra)):,} nodes ({excluded:,} in small components excluded)")

    hierarchy = build_hierarchy(
        G, main_nodes, extra,
        levels=args.levels,
        top_resolution=args.top_resolution,
        resolution=args.resolution,
        max_cluster_size=args.max_cluster_size,
        seed=args.seed
    )
    for level in hierarchy:
        sizes = sorted((len(c.members) for c in level), reverse=True)
        split = sum(c.is_split for c in level)
        print(f"  C{level[0].level}: {len(level):>4} communities | sizes max {sizes[0]}, median {sizes[len(sizes) // 2]} "
              f"| {split} split further")

    if args.dry_run:
        by_id = {c.community_id: c for level in hierarchy for c in level}
        llm = sum(
            1 for level in hierarchy for c in level
            if (c.children and c.is_split) or (not c.children and len(c.members) >= args.min_llm_size)
        )
        print(f"\nDry run: {llm} LLM calls needed (before cache), {len(by_id)} communities total.")
        return

    keys = load_api_keys(args.api_keys) if args.backend == "gemini" else \
        [k.strip() for k in (args.api_keys or os.environ.get("OPENAI_API_KEY", "local")).split(",") if k.strip()]

    start = time.time()
    complete = summarize_hierarchy(G, hierarchy, keys, args)
    print(f"\nSummarization took {time.time() - start:.0f}s.")
    if not complete:
        sys.exit(2)
    export(G, hierarchy, args, excluded)
    print("[Phase 4] Community detection & summarization completed successfully!")


if __name__ == "__main__":
    main()
