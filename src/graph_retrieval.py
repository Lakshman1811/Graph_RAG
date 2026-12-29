#!/usr/bin/env python3
"""
Graph-based retrieval over the Phase 3 knowledge graph.

1. Personalized PageRank (PPR), HippoRAG-style: relevance is seeded on entities
   (from the top dense-retrieved chunks and from entity names in the question)
   and spread through the weighted entity graph. Chunks are then scored by the
   PPR mass of the entities they mention.

2. PathRAG flow-based pruning: starting from each key entity, a unit of
   "resource" flows outward, split evenly across a node's neighbours and decayed
   by `alpha` at every hop. Nodes whose outgoing share falls below `theta` are not
   expanded, which prunes weak and hub-dominated branches. Simple paths between
   key entities through the surviving nodes are scored by their average resource
   (reliability), and only the most reliable ones are kept.
"""

import re
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import scipy.sparse as sp


def _normalize_text(text: str) -> str:
    return " " + re.sub(r"[^A-Z0-9]+", " ", text.upper()).strip() + " "


class EntityGraph:
    """Precomputed structures for fast PPR and path search on an undirected weighted graph."""

    def __init__(self, G: nx.Graph, min_name_length: int = 4):
        self.G = G
        self.nodes: List[str] = sorted(G.nodes())
        self.index: Dict[str, int] = {n: i for i, n in enumerate(self.nodes)}
        n = len(self.nodes)

        rows, cols, vals = [], [], []
        for u, v, d in G.edges(data=True):
            w = float(d.get("weight", 1.0))
            i, j = self.index[u], self.index[v]
            rows += [i, j]
            cols += [j, i]
            vals += [w, w]
        W = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
        strength = np.asarray(W.sum(axis=1)).ravel()
        self.dangling = strength == 0
        inv = np.divide(1.0, strength, out=np.zeros_like(strength), where=strength > 0)
        # Column-stochastic transition matrix: P_T[j, i] = W[i, j] / strength[i]
        self.P_T = (sp.diags(inv) @ W).T.tocsr()

        self.degree: Dict[str, int] = dict(G.degree())
        # Edges with a real relationship description. About half the raw relationships were
        # extracted without one; those edges only carry a placeholder and make empty path steps.
        self.informative = {
            (u, v) if u <= v else (v, u)
            for u, v, d in G.edges(data=True)
            if not str(d.get("description", "")).startswith("Relationship connecting")
        }
        # Longest names first so 'HONEY BEE' is preferred over 'BEE' when both match
        self.match_names: List[Tuple[str, str]] = sorted(
            ((_normalize_text(name), name) for name in self.nodes if len(name) >= min_name_length),
            key=lambda x: -len(x[0])
        )

    # ------------------------------------------------------------------
    # Personalized PageRank
    # ------------------------------------------------------------------

    def match_question_entities(self, question: str) -> List[str]:
        """Entities whose (singular or simple plural) name appears verbatim in the question."""
        q = _normalize_text(question)
        hits = []
        for norm, name in self.match_names:
            plural = norm[:-1] + "S "
            if norm in q or plural in q:
                if not any(norm in _normalize_text(h) for h in hits):
                    hits.append(name)
        return hits

    def personalized_pagerank(
        self,
        seeds: Dict[str, float],
        damping: float = 0.5,
        max_iter: int = 100,
        tol: float = 1e-9,
    ) -> np.ndarray:
        """
        PPR vector over self.nodes. With probability `damping` the walk follows an
        edge (proportionally to weight); otherwise it restarts at the seed
        distribution. Dangling mass also returns to the seeds.
        """
        s = np.zeros(len(self.nodes))
        for name, weight in seeds.items():
            if name in self.index and weight > 0:
                s[self.index[name]] += weight
        if s.sum() == 0:
            return s
        s /= s.sum()
        r = s.copy()
        for _ in range(max_iter):
            r_new = damping * (self.P_T @ r)
            r_new += (1.0 - damping + damping * r[self.dangling].sum()) * s
            if np.abs(r_new - r).sum() < tol:
                r = r_new
                break
            r = r_new
        return r

    def top_entities(self, ppr: np.ndarray, k: int) -> List[str]:
        order = np.argsort(-ppr)[:k]
        return [self.nodes[i] for i in order if ppr[i] > 0]

    # ------------------------------------------------------------------
    # PathRAG flow-based pruning
    # ------------------------------------------------------------------

    def propagate_resource(self, source: str, alpha: float, theta: float, max_hops: int) -> Dict[str, float]:
        """
        Layered resource flow from `source` (resource 1.0). A node passes
        alpha * resource / degree to each neighbour; nodes whose share would be
        below `theta` are not expanded (early stopping). Returns the resource of
        every reached node at the hop where it was first reached.
        """
        resource = {source: 1.0}
        frontier = {source: 1.0}
        for _ in range(max_hops):
            incoming: Dict[str, float] = defaultdict(float)
            for node, res in frontier.items():
                share = alpha * res / max(1, self.degree.get(node, 1))
                if share < theta:
                    continue
                for nb in self.G.neighbors(node):
                    incoming[nb] += share
            frontier = {nb: r for nb, r in incoming.items() if nb not in resource}
            resource.update(frontier)
            if not frontier:
                break
        return resource

    def flow_paths(
        self,
        key_entities: Sequence[str],
        alpha: float = 0.8,
        theta: float = 0.05,
        max_hops: int = 3,
        max_paths: int = 15,
        max_expansions: int = 20000,
        informative_only: bool = True,
    ) -> List[Tuple[List[str], float]]:
        """
        Most reliable relational paths between pairs of key entities.
        A path's reliability is the mean resource of the nodes it reaches after
        the source; only nodes that survived pruning are traversed, and (by
        default) only edges that carry a real relationship description.
        """
        keys = [k for k in dict.fromkeys(key_entities) if k in self.G]
        key_set = set(keys)
        best: Dict[Tuple[str, ...], float] = {}

        for source in keys:
            resource = self.propagate_resource(source, alpha, theta, max_hops)
            allowed = set(resource)
            budget = [max_expansions]

            def dfs(path: List[str]) -> None:
                if budget[0] <= 0:
                    return
                budget[0] -= 1
                node = path[-1]
                if len(path) > 1 and node in key_set:
                    score = float(np.mean([resource[n] for n in path[1:]]))
                    canonical = tuple(path) if path[0] <= path[-1] else tuple(reversed(path))
                    best[canonical] = max(best.get(canonical, 0.0), score)
                    return
                if len(path) - 1 >= max_hops:
                    return
                for nb in self.G.neighbors(node):
                    if nb in allowed and nb not in path and (
                        not informative_only or ((node, nb) if node <= nb else (nb, node)) in self.informative
                    ):
                        dfs(path + [nb])

            dfs([source])

        ranked = sorted(best.items(), key=lambda x: (-x[1], len(x[0]), x[0]))[:max_paths]
        return [(list(p), s) for p, s in ranked]

    def edge_statement(self, a: str, b: str, max_chars: int = 200) -> str:
        """One relationship description for edge a-b, written in its original direction."""
        data = self.G.edges[a, b]
        descriptions = [d.strip() for d in str(data.get("description", "")).split(" | ") if d.strip()]
        for prefix, arrow in ((f"{a} -> {b}:", f"{a} --> {b}"), (f"{b} -> {a}:", f"{b} --> {a}")):
            for d in descriptions:
                if d.startswith(prefix):
                    return f"{arrow}: {d[len(prefix):].strip()[:max_chars]}"
        text = descriptions[0][:max_chars] if descriptions else "related"
        return f"{a} -- {b}: {text}"

    def path_text(self, path: Sequence[str]) -> str:
        return " ; ".join(self.edge_statement(a, b) for a, b in zip(path, path[1:]))


def path_edges(paths: Iterable[Sequence[str]]) -> List[Tuple[str, str]]:
    """Unique undirected edges used by a set of paths, in first-seen order."""
    seen, edges = set(), []
    for p in paths:
        for a, b in zip(p, p[1:]):
            key = (a, b) if a <= b else (b, a)
            if key not in seen:
                seen.add(key)
                edges.append(key)
    return edges
