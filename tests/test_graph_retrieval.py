import os
import sys

import networkx as nx
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from graph_retrieval import EntityGraph, path_edges  # noqa: E402


def edge(G, a, b, w=1.0, desc=None):
    G.add_edge(a, b, weight=w, description=desc if desc is not None else f"{a} -> {b}: {a} relates to {b}")


def chain_graph():
    """A - B - C - D chain plus a hub H connected to many leaves."""
    G = nx.Graph()
    for a, b in [("A", "B"), ("B", "C"), ("C", "D")]:
        edge(G, a, b)
    for i in range(30):
        edge(G, "HUB", f"LEAF{i}")
    edge(G, "HUB", "A")
    return G


def test_ppr_is_a_distribution_concentrated_near_seeds():
    eg = EntityGraph(chain_graph())
    r = eg.personalized_pagerank({"A": 1.0})
    assert r.sum() == pytest.approx(1.0)
    score = {n: r[eg.index[n]] for n in eg.nodes}
    assert score["A"] > score["B"] > score["C"] > score["D"]
    assert eg.top_entities(r, 1) == ["A"]


def test_ppr_follows_edge_weights():
    G = nx.Graph()
    edge(G, "S", "STRONG", w=10.0)
    edge(G, "S", "WEAK", w=1.0)
    eg = EntityGraph(G)
    r = eg.personalized_pagerank({"S": 1.0})
    assert r[eg.index["STRONG"]] > r[eg.index["WEAK"]]


def test_ppr_without_valid_seeds_is_zero():
    eg = EntityGraph(chain_graph())
    assert eg.personalized_pagerank({"MISSING": 1.0}).sum() == 0


def test_question_entity_matching_prefers_longest_names_and_plurals():
    G = nx.Graph()
    for a, b in [("HONEY BEE", "VARROA MITE"), ("BEE", "BEEKEEPER"), ("BEEKEEPER", "HIVE TOOL")]:
        edge(G, a, b)
    eg = EntityGraph(G, min_name_length=3)
    hits = eg.match_question_entities("How do varroa mites harm honey bees, and how do beekeepers respond?")
    assert "HONEY BEE" in hits and "VARROA MITE" in hits and "BEEKEEPER" in hits
    # 'BEE' is part of the longer match 'HONEY BEE', so it is not added separately
    assert "BEE" not in hits


def test_flow_pruning_stops_at_hubs():
    eg = EntityGraph(chain_graph())
    # From A (degree 2) resource reaches B, C, D within 3 hops
    reached = eg.propagate_resource("A", alpha=0.8, theta=0.05, max_hops=3)
    assert {"B", "C", "D"} <= set(reached)
    # The hub has degree 31: its share alpha * r / 31 falls below theta, so its leaves are never reached
    assert not any(n.startswith("LEAF") for n in reached)
    assert reached["B"] > reached["C"] > reached["D"]


def test_flow_paths_connect_key_entities_and_rank_short_reliable_paths_first():
    G = chain_graph()
    edge(G, "A", "D")  # direct shortcut
    eg = EntityGraph(G)
    paths = eg.flow_paths(["A", "D"], alpha=0.8, theta=0.01, max_hops=3)
    assert paths, "expected at least one path"
    assert paths[0][0] in (["A", "D"], ["D", "A"])
    for p, score in paths:
        assert {p[0], p[-1]} == {"A", "D"} and 0 < score <= 1
    # No duplicate reversed paths
    assert len({tuple(p) for p, _ in paths}) == len({tuple(sorted([tuple(p), tuple(reversed(p))])) for p, _ in paths})


def test_flow_paths_skip_placeholder_edges():
    G = nx.Graph()
    edge(G, "A", "B", desc="Relationship connecting 'A' and 'B'.")
    edge(G, "B", "C")
    eg = EntityGraph(G)
    assert eg.flow_paths(["A", "C"], theta=0.01) == []
    assert eg.flow_paths(["A", "C"], theta=0.01, informative_only=False)


def test_edge_statement_keeps_original_direction():
    G = nx.Graph()
    G.add_edge("BEE", "MITE", weight=1.0, description="MITE -> BEE: The mite parasitizes the bee")
    eg = EntityGraph(G)
    assert eg.edge_statement("BEE", "MITE") == "MITE --> BEE: The mite parasitizes the bee"
    assert "MITE --> BEE" in eg.path_text(["BEE", "MITE"])


def test_path_edges_are_unique_and_undirected():
    assert path_edges([["A", "B", "C"], ["C", "B"], ["B", "A", "D"]]) == [("A", "B"), ("B", "C"), ("A", "D")]
