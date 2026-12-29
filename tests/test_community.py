import argparse
import json
import os
import sys

import networkx as nx
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import community  # noqa: E402


def clustered_graph(groups=4, size=12):
    """`groups` dense cliques joined in a ring by single weak edges."""
    G = nx.Graph()
    for g in range(groups):
        members = [f"G{g}_N{i}" for i in range(size)]
        for i, u in enumerate(members):
            G.add_node(u, type="CONCEPT", description=f"Entity {u}")
            for v in members[i + 1:]:
                G.add_edge(u, v, weight=3.0, description=f"{u} -> {v}: related")
    for g in range(groups):
        G.add_edge(f"G{g}_N0", f"G{(g + 1) % groups}_N0", weight=1.0, description="bridge")
    return G


def args_for(tmp_path, **overrides):
    defaults = dict(
        min_llm_size=5, max_context_chars=20000, cache_dir=str(tmp_path / "cache"),
        backend="gemini", model="fake-model", base_url="", delay_per_key=0.0,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def test_hierarchy_levels_are_complete_partitions():
    G = clustered_graph()
    nodes = sorted(G.nodes())
    hierarchy = community.build_hierarchy(G, nodes, [], levels=3, top_resolution=0.5, max_cluster_size=5)
    by_id = {c.community_id: c for level in hierarchy for c in level}
    for level in hierarchy:
        members = [n for c in level for n in c.members]
        assert sorted(members) == nodes, "every level must cover each node exactly once"
    for level in hierarchy[1:]:
        for c in level:
            parent = by_id[c.parent]
            assert set(c.members) <= set(parent.members)
            assert c.community_id in parent.children
    # The four cliques are found as top-level communities
    assert len(hierarchy[0]) == 4


def test_small_communities_are_carried_down_unchanged():
    G = clustered_graph()
    hierarchy = community.build_hierarchy(G, sorted(G.nodes()), [], levels=3, max_cluster_size=100)
    assert [len(level) for level in hierarchy] == [len(hierarchy[0])] * 3
    for parent, child in zip(hierarchy[0], hierarchy[1]):
        assert parent.children == [child.community_id]
        assert child.members == parent.members
        assert not parent.is_split


def test_summarize_bottom_up_with_cache_and_copies(tmp_path, monkeypatch):
    G = clustered_graph()
    hierarchy = community.build_hierarchy(G, sorted(G.nodes()), [], levels=2, max_cluster_size=100)
    prompts = []

    def fake_generator(key, model, schema=None):
        def generate(prompt):
            prompts.append(prompt)
            return json.dumps({"title": f"Title {len(prompts)}", "summary": "A summary."})
        return generate

    monkeypatch.setattr(community, "make_gemini_generator", fake_generator)
    args = args_for(tmp_path)
    assert community.summarize_hierarchy(G, hierarchy, ["k1", "k2"], args)

    leaves, tops = hierarchy[1], hierarchy[0]
    assert all(c.summary_source == "llm" for c in leaves)
    # Unsplit parents reuse their only child's report instead of calling the LLM
    assert all(c.summary_source == "copy" for c in tops)
    assert [c.title for c in tops] == [c.title for c in leaves]
    assert len(prompts) == len(leaves)
    assert all("ENTITIES" in p for p in prompts)

    # A second run is served entirely from the cache
    prompts.clear()
    hierarchy = community.build_hierarchy(G, sorted(G.nodes()), [], levels=2, max_cluster_size=100)
    assert community.summarize_hierarchy(G, hierarchy, ["k1"], args)
    assert prompts == []


def test_split_parents_roll_up_child_summaries(tmp_path, monkeypatch):
    G = clustered_graph()
    hierarchy = community.build_hierarchy(G, sorted(G.nodes()), [], levels=2, top_resolution=0.01, max_cluster_size=5)
    top = hierarchy[0]
    assert top and all(c.is_split for c in top)
    prompts = []

    def fake_generator(key, model, schema=None):
        def generate(prompt):
            prompts.append(prompt)
            return json.dumps({"title": "T", "summary": "S"})
        return generate

    monkeypatch.setattr(community, "make_gemini_generator", fake_generator)
    assert community.summarize_hierarchy(G, hierarchy, ["k1"], args_for(tmp_path))
    rollups = [p for p in prompts if "SUB-COMMUNITY REPORTS" in p]
    assert len(rollups) == len(top)
    # Parents are summarized from child reports, not from raw entity lists
    assert all("ENTITIES (name" not in p for p in rollups)
    for parent in top:
        assert any(all(child in p for child in parent.children) for p in rollups)


def test_tiny_leaves_get_template_without_llm(tmp_path, monkeypatch):
    G = nx.Graph()
    G.add_node("A", type="CROP", description="First | second")
    G.add_node("B", type="ANIMAL", description="Bee")
    G.add_edge("A", "B", weight=1.0, description="A -> B: pollinated by")
    hierarchy = community.build_hierarchy(G, ["A", "B"], [], levels=1)
    monkeypatch.setattr(community, "make_gemini_generator", lambda *a, **k: pytest.fail("LLM must not be called"))
    assert community.summarize_hierarchy(G, hierarchy, ["k1"], args_for(tmp_path))
    c = hierarchy[0][0]
    assert c.summary_source == "template"
    assert "A (CROP): First." in c.summary


def test_failed_reports_leave_run_incomplete(tmp_path, monkeypatch):
    G = clustered_graph()
    hierarchy = community.build_hierarchy(G, sorted(G.nodes()), [], levels=1)

    def broken_generator(key, model, schema=None):
        return lambda prompt: "not json"

    monkeypatch.setattr(community, "make_gemini_generator", broken_generator)
    monkeypatch.setattr(community, "generate_with_retry", lambda generate, prompt, thread_id: generate(prompt))
    assert not community.summarize_hierarchy(G, hierarchy, ["k1"], args_for(tmp_path))


def test_report_schema_keeps_field_named_title():
    # Schema cleanup strips Pydantic "title" metadata; it must not drop a property named "title"
    schema = community.response_json_schema(community.CommunityReport)
    assert set(schema["properties"]) == {"title", "summary"}
    assert set(schema["required"]) == {"title", "summary"}
    assert "title" not in schema["properties"]["title"]
