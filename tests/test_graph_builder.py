import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from graph_builder import ( 
    clean_name,
    clean_type,
    collect_head_nouns,
    deduplicate_entities,
    deduplicate_relationships,
    refine_type,
)

KNOWN_HEADS = collect_head_nouns([
    "HONEY BEE", "BEE", "FARMER", "COLONY", "CALF", "POTATO", "VIRUS", "COVER CROP",
    "CROP ROTATION", "CORN", "JAM", "GAIN", "COOKIE", "HORSE", "WEEK",
])


@pytest.mark.parametrize("raw, expected", [
    # Orthographic normalization
    ("  honey   bee. ", "HONEY BEE"),
    ('"Nitrogen"', "NITROGEN"),
    ("Appalachian Sustainable Agriculture Project (ASAP)", "APPALACHIAN SUSTAINABLE AGRICULTURE PROJECT"),
    # Synonyms, acronyms, scientific names, compounds
    ("USDA", "UNITED STATES DEPARTMENT OF AGRICULTURE"),
    ("Apis mellifera", "HONEY BEE"),
    ("maize", "CORN"),
    ("HONEYBEES", "HONEY BEE"),
    ("ROTATION OF CROPS", "CROP ROTATION"),
    # Attested singularization
    ("BEES", "BEE"),
    ("HONEY BEES", "HONEY BEE"),
    ("FARMERS", "FARMER"),
    ("COLONIES", "COLONY"),
    ("CALVES", "CALF"),
    ("POTATOES", "POTATO"),
    ("VIRUSES", "VIRUS"),
    ("COOKIES", "COOKIE"),
    ("HORSES", "HORSE"),
    ("COVER CROPS", "COVER CROP"),
    # Proper nouns / Latin words must not be mangled
    ("LISA JONES", "LISA JONES"),
    ("JAMES", "JAMES"),
    ("GAINES", "GAINES"),
    ("DIABETES", "DIABETES"),
    ("SPECIES", "SPECIES"),
    ("UNITED STATES", "UNITED STATES"),
    ("NEWS", "NEWS"),
])
def test_clean_name(raw, expected):
    assert clean_name(raw, KNOWN_HEADS) == expected


def test_clean_name_empty():
    assert clean_name(None, KNOWN_HEADS) == ""
    assert clean_name('  "" ', KNOWN_HEADS) == ""


@pytest.mark.parametrize("raw, expected", [
    ("PERSON", "PERSON"),
    ("crop", "CROP"),
    ('CROP", "DESCRIPTION": "FRUIT GROWN IN THE ORCHARDS"', "CROP"),
    ("ORGANIZATION”,", "ORGANIZATION"),
    ("ORGANIZATIONIDV0123456789 DESCRIPTION:", "ORGANIZATION"),
    ("PERSONS", "PERSON"),
    ("CROP/ANIMAL", "ANIMAL"),
    ("CROPURAL_ANIMAL", "ANIMAL"),
    ("DISEASE/PEST", "PEST_DISEASE"),
    ("INSECTICIDE", "CHEMICAL"),
    ("TECHNOLOGY / PRACTICE", "TECHNOLOGY"),
    ("BOOK", "PUBLICATION"),
    ("", "CONCEPT"),
    (None, "CONCEPT"),
    ("SOMETHING ELSE", "CONCEPT"),
])
def test_clean_type(raw, expected):
    assert clean_type(raw) == expected


def test_refine_type_overrides_catch_all_only():
    assert refine_type("HONEY BEE", "CROP") == "ANIMAL"
    assert refine_type("VARROA MITE", "CONCEPT") == "PEST_DISEASE"
    assert refine_type("HONEY", "CROP") == "PRODUCT"
    # Specific types are trusted over the head-noun table
    assert refine_type("AMERICAN BEE", "ORGANIZATION") == "ORGANIZATION"
    assert refine_type("CORN", "CROP") == "CROP"


def test_deduplicate_entities_merges_and_votes():
    raw = [
        {"name": "Honey bees", "type": "CROP", "description": "a", "source_chunk": "chunk_001"},
        {"name": "HONEYBEE", "type": "CROP", "description": "b", "source_chunk": "chunk_002"},
        {"name": "Apis mellifera", "type": "ANIMAL", "description": "a", "source_chunk": "chunk_002"},
        {"description": "no name", "source_chunk": "chunk_003"},
    ]
    ents = deduplicate_entities(raw, KNOWN_HEADS)
    assert list(ents) == ["HONEY BEE"]
    bee = ents["HONEY BEE"]
    assert bee["type"] == "ANIMAL"
    assert bee["frequency"] == 3
    assert bee["source_chunks"] == ["chunk_001", "chunk_002"]
    assert bee["description"] == "a | b"


def test_deduplicate_relationships_weight_is_distinct_chunks():
    ents = {}
    raw = [
        {"source": "VARROA MITE", "target": "HONEY BEE", "description": "parasitizes", "weight": 1e24, "source_chunk": "chunk_001"},
        {"source": "HONEY BEES", "target": "VARROA MITE", "description": "host of", "weight": float("inf"), "source_chunk": "chunk_001"},
        {"source": "VARROA MITE", "target": "HONEY BEE", "description": "parasitizes", "weight": None, "source_chunk": "chunk_002"},
        {"source": "BEE", "target": "BEES", "description": "self loop", "source_chunk": "chunk_002"},
        {"target": "HONEY BEE", "description": "missing source", "source_chunk": "chunk_003"},
    ]
    edges = deduplicate_relationships(raw, ents, known_heads=KNOWN_HEADS)
    assert list(edges) == [("HONEY BEE", "VARROA MITE")]
    edge = edges[("HONEY BEE", "VARROA MITE")]
    assert edge["weight"] == 2.0
    assert edge["mention_count"] == 3
    assert edge["llm_weight"] == 12.0  # 10 (clamped) + 1 (inf) + 1 (None)
    # Original direction survives in the descriptions of the undirected edge
    assert edge["all_descriptions"] == [
        "VARROA MITE -> HONEY BEE: parasitizes",
        "HONEY BEE -> VARROA MITE: host of",
    ]
    # Endpoints never extracted as entities are registered and counted per mention
    assert ents["VARROA MITE"]["type"] == "PEST_DISEASE"
    assert ents["VARROA MITE"]["frequency"] == 3
    assert ents["VARROA MITE"]["source_chunks"] == ["chunk_001", "chunk_002"]
