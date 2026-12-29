#!/usr/bin/env python3
"""
GraphRAG Phase 3: Knowledge Graph Assembly & Deduplication.

This module processes raw extracted entities and relationships from Phase 2
(either data/extracted_elements.json or directly from data/extracted_chunks/),
performs entity resolution and normalization, aggregates multi-edges, builds
a weighted NetworkX graph, and exports the graph in multiple formats (JSON, GraphML).
"""

import os
import sys
import re
import json
import math
import argparse
from collections import Counter, defaultdict
from typing import Dict, Any, Iterable, List, Tuple, Set, Optional
import networkx as nx

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_SCRIPT_DIR)
DATA_DIR = os.path.join(REPO_ROOT, "data")
DEFAULT_ELEMENTS_FILE = os.path.join(DATA_DIR, "extracted_elements.json")
DEFAULT_CHUNKS_DIR = os.path.join(DATA_DIR, "extracted_chunks")


# Regex matching characters disallowed in XML 1.0 documents
_ILLEGAL_XML_CHARS_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x84\x86-\x9f\ud800-\udfff\ufffe\uffff]"
)


def sanitize_for_xml(val: Any) -> str:
    """Removes non-printable control characters that are illegal in XML 1.0 / GraphML."""
    if val is None:
        return ""
    return _ILLEGAL_XML_CHARS_RE.sub("", str(val))


# Exceptions that end in S/ES but should NOT be singularized
PLURAL_EXCEPTIONS = {
    'UNITED STATES', 'GRASS', 'MASS', 'BASS', 'CROSS', 'LOSS', 'STATUS', 
    'VIRUS', 'SPECIES', 'SERIES', 'LIVESTOCK', 'HUMUS', 'BIOMASS', 'GAS', 
    'PHOSPHORUS', 'CITRUS', 'CAMPUS', 'CHASSIS', 'CORPS', 'DEBRIS', 'MOLASSES',
    'TEXAS', 'KANSAS', 'ARKANSAS', 'NETHERLANDS', 'WALES', 'BRUSSELS', 'PARIS',
    'ATHENS', 'ILLINOIS', 'MASSACHUSETTS', 'COLORADO SPRINGS', 'NEW ORLEANS'
}

# Irregular English noun plurals
IRREGULAR_PLURALS = {
    'GEESE': 'GOOSE', 'MICE': 'MOUSE', 'LICE': 'LOUSE', 'OXEN': 'OX',
    'CHILDREN': 'CHILD', 'MEN': 'MAN', 'WOMEN': 'WOMAN', 'PEOPLE': 'PERSON',
    'CALVES': 'CALF', 'LEAVES': 'LEAF', 'WOLVES': 'WOLF', 'LIVES': 'LIFE',
    'KNIVES': 'KNIFE', 'SHELVES': 'SHELF'
}

# Common domain compound / whitespace alias mappings
COMPOUND_ALIASES = {
    'HONEYBEE': 'HONEY BEE',
    'HONEYBEES': 'HONEY BEE',
    'BEEHIVE': 'BEE HIVE',
    'BEEHIVES': 'BEE HIVE',
    'BEEKEEPER': 'BEEKEEPER',
    'BEEKEEPERS': 'BEEKEEPER',
    'BEESWAX': 'BEESWAX',
    'BEEWAX': 'BEESWAX',
}

# Domain Synonyms, Acronyms, and Scientific Name mappings to canonical entities
DOMAIN_SYNONYMS = {
    # Acronyms -> Canonical Full Name
    "USDA": "UNITED STATES DEPARTMENT OF AGRICULTURE",
    "U.S.D.A.": "UNITED STATES DEPARTMENT OF AGRICULTURE",
    "U.S. DEPARTMENT OF AGRICULTURE": "UNITED STATES DEPARTMENT OF AGRICULTURE",
    "EPA": "ENVIRONMENTAL PROTECTION AGENCY",
    "E.P.A.": "ENVIRONMENTAL PROTECTION AGENCY",
    "IPM": "INTEGRATED PEST MANAGEMENT",
    "CSA": "COMMUNITY SUPPORTED AGRICULTURE",
    "ASAP": "APPALACHIAN SUSTAINABLE AGRICULTURE PROJECT",
    "SARE": "SUSTAINABLE AGRICULTURE RESEARCH AND EDUCATION",
    "NRCS": "NATURAL RESOURCES CONSERVATION SERVICE",
    "ARS": "AGRICULTURAL RESEARCH SERVICE",
    "USDA-ARS": "AGRICULTURAL RESEARCH SERVICE",
    "APHIS": "ANIMAL AND PLANT HEALTH INSPECTION SERVICE",
    "FSA": "FARM SERVICE AGENCY",
    "GMO": "GENETICALLY MODIFIED ORGANISM",
    "GMOS": "GENETICALLY MODIFIED ORGANISM",
    "ABF": "AMERICAN BEEKEEPING FEDERATION",
    "AHPA": "AMERICAN HONEY PRODUCERS ASSOCIATION",
    "IBRA": "INTERNATIONAL BEE RESEARCH ASSOCIATION",
    "LLCT": "LINCOLN LAND CONSERVATION TRUST",
    "JVUF": "JONES VALLEY URBAN FARM",

    # Scientific Names -> Common Names
    "APIS MELLIFERA": "HONEY BEE",
    "APIS MELLIFICA": "HONEY BEE",
    "ZEA MAYS": "CORN",
    "BOS TAURUS": "CATTLE",
    "GLYCINE MAX": "SOYBEAN",
    "SOLANUM TUBEROSUM": "POTATO",
    "SOLANUM LYCOPERSICUM": "TOMATO",
    "MEDICAGO SATIVA": "ALFALFA",
    "TRIFOLIUM": "CLOVER",

    # Agricultural & Botanical Synonyms
    "MAIZE": "CORN",
    "INDIAN CORN": "CORN",
    "ROTATIONAL CROPPING": "CROP ROTATION",
    "ROTATION OF CROPS": "CROP ROTATION",
    "ROTATION OF CROP": "CROP ROTATION",
    "SYNTHETIC FERTILIZER": "CHEMICAL FERTILIZER",
    "ARTIFICIAL FERTILIZER": "CHEMICAL FERTILIZER",
    "INORGANIC FERTILIZER": "CHEMICAL FERTILIZER",
    "MINERAL FERTILIZER": "CHEMICAL FERTILIZER",
    "ORGANIC MANURE": "MANURE",
    "ANIMAL MANURE": "MANURE",
    "BOVINE": "CATTLE",
    "DOMESTIC HONEY BEE": "HONEY BEE",
    "WESTERN HONEY BEE": "HONEY BEE",
    "EUROPEAN HONEY BEE": "HONEY BEE",
    "ITALIAN HONEY BEE": "HONEY BEE",
    "RUSSIAN HONEY BEE": "HONEY BEE",
    "CARNIOLAN HONEY BEE": "HONEY BEE",
    "AFRICANIZED HONEY BEE": "AFRICANIZED BEE",
    "BEEKEEPING OPERATION": "BEEKEEPING",
    "BEEKEEPING INDUSTRY": "BEEKEEPING",
    "BEEKEEPING PRACTICE": "BEEKEEPING",
    "EROSION OF SOIL": "SOIL EROSION",
    "PRODUCTION OF HONEY": "HONEY PRODUCTION",
    "POLLINATION OF CROP": "CROP POLLINATION",
    "POLLINATION OF CROPS": "CROP POLLINATION",
    "HEALTH OF SOIL": "SOIL HEALTH",
    "FERTILITY OF SOIL": "SOIL FERTILITY",
    "MANAGEMENT OF PEST": "PEST MANAGEMENT",
    "CONTROL OF PEST": "PEST CONTROL",
}


def singular_candidates(word: str) -> List[str]:
    """Returns plausible singular forms of an uppercase word, most likely first."""
    w = word.upper()
    if w in PLURAL_EXCEPTIONS or len(w) <= 3 or not w.endswith('S'):
        return []
    if w in IRREGULAR_PLURALS:
        return [IRREGULAR_PLURALS[w]]
    if w.endswith(('SS', 'US', 'IS')):
        return []
    candidates = []
    if w.endswith('IES') and len(w) > 4:
        candidates.append(w[:-3] + 'Y')
    candidates.append(w[:-1])
    if re.search(r'(S|SH|CH|X|Z|O)ES$', w) and len(w) > 4:
        candidates.append(w[:-2])
    return candidates


def to_singular_noun(word: str, known_heads: Optional[Set[str]] = None) -> str:
    """
    Converts a plural English noun to its canonical singular form.

    With `known_heads` (head nouns attested in the corpus), a singular form is
    only used if the corpus actually contains it, which keeps proper nouns and
    Latin/Greek words intact (JONES, DIABETES) and picks the right stem
    (VIRUSES -> VIRUS, not VIRUSE). Without it, falls back to suffix rules.
    """
    w = word.upper()
    candidates = singular_candidates(w)
    if not candidates:
        return w
    if known_heads is not None:
        for c in candidates:
            if c in known_heads:
                return c
        return w
    # Rule-only fallback
    if w in IRREGULAR_PLURALS or w.endswith('IES'):
        return candidates[0]
    if re.search(r'(SH|CH|X|Z|O|SS)ES$', w) or w.endswith('USES'):
        return w[:-2]
    return w[:-1]


def surface_form(name: Optional[str]) -> str:
    """
    Orthographic normalization of an entity name, before head-noun singularization:
    - Removes XML-incompatible control characters
    - Collapses whitespace and uppercases for case-insensitive matching
    - Trims surrounding quotes, backticks, brackets, and edge punctuation
    - Normalizes parenthetical acronyms (e.g. 'ORGANIZATION (ORG)' -> 'ORGANIZATION')
    - Maps domain synonyms, acronyms, scientific names, and compound aliases
    """
    if not name:
        return ""

    n = sanitize_for_xml(name)
    # Strip whitespace and collapse multiple spaces
    n = re.sub(r'\s+', ' ', n).strip()

    # Strip a trailing parenthetical acronym/qualifier (e.g. 'PROJECT (ASAP)' -> 'PROJECT').
    # Must run before bracket trimming, which would otherwise eat the ')' and leave 'PROJECT (ASAP'.
    n = re.sub(r'(?<=\S)\s*\([^()]*\)[.,;:!?]*$', '', n).strip()

    # Trim quotes and bracket artifacts
    n = n.strip("\"'`“”‘’[](){}")

    # Strip trailing punctuation (e.g. 'FERTILIZER.' -> 'FERTILIZER')
    n = n.rstrip(".,;:!?")

    # Uppercase
    n = n.upper().strip()
    if not n:
        return ""

    # Check domain synonyms / acronyms first
    if n in DOMAIN_SYNONYMS:
        n = DOMAIN_SYNONYMS[n]

    # Check compound aliases
    if n in COMPOUND_ALIASES:
        n = COMPOUND_ALIASES[n]

    return n


def collect_head_nouns(names: Iterable[Optional[str]]) -> Set[str]:
    """Collects the head noun (last token) of every surface-form name in the corpus."""
    heads = set()
    for name in names:
        tokens = surface_form(name).split()
        if tokens:
            heads.add(tokens[-1])
    return heads


def clean_name(name: Optional[str], known_heads: Optional[Set[str]] = None) -> str:
    """
    Canonicalizes an entity name:
    - Applies surface_form() normalization (case, punctuation, synonyms, compound aliases)
    - Singularizes the head noun (e.g. HONEY BEES -> HONEY BEE, FARMERS -> FARMER),
      only to singular forms attested in `known_heads` when provided
    - Normalizes inverted prepositional phrases (e.g. 'ROTATION OF CROPS' -> 'CROP ROTATION')
    """
    n = surface_form(name)
    if not n:
        return ""

    # Check whole-phrase exceptions
    if n in PLURAL_EXCEPTIONS:
        return n

    # Singularize the head noun (the trailing word of compound noun phrases)
    tokens = n.split()
    tokens[-1] = to_singular_noun(tokens[-1], known_heads)
    res = " ".join(tokens)
    
    # Check inverted prepositional phrases: "X OF Y" -> "Y X"
    if len(tokens) == 3 and tokens[1] == "OF":
        inv = f"{tokens[2]} {tokens[0]}"
        if inv in DOMAIN_SYNONYMS or inv in {
            "CROP ROTATION", "SOIL EROSION", "CROP POLLINATION", 
            "SOIL HEALTH", "SOIL FERTILITY", "HIVE MANAGEMENT", "HONEY PRODUCTION"
        }:
            res = inv

    # Check domain synonyms again on singularized form
    if res in DOMAIN_SYNONYMS:
        res = DOMAIN_SYNONYMS[res]
        
    return res


ENTITY_TYPES = (
    "PERSON", "ORGANIZATION", "LOCATION", "CROP", "ANIMAL", "ORGANISM",
    "PEST_DISEASE", "CHEMICAL", "TECHNOLOGY", "PRODUCT", "PUBLICATION",
    "EVENT", "CONCEPT",
)

# Keyword prefixes found in raw LLM type strings -> canonical type.
# Animal keywords are checked first so mixed labels like 'CROP/ANIMAL' or the
# glitched 'CROPURAL_ANIMAL' resolve to ANIMAL rather than CROP.
TYPE_KEYWORDS = [
    (("ANIMAL", "LIVESTOCK", "INSECT", "POLLINATOR", "BIRD", "FISH", "POULTRY", "BREED", "MAMMAL"), "ANIMAL"),
    (("PERSON", "PEOPLE", "AUTHOR", "RESEARCHER", "FARMER", "HUMAN", "SCIENTIST", "PHILOSOPHER"), "PERSON"),
    (("ORGANIZATION", "ORGANISATION", "COMPANY", "INSTITUTION", "AGENCY", "UNIVERSITY", "BRAND", "BUSINESS", "PROGRAM", "GOVERNMENT"), "ORGANIZATION"),
    (("LOCATION", "PLACE", "COUNTRY", "REGION", "CITY", "STATE", "GEOGRAPH", "FACILITY"), "LOCATION"),
    (("DISEASE", "PEST", "PATHOGEN", "PARASITE", "WEED", "VIRUS"), "PEST_DISEASE"),
    (("CHEMICAL", "FERTILIZER", "NUTRIENT", "SUBSTANCE", "MATERIAL", "COMPOUND", "MINERAL", "ELEMENT", "DRUG", "PESTICIDE", "HERBICIDE"), "CHEMICAL"),
    (("CROP", "PLANT", "TREE", "FRUIT", "VEGETABLE", "GRAIN", "HERB", "FLOWER", "SEED", "FORAGE"), "CROP"),
    (("ORGANISM", "MICRO", "BACTERI", "FUNG", "SPECIES", "BIOLOGICAL"), "ORGANISM"),
    (("TECHNOLOGY", "TECHNIQUE", "PRACTICE", "METHOD", "EQUIPMENT", "TOOL", "MACHINE", "SYSTEM", "STRUCTURE", "INFRASTRUCTURE"), "TECHNOLOGY"),
    (("PRODUCT", "FOOD", "COMMODITY"), "PRODUCT"),
    (("BOOK", "LITERATURE", "PUBLICATION", "JOURNAL", "MEDIA", "DOCUMENT", "REPORT", "MAGAZINE"), "PUBLICATION"),
    (("EVENT", "CONFERENCE", "FESTIVAL"), "EVENT"),
]

# Head nouns whose type is unambiguous. Applied when majority voting landed on a
# catch-all type, because the extraction prompt offered CROP but no ANIMAL type
# (e.g. BEE, COW and CATTLE were mostly labeled CROP).
HEAD_NOUN_TYPES = {
    **dict.fromkeys((
        "BEE", "DRONE", "COW", "CALF", "CATTLE", "BULL", "STEER", "HEIFER", "OX",
        "HORSE", "PIG", "HOG", "SWINE", "SOW", "SHEEP", "LAMB", "EWE", "GOAT",
        "CHICKEN", "HEN", "ROOSTER", "BROILER", "DUCK", "GOOSE", "TURKEY", "RABBIT",
        "LIVESTOCK", "POULTRY", "EARTHWORM", "WORM", "BIRD", "FISH", "BUMBLEBEE",
    ), "ANIMAL"),
    **dict.fromkeys((
        "MITE", "APHID", "WEEVIL", "BORER", "NEMATODE", "BLIGHT", "ROT", "MILDEW",
        "BROOD", "NOSEMA",
    ), "PEST_DISEASE"),
    **dict.fromkeys((
        "HONEY", "MILK", "CHEESE", "BUTTER", "BEESWAX", "WAX", "EGG", "MEAT",
        "BEEF", "PORK", "WOOL", "YOGURT", "MEAD",
    ), "PRODUCT"),
}
OVERRIDABLE_TYPES = {"CROP", "CONCEPT", "ORGANISM", "TECHNOLOGY", "PRODUCT", "CHEMICAL"}


def clean_type(type_str: Optional[str]) -> str:
    """
    Maps a raw LLM type string onto the closed ENTITY_TYPES vocabulary.
    Recovers labels from JSON-leak artifacts ('CROP", "DESCRIPTION": ...'),
    mixed labels ('CROP/ANIMAL'), and glitches ('ORGANIZATIONIDV0123456789').
    """
    if not type_str:
        return "CONCEPT"

    t = sanitize_for_xml(type_str).strip().upper()

    # Keep only the label before any leaked JSON field / quote / comma / colon
    t = re.split(r'["“”\'`,:;(]', t, maxsplit=1)[0].strip()
    if t in ENTITY_TYPES:
        return t

    words = re.findall(r'[A-Z]+', t)
    if any(w.endswith("CIDE") for w in words):  # INSECTICIDE must not match INSECT
        return "CHEMICAL"
    for keywords, canonical in TYPE_KEYWORDS:
        if any(w.startswith(k) for w in words for k in keywords):
            return canonical
    return "CONCEPT"


def refine_type(name: str, voted_type: str) -> str:
    """Overrides a catch-all voted type using unambiguous head nouns (BEE -> ANIMAL)."""
    if voted_type not in OVERRIDABLE_TYPES:
        return voted_type
    tokens = name.split()
    return HEAD_NOUN_TYPES.get(tokens[-1], voted_type) if tokens else voted_type


def clean_description(desc: Optional[str]) -> str:
    """Cleans a single description string and removes XML control characters."""
    if not desc:
        return ""
    d = sanitize_for_xml(desc)
    d = re.sub(r'\s+', ' ', d).strip()
    return d


def deduplicate_entities(
    raw_entities: List[Dict[str, Any]],
    known_heads: Optional[Set[str]] = None
) -> Dict[str, Dict[str, Any]]:
    """
    Deduplicates entities by canonical name:
    - Resolves type via majority voting over the closed ENTITY_TYPES vocabulary,
      then corrects catch-all votes using unambiguous head nouns
    - Collects and aggregates descriptions across chunks
    - Tracks provenance (source chunk IDs)
    - Counts mention frequency
    """
    entity_records: Dict[str, Dict[str, Any]] = defaultdict(lambda: {
        "types": Counter(),
        "descriptions": [],
        "source_chunks": set(),
        "frequency": 0
    })

    dropped = 0
    for ent in raw_entities:
        name = clean_name(ent.get("name"), known_heads)
        if not name or len(name) < 2:
            dropped += 1
            continue
        
        ent_type = clean_type(ent.get("type"))
        desc = clean_description(ent.get("description"))
        chunk_id = ent.get("source_chunk", "")
        
        rec = entity_records[name]
        rec["types"][ent_type] += 1
        rec["frequency"] += 1
        if chunk_id:
            rec["source_chunks"].add(chunk_id)
        if desc and desc not in rec["descriptions"]:
            rec["descriptions"].append(desc)

    if dropped:
        print(f"Dropped {dropped:,} entity mentions with a missing or unusable name.")

    # Finalize resolved entities
    resolved_entities: Dict[str, Dict[str, Any]] = {}
    for name, rec in entity_records.items():
        # Majority vote for entity type
        dominant_type = rec["types"].most_common(1)[0][0] if rec["types"] else "CONCEPT"
        dominant_type = refine_type(name, dominant_type)
        
        # Combine unique descriptions (up to top 5 distinct descriptions)
        descriptions = rec["descriptions"]
        if descriptions:
            combined_desc = " | ".join(descriptions[:5])
        else:
            combined_desc = f"Entity '{name}' of type {dominant_type}."
            
        resolved_entities[name] = {
            "name": name,
            "type": dominant_type,
            "description": combined_desc,
            "all_descriptions": descriptions,
            "frequency": rec["frequency"],
            "source_chunks": sorted(list(rec["source_chunks"]))
        }

    return resolved_entities


def deduplicate_relationships(
    raw_relationships: List[Dict[str, Any]],
    resolved_entities: Dict[str, Dict[str, Any]],
    allow_self_loops: bool = False,
    known_heads: Optional[Set[str]] = None
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """
    Deduplicates relationships into canonical undirected pairs (u, v):
    - Normalizes endpoints
    - Sets edge weight to the number of distinct chunks asserting the relationship.
      The LLM-reported weights are unreliable (mostly 1.0, plus inf / 1e24 / 1e-7
      artifacts), so their clamped sum is kept separately as `llm_weight`.
    - Aggregates relationship descriptions, prefixed with their original
      'SOURCE -> TARGET' direction since the graph itself is undirected
    - Ensures endpoints exist in resolved_entities (auto-registers missing nodes)
    """
    edge_records: Dict[Tuple[str, str], Dict[str, Any]] = defaultdict(lambda: {
        "llm_weight": 0.0,
        "descriptions": [],
        "source_chunks": set(),
        "mention_count": 0
    })
    discovered: Set[str] = set()
    dropped = 0

    for rel in raw_relationships:
        source = clean_name(rel.get("source"), known_heads)
        target = clean_name(rel.get("target"), known_heads)

        if not source or not target:
            dropped += 1
            continue

        if not allow_self_loops and source == target:
            continue
            
        # Canonical undirected pair ordering
        u, v = (source, target) if source <= target else (target, source)
        
        # Weight accumulation
        raw_weight = rel.get("weight", 1.0)
        try:
            w = float(raw_weight)
            if math.isnan(w) or math.isinf(w) or w <= 0:
                w = 1.0
            else:
                w = min(w, 10.0)
        except (ValueError, TypeError):
            w = 1.0
            
        desc = clean_description(rel.get("description"))
        chunk_id = rel.get("source_chunk", "")
        
        edge = edge_records[(u, v)]
        edge["llm_weight"] += w
        edge["mention_count"] += 1
        if chunk_id:
            edge["source_chunks"].add(chunk_id)
        if desc:
            desc = f"{source} -> {target}: {desc}"
            if desc not in edge["descriptions"]:
                edge["descriptions"].append(desc)

        # Ensure endpoints exist in resolved_entities
        for node in (u, v):
            if node not in resolved_entities:
                resolved_entities[node] = {
                    "name": node,
                    "type": refine_type(node, "CONCEPT"),
                    "description": f"Entity '{node}' discovered via relationship.",
                    "all_descriptions": [],
                    "frequency": 0,
                    "source_chunks": []
                }
                discovered.add(node)
            if node in discovered:
                ent = resolved_entities[node]
                ent["frequency"] += 1
                if chunk_id and chunk_id not in ent["source_chunks"]:
                    ent["source_chunks"].append(chunk_id)

    if dropped:
        print(f"Dropped {dropped:,} relationship mentions with a missing endpoint.")
    for node in discovered:
        resolved_entities[node]["source_chunks"].sort()

    # Finalize resolved relationships
    resolved_edges: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for (u, v), rec in edge_records.items():
        descriptions = rec["descriptions"]
        if descriptions:
            combined_desc = " | ".join(descriptions[:5])
        else:
            combined_desc = f"Relationship connecting '{u}' and '{v}'."
            
        resolved_edges[(u, v)] = {
            "source": u,
            "target": v,
            "weight": float(len(rec["source_chunks"]) or rec["mention_count"]),
            "llm_weight": round(rec["llm_weight"], 2),
            "mention_count": rec["mention_count"],
            "description": combined_desc,
            "all_descriptions": descriptions,
            "source_chunks": sorted(list(rec["source_chunks"]))
        }

    return resolved_edges


def build_knowledge_graph(
    entities: Dict[str, Dict[str, Any]],
    relationships: Dict[Tuple[str, str], Dict[str, Any]],
    filter_isolated: bool = False
) -> nx.Graph:
    """
    Constructs a NetworkX undirected weighted graph.
    Attaches clean node and edge attributes formatted for GraphML compatibility.
    """
    G = nx.Graph()

    # Add nodes
    for name, data in entities.items():
        clean_node_name = sanitize_for_xml(name)
        G.add_node(
            clean_node_name,
            name=clean_node_name,
            type=sanitize_for_xml(data["type"]),
            description=sanitize_for_xml(data["description"]),
            frequency=int(data["frequency"]),
            source_chunks=sanitize_for_xml(",".join(data["source_chunks"]))
        )

    # Add edges
    for (u, v), data in relationships.items():
        clean_u = sanitize_for_xml(u)
        clean_v = sanitize_for_xml(v)
        G.add_edge(
            clean_u, clean_v,
            source=clean_u,
            target=clean_v,
            weight=float(data["weight"]),
            llm_weight=float(data["llm_weight"]),
            mention_count=int(data["mention_count"]),
            description=sanitize_for_xml(data["description"]),
            source_chunks=sanitize_for_xml(",".join(data["source_chunks"]))
        )

    # Calculate degrees
    degrees = dict(G.degree())
    nx.set_node_attributes(G, degrees, "degree")

    # Filter isolated nodes if requested
    if filter_isolated:
        isolated_nodes = [node for node, degree in degrees.items() if degree == 0]
        G.remove_nodes_from(isolated_nodes)
        print(f"Filtered out {len(isolated_nodes)} isolated nodes.")

    return G


def load_raw_elements(input_path: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Loads raw entities and relationships from either a single JSON file
    (data/extracted_elements.json) or aggregates from a directory of chunk files.
    """
    if os.path.isfile(input_path):
        print(f"Loading extracted elements from file: {input_path}")
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("entities", []), data.get("relationships", [])
        
    elif os.path.isdir(input_path):
        print(f"Aggregating chunk files from directory: {input_path}")
        all_entities = []
        all_relationships = []
        chunk_files = [f for f in os.listdir(input_path) if f.endswith(".json")]
        chunk_files.sort()
        print(f"Found {len(chunk_files)} chunk checkpoint files.")
        
        for idx, filename in enumerate(chunk_files):
            file_path = os.path.join(input_path, filename)
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    chunk_data = json.load(f)
                all_entities.extend(chunk_data.get("entities", []))
                all_relationships.extend(chunk_data.get("relationships", []))
            except Exception as e:
                print(f"Warning: Failed to read {filename}: {e}", file=sys.stderr)
                
            if (idx + 1) % 1000 == 0:
                print(f"  Processed {idx + 1}/{len(chunk_files)} files...")
                
        return all_entities, all_relationships
    else:
        raise FileNotFoundError(f"Input path not found: {input_path}")


def export_artifacts(
    G: nx.Graph,
    resolved_entities: Dict[str, Dict[str, Any]],
    resolved_edges: Dict[Tuple[str, str], Dict[str, Any]],
    output_dir: str,
    suffix: str = ""
) -> Dict[str, str]:
    """
    Exports:
    1. deduplicated_elements{suffix}.json (Clean structured lists)
    2. graph{suffix}.json (NetworkX node-link JSON for Leiden clustering)
    3. knowledge_graph{suffix}.graphml (Standard GraphML for visualization)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Deduplicated elements JSON
    dedup_filename = f"deduplicated_elements{suffix}.json"
    dedup_path = os.path.join(output_dir, dedup_filename)
    print(f"Exporting deduplicated elements to {dedup_path}...")
    dedup_data = {
        "metadata": {
            "total_entities": len(resolved_entities),
            "total_relationships": len(resolved_edges),
            "total_graph_nodes": G.number_of_nodes(),
            "total_graph_edges": G.number_of_edges(),
            "suffix": suffix
        },
        "entities": list(resolved_entities.values()),
        "relationships": list(resolved_edges.values())
    }
    with open(dedup_path, "w", encoding="utf-8") as f:
        json.dump(dedup_data, f, indent=2, ensure_ascii=False)

    # 2. Node-Link JSON (data/graph{suffix}.json)
    graph_filename = f"graph{suffix}.json"
    graph_json_path = os.path.join(output_dir, graph_filename)
    print(f"Exporting node-link graph to {graph_json_path}...")
    # Pin the edge key: networkx >= 3.6 defaults to "edges", older versions only read "links"
    node_link_data = nx.node_link_data(G, edges="links")
    with open(graph_json_path, "w", encoding="utf-8") as f:
        json.dump(node_link_data, f, indent=2, ensure_ascii=False)

    # 3. GraphML (data/knowledge_graph{suffix}.graphml)
    graphml_filename = f"knowledge_graph{suffix}.graphml"
    graphml_path = os.path.join(output_dir, graphml_filename)
    print(f"Exporting GraphML to {graphml_path}...")
    nx.write_graphml(G, graphml_path)

    return {
        "deduplicated_elements": dedup_path,
        "graph_json": graph_json_path,
        "graphml": graphml_path
    }


def denoise_knowledge_graph(
    entities: Dict[str, Dict[str, Any]],
    relationships: Dict[Tuple[str, str], Dict[str, Any]],
    min_frequency: int = 2,
    min_weight: float = 1.0,
    filter_isolated: bool = True
) -> Tuple[nx.Graph, Dict[str, Dict[str, Any]], Dict[Tuple[str, str], Dict[str, Any]]]:
    """
    Denoises the Knowledge Graph based on literature findings (e.g. DEG-RAG / LightRAG):
    1. Prunes low-frequency tail entities (frequency < min_frequency).
    2. Prunes low-weight/unverified relationships (weight < min_weight).
    3. Removes isolated disconnected nodes (if filter_isolated=True).
    """
    # 1. Filter entities by mention frequency
    filtered_entities = {
        name: data for name, data in entities.items()
        if data.get("frequency", 1) >= min_frequency
    }

    # 2. Filter relationships where both endpoints survive and weight >= min_weight
    filtered_edges = {
        (u, v): data for (u, v), data in relationships.items()
        if u in filtered_entities and v in filtered_entities and data.get("weight", 1.0) >= min_weight
    }

    # 3. If filtering isolated nodes, only retain entities with at least one active edge
    if filter_isolated:
        connected_nodes = set()
        for (u, v) in filtered_edges.keys():
            connected_nodes.add(u)
            connected_nodes.add(v)
        filtered_entities = {n: filtered_entities[n] for n in connected_nodes}

    # 4. Build NetworkX graph
    G_denoised = build_knowledge_graph(filtered_entities, filtered_edges, filter_isolated=filter_isolated)

    return G_denoised, filtered_entities, filtered_edges


def print_graph_statistics(G: nx.Graph, title: str = "KNOWLEDGE GRAPH STATISTICS") -> None:
    """Calculates and prints insightful summary statistics for a Knowledge Graph."""
    num_nodes = G.number_of_nodes()
    num_edges = G.number_of_edges()
    density = nx.density(G)
    
    connected_components = sorted(nx.connected_components(G), key=len, reverse=True)
    num_components = len(connected_components)
    largest_cc_size = len(connected_components[0]) if connected_components else 0
    
    degrees = dict(G.degree())
    top_hubs = sorted(degrees.items(), key=lambda x: x[1], reverse=True)[:15]
    
    # Node type distribution
    type_counts = Counter(nx.get_node_attributes(G, "type").values())
    
    # Edge weight stats
    weights = [data["weight"] for _, _, data in G.edges(data=True)]
    avg_weight = sum(weights) / len(weights) if weights else 0.0
    max_weight = max(weights) if weights else 0.0
    
    print("\n" + "=" * 65)
    print(f"           {title}")
    print("=" * 65)
    print(f"Total Nodes (Entities):         {num_nodes:,}")
    print(f"Total Edges (Relationships):    {num_edges:,}")
    print(f"Graph Density:                  {density:.6f}")
    print(f"Connected Components:           {num_components:,}")
    print(f"Largest Component Size:         {largest_cc_size:,} nodes ({largest_cc_size/max(1, num_nodes)*100:.1f}%)")
    print(f"Average Edge Weight:            {avg_weight:.2f}")
    print(f"Maximum Edge Weight:            {max_weight:.2f}")
    
    print("\nTop 10 Entity Types:")
    for ent_type, count in type_counts.most_common(10):
        print(f"  - {ent_type:<25} {count:>6,} nodes")
        
    print("\nTop 15 Hub Entities by Degree:")
    for rank, (hub, degree) in enumerate(top_hubs, 1):
        ent_type = G.nodes[hub].get("type", "UNKNOWN")
        weight_sum = sum(d["weight"] for _, _, d in G.edges(hub, data=True))
        print(f"  {rank:>2}. {hub:<30} [{ent_type}] (degree: {degree}, total weight: {weight_sum:.1f})")
    print("=" * 65 + "\n")


def print_comparative_statistics(G_full: nx.Graph, G_denoised: nx.Graph) -> None:
    """Prints a side-by-side comparative summary of Full vs Denoised graph metrics."""
    f_nodes = G_full.number_of_nodes()
    f_edges = G_full.number_of_edges()
    f_density = nx.density(G_full)
    f_ccs = sorted(nx.connected_components(G_full), key=len, reverse=True)
    f_lcc = len(f_ccs[0]) if f_ccs else 0
    f_weights = [d["weight"] for _, _, d in G_full.edges(data=True)]
    f_avg_w = sum(f_weights) / len(f_weights) if f_weights else 0.0
    f_avg_deg = sum(dict(G_full.degree()).values()) / max(1, f_nodes)

    d_nodes = G_denoised.number_of_nodes()
    d_edges = G_denoised.number_of_edges()
    d_density = nx.density(G_denoised)
    d_ccs = sorted(nx.connected_components(G_denoised), key=len, reverse=True)
    d_lcc = len(d_ccs[0]) if d_ccs else 0
    d_weights = [d["weight"] for _, _, d in G_denoised.edges(data=True)]
    d_avg_w = sum(d_weights) / len(d_weights) if d_weights else 0.0
    d_avg_deg = sum(dict(G_denoised.degree()).values()) / max(1, d_nodes)

    node_pct = ((d_nodes - f_nodes) / f_nodes) * 100
    edge_pct = ((d_edges - f_edges) / f_edges) * 100
    density_mult = d_density / max(1e-9, f_density)

    print("\n" + "#" * 78)
    print("           COMPARATIVE ANALYSIS: FULL vs. DENOISED KNOWLEDGE GRAPH")
    print("#" * 78)
    print(f"{'Metric':<28} | {'Full Graph':<16} | {'Denoised Core Graph':<20} | {'Delta / Impact'}")
    print("-" * 78)
    print(f"{'Total Nodes (Entities)':<28} | {f_nodes:>14,} | {d_nodes:>18,} | {node_pct:+.1f}% (pruned tail noise)")
    print(f"{'Total Edges (Relations)':<28} | {f_edges:>14,} | {d_edges:>18,} | {edge_pct:+.1f}%")
    print(f"{'Graph Density':<28} | {f_density:>14.6f} | {d_density:>18.6f} | {density_mult:.2f}x denser")
    print(f"{'Connected Components':<28} | {len(f_ccs):>14,} | {len(d_ccs):>18,} | {((len(d_ccs)-len(f_ccs))/len(f_ccs))*100:+.1f}% components")
    print(f"{'Largest CC Size (LCC)':<28} | {f_lcc:>7,} ({f_lcc/f_nodes*100:4.1f}%) | {d_lcc:>11,} ({d_lcc/d_nodes*100:4.1f}%) | +{(d_lcc/d_nodes - f_lcc/f_nodes)*100:4.1f}% giant component")
    print(f"{'Average Degree':<28} | {f_avg_deg:>14.2f} | {d_avg_deg:>18.2f} | {((d_avg_deg-f_avg_deg)/f_avg_deg)*100:+.1f}% connectivity")
    print(f"{'Average Edge Weight':<28} | {f_avg_w:>14.2f} | {d_avg_w:>18.2f} | {((d_avg_w-f_avg_w)/f_avg_w)*100:+.1f}% confidence")
    print("-" * 78)
    print("Literature Benchmark Reference (DEG-RAG, ICLR 2025/2026 on UltraDomain Agriculture):")
    print("  - Baseline LLM extraction produces ~12k-16k entities (mostly single-mention tail noise).")
    print("  - 40%-55% pruning of unverified single mentions boosts QA win rate from 42.4% to 57.6%.")
    print("#" * 78 + "\n")


def main():
    parser = argparse.ArgumentParser(description="GraphRAG Phase 3: Knowledge Graph Assembly, Deduplication & Denoising.")
    parser.add_argument(
        "--input",
        default=None,
        help="Path to extracted_elements.json file or directory of extracted_chunks "
             "(default: data/extracted_elements.json if present, else data/extracted_chunks/)"
    )
    parser.add_argument(
        "--output-dir",
        default=DATA_DIR,
        help="Directory to save output graph artifacts (default: <repo>/data)"
    )
    parser.add_argument(
        "--filter-isolated",
        action="store_true",
        help="Filter out isolated nodes (degree == 0)"
    )
    parser.add_argument(
        "--allow-self-loops",
        action="store_true",
        help="Allow self-loops (source == target) in the graph"
    )
    parser.add_argument(
        "--min-frequency",
        type=int,
        default=1,
        help="Minimum mention frequency for entities (default: 1)"
    )
    parser.add_argument(
        "--min-weight",
        type=float,
        default=1.0,
        help="Minimum edge weight, i.e. number of distinct chunks asserting the relationship (default: 1.0)"
    )
    parser.add_argument(
        "--denoise",
        action="store_true",
        help="Apply standard DEG-RAG denoising (min_frequency=2, min_weight=1.0, filter_isolated=True)"
    )
    parser.add_argument(
        "--export-both",
        action="store_true",
        default=True,
        help="Export both full graph (graph.json) and denoised core graph (graph_denoised.json). Default: True."
    )
    parser.add_argument(
        "--no-export-both",
        dest="export_both",
        action="store_false",
        help="Disable exporting both graphs; only export the configured graph."
    )
    args = parser.parse_args()

    # If --denoise is explicitly flagged without custom thresholds, apply preset
    if args.denoise:
        if args.min_frequency == 1:
            args.min_frequency = 2
        args.filter_isolated = True

    if args.input is None:
        args.input = DEFAULT_ELEMENTS_FILE if os.path.isfile(DEFAULT_ELEMENTS_FILE) else DEFAULT_CHUNKS_DIR

    print("\n[Phase 3] Starting Knowledge Graph Construction, Deduplication & Denoising...")

    # 1. Load Raw Elements
    raw_entities, raw_relationships = load_raw_elements(args.input)
    print(f"Raw Input: {len(raw_entities):,} entity mentions, {len(raw_relationships):,} relationship mentions.")

    # Head nouns attested anywhere in the corpus; plurals are only singularized to these
    known_heads = collect_head_nouns(
        [e.get("name") for e in raw_entities]
        + [r.get(k) for r in raw_relationships for k in ("source", "target")]
    )

    # 2. Deduplicate Entities
    print("\nDeduplicating entities & resolving canonical names...")
    resolved_entities = deduplicate_entities(raw_entities, known_heads)
    print(f"Resolved to {len(resolved_entities):,} unique canonical entities.")

    # 3. Deduplicate Relationships
    print("\nDeduplicating relationships & calculating edge weights...")
    resolved_edges = deduplicate_relationships(
        raw_relationships,
        resolved_entities,
        allow_self_loops=args.allow_self_loops,
        known_heads=known_heads
    )
    print(f"Resolved to {len(resolved_edges):,} unique undirected edges.")
    print(f"Total entities after relationship endpoint discovery: {len(resolved_entities):,}")

    # 4. Build Full Knowledge Graph
    print("\nAssembling Full Knowledge Graph...")
    G_full = build_knowledge_graph(
        resolved_entities,
        resolved_edges,
        filter_isolated=args.filter_isolated if not args.export_both else False
    )

    # 5. Export Full Artifacts
    print("\nExporting Full Graph artifacts...")
    exported_files = export_artifacts(G_full, resolved_entities, resolved_edges, args.output_dir, suffix="")
    for name, path in exported_files.items():
        size_mb = os.path.getsize(path) / (1024 * 1024)
        print(f"  - {name}: {path} ({size_mb:.2f} MB)")

    print_graph_statistics(G_full, title="FULL KNOWLEDGE GRAPH STATISTICS")

    # 6. Denoised Core Graph (if export_both or custom filters)
    if args.export_both or args.denoise or args.min_frequency > 1 or args.min_weight > 1.0:
        denoise_min_f = max(2, args.min_frequency) if args.export_both and not args.denoise else args.min_frequency
        denoise_min_w = args.min_weight
        
        print(f"\nBuilding Denoised Core Knowledge Graph (min_frequency={denoise_min_f}, min_weight={denoise_min_w}, filter_isolated=True)...")
        G_denoised, denoised_entities, denoised_edges = denoise_knowledge_graph(
            resolved_entities,
            resolved_edges,
            min_frequency=denoise_min_f,
            min_weight=denoise_min_w,
            filter_isolated=True
        )

        print("\nExporting Denoised Graph artifacts...")
        denoised_files = export_artifacts(
            G_denoised,
            denoised_entities,
            denoised_edges,
            args.output_dir,
            suffix="_denoised"
        )
        for name, path in denoised_files.items():
            size_mb = os.path.getsize(path) / (1024 * 1024)
            print(f"  - {name}: {path} ({size_mb:.2f} MB)")

        print_graph_statistics(G_denoised, title="DENOISED CORE KNOWLEDGE GRAPH STATISTICS")
        print_comparative_statistics(G_full, G_denoised)

    print("[Phase 3] Knowledge Graph Assembly & Denoising completed successfully!\n")


if __name__ == "__main__":
    main()

