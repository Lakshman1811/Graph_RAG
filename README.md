# GraphRAG Pipeline

This repository implements a domain-specific **GraphRAG (Graph Retrieval-Augmented Generation)** pipeline. The pipeline processes raw domain documents into structured knowledge graphs with hierarchical community detection, enabling global and local reasoning over domain corpora (specifically agriculture).

---

## Architecture & Progress

| Phase | Description | Status | Output Artifacts |
| :--- | :--- | :--- | :--- |
| **Phase 1: Chunking** | Token-based sliding window chunking | ✅ Complete | `data/chunked_files/chunked_agriculture.json` (gitignored, regenerate locally) |
| **Phase 2: Extraction** | LLM-based Entity & Relationship extraction (5,000 chunks) | ✅ Complete | `data/extracted_chunks/` (5,000 JSON files) |
| **Phase 3: Graph Assembly** | Deduplication, entity resolution, denoising & NetworkX assembly | ✅ Complete | Full & Denoised graphs (`data/graph*.json`, `data/knowledge_graph*.graphml`, `data/deduplicated_elements*.json`) |
| **Phase 4: Clustering** | Hierarchical Leiden community detection & bottom-up LLM summaries | ✅ Complete | `data/community_summaries.json` (C0 → C2), `data/community_assignments.json` |
| **Phase 5: Query Engine** | Global search (map-reduce over summaries) & local search (embeddings) | ✅ Complete | `src/global_search.py`, `src/local_search.py` |
| **Phase 6: Evaluation** | Retrieval metrics and blind LLM-judge comparison of global search, local search and plain RAG | ✅ Complete | `data/eval/results.md`, `data/eval/phase6_results.md` |

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Regenerate the chunk file (downloads agriculture.jsonl from Hugging Face, ~70 MB)
python src/chunking.py

# Rebuild the knowledge graphs from the committed extraction checkpoints
python src/graph_builder.py

# Cluster the graph and summarize communities (needs API keys, see below)
python src/community.py --dry-run   # hierarchy + LLM call count, no API calls
python src/community.py

# Ask a broad question (uses the committed community summaries)
python src/global_search.py "What are the main challenges in sustainable agriculture?"

# Build the chunk index once, then ask a specific question
python src/local_search.py --build-index
python src/local_search.py "How do varroa mites affect honey bee colonies?"

# Run the tests
python -m pytest tests
```

All scripts resolve paths relative to the repository root, so they can be run from any directory.

### API Keys

Only the LLM and embedding steps need keys: Phase 2 extraction (`src/extraction.py`), Phase 4 summarization (`src/community.py`), Phase 5 search and Phase 6 evaluation. Chunking, graph building and clustering run offline. Put keys in a `.env` file in the repository root:

```bash
cp .env.example .env
```

Then edit `.env`:

```bash
# Gemini (default backend). Comma-separate several keys for one worker thread per key.
GEMINI_API_KEY=AIzaSy...key1,AIzaSy...key2

# Only for --backend openai with a hosted provider (OpenRouter, Together, ...).
# Not needed for a local Ollama / vLLM server.
OPENAI_API_KEY=
```

- `.env` is gitignored — **never commit it**. `.env.example` is the committed template with empty values.
- Real shell environment variables take precedence over `.env` (e.g. `export GEMINI_API_KEY=...`).
- Also supported: `--api-keys key1,key2` on the command line (ends up in shell history), or a legacy `api_keys.txt` in the repo root with one Gemini key per line.
- Get a Gemini key at [Google AI Studio](https://aistudio.google.com) → "Get API key".

---

## 1. Phase 1: Chunking

The chunking pipeline prepares documents using **Token-Based Sliding Window Chunking**:
- **Source File**: `data/raw/agriculture.jsonl`
- **Chunking Script**: [`src/chunking.py`](src/chunking.py)
- **Tokenizer**: `cl100k_base` via `tiktoken` (matches `gpt-4` / `gpt-3.5-turbo`)
- **Chunk Size**: `600` tokens
- **Overlap**: `100` tokens (`500` token stride)

Each chunk record contains:
- `chunk_id`: Unique identifier (`chunk_001` … `chunk_999`, then `chunk_1000` …; zero-padded to 3 digits)
- `text`: Extracted content decoded from tokens
- `source_doc`: Repo-relative document reference (`data/raw/agriculture.jsonl#<context_id>`)
- `token_start` / `token_end`: Absolute token offsets

The full corpus yields **30,218 chunks**; only the **first 5,000** were sent to extraction. Any component that works on chunk text (e.g. local search) should use those same 5,000 chunks so it stays aligned with the graph. The chunk file (~90 MB) is gitignored; `chunking.py` is deterministic, so regenerating it reproduces the same `chunk_id`s.

---

## 2. Phase 2: Entity & Relationship Extraction

Entities and relationships were extracted from the first **5,000 text chunks** using Google's Gemini models (`gemini-2.5-flash` / `gemini-2.0-flash`) via a multi-threaded extraction engine (one worker thread per API key) with a gleaning second pass. The 82 chunks with malformed output were later re-extracted — 6 with `gemini-3.5-flash` and 76 with `gemini-3.5-flash-lite` after the free-tier daily quota (20 requests/day per model) ran out. Each checkpoint's `"model"` field records which model produced it.

> **Model availability:** `gemini-2.5-flash` is no longer offered to new API keys, and newer models such as `gemini-3.8-flash` showed ~2 minute queueing per request on a free-tier key. The default is therefore `gemini-3.5-flash` (~5 s per request); override with `--model`.

### Dataset & Checkpoints
* **Directory**: [`data/extracted_chunks/`](data/extracted_chunks/)
* **Files**: Exactly **5,000 checkpoint files** (`chunk_001.json` through `chunk_5000.json`).
* **Why Individual Files**: Granular per-chunk checkpoints allow fault-tolerant extraction, incremental caching, and parallel processing across multiple threads.

### Extraction Statistics
* **Processed Chunks**: 5,000 / 5,000 (100% complete, 0 empty chunks)
* **Raw Entities Extracted**: **53,147** entries
* **Raw Relationships Extracted**: **27,306** entries
* **Defects in the original extraction**:
  - 419 entities without a `name` and 229 relationships without an endpoint across **82 chunks**. Cause: the response schema did not mark fields as required. Fixed in `extraction.py`, and all 82 chunks were re-extracted.
  - ~6,300 malformed `type` strings (leaked JSON such as `CROP", "DESCRIPTION": ...`, glued tokens, a few 200K-character runaway generations). Mapped onto the closed type vocabulary in Phase 3.
  - Unreliable LLM `weight` values (`inf`, `1e24`, `1e-7`, `null`). Replaced by chunk counts in Phase 3.

### Data Schema (per chunk file)
Each file in `data/extracted_chunks/chunk_*.json` conforms to the following JSON structure:

```json
{
  "chunk_id": "chunk_001",
  "entities": [
    {
      "name": "NITROGEN FERTILIZER",
      "type": "AGRICULTURAL_INPUT",
      "description": "Chemical or organic substance supplied to soil to provide nitrogen necessary for plant growth."
    }
  ],
  "relationships": [
    {
      "source": "NITROGEN FERTILIZER",
      "target": "CROP YIELD",
      "description": "Application of nitrogen fertilizer directly increases agricultural crop yield when managed properly.",
      "weight": 1.0
    }
  ]
}
```

Checkpoints written by the current `extraction.py` also record `"model"` (e.g. `"gemini:gemini-3.5-flash"`), restrict `type` to the closed vocabulary below, and always write `"weight": 1.0` (the LLM is no longer asked for a weight).

### Re-running Extraction

```bash
# Gemini (keys from .env — see Setup → API Keys; one thread per key)
python src/extraction.py --max-chunks 5000

# Re-extract only the chunks whose checkpoints have nameless entities / endpoint-less relationships
python src/extraction.py --chunk-ids malformed

# Same, using a local open model through any OpenAI-compatible server (Ollama, vLLM, llama.cpp, LM Studio)
ollama pull qwen2.5:7b-instruct
python src/extraction.py --backend openai --model qwen2.5:7b-instruct --chunk-ids malformed

# Specific chunks
python src/extraction.py --chunk-ids chunk_1984,chunk_1995
```

`--chunk-ids` overwrites those checkpoints and does not rewrite the aggregate `extracted_elements.json`; rebuild the graph from the checkpoint directory afterwards.

---

## 3. Phase 3: Knowledge Graph Assembly, Deduplication & Denoising

Raw extractions from Phase 2 (53,147 entity mentions and 27,306 relationship mentions) were processed through a multi-stage normalization, synonym elimination, and edge aggregation pipeline implemented in [`src/graph_builder.py`](src/graph_builder.py).

To support both **exhaustive global discovery** (high recall) and **high-precision question answering** (high signal-to-noise ratio), the pipeline generates two complementary graph topologies:
1. **Full Knowledge Graph**: Comprehensive representation containing all 12,976 resolved entities and 16,191 relationships.
2. **Denoised Core Knowledge Graph**: Pruned core semantic network (6,250 entities, 11,931 relationships) filtered according to recent GraphRAG literature benchmarks.

---

### Deduplication & Entity Resolution Mechanics

Raw LLM entity extractions suffer from grammatical variations, synonyms, spelling divergences, and formatting inconsistencies. The assembly engine applies a 5-step canonicalization pipeline:

1. **Orthographic Normalization**:
   - Case-folding to uppercase and collapsing whitespace.
   - Removing a trailing parenthetical acronym or qualifier (`COMMUNITY-SUPPORTED AGRICULTURE (CSA)` $\to$ `COMMUNITY-SUPPORTED AGRICULTURE`).
   - Stripping quotes, brackets, Markdown backticks, and trailing punctuation.
   - Sanitizing XML 1.0 illegal control characters (`\x00-\x08`, `\x0b-\x0c`, etc.) to guarantee compatibility with GraphML, Gephi, and Cytoscape.

2. **Compound Whitespace & Spelling Alias Resolution**:
   - Compound forms are canonicalized to standard terms (e.g., `HONEYBEE` / `HONEYBEES` $\to$ `HONEY BEE`, `BEEHIVE` $\to$ `BEE HIVE`, `BEEKEEPERS` $\to$ `BEEKEEPER`, `BEEWAX` $\to$ `BEESWAX`).

3. **Domain Synonym, Acronym & Scientific Taxonomy Elimination**:
   - **Acronyms**: Expanded or unified to standard forms (`USDA` / `U.S.D.A.` $\to$ `UNITED STATES DEPARTMENT OF AGRICULTURE`, `EPA` $\to$ `ENVIRONMENTAL PROTECTION AGENCY`, `IPM` $\to$ `INTEGRATED PEST MANAGEMENT`, `CSA` $\to$ `COMMUNITY SUPPORTED AGRICULTURE`, `GMO` $\to$ `GENETICALLY MODIFIED ORGANISM`).
   - **Scientific Names**: Mapped to canonical common entities (`APIS MELLIFERA` / `APIS MELLIFICA` $\to$ `HONEY BEE`, `ZEA MAYS` $\to$ `CORN`, `BOS TAURUS` $\to$ `CATTLE`, `GLYCINE MAX` $\to$ `SOYBEAN`, `MEDICAGO SATIVA` $\to$ `ALFALFA`).
   - **Agricultural Synonyms**: Reconciled direct synonyms (`MAIZE` $\to$ `CORN`, `ROTATION OF CROPS` $\to$ `CROP ROTATION`, `BEE CULTURE` $\to$ `BEEKEEPING`, `ORGANIC FARMING` $\to$ `ORGANIC AGRICULTURE`).

4. **Corpus-Attested Head-Noun Singularization**:
   - Plural head-nouns are reduced to a singular form **only if that singular head noun occurs somewhere in the corpus** (`HONEY BEES` $\to$ `HONEY BEE`, `BEES` $\to$ `BEE`, `FARMERS` $\to$ `FARMER`, `COLONIES` $\to$ `COLONY`, `CALVES` $\to$ `CALF`, `VIRUSES` $\to$ `VIRUS`).
   - This protects proper nouns and Latin/Greek words that blind suffix rules used to mangle (`LISA JONES`, `JAMES`, `DIABETES`, `A. C. OUDEMANS`, `NEWS` were previously `JONE`, `JAME`, `DIABETE`, `OUDEMAN`, `NEW`). It never loses a merge: if the singular head is not attested, there is no singular node to merge with. A plural with no singular counterpart therefore keeps its plural name.
   - Explicit exceptions remain protected (`UNITED STATES`, `GRASS`, `SPECIES`, `HUMUS`, `BIOMASS`, `PHOSPHORUS`, `LIVESTOCK`, `TEXAS`).

5. **Attribute Reconciliation & Multi-Description Concatenation**:
   - **Entity Type**: Raw type strings are mapped onto a closed vocabulary of 13 types — `PERSON`, `ORGANIZATION`, `LOCATION`, `CROP`, `ANIMAL`, `ORGANISM`, `PEST_DISEASE`, `CHEMICAL`, `TECHNOLOGY`, `PRODUCT`, `PUBLICATION`, `EVENT`, `CONCEPT` — recovering labels from leaked JSON and glitches (previously **979** distinct types in the graph). The type is then resolved by majority vote, and catch-all votes are corrected using unambiguous head nouns: the original prompt offered `CROP` but no animal type, so `BEE`, `HONEY BEE`, `COW` and `CATTLE` were voted `CROP` and are now `ANIMAL`; `HONEY` is `PRODUCT`; `VARROA MITE` is `PEST_DISEASE`.
   - **Description Merging**: Merged entities concatenate distinct perspectives across chunks into a cohesive summary (up to 5 unique descriptions joined with `" | "`).
   - **Relationship Multi-Edge Collapsing**: Directed / inverted mentions `(u, v)` and `(v, u)` are collapsed into one undirected edge.
     - `weight` = **number of distinct chunks asserting the relationship**. The LLM-reported weights are kept only as `llm_weight` (clamped sum) because they were unreliable — 98.6% were exactly `1.0` and the rest included `inf`, `1e24` and `1e-7`.
     - Each description is prefixed with its original direction (`VARROA MITE -> HONEY BEE: ...`), so direction is still available at summarization and query time even though the graph is undirected.
     - Combined descriptions and consolidated chunk provenance lists are kept on every edge.
   - Entities without a name and relationships without an endpoint are dropped and counted in the build log.

---

### Graph Density & Literature Benchmark Analysis

#### Why LLM Extraction Generates Tail Clutter
In open-domain and specialized corpus extraction, LLMs naturally extract a **long-tail distribution** of entities:
- A small core of domain hubs (`HONEY BEE`, `CORN`, `NITROGEN`, `GRASS`, `COW`) appears across hundreds of chunks.
- Over **51% of all entities** appear in only a single chunk. These singletons often consist of incidental mentions (e.g., a specific calendar year `"1994"`, a localized farm name, or transient descriptive phrases).
- In an unpruned graph, these tail entities create thousands of disconnected components (3,428 components in the full graph) and dilute community detection algorithms (like Leiden) with trivial, singleton communities.

#### Literature Benchmark: DEG-RAG (ICLR 2025/2026)
Research specifically evaluating the `TommyChien/UltraDomain` Agriculture corpus (*"Less is More: Denoising Knowledge Graphs for Retrieval Augmented Generation"*, ICLR 2025/2026) established key empirical findings:
- Baseline LLM extraction on 5,000 chunks yields **~12,000–16,000 raw entities**.
- By pruning **40%–55% of low-frequency tail entities** ($\text{frequency} < 2$) and unconfirmed weak relationships, the resulting core graph exhibits:
  - **3x–5x higher density** and a dominant giant connected component ($>90\%$).
  - Significantly higher Leiden modularity and clearer community boundaries.
  - **Downstream QA win rate improved from 42.40% to 57.60%** due to the elimination of retrieval distraction and hallucinated bridges.

---

### Comparative Graph Metrics: Full vs. Denoised

The table below presents the empirical topology of the **Full Graph** versus the **Denoised Core Graph** generated from our 5,000 chunks:

| Metric | Full Knowledge Graph | Denoised Core Graph | Impact / Delta |
| :--- | :---: | :---: | :--- |
| **Total Nodes (Entities)** | **12,976** | **6,250** | **-51.8%** (eliminated single-mention tail noise) |
| **Total Edges (Relationships)** | **16,191** | **11,931** | **-26.3%** (73.7% relation retention) |
| **Graph Density** | `0.000192` | `0.000611` | **3.18x denser** |
| **Connected Components** | `3,381` | **240** | **-92.9%** (massive fragmentation reduction) |
| **Largest Connected Component (LCC)** | `8,723` nodes (67.2%) | **5,634** nodes (**90.1%**) | **+22.9%** giant component coverage |
| **Average Node Degree** | `2.50` | **3.82** | **+53.0%** higher local connectivity |
| **Average Edge Weight** (chunks per edge) | `1.68` | **1.92** | **+14.4%** co-occurrence reinforcement |
| **Maximum Edge Weight** | `86` | `86` | Retains strong thematic anchors |

#### Top 15 Hub Entities by Degree

Degree (total edge weight); weight is the number of chunks asserting each edge.

| Rank | Full Graph Entity | Degree (Weight) | Denoised Core Entity | Degree (Weight) | Type (denoised) |
| :---: | :--- | :---: | :--- | :---: | :--- |
| **1** | `HONEY BEE` | 335 (661) | `HONEY BEE` | 246 (572) | ANIMAL |
| **2** | `BEE` | 285 (574) | `BEE` | 214 (503) | ANIMAL |
| **3** | `GRASS` | 168 (539) | `COW` | 150 (414) | ANIMAL |
| **4** | `COW` | 166 (430) | `GRASS` | 147 (518) | CROP |
| **5** | `HONEY` | 159 (285) | `HONEY` | 121 (247) | PRODUCT |
| **6** | `CORN` | 122 (296) | `CORN` | 111 (285) | CROP (*merged Maize, Zea mays*) |
| **7** | `NITROGEN` | 111 (318) | `NITROGEN` | 102 (309) | CHEMICAL |
| **8** | `SUSTAINABILITY` | 109 (247) | `SUSTAINABILITY` | 94 (232) | CONCEPT |
| **9** | `VARROA MITE` | 106 (190) | `AGRICULTURE` | 91 (142) | CONCEPT |
| **10** | `AGRICULTURE` | 104 (155) | `VARROA MITE` | 82 (166) | PEST_DISEASE |
| **11** | `HUMUS` | 103 (145) | `RATIONAL GRAZING` | 82 (248) | TECHNOLOGY |
| **12** | `COMPOST` | 101 (145) | `HIVE` | 79 (191) | TECHNOLOGY |
| **13** | `HIVE` | 95 (207) | `CATTLE` | 77 (159) | ANIMAL (*merged Bos taurus*) |
| **14** | `TOMATO` | 92 (153) | `HUMUS` | 76 (118) | CHEMICAL |
| **15** | `CATTLE` | 87 (169) | `BEEKEEPER` | 72 (152) | PERSON |

`BEE` and `HONEY BEE` are intentionally kept as separate entities: in this corpus `BEE` also covers bumblebees, wild and native bees.

---

### Output Artifacts Catalog

All graph artifacts are generated in [`data/`](data/):

| Artifact File | Size | Format | Description / Recommended Use |
| :--- | :---: | :---: | :--- |
| **`data/graph_denoised.json`** | **6.5 MB** | Node-Link JSON | **Recommended for Phase 4 Leiden clustering**. High-signal core graph (6,250 nodes, 11,931 edges). |
| **`data/knowledge_graph_denoised.graphml`** | **8.0 MB** | GraphML XML | Denoised graph for visual inspection in Gephi/Cytoscape without tail clutter. |
| **`data/deduplicated_elements_denoised.json`** | **10.4 MB** | Structured JSON | Deduplicated entities and relationships corresponding to the denoised core network. |
| **`data/graph.json`** | **9.5 MB** | Node-Link JSON | Complete full graph (12,976 nodes, 16,191 edges) for exhaustive exploration and high-recall search. |
| **`data/knowledge_graph.graphml`** | **11.8 MB** | GraphML XML | Full graph in standard GraphML format. |
| **`data/deduplicated_elements.json`** | **14.1 MB** | Structured JSON | Full deduplicated entity list and edge definitions with full chunk provenance. |

Node-link JSON files use the `"links"` edge key. Load them with `nx.node_link_graph(data, edges="links")` (networkx ≥ 3.6 otherwise expects `"edges"`).

---

### CLI Usage & Reproducibility

The graph builder script [`src/graph_builder.py`](src/graph_builder.py) provides flexible command-line arguments to customize deduplication and denoising:

```bash
# 1. Default Build: Exports both Full Graph and Denoised Core Graph simultaneously
#    (reads data/extracted_elements.json if present, otherwise data/extracted_chunks/)
python3 src/graph_builder.py

# 2. Explicit Denoised Run (sets min_frequency=2, min_weight=1.0, filter_isolated=True)
python3 src/graph_builder.py --denoise

# 3. Custom Threshold Run (e.g. only relationships asserted in >= 2 chunks)
python3 src/graph_builder.py --min-frequency 2 --min-weight 2.0 --filter-isolated

# 4. Generate only the Full Graph without denoised variants
python3 src/graph_builder.py --no-export-both
```

#### CLI Options:
- `--input`: Path to `data/extracted_elements.json` or directory of chunk checkpoint files (`data/extracted_chunks/`). Default: `data/extracted_elements.json` if it exists, else `data/extracted_chunks/`.
- `--output-dir`: Destination folder for generated artifacts. Default: `<repo>/data`.
- `--min-frequency`: Minimum mention frequency required for an entity to be retained (default: `1`).
- `--min-weight`: Minimum edge weight (number of chunks asserting the relationship) required for it to be retained (default: `1.0`).
- `--filter-isolated`: Prunes degree-0 nodes disconnected from the graph.
- `--denoise`: Preset shortcut enabling `min_frequency=2`, `min_weight=1.0`, and `filter_isolated=True`.
- `--export-both`: Automatically outputs both the full graph and the denoised core graph (default: `True`).

---

## 4. Phase 4: Hierarchical Community Detection & Summarization

Implemented in [`src/community.py`](src/community.py). Input: [`data/graph_denoised.json`](data/graph_denoised.json).

### 4.1 Clustering

- **Algorithm**: weighted Leiden (`leidenalg`, RB configuration model, seed 42) on edge `weight` (= number of chunks asserting the relationship).
- **Scope**: the largest connected component — **5,634 of 6,250 entities (90.1%)**. The remaining 616 entities sit in 239 tiny disconnected fragments that would each become a near-empty top-level community; this matches Microsoft GraphRAG's default. `--all-components` includes them.
- **Hierarchy** (same recursive scheme as GraphRAG's hierarchical Leiden):
  - **C0**: Leiden at resolution 0.5 → **38** broad themes (modularity ≈ 0.72).
  - **C1, C2**: every community larger than `--max-cluster-size` (80) is re-clustered at resolution 1.0 → **248** and **347** communities.
  - Communities that are small enough are **carried down unchanged**, so **every level is a complete partition** of the 5,634 entities. Global search can therefore answer from any single level.

| Level | Communities | Split further | Carried down | Size range |
| :---: | :---: | :---: | :---: | :--- |
| **C0** | 38 | 15 | 23 | 2 – 1,017 |
| **C1** | 248 | 10 | 238 | up to 188 |
| **C2** | 347 | – | – | 2 – 73 (leaves) |

Largest C0 themes: *Grassland Management, Grazing Systems, and Soil Health* (1,017 entities), *Honey Bee Biology, Beekeeping Management, and Environmental Impacts* (909), *Sustainable Agriculture, Urban Farming, and Local Food Systems* (688), *Agrarian Philosophy, Ethics, and Sustainable Agriculture* (633), *Organic Farming, Composting, and Soil Health Management* (336).

### 4.2 Bottom-Up Summarization

Every community gets a `title` and a 1–2 paragraph `summary`, deepest level first:

| Community kind | How its report is produced | LLM call? |
| :--- | :--- | :---: |
| Leaf with ≥ 5 entities | Member entities (by weighted degree) and internal relationships (by weight), with descriptions, within a 20,000-character budget | ✅ |
| Leaf with < 5 entities | Assembled from the entity descriptions | ❌ |
| Parent that was split | Rolled up from its **children's reports** plus its 15 most connected entity names — raw entities are never re-sent | ✅ |
| Parent that was not split | Reuses its single child's report (identical members) | ❌ |

The run took **274 LLM calls** (249 leaf + 10 C1 + 15 C0 roll-ups) on `gemini-3.5-flash-lite` with 2 keys, ~19 minutes. Every report is cached in `data/community_cache/` (gitignored), keyed by its prompt, so an interrupted run resumes where it stopped and unchanged communities are never re-summarized.

```bash
python src/community.py --dry-run                 # hierarchy + number of LLM calls, no API usage
python src/community.py                           # full run (Gemini, keys from .env)
python src/community.py --max-cluster-size 60     # finer C1/C2 levels (more LLM calls)
python src/community.py --backend openai --model qwen2.5:7b-instruct   # local model via Ollama
```

### 4.3 Output Contract

**`data/community_summaries.json`** — one list per level, keys `C0`, `C1`, `C2` only:

```json
{
  "C0": [
    {
      "community_id": "c0_2",
      "level": 0,
      "title": "Honey Bee Biology, Beekeeping Management, and Environmental Impacts",
      "summary": "Rolled up from its C1 children...",
      "size": 909,
      "entities": ["HONEY BEE", "BEE", "HONEY", "..."],
      "parent": null,
      "children": ["c1_23", "c1_24", "..."]
    }
  ],
  "C1": [ { "community_id": "c1_23", "level": 1, "parent": "c0_2", "children": ["c2_79", "c2_80", "..."], "...": "..." } ],
  "C2": [ { "community_id": "c2_80", "level": 2, "parent": "c1_23", "children": [], "...": "..." } ]
}
```

- `entities` is present at **every** level, ordered by weighted degree inside the community (most central first).
- `children` / `parent` link the levels; leaves have `children: []`, C0 has `parent: null`.

**`data/community_assignments.json`** — run metadata plus, for every clustered entity, its community at each level:

```json
{
  "metadata": { "communities_per_level": {"C0": 38, "C1": 248, "C2": 347}, "nodes_clustered": 5634, "...": "..." },
  "assignments": { "VARROA MITE": {"C0": "c0_2", "C1": "c1_23", "C2": "c2_80"} }
}
```

### 4.4 Use in Phase 5
- **Global search** (`src/global_search.py`): map-reduce over one level of `community_summaries.json`. C1 (248 reports) is a good default; C0 (38) is cheapest; C2 (347) is most detailed.
- **Local search** (`src/local_search.py`): embed the first 5,000 chunks of `data/chunked_files/chunked_agriculture.json` (run `python src/chunking.py` to regenerate). `community_assignments.json` maps any entity found in retrieved chunks to its communities for extra context.
