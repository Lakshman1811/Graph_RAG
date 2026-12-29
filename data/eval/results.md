# Local search evaluation

Questions: 57 single-hop + 36 multi-hop, 28 dev / 65 test. Model: gemini:gemini-3.5-flash-lite, embeddings: gemini-embedding-001. All numbers are on the test split.

## Retrieval

PPR mixing weight beta = 0.3 (chosen on dev from {0.1: 0.5714, 0.2: 0.5714, 0.3: 0.6071, 0.4: 0.6071, 0.5: 0.6071}).

| Config | Recall@10 | single-hop | multi-hop | MRR | Latency median (ms) | p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| dense/flat | 0.608 | 0.675 | 0.500 | 0.335 | 2.096 | 2.198 |
| dense/hnsw | 0.600 | 0.675 | 0.480 | 0.335 | 0.178 | 0.257 |
| ppr/flat | 0.646 | 0.700 | 0.560 | 0.400 | 13.124 | 15.502 |
| ppr/hnsw | 0.654 | 0.700 | 0.580 | 0.401 | 11.028 | 13.345 |

Latency is search time only (question embedding excluded; it is one identical API call for every config).

## Graph context (retrieval: ppr/hnsw, k = 8)

PathRAG threshold theta = 0.02 (chosen on dev from {0.02: 0.1532, 0.01: 0.1246, 0.005: 0.1167}).

| Mode | Relationship tokens | Graph-context tokens | Facts | Redundancy | Gold-fact precision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| relations | 809.3077 | 1827.1385 | 18.2154 | 0.364 | 0.133 |
| pathrag | 597.6462 | 1620.8 | 14.5231 | 0.402 | 0.167 |

Redundancy: share of relationship facts whose source chunks are all already in the retrieved chunks. Gold-fact precision: share of relationship facts that come from a gold chunk.

## Answer quality: PathRAG vs relations (40 questions x 2 orders = 80 judgments)

| Criterion | PathRAG wins | Relations wins | Ties | PathRAG win rate |
| :--- | :---: | :---: | :---: | :---: |
| correctness | 10 | 8 | 62 | 51.2% |
| comprehensiveness | 14 | 11 | 55 | 51.9% |
| diversity | 3 | 2 | 75 | 50.6% |
| empowerment | 14 | 11 | 55 | 51.9% |
| directness | 10 | 9 | 61 | 50.6% |
| overall | 15 | 12 | 53 | 51.9% |

Win rate counts a tie as half a win; 50% means no difference. Judge: same LLM, blind, both answer orders.
