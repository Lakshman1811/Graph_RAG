# Phase 6: global vs local vs plain RAG

89 UltraDomain agriculture benchmark questions (those whose source document is in the index). Answers and judge: gemini:gemini-3.5-flash-lite. Each pair is judged blind in both answer orders (178 judgments per pair); a tie counts as half a win.

| Method | What it uses | LLM calls / question | Avg answer length (tokens) |
| :--- | :--- | :---: | :---: |
| naive_rag | top-8 chunks by embedding similarity | 1 | 234 |
| local | PPR + HNSW top-8 chunks, entities, PathRAG paths, community reports | 1 | 219 |
| global | map-reduce over C1 community summaries | 7.7 | 152 |

## naive_rag vs local

| Criterion | naive_rag wins | local wins | Ties | naive_rag win rate |
| :--- | :---: | :---: | :---: | :---: |
| comprehensiveness | 78 | 61 | 39 | 54.8% |
| diversity | 64 | 43 | 71 | 55.9% |
| empowerment | 78 | 62 | 38 | 54.5% |
| directness | 37 | 27 | 114 | 52.8% |
| overall | 78 | 62 | 38 | 54.5% |

## naive_rag vs global

| Criterion | naive_rag wins | global wins | Ties | naive_rag win rate |
| :--- | :---: | :---: | :---: | :---: |
| comprehensiveness | 145 | 27 | 6 | 83.2% |
| diversity | 137 | 30 | 11 | 80.1% |
| empowerment | 146 | 27 | 5 | 83.4% |
| directness | 145 | 19 | 14 | 85.4% |
| overall | 147 | 27 | 4 | 83.7% |

## local vs global

| Criterion | local wins | global wins | Ties | local win rate |
| :--- | :---: | :---: | :---: | :---: |
| comprehensiveness | 143 | 25 | 10 | 83.2% |
| diversity | 131 | 29 | 18 | 78.6% |
| empowerment | 144 | 25 | 9 | 83.4% |
| directness | 139 | 18 | 21 | 84.0% |
| overall | 144 | 25 | 9 | 83.4% |

LLM judges tend to prefer longer answers; compare with the answer lengths above.
