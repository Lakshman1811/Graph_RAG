

import json
import os
import argparse
from dataclasses import dataclass, asdict
from typing import List, Optional, Callable, Iterable

import tiktoken
from huggingface_hub import hf_hub_download, HfApi

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_SCRIPT_DIR)

REPO_ID = "TommyChien/UltraDomain"
CHUNK_SIZE = 600
OVERLAP = 100
ENCODING_NAME = "cl100k_base"
RAW_DIR = os.path.join(REPO_ROOT, "data", "raw")          
DEFAULT_OUTPUT = os.path.join(REPO_ROOT, "data", "chunked_files", "chunked_agriculture.json")  

TEXT_FIELD_CANDIDATES = ["context", "input", "text"]
ID_FIELD_CANDIDATES = ["context_id", "id", "_id"]


def list_available_domains(repo_id: str = REPO_ID, extension: str = ".jsonl") -> List[str]:
    
    api = HfApi()
    files = api.list_repo_files(repo_id, repo_type="dataset")
    if not extension:
        return sorted(files)
    return sorted(f for f in files if f.endswith(extension))


def download_domain_file(domain_file: str, repo_id: str = REPO_ID, raw_dir: str = RAW_DIR) -> str:
   
    os.makedirs(raw_dir, exist_ok=True)
    local_path = hf_hub_download(
        repo_id=repo_id,
        filename=domain_file,
        repo_type="dataset",
        local_dir=raw_dir,
    )
    return local_path


def load_domain_records(domain_file: str, repo_id: str = REPO_ID, raw_dir: str = RAW_DIR) -> List[dict]:
   
    local_path = download_domain_file(domain_file, repo_id=repo_id, raw_dir=raw_dir)
    records = []
    with open(local_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def extract_text(record: dict) -> Optional[str]:
    for field in TEXT_FIELD_CANDIDATES:
        if field in record and record[field]:
            return record[field]
    return None


def extract_record_id(record: dict, fallback_index: int) -> str:
    for field in ID_FIELD_CANDIDATES:
        if field in record and record[field] is not None:
            return str(record[field])
    return str(fallback_index)



def min_tokens(n: int, enc) -> Callable:
    def _cond(record, text):
        return len(enc.encode(text)) >= n
    return _cond


def max_tokens(n: int, enc) -> Callable:
    def _cond(record, text):
        return len(enc.encode(text)) <= n
    return _cond


def field_equals(field: str, value) -> Callable:
    def _cond(record, text):
        return record.get(field) == value
    return _cond


def keyword_present(keyword: str) -> Callable:
    kw = keyword.lower()
    def _cond(record, text):
        return kw in text.lower()
    return _cond


def apply_conditions(records: Iterable[dict], conditions: List[Callable]) -> List[dict]:
    kept = []
    for r in records:
        text = extract_text(r)
        if text is None:
            continue
        if all(cond(r, text) for cond in conditions):
            kept.append(r)
    return kept


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source_doc: str
    token_start: int
    token_end: int


class ChunkIdGenerator:
    def __init__(self):
        self._counter = 0

    def next_id(self) -> str:
        self._counter += 1
        return f"chunk_{self._counter:03d}"


def chunk_text(
    text: str,
    source_doc: str,
    id_gen: ChunkIdGenerator,
    enc,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
) -> List[Chunk]:
    tokens = enc.encode(text)
    n = len(tokens)
    if n == 0:
        return []

    stride = chunk_size - overlap
    chunks: List[Chunk] = []
    start = 0
    while start < n:
        end = min(start + chunk_size, n)
        chunk_str = enc.decode(tokens[start:end])
        chunks.append(Chunk(
            chunk_id=id_gen.next_id(),
            text=chunk_str,
            source_doc=source_doc,
            token_start=start,
            token_end=end,
        ))
        if end == n:
            break
        start += stride
    return chunks


def chunk_hf_domain(
    domain_file: str,
    conditions: Optional[List[Callable]] = None,
    repo_id: str = REPO_ID,
    raw_dir: str = RAW_DIR,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
    encoding_name: str = ENCODING_NAME,
    enc=None,
    id_gen: Optional[ChunkIdGenerator] = None,
) -> List[dict]:
    
    enc = enc or tiktoken.get_encoding(encoding_name)
    id_gen = id_gen or ChunkIdGenerator()
    records = load_domain_records(domain_file, repo_id=repo_id, raw_dir=raw_dir)

    conditions = conditions or []
    kept_records = apply_conditions(records, conditions)

    all_chunks: List[dict] = []

    # Repo-relative so chunk provenance is identical on every machine
    local_doc_path = os.path.relpath(os.path.join(raw_dir, domain_file), REPO_ROOT)

    for i, record in enumerate(kept_records):
        text = extract_text(record)
        record_id = extract_record_id(record, fallback_index=i)
        source_doc = f"{local_doc_path}#{record_id}"

        doc_chunks = chunk_text(text, source_doc, id_gen, enc, chunk_size, overlap)
        all_chunks.extend(asdict(c) for c in doc_chunks)

    return all_chunks


def chunk_hf_domains(
    domain_files: List[str],
    conditions: Optional[List[Callable]] = None,
    repo_id: str = REPO_ID,
    raw_dir: str = RAW_DIR,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
    encoding_name: str = ENCODING_NAME,
) -> List[dict]:
   
    enc = tiktoken.get_encoding(encoding_name)
    id_gen = ChunkIdGenerator()

    all_chunks: List[dict] = []
    for domain_file in domain_files:
        chunks = chunk_hf_domain(
            domain_file,
            conditions=conditions,
            repo_id=repo_id,
            raw_dir=raw_dir,
            chunk_size=chunk_size,
            overlap=overlap,
            enc=enc,
            id_gen=id_gen,
        )
        all_chunks.extend(chunks)
    return all_chunks


def write_chunks_json(chunks: List[dict], output_path: str = DEFAULT_OUTPUT) -> None:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chunk one, several, or all UltraDomain HF domain files.")
    parser.add_argument("--domain-file", default="agriculture.jsonl",
                         help="One file (agriculture.jsonl), several comma-separated "
                              "(agriculture.jsonl,cs.jsonl), or 'all' to chunk every "
                              ".jsonl file in the repo.")
    parser.add_argument("--list-domains", action="store_true",
                         help="List available domain files in the repo and exit.")
    parser.add_argument("--min-tokens", type=int, default=None,
                         help="Skip documents shorter than this many tokens.")
    parser.add_argument("--max-tokens", type=int, default=None,
                         help="Skip documents longer than this many tokens.")
    parser.add_argument("--keyword", default=None,
                         help="Only keep documents containing this keyword.")
    parser.add_argument("--raw-dir", default=RAW_DIR,
                         help="Local folder to save downloaded dataset files into.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT,
                         help="Where to write chunk output (default: data/chunked_files/chunked_agriculture.json)")
    args = parser.parse_args()

    if args.list_domains:
        for name in list_available_domains():
            print(name)
        raise SystemExit(0)

    enc = tiktoken.get_encoding(ENCODING_NAME)
    conditions = []
    if args.min_tokens is not None:
        conditions.append(min_tokens(args.min_tokens, enc))
    if args.max_tokens is not None:
        conditions.append(max_tokens(args.max_tokens, enc))
    if args.keyword is not None:
        conditions.append(keyword_present(args.keyword))

    if args.domain_file.strip().lower() == "all":
        domain_files = list_available_domains()
        print(f"Found {len(domain_files)} domain files: {', '.join(domain_files)}")
    else:
        domain_files = [d.strip() for d in args.domain_file.split(",") if d.strip()]

    chunks = chunk_hf_domains(domain_files, conditions=conditions, raw_dir=args.raw_dir)
    write_chunks_json(chunks, args.output)
    print(f"Downloaded {len(domain_files)} file(s) into {args.raw_dir}/")
    print(f"Wrote {len(chunks)} chunks from {len(domain_files)} domain file(s) to {args.output}")