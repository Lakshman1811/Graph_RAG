#!/usr/bin/env python3
import enum
import json
import os
import sys
import time
import argparse
import concurrent.futures
import urllib.error
import urllib.request
from typing import Callable, List, Dict, Any, Optional
from pydantic import BaseModel, Field
import google.generativeai as genai
from google.api_core import exceptions as google_exceptions

from graph_builder import ENTITY_TYPES, clean_type

# Setup directories
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(_SCRIPT_DIR)
DEFAULT_INPUT = os.path.join(REPO_ROOT, "data", "chunked_files", "chunked_agriculture.json")
DEFAULT_OUTPUT = os.path.join(REPO_ROOT, "data", "extracted_elements.json")
API_KEYS_FILE = os.path.join(REPO_ROOT, "api_keys.txt")
DOTENV_FILE = os.path.join(REPO_ROOT, ".env")

# Closed type vocabulary shared with graph_builder.py so extraction and graph assembly agree
EntityType = enum.Enum("EntityType", {t: t for t in ENTITY_TYPES}, type=str)


# Define target model schemas using Pydantic
class Entity(BaseModel):
    name: str = Field(description="Name of the entity, capitalized and normalized (e.g., 'ORGANIC FERTILIZER', 'JOHN DEERE')")
    type: EntityType = Field(description="Category of the entity. Use ANIMAL for livestock, bees and other animals; CROP only for plants.")
    description: str = Field(description="Detailed description of the entity's role, importance, and context in the text")

class Relationship(BaseModel):
    # No LLM-reported weight: it was unreliable (inf / 1e24 / 1e-7); graph_builder.py
    # weights edges by the number of chunks asserting them instead.
    source: str = Field(description="The name of the source entity")
    target: str = Field(description="The name of the target entity")
    description: str = Field(description="Detailed explanation of how the source and target entities relate to each other in the text")

class ExtractionResult(BaseModel):
    entities: List[Entity]
    relationships: List[Relationship]


def response_json_schema(model: type = ExtractionResult, closed_objects: bool = False) -> Dict[str, Any]:
    """
    Plain JSON schema with $refs inlined, titles removed and every field required.
    Passing this dict (instead of the Pydantic class) matters for Gemini: the SDK's
    class conversion drops `required`, which let the model omit entity names.
    `closed_objects` adds additionalProperties: false, required by OpenAI strict mode.
    """
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def resolve(node, is_properties_map: bool = False):
        if isinstance(node, dict):
            if is_properties_map:
                # Keys here are field names (which may be literally "title"), not schema keywords
                return {name: resolve(sub) for name, sub in node.items()}
            out = {
                k: resolve(v, is_properties_map=(k == "properties"))
                for k, v in node.items() if k not in ("title", "$ref")
            }
            if "$ref" in node:
                out = {**resolve(defs[node["$ref"].split("/")[-1]]), **out}
            if closed_objects and out.get("type") == "object":
                out["additionalProperties"] = False
            return out
        if isinstance(node, list):
            return [resolve(v) for v in node]
        return node

    return resolve(schema)


# Prompts
SYSTEM_PROMPT = """You are an expert knowledge graph extractor specializing in agriculture.
Your task is to analyze the provided text chunk and extract all major entities and their relationships.

1. Identify entities and give each exactly one type from: {types}.
   - Use ANIMAL for livestock, bees, insects and other animals; CROP only for plants; PEST_DISEASE for pests, parasites and diseases.
   - For entity names, use normalized, clear uppercase names (e.g. 'NITROGEN RUNOFF' instead of 'nitrogen runoffs').
   - Every entity must have a non-empty name, and every relationship a non-empty source and target.
2. Identify relationships between those entities.
   - For each relationship, write a description of how they interact in the context.

CRITICAL JSON RULES:
- You must respond strictly in JSON format matching the schema provided.
- Do not use unescaped double quotes inside description or text fields (e.g., do not write "the "greenhouse" effect"). If you need to quote something, use single quotes (e.g., 'greenhouse').
""".replace("{types}", ", ".join(ENTITY_TYPES))

BASE_EXTRACTION_PROMPT = """Analyze the following text chunk and extract all entities and relationships.

TEXT CHUNK:
{text}
"""

GLEANING_PROMPT = """You are a meticulous knowledge graph extractor. 
Review the following text chunk and the list of entities and relationships that were already extracted from it.

TEXT CHUNK:
{text}

PREVIOUS EXTRACTION:
Entities: {previous_entities}
Relationships: {previous_relationships}

Identify if you missed any critical entities or relationships in the first pass. 
Only extract the NEW elements that were NOT present in the previous extraction. 
If no new elements are found, return empty lists. 
Do not duplicate any entities or relationships that were already extracted.
"""


def load_dotenv(path: str = DOTENV_FILE) -> None:
    """Loads KEY=VALUE lines from the repo's .env into os.environ (real environment variables win)."""
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            name = name.removeprefix("export ").strip()
            value = value.strip().strip("\"'")
            if name and value:
                os.environ.setdefault(name, value)


def load_api_keys(cli_keys: Optional[str] = None) -> List[str]:
    """Loads Gemini API keys from CLI arguments, api_keys.txt, or environment variables / .env."""
    keys = []
    
    # 1. From CLI
    if cli_keys:
        keys = [k.strip() for k in cli_keys.split(",") if k.strip()]
        if keys:
            print(f"Loaded {len(keys)} key(s) from command line.")
            return keys

    # 2. From api_keys.txt
    if os.path.exists(API_KEYS_FILE):
        try:
            with open(API_KEYS_FILE, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    # Skip empty lines and comment lines
                    if line and not line.startswith("#"):
                        keys.append(line)
            if keys:
                print(f"Loaded {len(keys)} key(s) from '{API_KEYS_FILE}'.")
                return keys
        except Exception as e:
            print(f"Warning: Failed to read {API_KEYS_FILE}: {e}", file=sys.stderr)

    # 3. From Environment Variables (including .env); comma-separated for multiple keys
    env_keys = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    keys = [k.strip() for k in (env_keys or "").split(",") if k.strip()]
    if keys:
        print(f"Loaded {len(keys)} key(s) from GEMINI_API_KEY.")
        return keys

    print("ERROR: No API keys found! Please either:", file=sys.stderr)
    print(f"  1. Set GEMINI_API_KEY=key1,key2 in '{DOTENV_FILE}' (copy .env.example).", file=sys.stderr)
    print("  2. Set GEMINI_API_KEY in your shell environment.", file=sys.stderr)
    print("  3. Pass keys using the --api-keys argument.", file=sys.stderr)
    sys.exit(1)


GenerateFn = Callable[[str], str]


def make_gemini_generator(api_key: str, model_name: str, schema: Optional[Dict[str, Any]] = None) -> GenerateFn:
    """Gemini backend with a client bound to this thread's key. `schema` defaults to ExtractionResult."""
    from google.generativeai import client as genai_client

    # genai.configure() is process-global, so with one thread per key every thread
    # would share whichever key was configured last. Give each its own client instead.
    manager = genai_client._ClientManager()
    manager.configure(api_key=api_key)
    model = genai.GenerativeModel(model_name=model_name)
    model._client = manager.get_default_client("generative")
    config = genai.GenerationConfig(
        response_mime_type="application/json",
        response_schema=schema or response_json_schema(),
        temperature=0.0
    )

    def generate(prompt: str) -> str:
        return model.generate_content(prompt, generation_config=config).text

    return generate


def make_openai_generator(
    api_key: str,
    model_name: str,
    base_url: str,
    timeout: float = 1800.0,
    schema: Optional[Dict[str, Any]] = None
) -> GenerateFn:
    """
    Backend for any OpenAI-compatible chat completions server with JSON-schema
    constrained decoding: Ollama, vLLM, llama.cpp server, LM Studio, OpenRouter, etc.
    e.g. --backend openai --base-url http://localhost:11434/v1 --model qwen2.5:7b-instruct
    """
    url = base_url.rstrip("/") + "/chat/completions"
    schema = schema or response_json_schema(closed_objects=True)

    def generate(prompt: str) -> str:
        body = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "extraction_result", "schema": schema, "strict": True},
            },
        }
        request = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.load(response)
        return payload["choices"][0]["message"]["content"]

    return generate


def make_generator(backend: str, api_key: str, model_name: str, base_url: str, schema: Dict[str, Any]) -> GenerateFn:
    """Builds a JSON-schema constrained generator for either backend."""
    if backend == "gemini":
        return make_gemini_generator(api_key, model_name, schema=schema)
    return make_openai_generator(api_key, model_name, base_url, schema=schema)


def load_backend_keys(backend: str, cli_keys: Optional[str] = None) -> List[str]:
    """Gemini keys from CLI / .env / api_keys.txt, or the OpenAI-compatible key (a local server needs none)."""
    if backend == "gemini":
        return load_api_keys(cli_keys)
    return [k.strip() for k in (cli_keys or os.environ.get("OPENAI_API_KEY", "local")).split(",") if k.strip()]


def generate_with_retry(
    generate: GenerateFn,
    prompt: str,
    thread_id: int,
    max_retries: int = 3
) -> str:
    """Executes a text generation request, retrying with a cool-down on failure."""
    for attempt in range(max_retries):
        try:
            text = generate(prompt)
            if text:
                return text
            raise ValueError("Empty response text received.")
        except (google_exceptions.PermissionDenied, google_exceptions.Unauthenticated, google_exceptions.NotFound):
            # Retrying cannot fix a bad key or an unavailable model
            raise
        except Exception as e:
            print(f"  [Thread-{thread_id} Warning] Attempt {attempt+1}/{max_retries} failed: {e}", file=sys.stderr)
            if attempt < max_retries - 1:
                # Sleep longer on subsequent failures to let rate limit cool down
                sleep_time = (attempt + 1) * 5.0
                print(f"  [Thread-{thread_id}] Sleeping {sleep_time}s before retry...", file=sys.stderr)
                time.sleep(sleep_time)
            else:
                raise e
    raise RuntimeError("Failed to generate content after max retries.")


def parse_extraction(response_text: str, chunk_id: str) -> Dict[str, List[Dict[str, Any]]]:
    """
    Parses a model response and keeps only well-formed items: entities need a name,
    relationships need both endpoints. Types are mapped onto ENTITY_TYPES, since
    servers without constrained decoding can still return free-form labels.
    """
    data = json.loads(response_text, strict=False)
    entities = []
    for e in data.get("entities") or []:
        name = str(e.get("name") or "").strip() if isinstance(e, dict) else ""
        if not name:
            continue
        entities.append({
            "name": name,
            "type": clean_type(e.get("type")),
            "description": str(e.get("description") or "").strip(),
            "source_chunk": chunk_id,
        })
    relationships = []
    for r in data.get("relationships") or []:
        if not isinstance(r, dict):
            continue
        source = str(r.get("source") or "").strip()
        target = str(r.get("target") or "").strip()
        if not source or not target:
            continue
        relationships.append({
            "source": source,
            "target": target,
            "description": str(r.get("description") or "").strip(),
            "weight": 1.0,  # kept for schema compatibility; graph_builder weights by chunk count
            "source_chunk": chunk_id,
        })
    return {"entities": entities, "relationships": relationships}


def extract_from_chunk(
    generate: GenerateFn,
    text: str,
    chunk_id: str,
    thread_id: int,
    glean: bool = True,
    delay: float = 4.0
) -> Dict[str, List[Dict[str, Any]]]:
    """Extracts entities and relationships from a single chunk, applying rate limits locally."""
    # 1. First Pass
    print(f"[Thread-{thread_id}] [{chunk_id}] Pass 1: Extracting...")
    try:
        prompt = f"{SYSTEM_PROMPT}\n\n{BASE_EXTRACTION_PROMPT.format(text=text)}"
        response_text = generate_with_retry(generate, prompt, thread_id)
        first = parse_extraction(response_text, chunk_id)
        extracted_entities = first["entities"]
        extracted_relationships = first["relationships"]
        print(f"[Thread-{thread_id}] [{chunk_id}] Pass 1 got {len(extracted_entities)} entities, {len(extracted_relationships)} relationships")

    except Exception as e:
        print(f"[Thread-{thread_id}] [{chunk_id}] Pass 1 failed completely: {e}", file=sys.stderr)
        raise e

    # Enforce local thread rate-limiting
    time.sleep(delay)

    # 2. Gleaning Pass
    if glean and (len(extracted_entities) > 0 or len(extracted_relationships) > 0):
        print(f"[Thread-{thread_id}] [{chunk_id}] Pass 2: Gleaning...")
        try:
            prev_entities_summary = ", ".join([e["name"] for e in extracted_entities])
            prev_rels_summary = ", ".join([f"{r['source']} -> {r['target']}" for r in extracted_relationships])

            prompt_content = GLEANING_PROMPT.format(
                text=text,
                previous_entities=prev_entities_summary,
                previous_relationships=prev_rels_summary
            )
            prompt = f"{SYSTEM_PROMPT}\n\n{prompt_content}"

            response_text = generate_with_retry(generate, prompt, thread_id)
            gleaned = parse_extraction(response_text, chunk_id)

            added_entities = 0
            added_rels = 0

            # Merge while avoiding duplicate entity names (case-insensitive)
            existing_entity_names = {e["name"].upper() for e in extracted_entities}
            for e in gleaned["entities"]:
                if e["name"].upper() not in existing_entity_names:
                    extracted_entities.append(e)
                    existing_entity_names.add(e["name"].upper())
                    added_entities += 1

            # Merge while avoiding duplicate relationships
            existing_rels = {(r["source"].upper(), r["target"].upper()) for r in extracted_relationships}
            for r in gleaned["relationships"]:
                rel_key = (r["source"].upper(), r["target"].upper())
                if rel_key not in existing_rels:
                    extracted_relationships.append(r)
                    existing_rels.add(rel_key)
                    added_rels += 1

            print(f"[Thread-{thread_id}] [{chunk_id}] Pass 2 added {added_entities} entities, {added_rels} relationships")

        except Exception as e:
            print(f"[Thread-{thread_id}] [{chunk_id}] Pass 2 failed: {e}", file=sys.stderr)

        # Enforce rate limiting after Pass 2
        time.sleep(delay)

    return {
        "entities": extracted_entities,
        "relationships": extracted_relationships
    }


def is_fatal_error(error: Exception) -> bool:
    """Quota / auth errors that make every further request with this key fail."""
    if isinstance(error, (google_exceptions.ResourceExhausted, google_exceptions.PermissionDenied,
                          google_exceptions.Unauthenticated, google_exceptions.NotFound)):
        return True
    return isinstance(error, urllib.error.HTTPError) and error.code in (401, 403, 404)


def process_slice(
    key: str,
    thread_id: int,
    chunk_slice: List[Dict[str, Any]],
    args: argparse.Namespace,
    chunks_cache_dir: str
) -> Dict[str, List[Dict[str, Any]]]:
    """Worker thread target to process a slice of chunks using a dedicated API key and checkpoint files."""
    if args.backend == "gemini":
        generate = make_gemini_generator(key, args.model)
    else:
        generate = make_openai_generator(key, args.model, args.base_url)

    slice_entities = []
    slice_relationships = []

    print(f"[Thread-{thread_id}] Started processing {len(chunk_slice)} chunks...")

    for idx, chunk in enumerate(chunk_slice):
        chunk_id = chunk.get("chunk_id", f"chunk_{thread_id}_{idx+1:03d}")
        text = chunk.get("text", "")

        if not text:
            continue

        chunk_file = os.path.join(chunks_cache_dir, f"{chunk_id}.json")

        # Check if checkpoint exists
        if os.path.exists(chunk_file) and not args.force:
            print(f"[Thread-{thread_id}] [{chunk_id}] Checkpoint found. Loading cached result...")
            try:
                with open(chunk_file, "r", encoding="utf-8") as cf:
                    res = json.load(cf)
                slice_entities.extend(res.get("entities", []))
                slice_relationships.extend(res.get("relationships", []))
                continue
            except Exception as ce:
                print(f"[Thread-{thread_id}] [{chunk_id}] Failed to load checkpoint: {ce}. Re-extracting...", file=sys.stderr)

        # Execute API calls
        try:
            res = extract_from_chunk(
                generate=generate,
                text=text,
                chunk_id=chunk_id,
                thread_id=thread_id,
                glean=not args.no_glean,
                delay=args.delay_per_key
            )
            # Save to checkpoint file immediately, recording which model produced it
            with open(chunk_file, "w", encoding="utf-8") as cf:
                json.dump({"chunk_id": chunk_id, "model": f"{args.backend}:{args.model}", **res}, cf, indent=2, ensure_ascii=False)

            slice_entities.extend(res["entities"])
            slice_relationships.extend(res["relationships"])
        except Exception as e:
            if is_fatal_error(e):
                print(f"[Thread-{thread_id}] [API ERROR] [{chunk_id}] {e}. Aborting slice due to fatal API quota/auth limits.", file=sys.stderr)
                break
            # For JSONDecodeError, ValueErrors (like safety blocks), transient API errors: warn and skip the chunk
            print(f"[Thread-{thread_id}] [WARNING] [{chunk_id}] Extraction or parsing failed: {e}. Checkpoint NOT saved.", file=sys.stderr)
            time.sleep(args.delay_per_key)
            continue

    print(f"[Thread-{thread_id}] Completed slice. Extracted {len(slice_entities)} entities, {len(slice_relationships)} relationships")
    return {
        "entities": slice_entities,
        "relationships": slice_relationships
    }


def find_malformed_chunks(chunks_cache_dir: str) -> List[str]:
    """Chunk ids whose checkpoint has entities without a name or relationships without endpoints."""
    bad = []
    for filename in sorted(os.listdir(chunks_cache_dir)):
        if not filename.endswith(".json"):
            continue
        with open(os.path.join(chunks_cache_dir, filename), "r", encoding="utf-8") as f:
            data = json.load(f)
        if any(not e.get("name") for e in data.get("entities", [])) or \
           any(not r.get("source") or not r.get("target") for r in data.get("relationships", [])):
            bad.append(filename[:-len(".json")])
    return bad


def main():
    parser = argparse.ArgumentParser(description="GraphRAG Phase 2: Parallelized Entity & Relationship Extraction with checkpoints.")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Path to chunked_agriculture.json file")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Path to write extracted_elements.json")
    parser.add_argument("--backend", choices=["gemini", "openai"], default="gemini",
                        help="'gemini' (Google AI Studio) or 'openai' for any OpenAI-compatible server "
                             "such as Ollama / vLLM / llama.cpp (default: gemini)")
    parser.add_argument("--base-url", default="http://localhost:11434/v1",
                        help="Base URL for --backend openai (default: Ollama at http://localhost:11434/v1)")
    parser.add_argument("--model", default=None,
                        help="Model name (default: gemini-3.5-flash for gemini, qwen2.5:7b-instruct for openai)")
    parser.add_argument("--max-chunks", type=int, default=None,
                        help="Maximum number of chunks to process (useful for testing)")
    parser.add_argument("--chunk-ids", default=None,
                        help="Only process these chunks: comma-separated ids, or 'malformed' for checkpoints "
                             "with nameless entities / endpoint-less relationships. Implies --force.")
    parser.add_argument("--force", action="store_true", help="Re-extract even if a checkpoint exists (overwrites it)")
    parser.add_argument("--no-glean", action="store_true", help="Disable the gleaning (second-pass) loop to save tokens")
    parser.add_argument("--delay-per-key", type=float, default=None,
                        help="Delay in seconds between successive requests to the SAME key "
                             "(default: 4.0s for gemini free tier at 15 RPM, 0 for openai)")
    parser.add_argument("--api-keys", default=None,
                        help="Comma-separated API keys (gemini: one thread per key; openai: defaults to $OPENAI_API_KEY or none)")
    args = parser.parse_args()

    # Show progress immediately even when output is redirected to a log file
    sys.stdout.reconfigure(line_buffering=True)
    load_dotenv()
    if args.model is None:
        args.model = "gemini-3.5-flash" if args.backend == "gemini" else "qwen2.5:7b-instruct"
    if args.delay_per_key is None:
        args.delay_per_key = 4.0 if args.backend == "gemini" else 0.0

    # Load API Keys. A local OpenAI-compatible server needs no real key and one worker.
    if args.backend == "gemini":
        keys = load_api_keys(args.api_keys)
    else:
        keys = [k.strip() for k in (args.api_keys or os.environ.get("OPENAI_API_KEY", "local")).split(",") if k.strip()]

    # Read Input Chunks
    if not os.path.exists(args.input):
        print(f"ERROR: Input file not found: {args.input}", file=sys.stderr)
        print("Run `python src/chunking.py` first to download and chunk the dataset.", file=sys.stderr)
        sys.exit(1)

    print(f"Reading chunks from {args.input}...")
    with open(args.input, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    # Create checkpoint cache directory
    chunks_cache_dir = os.path.join(os.path.dirname(args.output) or ".", "extracted_chunks")
    os.makedirs(chunks_cache_dir, exist_ok=True)

    # Select chunks
    if args.chunk_ids is not None:
        if args.chunk_ids.strip().lower() == "malformed":
            wanted = find_malformed_chunks(chunks_cache_dir)
        else:
            wanted = [c.strip() for c in args.chunk_ids.split(",") if c.strip()]
        wanted_set = set(wanted)
        chunks = [c for c in chunks if c.get("chunk_id") in wanted_set]
        missing = wanted_set - {c.get("chunk_id") for c in chunks}
        if missing:
            print(f"Warning: {len(missing)} requested chunk id(s) not found in input: {sorted(missing)[:10]}", file=sys.stderr)
        args.force = True
        print(f"Re-extracting {len(chunks)} selected chunk(s).")
    elif args.max_chunks is not None:
        chunks = chunks[:args.max_chunks]
        print(f"Limit applied: Processing only first {len(chunks)} chunks.")
    else:
        print(f"Total chunks to process: {len(chunks)}")

    # Partition chunks into N slices, one per key
    num_keys = len(keys)
    chunk_slices = [chunks[i::num_keys] for i in range(num_keys)]

    all_entities = []
    all_relationships = []

    start_time = time.time()

    print(f"\nSpawning {num_keys} parallel worker threads ({args.backend}:{args.model})...")

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_keys) as executor:
        futures = []
        for i, key in enumerate(keys):
            chunk_slice = chunk_slices[i]
            if not chunk_slice:
                continue
            print(f"  [Thread-{i}] Assigned {len(chunk_slice)} chunks using key: {key[:8]}...")
            futures.append(executor.submit(process_slice, key, i, chunk_slice, args, chunks_cache_dir))

        # Collect results
        for future in concurrent.futures.as_completed(futures):
            try:
                res = future.result()
                all_entities.extend(res["entities"])
                all_relationships.extend(res["relationships"])
            except Exception as e:
                print(f"ERROR: A worker thread failed: {e}", file=sys.stderr)

    duration = time.time() - start_time
    print(f"\nAll threads completed in {duration:.2f} seconds.")
    print(f"Total aggregated: {len(all_entities)} entities, {len(all_relationships)} relationships")

    if args.chunk_ids is not None:
        # A partial re-extraction would overwrite the aggregate with a subset;
        # graph_builder.py reads the checkpoint directory directly instead.
        print(f"Updated checkpoints in {chunks_cache_dir}. Rebuild with: python src/graph_builder.py --input {chunks_cache_dir}")
        return

    # Create output directory if it doesn't exist
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # Save Output
    output_data = {
        "entities": all_entities,
        "relationships": all_relationships
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"Wrote extracted elements to {args.output}")


if __name__ == "__main__":
    main()
