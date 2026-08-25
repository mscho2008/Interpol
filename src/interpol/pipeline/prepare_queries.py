                      
                                                                                            

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any, Iterable

from interpol.paths import resolve_from_root
from interpol.template_io import Template, sha256, write_template


DEFAULT_DATASETS = {
    "alpaca": "tatsu-lab/alpaca",
    "arena": "lmarena-ai/arena-human-preference-140k",
}
QUERY_COUNT = 1400


def parse_ratio(spec: str) -> tuple[float, float, float]:
    values = tuple(float(value) for value in spec.split(":"))
    if len(values) != 3 or any(value < 0 for value in values) or sum(values) <= 0:
        raise ValueError("--split-ratio must contain three non-negative values, such as 5:1:1")
    return values


def split_counts(count: int, ratio: tuple[float, float, float]) -> tuple[int, int, int]:
    total = sum(ratio)
    train = int(count * ratio[0] / total)
    validation = int(count * ratio[1] / total)
    return train, validation, count - train - validation


def write_split(path: Path, count: int, seed: int, ratio_spec: str = "5:1:1") -> None:
    ratio = parse_ratio(ratio_spec)
    train_count, validation_count, _ = split_counts(count, ratio)
    ids = list(range(1, count + 1))
    random.Random(seed).shuffle(ids)
    split = {
        "description": "InterPol train/validation/test split",
        "train_ids": sorted(ids[:train_count]),
        "validation_ids": sorted(ids[train_count : train_count + validation_count]),
        "test_ids": sorted(ids[train_count + validation_count :]),
        "split_ratio": ratio_spec,
        "random_seed": seed,
        "count": count,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")


def content_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type", "text") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(part.strip() for part in parts if part.strip()).strip()
    if isinstance(value, dict):
        return content_text(value.get("content", value.get("text", "")))
    return ""


def arena_prompt(row: dict[str, Any], single_turn_only: bool) -> str:
    conversation = row.get("conversation_a") or []
    if single_turn_only and len(conversation) != 2:
        return ""
    for message in conversation:
        if isinstance(message, dict) and message.get("role") == "user":
            return content_text(message.get("content", ""))
    full = row.get("full_conversation") or []
    for turn in full:
        if isinstance(turn, dict) and "user" in turn:
            return content_text(turn["user"])
    return ""


def load_huggingface(
    source: str,
    dataset_name: str,
    dataset_config: str,
    split: str,
    language: str,
    single_turn_only: bool,
) -> Iterable[dict[str, Any]]:
    from datasets import load_dataset

    dataset = load_dataset(dataset_name, dataset_config or None, split=split)
    for source_index, row in enumerate(dataset):
        if source == "alpaca":
            instruction = str(row.get("instruction", "")).strip()
            input_text = str(row.get("input", "")).strip()
        else:
            if language and str(row.get("language", "")).lower() != language.lower():
                continue
            instruction = arena_prompt(dict(row), single_turn_only)
            input_text = ""
        if instruction:
            yield {"source_index": source_index, "instruction": instruction, "input": input_text}


def load_local(path: Path, instruction_field: str, input_field: str) -> Iterable[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    elif suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    elif suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload.get("queries", payload.get("data", payload)) if isinstance(payload, dict) else payload
    else:
        raise ValueError("Local query input must be .csv, .json, or .jsonl")
    for source_index, row in enumerate(rows):
        instruction = str(row.get(instruction_field, "")).strip()
        input_text = str(row.get(input_field, "")).strip() if input_field else ""
        if instruction:
            yield {"source_index": source_index, "instruction": instruction, "input": input_text}


def load_manifest(path: Path) -> Iterable[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    for source_index, row in enumerate(payload["queries"]):
        yield {
            "source_index": row.get("source_id", source_index),
            "instruction": str(row["instruction"]).strip(),
            "input": str(row.get("input", "")).strip(),
            "template_text": row.get("template_text"),
            "expected_sha256": row.get("sha256"),
        }


def select_rows(rows: Iterable[dict[str, Any]], count: int, seed: int, max_prompt_chars: int) -> list[dict[str, Any]]:
    unique: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for row in rows:
        instruction = row["instruction"].strip()
        input_text = row.get("input", "").strip()
        if max_prompt_chars and len(instruction) + len(input_text) > max_prompt_chars:
            continue
        key = (instruction, input_text)
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    if len(unique) < count:
        raise ValueError(f"Requested {count} queries, but only {len(unique)} unique valid rows are available")
    selected_indices = sorted(random.Random(seed).sample(range(len(unique)), count))
    return [unique[index] for index in selected_indices]


def existing_pool_is_complete(output_dir: Path, count: int) -> bool:
    templates = output_dir / "templates"
    split = output_dir / "data_split.json"
    return split.exists() and len(list(templates.glob("template_*.txt"))) == count


def materialize(
    rows: list[dict[str, Any]],
    output_dir: Path,
    source_metadata: dict[str, Any],
    seed: int,
    split_ratio: str,
    overwrite: bool,
) -> None:
    if existing_pool_is_complete(output_dir, len(rows)) and not overwrite:
        print(f"[OK] reusing {len(rows)} existing queries in {output_dir}")
        return
    template_dir = output_dir / "templates"
    template_dir.mkdir(parents=True, exist_ok=True)
    for old in template_dir.glob("template_*.txt"):
        old.unlink()
    manifest_rows = []
    for item_id, row in enumerate(rows, start=1):
        path = template_dir / f"template_{item_id}.txt"
        if row.get("template_text") is not None:
            path.write_bytes(str(row["template_text"]).encode("utf-8"))
        else:
            write_template(path, Template(row["instruction"], row.get("input", "")))
        digest = sha256(path)
        expected = row.get("expected_sha256")
        if expected and digest != expected:
            raise ValueError(f"Private manifest hash mismatch for query {item_id}")
        manifest_row = {
            "id": item_id,
            "source_id": row["source_index"],
            "instruction": row["instruction"],
            "input": row.get("input", ""),
            "sha256": digest,
        }
        if row.get("template_text") is not None:
            manifest_row["template_text"] = row["template_text"]
        manifest_rows.append(manifest_row)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "query_manifest.json").write_text(
        json.dumps({**source_metadata, "count": len(rows), "queries": manifest_rows}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_split(output_dir / "data_split.json", len(rows), seed, split_ratio)
    print(f"[OK] wrote {len(rows)} queries to {template_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["alpaca", "arena", "all", "local"], default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-ratio", default="5:1:1")
    parser.add_argument("--data-root", default="data/query_pools")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--dataset-name", default="")
    parser.add_argument("--dataset-config", default="")
    parser.add_argument("--dataset-split", default="train")
    parser.add_argument("--input-file", default="")
    parser.add_argument("--instruction-field", default="instruction")
    parser.add_argument("--input-field", default="input")
    parser.add_argument("--language", default="en")
    parser.add_argument("--allow-multiturn", action="store_true")
    parser.add_argument("--max-prompt-chars", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    datasets = ["alpaca", "arena"] if args.dataset == "all" else [args.dataset]
    for dataset in datasets:
        if dataset == "local":
            if not args.input_file or not args.output_dir:
                raise ValueError("--input-file and --output-dir are required for --dataset local")
            output_dir = resolve_from_root(args.output_dir)
        else:
            output_dir = resolve_from_root(args.data_root) / dataset / "selected_1400"

        if existing_pool_is_complete(output_dir, QUERY_COUNT) and not args.overwrite:
            print(f"[OK] reusing {QUERY_COUNT} existing queries in {output_dir}")
            continue

        existing_manifest = output_dir / "query_manifest.json"
        if existing_manifest.exists():
            candidates = load_manifest(existing_manifest)
            metadata = {"source": "existing_manifest", "manifest": str(existing_manifest)}
        elif dataset == "local":
            input_path = resolve_from_root(args.input_file)
            candidates = load_local(input_path, args.instruction_field, args.input_field)
            metadata = {"source": "local", "input_file": str(Path(args.input_file))}
        else:
            dataset_name = args.dataset_name or DEFAULT_DATASETS[dataset]
            candidates = load_huggingface(
                dataset,
                dataset_name,
                args.dataset_config,
                args.dataset_split,
                args.language,
                not args.allow_multiturn,
            )
            metadata = {"source": dataset, "dataset_name": dataset_name, "dataset_split": args.dataset_split}
        rows = select_rows(candidates, QUERY_COUNT, args.seed, args.max_prompt_chars)
        materialize(rows, output_dir, metadata, args.seed, args.split_ratio, args.overwrite)


if __name__ == "__main__":
    main()
