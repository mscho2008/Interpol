                      
                                                                                    

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

from interpol.paths import resolve_from_root
from interpol.template_io import Template, parse_template, write_template


def parse_ids(spec: str, template_dir: Path) -> list[int]:
    if spec == "all":
        return sorted(int(path.stem.rsplit("_", 1)[-1]) for path in template_dir.glob("template_*.txt"))
    ids: set[int] = set()
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            start, end = (int(value) for value in token.split("-", 1))
            ids.update(range(start, end + 1))
        else:
            ids.add(int(token))
    return sorted(ids)


def load_tasks(template_dir: Path, ids: list[int]) -> list[dict[str, Any]]:
    tasks = []
    for item_id in ids:
        path = template_dir / f"template_{item_id}.txt"
        if not path.exists():
            raise FileNotFoundError(path)
        item = parse_template(path)
        tasks.append({"id": item_id, "template": item})
    return tasks


def output_path(output_dir: Path, model_name: str, item_id: int) -> Path:
    return output_dir / f"{model_name}_templates" / f"{model_name}_template_{item_id}.txt"


def write_response(output_dir: Path, model_name: str, task: dict[str, Any], response: str) -> None:
    source = task["template"]
    write_template(
        output_path(output_dir, model_name, task["id"]),
        Template(source.instruction, source.input_text, response.strip()),
    )


def run_vllm(
    config: dict[str, Any],
    model_name: str,
    tasks: list[dict[str, Any]],
    output_dir: Path,
    temperature: float,
    top_p: float,
    max_tokens: int,
    tensor_parallel_size: int,
) -> None:
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=config["id"],
        tensor_parallel_size=tensor_parallel_size,
        trust_remote_code=bool(config.get("trust_remote_code", True)),
        dtype=config.get("dtype", "auto"),
    )
    tokenizer = llm.get_tokenizer()
    conversations = [[{"role": "user", "content": task["template"].prompt}] for task in tasks]
    prompts = [tokenizer.apply_chat_template(row, tokenize=False, add_generation_prompt=True) for row in conversations]
    sampling = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        stop=["<|eot_id|>", "<|end_of_text|>"],
    )
    for task, generated in zip(tasks, llm.generate(prompts, sampling), strict=True):
        write_response(output_dir, model_name, task, generated.outputs[0].text)


async def generate_one_api(
    config: dict[str, Any],
    prompt: str,
    temperature: float,
    top_p: float | None,
    max_tokens: int,
) -> tuple[str, dict[str, Any]]:
    kind = config["kind"]
    model_id = config["id"]
    if kind == "openai-chat":
        from openai import AsyncOpenAI

        kwargs = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if top_p is not None:
            kwargs["top_p"] = top_p
        response = await AsyncOpenAI(api_key=os.environ.get(config.get("api_key_env", "OPENAI_API_KEY"))).chat.completions.create(**kwargs)
        usage = response.usage.model_dump() if response.usage else {}
        return response.choices[0].message.content or "", usage
    if kind == "openai-responses":
        from openai import AsyncOpenAI

        kwargs: dict[str, Any] = {
            "model": model_id,
            "input": prompt,
            "max_output_tokens": max_tokens,
            "reasoning": {"effort": config.get("reasoning_effort", "minimal")},
            "store": False,
        }
        if config.get("supports_sampling", False):
            kwargs["temperature"] = temperature
            if top_p is not None:
                kwargs["top_p"] = top_p
        response = await AsyncOpenAI(api_key=os.environ.get(config.get("api_key_env", "OPENAI_API_KEY"))).responses.create(**kwargs)
        usage = response.usage.model_dump() if response.usage else {}
        return response.output_text or "", usage
    if kind == "anthropic":
        import anthropic

        kwargs = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if top_p is not None:
            kwargs["top_p"] = top_p
        response = await anthropic.AsyncAnthropic(
            api_key=os.environ.get(config.get("api_key_env", "ANTHROPIC_API_KEY"))
        ).messages.create(**kwargs)
        usage = {
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
        }
        return "".join(block.text for block in response.content if getattr(block, "type", None) == "text"), usage
    if kind == "google":
        import google.generativeai as genai

        genai.configure(api_key=os.environ.get(config.get("api_key_env", "GOOGLE_API_KEY")))
        model = genai.GenerativeModel(model_id)
        generation_config = {"temperature": temperature, "max_output_tokens": max_tokens}
        if top_p is not None:
            generation_config["top_p"] = top_p
        response = await model.generate_content_async(prompt, generation_config=generation_config)
        usage_obj = getattr(response, "usage_metadata", None)
        usage = {
            "input_tokens": int(getattr(usage_obj, "prompt_token_count", 0) or 0),
            "output_tokens": int(getattr(usage_obj, "candidates_token_count", 0) or 0),
        }
        return response.text, usage
    if kind == "bedrock":
        import boto3

        client = boto3.client("bedrock-runtime", region_name=config.get("region") or os.getenv("AWS_REGION", "us-east-1"))
        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
        }
        if top_p is not None:
            body["top_p"] = top_p
        raw = await asyncio.to_thread(
            client.invoke_model,
            modelId=model_id,
            body=json.dumps(body),
            contentType="application/json",
            accept="application/json",
        )
        payload = json.loads(raw["body"].read())
        text = "".join(block.get("text", "") for block in payload.get("content", []) if block.get("type") == "text")
        return text, payload.get("usage", {})
    raise ValueError(f"Unsupported model kind: {kind}")


async def run_api(
    config: dict[str, Any],
    model_name: str,
    tasks: list[dict[str, Any]],
    output_dir: Path,
    temperature: float,
    top_p: float | None,
    max_tokens: int,
    concurrency: int,
    overwrite: bool,
) -> None:
    semaphore = asyncio.Semaphore(concurrency)
    usage_dir = output_dir / "_api_usage"
    usage_dir.mkdir(parents=True, exist_ok=True)
    usage_path = usage_dir / f"{model_name}_usage.jsonl"

    async def worker(task: dict[str, Any]) -> None:
        path = output_path(output_dir, model_name, task["id"])
        if not overwrite and path.exists() and path.stat().st_size > 0:
            return
        async with semaphore:
            started = time.time()
            last_error: Exception | None = None
            for attempt in range(6):
                try:
                    response, usage = await generate_one_api(
                        config, task["template"].prompt, temperature, top_p, max_tokens
                    )
                    write_response(output_dir, model_name, task, response)
                    record = {"id": task["id"], "elapsed_seconds": time.time() - started, **usage}
                    with usage_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    return
                except Exception as error:
                    last_error = error
                    await asyncio.sleep(min(2**attempt, 30))
            raise RuntimeError(f"generation failed for ID {task['id']}") from last_error

    await asyncio.gather(*(worker(task) for task in tasks))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", default="configs/models.json")
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-path", default="", help="Override registry model ID with a local path")
    parser.add_argument("--templates", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--ids", default="all")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--api-top-p", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--api-concurrency", type=int, default=8)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    registry = json.loads(resolve_from_root(args.registry).read_text(encoding="utf-8"))["models"]
    if args.model not in registry and not args.model_path:
        raise KeyError(f"Unknown model '{args.model}'. Add it to {args.registry} or pass --model-path")
    config = dict(registry.get(args.model, {"kind": "vllm"}))
    if args.model_path:
        config.update(kind="vllm", id=str(resolve_from_root(args.model_path)))
    templates = resolve_from_root(args.templates)
    output = resolve_from_root(args.output)
    tasks = load_tasks(templates, parse_ids(args.ids, templates))
    if not args.overwrite:
        tasks = [
            task
            for task in tasks
            if not output_path(output, args.model, task["id"]).exists()
            or output_path(output, args.model, task["id"]).stat().st_size == 0
        ]
    if not tasks:
        print(f"[OK] {args.model}: all requested responses already exist in {output}")
        return
    temperature = args.temperature if args.temperature is not None else (0.7 if config["kind"] == "vllm" else 0.0)
    top_p = args.top_p if config["kind"] == "vllm" else args.api_top_p

    if config["kind"] == "vllm":
        run_vllm(
            config,
            args.model,
            tasks,
            output,
            temperature,
            top_p,
            args.max_tokens,
            args.tensor_parallel_size,
        )
    else:
        asyncio.run(
            run_api(
                config,
                args.model,
                tasks,
                output,
                temperature,
                top_p,
                args.max_tokens,
                args.api_concurrency,
                args.overwrite,
            )
        )
    print(f"[OK] {args.model}: generated {len(tasks)} responses in {output}")


if __name__ == "__main__":
    main()
