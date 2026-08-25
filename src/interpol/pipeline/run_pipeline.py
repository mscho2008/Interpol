                      
                                                                                      

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from interpol.paths import model_root, project_root, resolve_from_root


STAGES = ["prepare", "collect", "copy", "blend", "middle", "triplets", "detector"]


def run(command: list[str], execute: bool, env: dict[str, str]) -> None:
    print("$", shlex.join(command))
    if execute:
        subprocess.run(command, check=True, env=env)


def module(name: str) -> list[str]:
    return [sys.executable, "-m", name]


def response_model_name(target: str, alpha: float) -> str:
    return f"phi4_{target}_alpha_{alpha:g}"


def paths_for(dataset: str, target: str) -> dict[str, Path]:
    root = project_root()
    models = model_root()
    experiment = f"{dataset}_phi4_{target}"
    return {
        "queries": root / "data" / "query_pools" / dataset / "selected_1400",
        "responses": root / "data" / "model_pool_17_responses" / dataset,
        "copy": models / "copy_models" / experiment,
        "blended": models / "blended_models" / experiment,
        "middle": root / "data" / "generated" / "interpolated" / experiment,
        "triplets": root / "data" / "generated" / "triplets" / experiment,
        "detectors": models / "detectors" / experiment,
    }


def prepare_commands(dataset: str) -> list[list[str]]:
    return [module("interpol.pipeline.prepare_queries") + ["--dataset", dataset]]


def collect_commands(dataset: str, selected_models: list[str], paths: dict[str, Path], args: argparse.Namespace) -> list[list[str]]:
    commands = []
    for model in selected_models:
        commands.append(
            module("interpol.pipeline.generate_responses")
            + [
                "--model",
                model,
                "--templates",
                str(paths["queries"] / "templates"),
                "--output",
                str(paths["responses"]),
                "--ids",
                "all",
                "--api-concurrency",
                str(args.api_concurrency),
                "--tensor-parallel-size",
                str(args.tensor_parallel_size),
            ]
        )
    return commands


def copy_commands(target: str, paths: dict[str, Path], config: dict) -> list[list[str]]:
    copy_cfg = config["copy_model"]
    return [
        module("interpol.training.train_copy_model")
        + [
            "--base_model_name",
            copy_cfg["base_model"],
            "--target_style",
            target,
            "--epochs",
            str(copy_cfg["epochs"]),
            "--batch_size",
            str(copy_cfg["batch_size"]),
            "--lr",
            str(copy_cfg["learning_rate"]),
            "--max_length",
            str(copy_cfg["max_length"]),
            "--api_responses_dir",
            str(paths["responses"]),
            "--data_split_path",
            str(paths["queries"] / "data_split.json"),
            "--output_dir",
            str(paths["copy"]),
        ]
    ]


def blend_commands(target: str, paths: dict[str, Path], config: dict, device: str) -> list[list[str]]:
    commands = []
    for alpha in config["interpolation"]["alphas"]:
        commands.append(
            module("interpol.pipeline.blend_models")
            + [
                "--base_model_path",
                config["copy_model"]["base_model"],
                "--tuned_model_path",
                str(paths["copy"]),
                "--output_path",
                str(paths["blended"] / f"alpha_{alpha:g}"),
                "--alpha",
                str(alpha),
                "--device",
                device,
            ]
        )
    return commands


def middle_commands(target: str, paths: dict[str, Path], config: dict, args: argparse.Namespace) -> list[list[str]]:
    commands = []
    generation = config["generation"]
    for alpha in config["interpolation"]["alphas"]:
        name = response_model_name(target, alpha)
        commands.append(
            module("interpol.pipeline.generate_responses")
            + [
                "--model",
                name,
                "--model-path",
                str(paths["blended"] / f"alpha_{alpha:g}"),
                "--templates",
                str(paths["queries"] / "templates"),
                "--output",
                str(paths["middle"]),
                "--temperature",
                str(generation["local_temperature"]),
                "--top-p",
                str(generation["local_top_p"]),
                "--max-tokens",
                str(generation["max_new_tokens"]),
                "--tensor-parallel-size",
                str(args.tensor_parallel_size),
            ]
        )
        commands.append(
            module("interpol.pipeline.convert_templates_to_json")
            + [
                "--model_name",
                name,
                "--search_root",
                str(paths["middle"]),
                "--output_file",
                str(paths["middle"] / "json" / f"{name}_responses.json"),
                "--start_id",
                "1",
                "--end_id",
                "1400",
            ]
        )
    return commands


def triplet_commands(target: str, paths: dict[str, Path], config: dict, args: argparse.Namespace) -> list[list[str]]:
    commands = []
    preprocess = project_root() / "src" / "interpol" / "pipeline" / "triplet_preprocess.py"
    for alpha in config["interpolation"]["alphas"]:
        name = response_model_name(target, alpha)
        command = module("interpol.pipeline.build_triplet_dataset_noninteractive") + [
            "--triplet_preprocess_path",
            str(preprocess),
            "--api_responses_dir",
            str(paths["responses"]),
            "--data_split_path",
            str(paths["queries"] / "data_split.json"),
            "--high_model",
            target,
            "--middle_mode",
            "json",
            "--middle_json_path",
            str(paths["middle"] / "json" / f"{name}_responses.json"),
            "--low_mode",
            args.low_mode,
            "--expand_models",
            "all",
            "--train_size",
            str(args.train_size),
            "--output_dir",
            str(paths["triplets"] / f"alpha_{alpha:g}"),
        ]
        commands.append(command)
    return commands


def detector_command(
    csv_dir: Path,
    output_dir: Path,
    reward_model: str,
    prefix: str,
    learning_rate: float,
    config: dict,
    args: argparse.Namespace,
) -> list[str]:
    detector = config["detector"]
    torchrun = shutil.which("torchrun") or "torchrun"
    command = [
        torchrun,
        "--nproc_per_node",
        str(args.detector_gpus),
        str(project_root() / "src" / "interpol" / "training" / "train_detector.py"),
        "--train_csv",
        str(csv_dir / "train.csv"),
        "--val_csv",
        str(csv_dir / "val.csv"),
        "--test_csv",
        str(csv_dir / "test.csv"),
        "--reward_model",
        reward_model,
        "--reward_prefix",
        prefix,
        "--epochs",
        str(detector["epochs_per_stage"]),
        "--batch_size",
        str(detector["batch_size"]),
        "--lr",
        str(learning_rate),
        "--max_length",
        str(detector["max_length"]),
        "--lambdas",
        args.lambdas or detector["lambdas"],
        "--hard_fail_ratio",
        str(detector["hard_fail_ratio"]),
        "--policy",
        args.policy,
        "--gradient_accumulation_steps",
        str(detector["gradient_accumulation_steps"]),
        "--seed",
        str(config["seed"]),
        "--output_dir",
        str(output_dir),
    ]
    precision = "bf16" if args.bf16 else detector.get("precision", "fp16")
    if precision == "bf16":
        command.append("--bf16")
    elif precision == "fp32":
        command.append("--no_fp16")
    elif precision != "fp16":
        raise ValueError(f"Unsupported detector precision: {precision}")
    if args.response_only:
        command.append("--response_only")
    return command


def detector_commands(paths: dict[str, Path], config: dict, args: argparse.Namespace) -> list[list[str]]:
    alphas = config["interpolation"]["alphas"]
    stage1_data = resolve_from_root(args.stage1_data) if args.stage1_data else paths["triplets"] / f"alpha_{alphas[0]:g}"
    stage2_data = resolve_from_root(args.stage2_data) if args.stage2_data else paths["triplets"] / f"alpha_{alphas[1]:g}"
    stage1_out = paths["detectors"] / "stage1"
    stage2_out = paths["detectors"] / "stage2"
    stage1_model = stage1_out / "triplet_train"
    detector = config["detector"]
    return [
        detector_command(
            stage1_data,
            stage1_out,
            detector["base_model"],
            "triplet",
            detector["stage1_learning_rate"],
            config,
            args,
        ),
        detector_command(
            stage2_data,
            stage2_out,
            str(stage1_model),
            "iterative",
            detector["stage2_learning_rate"],
            config,
            args,
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES + ["all", "full"])
    parser.add_argument("--dataset", default="alpaca", help="Query-pool directory name, or all")
    parser.add_argument("--target", default="gpt4o", help="Target model alias from the registry, or all")
    parser.add_argument("--config", default="configs/paper_experiments.json")
    parser.add_argument("--execute", action="store_true", help="Run commands; default is a dry run")
    parser.add_argument("--collect-models", default="paper", help="paper, all, or comma-separated registry names")
    parser.add_argument("--api-concurrency", type=int, default=8)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--detector-gpus", type=int, default=1)
    parser.add_argument("--blend-device", default="cpu")
    parser.add_argument("--train-size", type=int, default=0)
    parser.add_argument("--low-mode", choices=["hard", "easy", "random"], default="hard")
    parser.add_argument("--policy", choices=["default", "reverse", "all_triplet"], default="default")
    parser.add_argument("--lambdas", default="")
    parser.add_argument("--response-only", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--copy-base-model", default="")
    parser.add_argument("--detector-base-model", default="")
    parser.add_argument("--stage1-data", default="", help="Use an existing Stage 1 train/val/test CSV directory")
    parser.add_argument("--stage2-data", default="", help="Use an existing Stage 2 train/val/test CSV directory")
    args = parser.parse_args()

    config = json.loads(resolve_from_root(args.config).read_text(encoding="utf-8"))
    if args.copy_base_model:
        config["copy_model"]["base_model"] = args.copy_base_model
    if args.detector_base_model:
        config["detector"]["base_model"] = args.detector_base_model
    datasets = config["datasets"] if args.dataset == "all" else [args.dataset]
    targets = config["targets"] if args.target == "all" else [args.target]
    if (args.stage1_data or args.stage2_data) and (len(datasets) != 1 or len(targets) != 1):
        parser.error("--stage1-data/--stage2-data require one dataset and one target")
    if args.collect_models == "paper":
        collect_models = config["candidate_pool"]
    elif args.collect_models == "all":
        collect_models = config["candidate_pool"] + config.get("additional_targets", [])
    else:
        collect_models = [value.strip() for value in args.collect_models.split(",") if value.strip()]

    env = dict(os.environ)
    source_dir = str(project_root() / "src")
    env["PYTHONPATH"] = source_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    selected_stages = STAGES if args.stage == "full" else (STAGES[2:] if args.stage == "all" else [args.stage])

    for dataset in datasets:
        if "prepare" in selected_stages:
            if dataset not in {"alpaca", "arena"}:
                parser.error("Custom query pools must be created with prepare_queries --dataset local before running collect/all")
            for command in prepare_commands(dataset):
                run(command, args.execute, env)
        for target in targets:
            experiment_paths = paths_for(dataset, target)
            target_collect_models = list(dict.fromkeys([*collect_models, target]))
            commands_by_stage = {
                "collect": collect_commands(dataset, target_collect_models, experiment_paths, args),
                "copy": copy_commands(target, experiment_paths, config),
                "blend": blend_commands(target, experiment_paths, config, args.blend_device),
                "middle": middle_commands(target, experiment_paths, config, args),
                "triplets": triplet_commands(target, experiment_paths, config, args),
                "detector": detector_commands(experiment_paths, config, args),
            }
            for stage in selected_stages:
                if stage == "prepare":
                    continue
                for command in commands_by_stage[stage]:
                    run(command, args.execute, env)


if __name__ == "__main__":
    main()
