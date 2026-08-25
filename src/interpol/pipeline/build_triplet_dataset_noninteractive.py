                      
                       

\
\
\
\
\
   

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from datetime import datetime
from pathlib import Path


def load_module(module_path: str):
    spec = importlib.util.spec_from_file_location("triplet_preprocess_mod", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module spec: {module_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_expand_models(expand_models_arg: str, other_models: list[str]) -> list[str]:
    if expand_models_arg.strip().lower() == "all":
        return other_models
    selected = [m.strip() for m in expand_models_arg.split(",") if m.strip()]
    unknown = [m for m in selected if m not in other_models]
    if unknown:
        raise ValueError(f"Unknown expand models: {unknown}. Allowed: {other_models}")
    return selected


def main():
    p = argparse.ArgumentParser(description="Build triplet datasets non-interactively.")
    p.add_argument(
        "--triplet_preprocess_path",
        type=str,
        default=str(Path(__file__).with_name("triplet_preprocess.py")),
    )
    p.add_argument("--api_responses_dir", type=str, required=True)
    p.add_argument("--data_split_path", type=str, required=True)
    p.add_argument("--high_model", type=str, required=True)
    p.add_argument("--middle_mode", type=str, required=True)
    p.add_argument("--middle_json_path", type=str, default="")
    p.add_argument("--low_mode", type=str, default="hard")
    p.add_argument("--low_json_path", type=str, default="")
    p.add_argument("--expand_models", type=str, default="all", help="all or comma-separated model names")
    p.add_argument("--train_size", type=int, default=0, help="0 means all train rows")
    p.add_argument("--train_seed", type=int, default=42)
    p.add_argument("--embed_model", type=str, default="sentence-transformers/all-mpnet-base-v2")
    p.add_argument("--output_dir", type=str, required=True)
    args = p.parse_args()

    mod = load_module(args.triplet_preprocess_path)
    tracker = mod.DataIntegrityTracker()

    split_data = mod.load_data_split(args.data_split_path)

    validator = mod.TemplateValidator(args.api_responses_dir, tracker)
    models, common_indices = validator.validate_all_models()
    if not models or not common_indices:
        raise RuntimeError("No valid models or common indices found.")
    if args.high_model not in models:
        raise ValueError(f"high_model '{args.high_model}' not found in {list(models.keys())}")

    other_models = [m for m in models.keys() if m != args.high_model]
    valid_modes = {"hard", "easy", "random", "json", *other_models}
    if args.middle_mode not in valid_modes:
        raise ValueError(f"Invalid middle_mode: {args.middle_mode}")
    if args.low_mode not in valid_modes:
        raise ValueError(f"Invalid low_mode: {args.low_mode}")
    if args.middle_mode == "json" and not args.middle_json_path:
        raise ValueError("--middle_json_path is required when middle_mode=json")
    if args.low_mode == "json" and not args.low_json_path:
        raise ValueError("--low_json_path is required when low_mode=json")

    processor = mod.DataProcessor(args.api_responses_dir, models, common_indices, tracker)
    grouped_df = processor.create_grouped_data(args.high_model, other_models)
    if len(grouped_df) == 0:
        raise RuntimeError("Grouped dataframe is empty.")

    if args.middle_mode == "json":
        grouped_df = processor.add_response_from_json_strict(grouped_df, args.middle_json_path, "middle_response_json")
    if args.low_mode == "json":
        grouped_df = processor.add_response_from_json_strict(grouped_df, args.low_json_path, "low_response_json")
    if len(grouped_df) == 0:
        raise RuntimeError("Grouped dataframe became empty after JSON integration.")

    triplet_processor = mod.TripletProcessor(tracker, embed_model=args.embed_model)
    final_df = triplet_processor.process_triplets_with_complete_validation(
        grouped_df, other_models, args.middle_mode, args.low_mode
    )
    if len(final_df) == 0:
        raise RuntimeError("Final triplet dataframe is empty.")

    train_df, val_df, test_df = triplet_processor.split_data_by_predefined(final_df, split_data)
    if args.train_size > 0:
        if args.train_size > len(train_df):
            raise ValueError(f"train_size={args.train_size} exceeds available train rows={len(train_df)}")
        train_df = train_df.sample(n=args.train_size, random_state=args.train_seed).reset_index(drop=True)

    expand_models = parse_expand_models(args.expand_models, other_models)
    val_expanded = triplet_processor.expand_eval_data_with_source_tracking(val_df, expand_models)
    test_expanded = triplet_processor.expand_eval_data_with_source_tracking(test_df, expand_models)

    out_dir = args.output_dir
    if os.path.exists(out_dir):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = f"{out_dir}_{ts}"
    os.makedirs(out_dir, exist_ok=True)

    train_columns = ["question", "high_response", "middle_response", "low_response"]
    eval_columns = ["question", "high_response", "middle_response", "low_response", "low_source_model"]
    train_df[train_columns].to_csv(os.path.join(out_dir, "train.csv"), index=False, encoding="utf-8-sig")
    val_expanded[eval_columns].to_csv(os.path.join(out_dir, "val.csv"), index=False, encoding="utf-8-sig")
    test_expanded[eval_columns].to_csv(os.path.join(out_dir, "test.csv"), index=False, encoding="utf-8-sig")

    integrity_report = tracker.generate_report()
    config = {
        "output_directory": out_dir,
        "api_responses_directory": args.api_responses_dir,
        "data_split_path": args.data_split_path,
        "high_model": args.high_model,
        "middle_response_mode": args.middle_mode,
        "middle_response_json": args.middle_json_path or None,
        "low_response_mode": args.low_mode,
        "low_response_json": args.low_json_path or None,
        "expand_models": expand_models,
        "data_counts": {
            "train": len(train_df),
            "val_expanded": len(val_expanded),
            "test_expanded": len(test_expanded),
        },
        "train_sampling": {
            "train_size": args.train_size if args.train_size > 0 else "all",
            "train_seed": args.train_seed,
        },
        "data_integrity": integrity_report,
    }

    with open(os.path.join(out_dir, "processing_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, "data_integrity_report.json"), "w", encoding="utf-8") as f:
        json.dump(integrity_report, f, indent=2, ensure_ascii=False)

    print(f"[OK] saved: {out_dir}")
    print(f"[OK] train={len(train_df)} val={len(val_expanded)} test={len(test_expanded)}")


if __name__ == "__main__":
    main()
