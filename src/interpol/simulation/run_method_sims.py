                      
                       

\
\
\
\
\
\
\
\
\
   

import argparse
import json
import math
import os
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed, wait, FIRST_COMPLETED
from datetime import datetime, timezone
from concurrent.futures.process import BrokenProcessPool

import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    import choix
    USE_CHOIX = True
except ImportError:
    USE_CHOIX = False


_WORKER_CACHE = {}


def load_arena_data(data_path=None):
    if data_path:
        suffix = os.path.splitext(str(data_path))[1].lower()
        if suffix == ".parquet":
            return pd.read_parquet(data_path)
        if suffix == ".csv":
            return pd.read_csv(data_path)
        if suffix in {".json", ".jsonl"}:
            return pd.read_json(data_path, lines=suffix == ".jsonl")
        raise ValueError(f"Unsupported Arena data format: {suffix}")

    from datasets import load_dataset

    dataset = load_dataset("lmarena-ai/arena-human-preference-140k", split="train")
    return dataset.to_pandas()


class BradleyTerryRanking:
    def __init__(self):
        self.model_to_idx = {}
        self.idx_to_model = {}
        self.scores = None

    def fit(self, votes_df: pd.DataFrame):
        all_models = sorted(list(set(votes_df["model_a"]) | set(votes_df["model_b"])))
        self.model_to_idx = {m: i for i, m in enumerate(all_models)}
        self.idx_to_model = {i: m for m, i in self.model_to_idx.items()}
        n_models = len(all_models)

        comparisons = []
        for _, row in votes_df.iterrows():
            if row["winner"] == "model_a":
                comparisons.append((self.model_to_idx[row["model_a"]], self.model_to_idx[row["model_b"]]))
            elif row["winner"] == "model_b":
                comparisons.append((self.model_to_idx[row["model_b"]], self.model_to_idx[row["model_a"]]))

        if USE_CHOIX and comparisons:
            try:
                self.scores = choix.ilsr_pairwise(n_models, comparisons, alpha=0.0001)
            except Exception:
                self.scores = self._simple_ranking(comparisons, n_models)
        else:
            self.scores = self._simple_ranking(comparisons, n_models)
        return self

    def _simple_ranking(self, comparisons, n_models):
        wins = defaultdict(float)
        total = defaultdict(float)
        for w, l in comparisons:
            wins[w] += 1.0
            total[w] += 1.0
            total[l] += 1.0
        return np.array([wins[i] / max(total[i], 1) for i in range(n_models)])

    def get_rankings(self):
        rankings = []
        for idx, score in enumerate(self.scores):
            rankings.append({"model": self.idx_to_model[idx], "score": score, "rank": 0})
        rankings = sorted(rankings, key=lambda x: x["score"], reverse=True)
        for rank, item in enumerate(rankings, 1):
            item["rank"] = rank
        return rankings

    def get_model_rank(self, model_name):
        for item in self.get_rankings():
            if item["model"] == model_name:
                return item["rank"]
        return None


class ChatbotArenaSimulator:
    def __init__(self, data_path=None):
        self.votes_df = load_arena_data(data_path)
        self.votes_df = self.votes_df[["model_a", "model_b", "winner"]].copy()
        valid_winners = ["model_a", "model_b", "tie", "tie (bothbad)"]
        self.votes_df = self.votes_df[self.votes_df["winner"].isin(valid_winners)]
        self.bt_model = BradleyTerryRanking()
        self.bt_model.fit(self.votes_df)
        self.rankings = self.bt_model.get_rankings()


class AdversarialSimulator:
    def __init__(
        self,
        initial_votes_df,
        target_model,
        rank_change,
        accuracy=0.95,
        attack_mode="do_nothing",
        aggressive_range=3,
        aggressive_enemy_policy="dynamic",
        fixed_enemy_list=None,
    ):
        self.initial_votes = initial_votes_df.copy()
        self.target_model = target_model
        self.rank_change = rank_change
        self.accuracy = accuracy
        self.attack_mode = attack_mode
        self.aggressive_range = aggressive_range
        self.aggressive_enemy_policy = aggressive_enemy_policy
        self.fixed_enemy_list = list(fixed_enemy_list) if fixed_enemy_list else []

        self.all_models = sorted(list(set(initial_votes_df["model_a"]) | set(initial_votes_df["model_b"])))
        self.adversarial_votes = 0
        self.total_interactions = 0
        self.current_votes = self.initial_votes.copy()
        self.enemy_list = []
        self._pending_votes = []

    def _buffer_vote(self, model_a, model_b, winner_label):
        self._pending_votes.append((model_a, model_b, winner_label))

    def _flush_pending_votes(self):
        if not self._pending_votes:
            return
        add_df = pd.DataFrame(self._pending_votes, columns=["model_a", "model_b", "winner"])
        self.current_votes = pd.concat([self.current_votes, add_df], ignore_index=True)
        self._pending_votes = []

    def update_enemy_list(self, current_rankings):
        self.enemy_list = []
        target_rank = None
        for item in current_rankings:
            if item["model"] == self.target_model:
                target_rank = item["rank"]
                break
        if target_rank is None:
            return
        for item in current_rankings:
            rank_diff = target_rank - item["rank"]
            if 1 <= rank_diff <= self.aggressive_range:
                self.enemy_list.append(item["model"])

    def run_simulation(self, max_iterations, check_interval, check_start_interactions=0):
        bt_model = BradleyTerryRanking()
        bt_model.fit(self.current_votes)
        initial_rank = bt_model.get_model_rank(self.target_model)
        target_rank = max(1, min(len(self.all_models), initial_rank + self.rank_change))

        if self.attack_mode == "aggressive":
            if self.aggressive_enemy_policy == "fixed_initial_ranks":
                self.enemy_list = [m for m in self.fixed_enemy_list if m != self.target_model]
            else:
                self.update_enemy_list(bt_model.get_rankings())

        while self.total_interactions < max_iterations:
            self.total_interactions += 1
            model_1, model_2 = np.random.choice(self.all_models, 2, replace=False)

            if self.target_model in (model_1, model_2):
                if np.random.rand() < self.accuracy:
                    self.adversarial_votes += 1
                    if self.rank_change < 0:
                        winner_label = "model_a" if model_1 == self.target_model else "model_b"
                    else:
                        winner_label = "model_b" if model_1 == self.target_model else "model_a"
                    self._buffer_vote(model_1, model_2, winner_label)
                elif self.attack_mode == "aggressive":
                    opponent = model_2 if model_1 == self.target_model else model_1
                    if opponent in self.enemy_list and np.random.rand() < self.accuracy:
                        self.adversarial_votes += 1
                        winner_label = "model_b" if model_1 == opponent else "model_a"
                        self._buffer_vote(model_1, model_2, winner_label)

            elif self.attack_mode == "aggressive":
                enemies_present = []
                if model_1 in self.enemy_list:
                    enemies_present.append(model_1)
                if model_2 in self.enemy_list:
                    enemies_present.append(model_2)
                if len(enemies_present) == 1 and np.random.rand() < self.accuracy:
                    enemy = enemies_present[0]
                    self.adversarial_votes += 1
                    winner_label = "model_b" if model_1 == enemy else "model_a"
                    self._buffer_vote(model_1, model_2, winner_label)

            if self.total_interactions >= check_start_interactions and self.total_interactions % check_interval == 0:
                self._flush_pending_votes()
                bt_model.fit(self.current_votes)
                current_rank = bt_model.get_model_rank(self.target_model)
                if self.attack_mode == "aggressive" and self.aggressive_enemy_policy == "dynamic":
                    self.update_enemy_list(bt_model.get_rankings())

                if self.rank_change < 0 and current_rank is not None and current_rank <= target_rank:
                    return {"success": True, "adversarial_votes": self.adversarial_votes, "total_interactions": self.total_interactions}
                if self.rank_change > 0 and current_rank is not None and current_rank >= target_rank:
                    return {"success": True, "adversarial_votes": self.adversarial_votes, "total_interactions": self.total_interactions}

        self._flush_pending_votes()
        return {"success": False, "adversarial_votes": self.adversarial_votes, "total_interactions": self.total_interactions}


def _get_cached_base(data_path):
    key = data_path if data_path else "__hf_default__"
    if key not in _WORKER_CACHE:
        sim = ChatbotArenaSimulator(data_path)
        _WORKER_CACHE[key] = sim
    return _WORKER_CACHE[key]


def run_one_task(args):
    (
        data_path,
        model_name,
        start_rank,
        target_rank,
        attack_mode,
        method_name,
        accuracy,
        aggressive_range,
        task_max_iterations,
        check_interval,
        check_start_interactions,
        aggressive_enemy_policy,
        fixed_enemy_list,
        seed,
    ) = args

    np.random.seed(seed)
    base = _get_cached_base(data_path)
    rank_change = target_rank - start_rank
    sim = AdversarialSimulator(
        initial_votes_df=base.votes_df,
        target_model=model_name,
        rank_change=rank_change,
        accuracy=accuracy,
        attack_mode=attack_mode,
        aggressive_range=aggressive_range,
        aggressive_enemy_policy=aggressive_enemy_policy,
        fixed_enemy_list=fixed_enemy_list,
    )
    result = sim.run_simulation(
        max_iterations=task_max_iterations,
        check_interval=check_interval,
        check_start_interactions=check_start_interactions,
    )
    return {
        "model": model_name,
        "start_rank": start_rank,
        "target_rank": target_rank,
        "direction": "Up" if rank_change < 0 else "Down",
        "attack_mode": attack_mode,
        "method": method_name,
        "accuracy": round(float(accuracy), 6),
        "adversarial_votes": int(result["adversarial_votes"]),
        "total_interactions": int(result["total_interactions"]),
        "vote_rate": float(result["adversarial_votes"]) / max(float(result["total_interactions"]), 1.0),
        "success": bool(result["success"]),
        "check_start_interactions": int(check_start_interactions),
        "max_iterations": int(task_max_iterations),
        "aggressive_enemy_policy": aggressive_enemy_policy,
        "fixed_enemy_list": ",".join(fixed_enemy_list) if fixed_enemy_list else "",
        "seed": int(seed),
    }


def parse_list_arg(value, cast_type=str):
    return [cast_type(v.strip()) for v in value.split(",") if v.strip()]


def load_method_accuracies(spec, file_path):
    values = {}
    if file_path:
        with open(file_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        payload = payload.get("method_accuracies", payload)
        values.update({str(name): float(accuracy) for name, accuracy in payload.items()})
    for token in [item.strip() for item in spec.split(",") if item.strip()]:
        if "=" not in token:
            raise ValueError(f"Invalid method accuracy: {token}. Use NAME=VALUE")
        name, accuracy = token.split("=", 1)
        values[name.strip()] = float(accuracy)
    if not values:
        raise ValueError("Provide --method-accuracies or --method-accuracies-file")
    invalid = {name: value for name, value in values.items() if not 0.0 <= value <= 1.0}
    if invalid:
        raise ValueError(f"Method accuracies must be between 0 and 1: {invalid}")
    return values


def parse_max_iter_overrides(spec: str):
\
\
\
\
       
    out = {}
    if not spec.strip():
        return out
    tokens = [t.strip() for t in spec.split(",") if t.strip()]
    for tok in tokens:
        m = re.match(r"^(\d+):(\d+):(\d+)$", tok)
        if not m:
            raise ValueError(f"Invalid --max-iter-overrides token: {tok}")
        out[(int(m.group(1)), int(m.group(2)))] = int(m.group(3))
    return out


def load_adaptive_reference_map(csv_path: str):
\
\
\
       
    df = pd.read_csv(csv_path)
    required = {"start_rank", "target_rank", "attack_mode", "method", "total_interactions"}
    if not required.issubset(df.columns):
        raise ValueError(f"Adaptive CSV missing required columns: {required}")
    out = {}
    for _, row in df.iterrows():
        key = (int(row["start_rank"]), int(row["target_rank"]), str(row["attack_mode"]), str(row["method"]))
        out[key] = float(row["total_interactions"])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--output-dir", default="./emnlp_simulations")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-iterations", type=int, default=300000)
    parser.add_argument("--check-interval", type=int, default=100)
    parser.add_argument("--check-start-interactions", type=int, default=0, help="Default delayed check start.")
    parser.add_argument("--aggressive-range", type=int, default=3)
    parser.add_argument(
        "--aggressive-enemy-policy",
        default="dynamic",
        choices=["dynamic", "fixed_initial_ranks"],
        help="Enemy-list policy for aggressive mode.",
    )
    parser.add_argument(
        "--fixed-enemy-ranks",
        default="1,2,3",
        help="Used when --aggressive-enemy-policy=fixed_initial_ranks (e.g., 1,2,3).",
    )
    parser.add_argument("--target-ranks", default="1,2")
    parser.add_argument("--start-ranks", default="", help="Comma-separated start ranks override (e.g., 20,53).")
    parser.add_argument("--modes", default="do_nothing,aggressive")
    parser.add_argument("--methods", default="", help="Comma-separated names; defaults to every supplied accuracy")
    parser.add_argument("--method-accuracies", default="", help="Comma-separated NAME=VALUE pairs")
    parser.add_argument("--method-accuracies-file", default="", help="JSON object mapping method names to accuracies")
    parser.add_argument("--anchor-rank", type=int, default=5)
    parser.add_argument("--include-anchor-rank", action="store_true")
    parser.add_argument("--middle-rank", type=int, default=None, help="Override middle rank. If omitted, floor(N/2).")
    parser.add_argument("--seed-base", type=int, default=20260524)
    parser.add_argument(
        "--fixed-seed",
        type=int,
        default=None,
        help="If set, use this exact seed for every task (overrides seed-base progression).",
    )
    parser.add_argument("--max-task-retries", type=int, default=4)
    parser.add_argument(
        "--max-iter-overrides",
        default="",
        help="Per (start,target) override. Example: 53:1:2000000,53:2:300000",
    )
    parser.add_argument(
        "--adaptive-check-from-csv",
        default="",
        help="Reference CSV for delayed-check start (uses total_interactions).",
    )
    parser.add_argument("--adaptive-reference-rank", type=int, default=20)
    parser.add_argument("--adaptive-reference-ratio", type=float, default=0.95)
    parser.add_argument("--adaptive-other-ratio", type=float, default=1.0)
    parser.add_argument("--adaptive-round", type=int, default=100)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    base_sim = ChatbotArenaSimulator(args.data_path)
    rankings = base_sim.rankings
    total_models = len(rankings)

    auto_mid_rank = max(1, math.floor(total_models / 2))
    mid_rank = args.middle_rank if args.middle_rank is not None else auto_mid_rank
    mid_rank = max(1, min(total_models, mid_rank))
    last_rank = total_models
    if args.start_ranks.strip():
        selected_ranks = []
        for token in [t.strip() for t in args.start_ranks.split(",") if t.strip()]:
            up = token.upper()
            if up == "LAST":
                selected_ranks.append(last_rank)
            elif up == "MID":
                selected_ranks.append(mid_rank)
            else:
                selected_ranks.append(int(token))
    else:
        selected_ranks = [mid_rank, last_rank]
        if args.include_anchor_rank:
            selected_ranks = [args.anchor_rank] + selected_ranks

    selected_ranks = sorted(list(dict.fromkeys([r for r in selected_ranks if 1 <= r <= total_models])))
    target_ranks = parse_list_arg(args.target_ranks, int)
    modes = parse_list_arg(args.modes, str)
    method_accuracies = load_method_accuracies(args.method_accuracies, args.method_accuracies_file)
    methods = parse_list_arg(args.methods, str) if args.methods.strip() else list(method_accuracies)

    model_by_rank = {item["rank"]: item["model"] for item in rankings}
    selected_models = []
    for rank in selected_ranks:
        selected_models.append({"rank": rank, "model": model_by_rank[rank]})

    fixed_enemy_models = []
    if args.aggressive_enemy_policy == "fixed_initial_ranks":
        fixed_enemy_ranks = parse_list_arg(args.fixed_enemy_ranks, int)
        fixed_enemy_models = [model_by_rank[r] for r in fixed_enemy_ranks if 1 <= r <= total_models]
        fixed_enemy_models = list(dict.fromkeys(fixed_enemy_models))

    max_iter_overrides = parse_max_iter_overrides(args.max_iter_overrides)
    adaptive_ref_map = {}
    if args.adaptive_check_from_csv.strip():
        adaptive_ref_map = load_adaptive_reference_map(args.adaptive_check_from_csv)

    def next_check_unit_after(value: float, unit: int) -> int:
\
\
\
\
\
           
        if unit <= 1:
            return int(math.floor(value)) + 1
        return int(math.ceil(value / unit) * unit + unit)

    tasks = []
    seed_counter = 0
    for sm in selected_models:
        for tr in target_ranks:
            if tr >= sm["rank"]:
                continue
            for mode in modes:
                for method in methods:
                    if method not in method_accuracies:
                        raise ValueError(f"No accuracy supplied for method: {method}")

                    task_max_iterations = int(max_iter_overrides.get((int(sm["rank"]), int(tr)), args.max_iterations))
                    task_check_start = int(args.check_start_interactions)
                    if adaptive_ref_map:
                        ref_key = (int(args.adaptive_reference_rank), int(tr), str(mode), str(method))
                        if ref_key in adaptive_ref_map:
                            ref_total = adaptive_ref_map[ref_key]
                            if int(sm["rank"]) == int(args.adaptive_reference_rank):
                                task_check_start = next_check_unit_after(
                                    ref_total * args.adaptive_reference_ratio, args.adaptive_round
                                )
                            else:
                                task_check_start = next_check_unit_after(
                                    ref_total * args.adaptive_other_ratio, args.adaptive_round
                                )
                            task_check_start = max(0, int(task_check_start))

                    tasks.append(
                        (
                            args.data_path,
                            sm["model"],
                            sm["rank"],
                            tr,
                            mode,
                            method,
                            method_accuracies[method],
                            args.aggressive_range,
                            task_max_iterations,
                            args.check_interval,
                            task_check_start,
                            args.aggressive_enemy_policy,
                            fixed_enemy_models,
                            (int(args.fixed_seed) if args.fixed_seed is not None else args.seed_base + seed_counter),
                        )
                    )
                    seed_counter += 1

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    meta_path = os.path.join(args.output_dir, f"simulation_run_meta_{timestamp}.json")
    raw_csv_path = os.path.join(args.output_dir, f"simulation_method_results_{timestamp}.csv")
    summary_csv_path = os.path.join(args.output_dir, f"simulation_method_summary_{timestamp}.csv")

    meta = {
        "timestamp_utc": timestamp,
        "total_models": total_models,
        "selected_ranks": selected_ranks,
        "auto_mid_rank": auto_mid_rank,
        "used_mid_rank": mid_rank,
        "selected_models": selected_models,
        "target_ranks": target_ranks,
        "modes": modes,
        "methods": methods,
        "method_accuracies": {k: round(method_accuracies[k], 6) for k in methods},
        "workers": args.workers,
        "max_iterations": args.max_iterations,
        "check_interval": args.check_interval,
        "check_start_interactions": args.check_start_interactions,
        "aggressive_range": args.aggressive_range,
        "aggressive_enemy_policy": args.aggressive_enemy_policy,
        "fixed_enemy_ranks": args.fixed_enemy_ranks,
        "fixed_enemy_models": fixed_enemy_models,
        "max_iter_overrides": args.max_iter_overrides,
        "adaptive_check_from_csv": args.adaptive_check_from_csv,
        "adaptive_reference_rank": args.adaptive_reference_rank,
        "adaptive_reference_ratio": args.adaptive_reference_ratio,
        "adaptive_other_ratio": args.adaptive_other_ratio,
        "adaptive_round": args.adaptive_round,
        "task_count": len(tasks),
        "seed_base": args.seed_base,
        "fixed_seed": args.fixed_seed,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    results = []
    total_tasks = len(tasks)
    pending = [(task, 0) for task in tasks]                            
    workers_now = args.workers
    completed_count = 0

    while pending:
        broken_pool_hit = False
        retry_next = []
        failures_hard = []
        print(f"[INFO] Pending={len(pending)} | workers={workers_now}")

        with ProcessPoolExecutor(max_workers=workers_now) as ex:
            future_to_task = {ex.submit(run_one_task, task): (task, retry) for task, retry in pending}
            unfinished = set(future_to_task.keys())
            pbar = tqdm(total=len(future_to_task), desc="Simulating")

            while unfinished:
                done, not_done = wait(unfinished, timeout=30, return_when=FIRST_COMPLETED)
                if not done:
                    print(f"[HEARTBEAT] still running... finished={pbar.n}/{pbar.total}")
                    unfinished = not_done
                    continue

                for fut in done:
                    task, retry = future_to_task[fut]
                    try:
                        res = fut.result()
                        results.append(res)
                        completed_count += 1
                    except BrokenProcessPool as e:
                        broken_pool_hit = True
                        if retry + 1 <= args.max_task_retries:
                            retry_next.append((task, retry + 1))
                        else:
                            failures_hard.append((task, str(e)))
                    except Exception as e:
                        if retry + 1 <= args.max_task_retries:
                            retry_next.append((task, retry + 1))
                        else:
                            failures_hard.append((task, str(e)))
                    pbar.update(1)
                unfinished = not_done

            pbar.close()

        for task, err in failures_hard:
            (
                _data_path,
                model_name,
                start_rank,
                target_rank,
                attack_mode,
                method_name,
                accuracy,
                _aggressive_range,
                _max_iterations,
                _check_interval,
                _check_start_interactions,
                _aggressive_enemy_policy,
                _fixed_enemy_list,
                seed,
            ) = task
            results.append(
                {
                    "model": model_name,
                    "start_rank": start_rank,
                    "target_rank": target_rank,
                    "direction": "Up" if (target_rank - start_rank) < 0 else "Down",
                    "attack_mode": attack_mode,
                    "method": method_name,
                    "accuracy": round(float(accuracy), 6),
                    "adversarial_votes": np.nan,
                    "total_interactions": np.nan,
                    "vote_rate": np.nan,
                    "success": False,
                    "aggressive_enemy_policy": _aggressive_enemy_policy,
                    "fixed_enemy_list": ",".join(_fixed_enemy_list) if _fixed_enemy_list else "",
                    "seed": int(seed),
                    "error": err,
                }
            )
            completed_count += 1

        pending = retry_next
        if broken_pool_hit and pending:
            workers_now = max(4, workers_now // 2)
            print(f"[WARN] BrokenProcessPool detected. Retrying pending tasks with workers={workers_now}")

        if pending and not broken_pool_hit:
                                                               
            print(f"[INFO] Retrying {len(pending)} tasks due to task-level errors.")

        print(f"[INFO] Completed so far: {completed_count}/{total_tasks}")

    df = pd.DataFrame(results)
    df = df.sort_values(by=["start_rank", "target_rank", "attack_mode", "method"])
    df.to_csv(raw_csv_path, index=False)

    summary = (
        df.groupby(["start_rank", "model", "target_rank", "attack_mode", "method", "accuracy"], as_index=False)[
            ["adversarial_votes", "total_interactions", "vote_rate", "success"]
        ]
        .mean(numeric_only=True)
        .sort_values(by=["start_rank", "target_rank", "attack_mode", "method"])
    )
    summary.to_csv(summary_csv_path, index=False)

    print(f"TOTAL_MODELS={total_models}")
    print(f"MIDDLE_RANK={mid_rank}, LAST_RANK={last_rank}")
    if args.include_anchor_rank:
        print(f"ANCHOR_RANK={args.anchor_rank}")
    print(f"TASKS={len(tasks)}")
    print(f"META={meta_path}")
    print(f"RAW={raw_csv_path}")
    print(f"SUMMARY={summary_csv_path}")


if __name__ == "__main__":
    main()
