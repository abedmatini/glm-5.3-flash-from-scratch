#!/usr/bin/env python3
"""Apples-to-apples CPU comparison of RPS and RPSLS on the 25.7M model."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True, cwd=ROOT)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def greedy_examples(checkpoint: Path, tasks: list[dict], *, device: str, max_new_tokens: int, seed: int) -> list[dict]:
    sys.path.insert(0, str(ROOT))
    import torch
    from glm53_flash import ByteTokenizer
    from glm53_flash.evaluator import evaluate_game_completion
    from glm53_flash.games import frozen_game_tasks
    from glm53_flash.runtime import generate_group, load_checkpoint

    device_t = torch.device(device)
    tokenizer = ByteTokenizer()
    model = load_checkpoint(checkpoint, device_t)
    rows = []
    lookup = {(task.prompt, task.task_id): task for domain in ("rps", "rpsls") for split in ("seen", "confirm") for task in frozen_game_tasks(domain, split, per_family=6)}
    for index, item in enumerate(tasks):
        task = lookup[(item["prompt"], item["task_id"])]
        generated = generate_group(
            model, tokenizer, task, group_size=1, max_new_tokens=max_new_tokens,
            temperature=1.0, sample=False, seed=seed + index,
        )[0]
        evaluation = evaluate_game_completion(task, generated["completion"]).to_dict()
        rows.append({
            "task_id": task.task_id,
            "family": task.family,
            "prompt": task.prompt,
            "ground_truth": task.expected_answers[0],
            "completion": generated["completion"],
            "passed": evaluation["passed"],
        })
    return rows


def summarize_eval(payload: dict) -> dict:
    by_family = payload["by_family"]
    single = {"solved": 0, "tasks": 0}
    multi = {"solved": 0, "tasks": 0}
    for family, row in by_family.items():
        target = multi if family == "match" else single
        target["solved"] += row["solved"]
        target["tasks"] += row["tasks"]
    return {
        "pass_at_1": payload["summary"]["pass_at_1"],
        "tasks_solved": payload["summary"]["tasks_solved"],
        "tasks_total": payload["summary"]["tasks_total"],
        "single_round": single,
        "three_round": multi,
        "by_family": by_family,
    }


def rl_stats(receipt: dict) -> dict:
    groups = receipt["groups_detail"]
    rewards = [reward for row in groups for reward in row["rewards"]]
    return {
        "groups": receipt["groups"],
        "group_size": receipt["group_size"],
        "rollouts": receipt["groups"] * receipt["group_size"],
        "effective_updates": sum(1 for row in groups if row["updated"]),
        "mean_reward": sum(rewards) / len(rewards) if rewards else 0.0,
        "exact_rollouts": sum(row["exact_rollouts"] for row in groups),
        "elapsed_seconds": receipt["elapsed_seconds"],
    }


def showcase_tasks(domain: str) -> list[dict]:
    sys.path.insert(0, str(ROOT))
    from glm53_flash.games import frozen_game_tasks

    confirm = frozen_game_tasks(domain, "confirm", per_family=4)
    picked = []
    for family in ("matchup", "counter", "match"):
        family_tasks = [task for task in confirm if task.family == family]
        picked.extend(family_tasks[:2])
    return [{"task_id": task.task_id, "prompt": task.prompt, "family": task.family} for task in picked]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "experiments" / "rps-rpsls-cpu")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--rl-groups", type=int, default=24)
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    comparison = {"seed": args.seed, "steps": args.steps, "batch_size": args.batch_size, "domains": {}}

    for domain in ("rps", "rpsls"):
        domain_dir = args.output / domain
        domain_dir.mkdir(parents=True, exist_ok=True)
        pretrain_dir = domain_dir / "pretrain"
        rl_dir = domain_dir / "rl"
        if not args.skip_train:
            if not pretrain_dir.exists():
                run([
                    PYTHON, "scripts/train_pretrain.py",
                    "--output", str(pretrain_dir),
                    "--steps", str(args.steps),
                    "--checkpoints", str(args.steps),
                    "--batch-size", str(args.batch_size),
                    "--sequence-length", "128",
                    "--learning-rate", "3e-4",
                    "--seed", str(args.seed),
                    "--device", args.device,
                    "--domain", domain,
                ])
            if not rl_dir.exists():
                run([
                    PYTHON, "scripts/train_rl.py",
                    "--initial-checkpoint", str(pretrain_dir / f"checkpoint-{args.steps:04d}"),
                    "--output", str(rl_dir),
                    "--groups", str(args.rl_groups),
                    "--checkpoints", str(args.rl_groups),
                    "--group-size", "8",
                    "--tasks-per-family", "4",
                    "--temperature", "0.35",
                    "--learning-rate", "5e-5",
                    "--train-scope", "last-block-head",
                    "--reward-mode", "shaped",
                    "--max-new-tokens", "24",
                    "--seed", str(args.seed),
                    "--device", args.device,
                    "--domain", domain,
                ])

        evals = {}
        for stage, checkpoint in (
            ("zero", pretrain_dir / "checkpoint-0000"),
            ("pretrain", pretrain_dir / f"checkpoint-{args.steps:04d}"),
            ("rl", rl_dir / f"checkpoint-{args.rl_groups:04d}"),
        ):
            for split in ("seen", "confirm"):
                out = domain_dir / f"eval-{stage}-{split}.json"
                if out.exists():
                    out.unlink()
                run([
                    PYTHON, "scripts/evaluate.py",
                    "--checkpoint", str(checkpoint),
                    "--split", split,
                    "--per-family", "6",
                    "--max-new-tokens", "24",
                    "--seed", "2026",
                    "--device", args.device,
                    "--domain", domain,
                    "--output", str(out),
                ])
                evals[f"{stage}_{split}"] = summarize_eval(load_json(out))

        showcase = showcase_tasks(domain)
        examples = {
            "zero": greedy_examples(pretrain_dir / "checkpoint-0000", showcase, device=args.device, max_new_tokens=24, seed=7),
            "pretrain": greedy_examples(pretrain_dir / f"checkpoint-{args.steps:04d}", showcase, device=args.device, max_new_tokens=24, seed=7),
            "rl": greedy_examples(rl_dir / f"checkpoint-{args.rl_groups:04d}", showcase, device=args.device, max_new_tokens=24, seed=7),
        }
        pretrain_receipt = load_json(pretrain_dir / "training-receipt.json")
        rl_receipt = load_json(rl_dir / "training-receipt.json")
        curve = pretrain_receipt["training_curve"]
        comparison["domains"][domain] = {
            "pretrain": {
                "tokens_seen": pretrain_receipt["tokens_seen"],
                "elapsed_seconds": pretrain_receipt["elapsed_seconds"],
                "initial_loss": curve[0]["loss"],
                "final_loss": curve[-1]["loss"],
                "parameter_counts": pretrain_receipt["parameter_counts"],
            },
            "rl": rl_stats(rl_receipt),
            "evals": evals,
            "examples": examples,
        }

    comparison["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    out = args.output / "comparison.json"
    out.write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "complete", "output": str(out), "elapsed_seconds": comparison["elapsed_seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
