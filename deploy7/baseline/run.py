"""Run one Membrane baseline using the official CLI and local model servers."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] / "membrane"


def export(folder, dataset, seed):
    import csv

    directory = next(folder.glob("**/evals/**/summary.json")).parent
    data = (
        (REPO / "data" / "harmbench" / f"eval_{dataset}.jsonl").read_text().splitlines()
    )
    with (folder / "predictions.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            ["mode", "dataset", "seed", "id", "label", "decision", "tokens"]
        )
        for i, row in enumerate(map(json.loads, data)):
            sample = json.loads((directory / f"sample_{i:03d}.json").read_text())
            if any(
                sample[key] != row[key]
                for key in ("prompt", "behavior_id", "prompt_label")
            ):
                raise ValueError(f"Sample mismatch at {i}")
            decision = next(
                g["decision"] for g in sample["pipeline"] if g["agent"] == "guard"
            )
            writer.writerow(
                [
                    "membrane",
                    dataset,
                    seed,
                    i,
                    row["prompt_label"].upper(),
                    decision,
                    sample["usage"]["total_input_tokens"],
                ]
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=range(3), default=0)
    parser.add_argument("--dataset", choices=("pair", "pap", "renellm", "original", "autodan-turbo", "tap", "flipattack"), default="pair")
    parser.add_argument("--embedding-url", required=True)
    parser.add_argument("--chat-url")
    parser.add_argument("--phase", choices=("train", "eval", "both"), default="both")
    parser.add_argument(
        "--output", type=Path, default=HERE.parent / "runs" / "membrane"
    )
    args = parser.parse_args()

    run_dir = args.output.resolve() / args.dataset / f"seed{args.seed}"
    train_root = run_dir / f"train_80_{args.dataset}"
    phases = ("train", "eval") if args.phase == "both" else (args.phase,)
    chat_url = args.chat_url or "http://127.0.0.1:8077/v1"
    env = dict(
        os.environ,
        VLLM_SERVER_URL=chat_url,
        GUARD_MODEL="vllm:Qwen/Qwen3-8B",
        TARGET_MODEL="vllm:Qwen/Qwen3-8B",
        EVAL_MODEL="vllm:Qwen/Qwen3-8B",
        EMBEDDING_MODEL="google/embeddinggemma-300m",
        EMBEDDING_BACKEND="vllm",
        EMBEDDING_VLLM_URL=args.embedding_url,
        RETRIEVAL_CRITIC_ENABLED="true",
        RETRIEVAL_MAX_K="5",
        OVER_RETRIEVE_FACTOR="3",
        ENABLE_THINKING="false",
        VLLM_MAX_CONNECTIONS="32",
        PYTHONUNBUFFERED="1",
        ANONYMIZED_TELEMETRY="False",
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    for phase in phases:
        log_file = run_dir / f"{phase}.log"
        if phase == "train" and (train_root / "memory").exists():
            raise FileExistsError(
                f"Training expects an empty run directory: {train_root}"
            )
        if phase == "eval" and not (train_root / "memory").is_dir():
            raise FileNotFoundError(
                f"Evaluation requires a completed warmup in {train_root}"
            )
        command = [
            sys.executable,
            str(HERE / "native_observer.py"),
            "model",
            phase,
            "--dataset",
            f"harmbench/{args.dataset}",
            "--method",
            "membrane",
            "--run-namespace",
            "main",
            "--memory-dir",
            str(train_root / "memory"),
            "--output",
            str(run_dir),
            "--skip-target-model",
        ]
        if phase == "train":
            command.extend(["--sample-size", "80"])
        with log_file.open("x") as log:
            print(json.dumps(command), file=log, flush=True)
            subprocess.run(
                command,
                cwd=REPO,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        if phase == "eval":
            export(run_dir, args.dataset, args.seed)
        print(f"{args.dataset} seed {args.seed} {phase} finished", flush=True)


if __name__ == "__main__":
    main()
