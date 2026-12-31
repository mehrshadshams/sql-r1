import json
import logging
import os
import subprocess
import time
import argparse
from pathlib import Path

import wandb

from sql_r1.scorer import Scorer

DEFAULT_TRAIN_FILE = "dataset/spider_data/train_spider.json"
DEFAULT_DEV_FILE = "dataset/spider_data/dev.json"
DEFAULT_VAL_FILE = "data/val.json"
DEFAULT_SOLVED_FILE = "data/train_solved_ids.json"


class _ColorFormatter(logging.Formatter):
    _colors = {
        logging.DEBUG: "\x1b[36m",
        logging.INFO: "\x1b[32m",
        logging.WARNING: "\x1b[33m",
        logging.ERROR: "\x1b[31m",
        logging.CRITICAL: "\x1b[31m",
    }

    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        color = self._colors.get(record.levelno)
        return f"{color}{message}\x1b[0m" if color else message


def _git_state() -> tuple[str | None, bool | None]:
    """The current commit and whether the working tree has uncommitted changes."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return commit, bool(status)


def main() -> None:
    parser = argparse.ArgumentParser(description="SQL-R1 Scorer")
    parser.add_argument(
        "--train-file", type=str, default=DEFAULT_TRAIN_FILE, help="Path to the training file"
    )
    parser.add_argument(
        "--val-file", type=str, default=DEFAULT_VAL_FILE, help="Path to the validation file"
    )
    parser.add_argument(
        "--dev-file", type=str, default=DEFAULT_DEV_FILE, help="Full dev file, used by --check-gold"
    )
    parser.add_argument(
        "--sample-size", type=int, default=None, help="Sample size for scoring"
    )
    parser.add_argument(
        "--train-size", type=int, default=512, help="Number of training questions (with a working gold query)"
    )
    parser.add_argument(
        "--solved-file", type=str, default=DEFAULT_SOLVED_FILE,
        help="IDs of training questions the base model solves in every sample; training drops them",
    )
    parser.add_argument(
        "--resume", type=str, default=None, help="Checkpoint directory to resume training from"
    )
    parser.add_argument(
        "--reward-config", type=str, default="config/default_reward.json", help="Path to the reward configuration file"
    )
    parser.add_argument(
        "--wandb-project", type=str, default=None, help="WandB project name for logging"
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Log every query and entry (DEBUG)"
    )
    parser.add_argument(
        "--database", type=str, default="database", help="Path to the database file"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--train", action="store_true", help="Enable training mode for the model"
    )
    mode.add_argument(
        "--check-gold", action="store_true",
        help="Score every gold query against itself (train and dev) and list those that do not score 1.0",
    )
    mode.add_argument(
        "--filter-train", action="store_true",
        help="Find training questions the base model solves in every sample and save their IDs",
    )
    commands = parser.add_subparsers(dest="command")
    train_parser = commands.add_parser(
        "train", help="Train the model",
        epilog="Pass training flags before the subcommand, e.g. sql-r1 --train-size 512 train grpo.",
    )
    train_parser.add_argument(
        "method", type=str.lower, choices=("sft", "grpo"),
        help="Training method (sft is not implemented yet)",
    )
    train_parser.add_argument(
        "--epochs", type=int, default=1, help="Number of training epochs"
    )
    args = parser.parse_args()

    if args.command == "train":
        if args.train or args.check_gold or args.filter_train:
            parser.error("train cannot be combined with --train, --check-gold, or --filter-train")
        args.train = True

    handler = logging.StreamHandler()
    if handler.stream.isatty() and not os.environ.get("NO_COLOR"):
        handler.setFormatter(_ColorFormatter(logging.BASIC_FORMAT))
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, handlers=[handler])

    LOGGER = logging.getLogger(__name__)

    config = {
        "train_batch_size": 4,
        "eval_batch_size": 16,
        "lr": 3e-5,
        "train_method": getattr(args, "method", None),
        "database": args.database,
    }

    commit, dirty = _git_state()
    if dirty:
        LOGGER.warning("Uncommitted changes in the working tree; commit before a run so it matches a commit")

    if args.wandb_project:
        wandb.init(project=args.wandb_project, config={**config, "train_size": args.train_size,
                                                       "git_commit": commit, "git_dirty": dirty},
                   save_code=True)
        wandb.run.log_code("src")

    scorer = Scorer(reward_config=args.reward_config, wandb_project=args.wandb_project, train=args.train, **config)

    if args.wandb_project:
        wandb.config.update(scorer.run_config(), allow_val_change=True)

    start_time = time.perf_counter()

    if args.check_gold:
        scorer.check_gold([args.train_file, args.dev_file])
        return

    if args.filter_train:
        questions = scorer.first_valid_gold(scorer.load_file(args.train_file), args.train_size)
        solved = scorer.find_solved(questions)
        Path(args.solved_file).parent.mkdir(parents=True, exist_ok=True)
        with open(args.solved_file, "w") as f:
            json.dump({"config": scorer.run_config(), "train_file": args.train_file,
                       "train_size": args.train_size, "ids": solved}, f)
        LOGGER.info(f"{len(solved)}/{len(questions)} questions are solved in every sample; saved to {args.solved_file}")
        return

    if args.train:
        scorer.train(
            train_file=args.train_file,
            val_file=args.val_file,
            sample_size=args.sample_size,
            train_size=args.train_size,
            solved_file=args.solved_file,
            resume=args.resume,
            epochs=args.epochs,
        )
        LOGGER.info(f"Training completed in {time.perf_counter() - start_time:.1f} seconds")
        return

    scorer.evaluate(val_file=args.val_file, sample_size=args.sample_size, sampled=True, resume=args.resume)

    LOGGER.info(
        f"Scoring completed in {time.perf_counter() - start_time:.4f} seconds. "
        f"Total questions: {scorer.total}, pass@1: {scorer.pass1:.4f}, pass@8: {getattr(scorer, 'pass8', 'N/A')}"
    )
