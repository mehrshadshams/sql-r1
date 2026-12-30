import logging
import os
import time
import argparse

import wandb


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


def main() -> None:
    parser = argparse.ArgumentParser(description="SQL-R1 Scorer")
    parser.add_argument(
        "--file", type=str, default="dev.json", help="Path to the input file"
    )
    parser.add_argument(
        "--sample-size", type=int, default=None, help="Sample size for scoring"
    )
    parser.add_argument(
        "--reward-config", type=str, default="config/default_reward.json", help="Path to the reward configuration file"
    )
    parser.add_argument(
        "--wandb-project", type=str, default=None, help="WandB project name for logging"
    )
    args = parser.parse_args()

    handler = logging.StreamHandler()
    if handler.stream.isatty() and not os.environ.get("NO_COLOR"):
        handler.setFormatter(_ColorFormatter(logging.BASIC_FORMAT))
    logging.basicConfig(level=logging.INFO, handlers=[handler])
    LOGGER = logging.getLogger(__name__)

    from sql_r1.scorer import Scorer

    if args.wandb_project:
        wandb.init(project=args.wandb_project)

    scorer = Scorer(reward_config=args.reward_config, wandb_project=args.wandb_project)

    start_time = time.perf_counter()

    scorer.score_all(file_name=args.file, sample_size=args.sample_size)

    LOGGER.info(
        f"Scoring completed in {time.perf_counter() - start_time:.4f} seconds. "
        f"Total questions: {scorer.total}, Correct: {scorer.score}, "
        f"Accuracy: {scorer.get_accuracy():.4f}"
    )
