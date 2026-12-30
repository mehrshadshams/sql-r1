import concurrent
import json
import logging
import random
import sqlite3
import time
from contextlib import closing
from itertools import islice
from pathlib import Path
from typing import TypedDict
from contextlib import contextmanager

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

import wandb

MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
ROOT_PATH = Path("dataset/spider_data")
SYSTEM_MESSAGE = (
    "You translate questions into SQLite queries. "
    "Use only the tables and columns in the given schema. "
    "Respond with exactly one SQLite query inside <sql></sql> tags, "
    "with no explanation and no other text."
)
SEED = 42
TIMEOUT = 5
MAX_RESULTS = 10000



class _ScoringEntry(TypedDict):
    db_id: str
    query: str
    question: str


@contextmanager
def query_timeout(conn: sqlite3.Connection, seconds: float):
    deadline = time.perf_counter() + seconds

    def handler():
        return 1 if time.perf_counter() > deadline else 0

    # Check every 10,000 SQLite VM opcodes
    conn.set_progress_handler(handler, 10_000)
    try:
        yield
    finally:
        conn.set_progress_handler(None, 0)


class MetricLogger:
    def __init__(self, wandb_project: str | None = None):
        self.wandb_project = wandb_project

    def log(self, metrics: dict):
        # Only log when a run is active, so callers that never call wandb.init() still work.
        if self.wandb_project and wandb.run is not None:
            wandb.log(metrics)


class Scorer:
    _logger = logging.getLogger(__name__)

    def __init__(
        self,
        root_path: Path = ROOT_PATH,
        model_id=MODEL_ID,
        timeout: int = TIMEOUT,
        max_results: int = MAX_RESULTS,
        reward_config: str = "config/default_reward.json",
        wandb_project: str | None = None,
        batch_size: int = 16,
    ) -> None:
        self.total = 0
        self.score = 0.0

        self.model_id = model_id
        self.root_path = root_path
        self.timeout = timeout
        self.max_results = max_results
        self.metric_logger = MetricLogger(wandb_project)
        self.batch_size = batch_size

        with open(reward_config) as f:
            self.reward_config = json.load(f)

        self._random = random.Random(SEED)
        self._schema_cache: dict[str, list[tuple[str]]] = {}
        torch.manual_seed(SEED)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, padding_side="left")
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype="auto",
            device_map="auto",
        )
        self._model.eval()
        Scorer._logger.info("Initialized Scorer with model_id=%s, device=%s", self.model_id, self._model.device)

        COMMON = dict(
            max_new_tokens=512,
            repetition_penalty=1.0,
            pad_token_id=self._tokenizer.pad_token_id,
            eos_token_id=self._tokenizer.eos_token_id,
            stop_strings=["</sql>"],
        )

        self.GREEDY = GenerationConfig(do_sample=False, num_return_sequences=1,
                                temperature=1.0, top_p=1.0, top_k=0, **COMMON)

        self.SAMPLED = GenerationConfig(do_sample=True, num_return_sequences=8,
                                temperature=1.0, top_p=1.0, top_k=0, **COMMON)

    def _database_path(self, db_id: str) -> Path:
        return self.root_path / "database" / db_id / f"{db_id}.sqlite"

    def get_schema(self, db_id: str) -> list[tuple[str]]:
        if db_id not in self._schema_cache:
            with closing(sqlite3.connect(self._database_path(db_id))) as conn:
                rows = conn.execute("SELECT sql from sqlite_master").fetchall()
            self._schema_cache[db_id] = [row for row in rows if row[0]]
        return self._schema_cache[db_id]

    def execute_llm(self, db_id: str, question: str) -> tuple[str, int, float]:
        schema = self.get_schema(db_id)
        user_prompt = (
            "Database schema: \n" + "\n".join(row[0] for row in schema) + "\n\n"
            f"Question: {question}"
        )
        messages = [
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": user_prompt},
        ]

        text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._tokenizer([text], return_tensors="pt").to(self._model.device)

        start_time = time.perf_counter()
        with torch.inference_mode():
            generated_ids = self._model.generate(
                **inputs,
                max_new_tokens=512,
            )

        # Synchronize CUDA to ensure all operations are complete before proceeding
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        gen_seconds = time.perf_counter() - start_time

        new_ids = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        num_tokens = sum(len(ids) for ids in new_ids)

        response = self._tokenizer.batch_decode(new_ids, skip_special_tokens=True)[0]
        return response, num_tokens, gen_seconds

    def execute_query(self, db_id: str, query: str) -> tuple[object, ...] | None:
        path = self._database_path(db_id)
        with closing(
            sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=self.timeout)
        ) as conn:
            try:
                with query_timeout(conn, self.timeout):
                    cur = conn.execute(query)
                    result = cur.fetchmany(self.max_results)
                    if result:
                        return result[0]

                    return ()
            except sqlite3.Error as e:
                self._logger.error(f"Error executing query {query}, db: {db_id}: {e}")
                return None

    def score_entry(
        self, db_id: str, ground_truth_query: str, model_response: str | None = None
    ) -> float | None:
        try:
            generated_query = (
                model_response.split("<sql>")[1].split("</sql>")[0].strip()
            )
            generated_query = (
                generated_query.strip().removeprefix("```sql").removesuffix("```")
            )
        except IndexError as e:
            self._logger.error(
                f"Error extracting SQL query from response {model_response}, db: {db_id}: {e}"
            )
            return self.reward_config["NO_SQL"]

        ground_truth_result = self.execute_query(db_id, ground_truth_query)

        if not generated_query:
            # If the LLM fails to generate a query, return a score of 0.0
            return self.reward_config["NO_SQL"]

        generated_result = self.execute_query(db_id, generated_query)
        if generated_result is None:
            # If the generated query does not run or times out, return a score of 0.1
            return self.reward_config["INVALID_SQL"]

        if not generated_result and not ground_truth_result:
            # If both the generated and ground truth queries return no rows, consider it as wrong result
            return self.reward_config["WRONG_RESULT"]

        reward = (
            self.reward_config["CORRECT_RESULT"]
            if generated_result == ground_truth_result
            else self.reward_config["WRONG_RESULT"]
        )
        return reward

    def execute_entry(self, entry: _ScoringEntry) -> dict | None:
        db_id = entry["db_id"]
        question = entry["question"]
        expected_query = entry["query"]

        try:
            start_time = time.perf_counter()

            model_response, num_tokens, gen_seconds = self.execute_llm(db_id, question)

            reward = self.score_entry(db_id, expected_query, model_response)

            tps = num_tokens / gen_seconds if gen_seconds > 0 else 0

            self.metric_logger.log({"gen_seconds": gen_seconds, "num_tokens": num_tokens, "reward": reward, "tps": tps})

            self._logger.info(
                f"DB: {db_id}, Question: {question}, Result: {model_response}, Time: {time.perf_counter() - start_time:.4f}s, Correct: {reward}, TPS: {tps:.4f}"
            )
        except Exception as e:
            self._logger.error(
                f"Error processing entry db: {db_id}, question: {question}, error: {e}"
            )
            return {
                "reward": self.reward_config["INVALID_SQL"],
                "tps": 0,
                "num_tokens": 0,
                "model_response": None,
            }

        return {"reward": reward, "tps": tps, "num_tokens": num_tokens, "model_response": model_response}

    def score_all(self, file_name: str, sample_size: int | None = None) -> None:
        """Score the dataset or a random sample and replace the previous totals."""
        with (self.root_path / file_name).open() as f:
            self.json_data: list[_ScoringEntry] = json.load(f)

        questions = self.json_data
        if sample_size is not None:
            self._logger.info(f"Total questions before sampling: {len(questions)}")
            questions = self._random.sample(questions, sample_size)
            self._logger.info(f"Total questions after sampling: {len(questions)}")

        max_in_flight = 16
        entries = iter(questions)
        total = 0
        score = 0.0

        run = wandb.run
        stamp = time.strftime("%Y%m%d-%H%M%S")
        run_tag = f"{stamp}-{run.id}" if run else stamp
        out_dir = Path("results") / run_tag
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{Path(file_name).stem}.jsonl"

        with out_path.open("w", encoding="utf-8") as out, concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            pending = {
                executor.submit(self.execute_entry, entry)
                for entry in islice(entries, max_in_flight)
            }

            while pending:
                done, pending = concurrent.futures.wait(
                    pending, return_when=concurrent.futures.FIRST_COMPLETED
                )
                for future in done:
                    try:
                        result = future.result()
                        if result is not None:
                            total += 1
                            score += result["reward"]
                            out.write(json.dumps(result,  ensure_ascii=False) + "\n")
                            out.flush()
                    except Exception as e:
                        self._logger.error(f"Error processing entry: {e}")

                pending.update(
                    executor.submit(self.execute_entry, entry)
                    for entry in islice(entries, len(done))
                )

        self.total = total
        self.score = score
        self.metric_logger.log({"total": total, "score": score, "accuracy": self.get_accuracy()})

    def get_accuracy(self) -> float:
        """Return the mean score across the questions counted in the last run."""
        if self.total == 0:
            raise ValueError("Accuracy is undefined because no questions were scored.")
        return self.score / self.total
