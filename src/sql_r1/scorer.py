import concurrent
import json
import random
import time
import logging
from itertools import islice

from pathlib import Path

import sqlite3
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

LOGGER = logging.getLogger(__name__)

ROOT_PATH = "dataset/spider_data"
SYSTEM_MESSAGE = (
    "You translate questions into SQLite queries. "
    "Use only the tables and columns in the given schema. "
    "Respond with exactly one SQLite query inside <sql></sql> tags, "
    "with no explanation and no other text."
)

SEED = 42
TIMEOUT = 5
MAX_RESULTS = 10

random.seed(SEED)
torch.manual_seed(SEED)

schema_cache = {}

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype="auto",
    device_map="auto",
)


def get_schema(db_id):
    if db_id in schema_cache:
        return schema_cache[db_id]
    path = Path(ROOT_PATH) / "database" / db_id / f"{db_id}.sqlite"
    conn = sqlite3.connect(path)
    cur = conn.execute("SELECT sql from sqlite_master")
    schema = []
    for row in cur.fetchall():
        if row[0]:
            schema.append(row)
    conn.close()
    schema_cache[db_id] = schema
    return schema


def execute_llm(
    db_id,
    question,
):
    path = Path(ROOT_PATH) / "database" / db_id / f"{db_id}.sqlite"
    conn = sqlite3.connect(path)
    schema = get_schema(db_id)
    user_prompt = (
        "Database schema: \n"
        + "\n".join(row[0] for row in schema if row is not None)
        + "\n\n"
        f"Question: {question}"
    )

    messages = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": user_prompt},
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=512,
        )

    new_ids = [
        out_ids[len(in_ids) :]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    response = tokenizer.batch_decode(new_ids, skip_special_tokens=True)[0]

    try:
        query = response.split("<sql>")[1].split("</sql>")[0].strip()
        return query
    except Exception as e:
        LOGGER.error(
            f"Error extracting SQL query from response {response}, db: {db_id}: {e}"
        )

    return None


def execute_query(db_id, query):
    path = Path(ROOT_PATH) / "database" / db_id / f"{db_id}.sqlite"
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=TIMEOUT)
    try:
        cur = conn.execute(query)

        result = cur.fetchmany(MAX_RESULTS)
        return result[0] if result else None
    except Exception as e:
        LOGGER.error(f"Error executing query {query}, db: {db_id}: {e}")
        return None
    finally:
        conn.close()


class Scorer:
    def __init__(self, file_name="dev.json"):
        self.total = 0
        self.score = 0
        with open(Path(ROOT_PATH) / file_name) as f:
            json_data = json.load(f)

        self.json_data = json_data


def main() -> None:
    with open(Path(ROOT_PATH) / "dev.json") as f:
        json_data = json.load(f)

    LOGGER.info(f"Total questions before sampling: {len(json_data)}")

    json_data = random.sample(json_data, 200)
    LOGGER.info(f"Total questions after sampling: {len(json_data)}")

    def process_entry(entry):
        db_id = entry["db_id"]
        ground_truth_query = entry["query"]
        question = entry["question"]

        try:
            ground_truth_result = execute_query(db_id, ground_truth_query)
            if not ground_truth_result:
                return None
        except Exception as e:
            LOGGER.error(
                f"Error processing entry db: {db_id}, query: {ground_truth_query}, error: {e}"
            )

        score = 0
        try:
            start_time = time.perf_counter()
            generated_query = execute_llm(db_id, question)
            if generated_query is None:
                # If the LLM fails to generate a query, return a score of 0.0
                return 0.0

            generated_result = execute_query(db_id, generated_query)
            if not generated_result:
                # If the generated query does not run or times out, return a score of 0.1
                return 0.1

            end_time = time.perf_counter()
            score = int(generated_result == ground_truth_result)
            if score == 0:
                # If the generated result is incorrect, return a score of 0.3
                score = 0.3

            print(
                f"DB: {db_id}, Question: {question}, Result: {generated_result}, Time: {end_time - start_time:.4f}s, Correct: {score}"
            )
        except Exception as e:
            LOGGER.error(
                f"Error processing entry db: {db_id}, question: {question}, error: {e}"
            )
            return 0
        return score

    max_in_flight = 16
    entries = iter(json_data)

    with (
        tqdm(total=len(json_data), desc="Scoring", unit="question") as progress,
        concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor,
    ):
        pending = {
            executor.submit(process_entry, entry)
            for entry in islice(entries, max_in_flight)
        }

        total = 0
        score = 0.0

        while pending:
            done, pending = concurrent.futures.wait(
                pending, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in done:
                try:
                    result = future.result()
                    if result is not None:
                        total += 1
                        score += result
                except Exception as e:
                    LOGGER.error(f"Error processing entry: {e}")

            pending.update(
                executor.submit(process_entry, entry)
                for entry in islice(entries, len(done))
            )

    LOGGER.info(
        f"Total questions: {total}, Correct: {score}, Accuracy: {score / total:.4f}"
    )
