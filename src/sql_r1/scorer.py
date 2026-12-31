import functools
from collections import deque, Counter
import concurrent
import json
import logging
import random
import re
import sqlite3
import time
from contextlib import closing
from itertools import islice
from pathlib import Path
from typing import TypedDict
from contextlib import contextmanager

import torch
import pandas as pd
from peft import LoraConfig, TaskType, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

import wandb
import rich

MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
ROOT_PATH = Path("dataset/spider_data")
SYSTEM_MESSAGE = (
    "You translate questions into SQLite queries. "
    "Use only the tables and columns in the given schema. "
    "Respond with exactly one SQLite query inside <sql></sql> tags, "
    "with no explanation and no other text."
)
SEED = 42
TIMEOUT = 1
MAX_RESULTS = 10000
MICRO_BATCH = 2  # sequences per forward/backward pass; lower to 2 if still out of memory
MAX_NEW_TOKENS = 256
TEMPERATURE = 1.0
GROUP_SIZE = 8  # sampled answers per question
LORA_R = 16
LORA_ALPHA = 32
PROMPT_TEMPLATE_VERSION = "v1"
EVAL_EVERY = 50  # training steps between evaluations and checkpoints
OUTCOMES = ("format_error", "ground_truth_error", "sql_error", "wrong_result", "correct_result")

# Tolerates a truncated closing tag ("</sql") and a missing one (generation hit the token cap).
_SQL_BLOCK = re.compile(r"<sql>(.*?)(?:</sql>?|$)", re.DOTALL)



class _ScoringEntry(TypedDict):
    id: int
    db_id: str
    query: str
    question: str
    schema: list[tuple[str]]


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
    def __init__(self, logger: logging.Logger | None = None, wandb_project: str | None = None):
        self.logger = logger or logging.getLogger(__name__)
        self.wandb_project = wandb_project

    def log(self, metrics: dict):
        # Only log when a run is active, so callers that never call wandb.init() still work.
        if self.wandb_project and wandb.run is not None:
            wandb.log(metrics)
        self.logger.info(metrics)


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
        train_batch_size: int = 4,
        eval_batch_size: int = 16,
        train: bool = False,
        lr: float = 1e-5,
        train_method: str = None,
        database: str = "database"
    ) -> None:
        self.total = 0

        self.model_id = model_id
        self.lr = lr
        self.root_path = root_path
        self.timeout = timeout
        self.max_results = max_results
        self.metric_logger = MetricLogger(logger=self._logger, wandb_project=wandb_project)
        self.train_batch_size = train_batch_size
        self.eval_batch_size = eval_batch_size
        self.training = train
        self.train_method = train_method
        self.database = database

        with open(reward_config) as f:
            self.reward_config = json.load(f)

        self._random = random.Random(SEED)
        self._schema_cache: dict[str, list[tuple[str]]] = {}
        torch.manual_seed(SEED)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, padding_side="left")
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype="auto",
            device_map="auto",
        )
        peft_config = LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            task_type=TaskType.CAUSAL_LM,
        )

        self._model = get_peft_model(model, peft_config)
        self._model.gradient_checkpointing_enable()
        self._model.enable_input_require_grads()

        # peft stores the matched module names once the adapters are injected
        self.lora_targets = sorted(
            {name.split(".")[-1] for name in self._model.peft_config["default"].target_modules}
        )
        if not self.training:
            self._model.eval()
        else:
            self._model.train()
            self._model.print_trainable_parameters()

            self._trainable_params = [p for p in self._model.parameters() if p.requires_grad]
            self._optimizer = torch.optim.AdamW(self._trainable_params, lr=lr)

        Scorer._logger.info("Initialized Scorer with model_id=%s, device=%s", self.model_id, self._model.device)

        COMMON = dict(
            max_new_tokens=MAX_NEW_TOKENS,
            repetition_penalty=1.0,
            pad_token_id=self._tokenizer.pad_token_id,
            eos_token_id=self._tokenizer.eos_token_id,
            stop_strings=["</sql>"],
        )

        self.GREEDY = GenerationConfig(do_sample=False, num_return_sequences=1,
                                temperature=TEMPERATURE, top_p=1.0, top_k=0, **COMMON)

        self.SAMPLED = GenerationConfig(do_sample=True, num_return_sequences=GROUP_SIZE,
                                temperature=TEMPERATURE, top_p=1.0, top_k=0, **COMMON)

    def run_config(self) -> dict:
        """Hyperparameters that define a run, for the experiment tracker."""
        return {
            "model_id": self.model_id,
            "lr": self.lr,
            "group_size": GROUP_SIZE,
            "train_batch_size": self.train_batch_size,
            "eval_batch_size": self.eval_batch_size,
            "micro_batch": MICRO_BATCH,
            "lora_r": LORA_R,
            "lora_alpha": LORA_ALPHA,
            "lora_targets": self.lora_targets,
            "max_new_tokens": MAX_NEW_TOKENS,
            "temperature": TEMPERATURE,
            "prompt_template_version": PROMPT_TEMPLATE_VERSION,
            "reward_values": self.reward_config,
            "query_timeout": self.timeout,
            "seed": SEED,
            "train_method": self.train_method,
        }

    def _database_path(self, db_id: str) -> Path:
        return self.root_path / self.database / db_id / f"{db_id}.sqlite"

    def get_schema(self, db_id: str) -> list[tuple[str]]:
        if db_id not in self._schema_cache:
            with closing(sqlite3.connect(self._database_path(db_id))) as conn:
                rows = conn.execute("SELECT sql from sqlite_master WHERE type = 'table'").fetchall()
            self._schema_cache[db_id] = [row for row in rows if row[0]]
        return self._schema_cache[db_id]

    @functools.lru_cache(maxsize=10_000)
    def execute_query(self, db_id: str, query: str) -> tuple[tuple[tuple, ...] | None, str | None]:
        """Returns (rows, error); rows is None when the query failed. Results are cached, so rows is a tuple."""
        path = self._database_path(db_id)
        with closing(
            sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=self.timeout)
        ) as conn:
            try:
                with query_timeout(conn, self.timeout):
                    cur = None
                    try:
                        cur = conn.execute(query)
                        return tuple(cur.fetchmany(self.max_results)), None
                    finally:
                        self._logger.debug(f"Finished executing query {query}, db: {db_id}")
                        if cur is not None:
                            cur.close()
            except (sqlite3.Error, ValueError, OverflowError) as e:
                self._logger.debug(f"Error executing query {query}, db: {db_id}: {e}")
                return None, f"{type(e).__name__}: {e}"

    @staticmethod
    def _normalize(rows):
        return [tuple(round(v, 6) if isinstance(v, float) else v for v in r) for r in rows]

    def results_match(self, gold_sql, gold_rows, gen_rows) -> bool:
        g, p = self._normalize(gold_rows), self._normalize(gen_rows)
        if "order by" in gold_sql.lower():
            return g == p                                # order matters
        return Counter(g) == Counter(p)                  # order doesn't

    def score_entry(
        self, db_id: str, ground_truth_query: str, model_response: str
    ) -> tuple[float, str, str | None]:
        """Returns (reward, outcome, error message)."""
        match = _SQL_BLOCK.search(model_response)
        if match is None:
            self._logger.debug(f"No <sql> block in response {model_response}, db: {db_id}")
            return self.reward_config["NO_SQL"], "format_error", "no <sql> block"

        generated_query = match.group(1).strip().removeprefix("```sql").removesuffix("```").strip()
        if not generated_query:
            return self.reward_config["NO_SQL"], "format_error", "empty <sql> block"

        ground_truth_result, gold_error = self.execute_query(db_id, ground_truth_query)

        if ground_truth_result is None:
            # A failing reference query is a data problem, not the model's fault
            self._logger.error(f"Gold query failed, db: {db_id}, query: {ground_truth_query}: {gold_error}")
            return self.reward_config["NO_SQL"], "ground_truth_error", gold_error

        generated_result, error = self.execute_query(db_id, generated_query)
        if generated_result is None:
            # If the generated query does not run or times out, return a score of 0.1
            return self.reward_config["INVALID_SQL"], "sql_error", error

        if not generated_result and not ground_truth_result:
            # If both the generated and ground truth queries return no rows, consider it as wrong result
            return self.reward_config["WRONG_RESULT"], "wrong_result", None

        if self.results_match(ground_truth_query, ground_truth_result, generated_result):
            return self.reward_config["CORRECT_RESULT"], "correct_result", None
        return self.reward_config["WRONG_RESULT"], "wrong_result", None

    def build_masks(self, sequences, prompt_attention_mask, num_return_sequences, eos_token_ids) -> torch.Tensor:
        """
        sequences:             (B*G, L) full output of generate(): prompt + answer
        prompt_attention_mask: (B, P)   attention mask from tokenizing the prompts (left-padded)
        num_return_sequences:  G        answers per prompt
        eos_token_ids:         list of token ids that end an answer
        Returns attention_mask and answer_mask, both (B*G, L).
        """
        prompt_len = prompt_attention_mask.shape[1]
        completion = sequences[:, prompt_len:]                       # (B*G, C)
        C = completion.shape[1]

        # Position of the first end-of-sequence token in each answer (C if none).
        eos = torch.tensor(eos_token_ids, device=sequences.device)
        is_eos = torch.isin(completion, eos)                          # (B*G, C)
        has_eos = is_eos.any(dim=1)
        first_eos = torch.where(has_eos, is_eos.int().argmax(dim=1),
                                torch.full_like(has_eos, C, dtype=torch.long))

        # 1 for answer tokens up to and including the first EOS, 0 after.
        positions = torch.arange(C, device=sequences.device).unsqueeze(0)  # (1, C)
        completion_mask = (positions <= first_eos.unsqueeze(1)).long()     # (B*G, C)

        # generate() returns answers grouped per prompt: p0 x G, p1 x G, ...
        prompt_mask = prompt_attention_mask.repeat_interleave(num_return_sequences, dim=0)

        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        answer_mask = torch.cat([torch.zeros_like(prompt_mask), completion_mask], dim=1)
        return attention_mask, answer_mask

    @torch.no_grad()
    def generate(self, prompts: list[str], generation_config: GenerationConfig) -> tuple[list[str], torch.Tensor, torch.Tensor, int, float]:
        self._model.eval()
        self._model.generation_config = generation_config
        batch = self._tokenizer(prompts, return_tensors="pt", padding=True).to(self._model.device)

        start_time = time.perf_counter()
        out = self._model.generate(**batch, generation_config=generation_config, tokenizer=self._tokenizer)

        # Synchronize CUDA to ensure all operations are complete before proceeding
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        gen_seconds = time.perf_counter() - start_time

        new_tokens = out[:, batch["input_ids"].shape[1]:]  # drop the prompt
        num_tokens = sum(len(ids) for ids in new_tokens)

        texts = self._tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        n = generation_config.num_return_sequences
        return [texts[i * n:(i + 1) * n] for i in range(len(prompts))], out, batch["attention_mask"], num_tokens, gen_seconds

    def build_prompts(self, batch: list[_ScoringEntry]) -> list[str]:
        prompts = []
        for entry in batch:
            schema = entry["schema"]
            question = entry["question"]

            user_prompt = (
                "Database schema: " + "\n\n".join(row[0] for row in schema) + "\n\n"
                f"Question: {question}"
            )
            messages = [
                {"role": "system", "content": SYSTEM_MESSAGE},
                {"role": "user", "content": user_prompt},
            ]

            prompts.append(
                self._tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )

        return prompts

    def evaluate_batch(self, batch: list[_ScoringEntry], sampled: bool = False) -> list[dict]:
        self._model.eval()

        prompts = self.build_prompts(batch)

        # one completion per prompt for greedy, multiple for sampled
        greedy_completions, out, t1_mask, t1, s1 = self.generate(prompts, self.GREEDY)
        if sampled:
            sampled_completions, out, t2_mask, t2, s2 = self.generate(prompts, self.SAMPLED)
        else:
            sampled_completions, out, t2_mask, t2, s2 = [], None, None, 0, 0

        num_tokens = t1 + (t2 if sampled else 0)
        gen_seconds = s1 + (s2 if sampled else 0)

        self._logger.info(f"Generated {num_tokens} tokens in {gen_seconds:.2f} seconds")

        score_start = time.perf_counter()
        result = []
        for entry, completion in zip(batch, greedy_completions):
            result.append(self.process_completion(entry, completion[0], "greedy"))

        for entry, completion_list in zip(batch, sampled_completions):
            for idx, completion in enumerate(completion_list):
                result.append(self.process_completion(entry, completion, "sampled", idx))
        score_seconds = time.perf_counter() - score_start

        tps = num_tokens / gen_seconds if gen_seconds > 0 else 0

        self.metric_logger.log(
            {"gen_seconds": gen_seconds, "score_seconds": score_seconds, "num_tokens": num_tokens, "tps": tps}
        )

        return result

    def process_completion(self, entry, completion, run_type, sample_number = 0):
        db_id = entry["db_id"]
        query = entry["query"]

        reward, outcome_type, error = self.score_entry(db_id, query, completion)

        return {
            "id": entry["id"],
            "db_id": entry["db_id"],
            "reward": reward,
            "outcome_type": outcome_type,
            "error": error,
            "completion": completion,
            "run_type": run_type,
            "sample_number": sample_number
        }

    def answer_logps(self, out: torch.Tensor, attention_mask: torch.Tensor, prompt_len: int) -> torch.Tensor:
        """Per-token log-probs of the answer tokens, with gradients. Returns (N, C)."""
        C = out.shape[1] - prompt_len
        logits = self._model(
            input_ids=out,
            attention_mask=attention_mask,
            logits_to_keep=C + 1,      # older Transformers: num_logits_to_keep
            use_cache=False,
        ).logits[:, :-1]               # (N, C, V): position t predicts answer token t
        targets = out[:, prompt_len:]  # (N, C)

        rows = []
        for row_logits, row_targets in zip(logits, targets):   # one row at a time keeps float32 small
            row_logits = row_logits.float()
            picked = row_logits.gather(-1, row_targets.unsqueeze(-1)).squeeze(-1)
            rows.append(picked - torch.logsumexp(row_logits, dim=-1))
        return torch.stack(rows)

    def train_step(self, batch: list[_ScoringEntry]) -> None:
        if self.train_method == "grpo":
            self.grpo_train_step(batch)
        elif self.train_method == "sft":
            self.sft_train_step(batch)
        else:
            raise ValueError(f"Unsupported training method: {self.train_method}")

    def sft_train_step(self, batch: list[_ScoringEntry]) -> None:
        prompts = self.build_prompts(batch)

    def grpo_train_step(self, batch: list[_ScoringEntry]) -> tuple[torch.Tensor, torch.Tensor]:
        if self.train_method != "grpo":
            raise ValueError(f"Unsupported training method: {self.train_method}")

        prompts = self.build_prompts(batch)

        G = self.SAMPLED.num_return_sequences
        # 1. Generate (no grad inside generate)
        sampled, out, prompt_mask, num_tokens, gen_seconds = self.generate(prompts, self.SAMPLED)

        torch.cuda.empty_cache()  # release generation memory before training

        # 2. Rewards in the same order as the rows of `out`: p0 x G, p1 x G, ...
        score_start = time.perf_counter()
        rewards = []
        outcomes = Counter()
        for entry, completions in zip(batch, sampled):
            for c in completions:
                reward, outcome, _ = self.score_entry(entry["db_id"], entry["query"], c)
                rewards.append(reward)
                outcomes[outcome] += 1
        score_seconds = time.perf_counter() - score_start
        rewards = torch.tensor(rewards, device=out.device, dtype=torch.float32).view(len(batch), G)

        # 3. Advantages within each group
        mean = rewards.mean(dim=1, keepdim=True)   # (B, 1)
        std = rewards.std(dim=1, keepdim=True)   # (B, 1)
        advantages = ((rewards - mean) / (std + 1e-4)).view(-1)  # (B*G,)

        # 4. Masks
        eos_ids = self._model.generation_config.eos_token_id
        eos_ids = eos_ids if isinstance(eos_ids, list) else [eos_ids]
        eos_ids = list({*eos_ids, self._tokenizer.pad_token_id})   # padding also ends an answer
        attention_mask, answer_mask = self.build_masks(out, prompt_mask, G, eos_ids)
        prompt_len = prompt_mask.shape[1]
        answer_only_mask = answer_mask[:, prompt_len:].float()    # (B*G, C), lines up with answer_logps

        # # 5. Forward/backward in micro-batches, one optimizer step
        # self._model.train()

        # logits = self._model(input_ids=out, attention_mask=attention_mask).logits[:, :-1]   # predicts token t+1
        # targets = out[:, 1:]
        # token_logps = torch.log_softmax(logits.float(), dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        # mask = answer_mask[:, 1:].float()                                              # shift the mask the same way
        # seq_logp = (token_logps * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)     # mean log-prob per answer

        # 5. Loss and update
        update_start = time.perf_counter()
        self._model.train()
        self._optimizer.zero_grad()
        N = out.shape[0]
        total_loss = 0.0
        seq_logps = []

        # TODO: Dr.GRPO
        for i in range(0, N, MICRO_BATCH):
            sl = slice(i, i + MICRO_BATCH)
            logps = self.answer_logps(out[sl], attention_mask[sl], prompt_len)
            m = answer_only_mask[sl]
            seq_logp = (logps * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)   # mean log-prob per answer

            loss = -(advantages[sl] * seq_logp).sum() / N   # divide by N so the sum equals the full-batch mean
            loss.backward()                                 # frees this chunk's activations

            total_loss += loss.item()
            seq_logps.append(seq_logp.detach())

        torch.nn.utils.clip_grad_norm_(self._trainable_params, 1.0)
        self._optimizer.step()
        self._optimizer.zero_grad(set_to_none=True)
        self._model.eval()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        update_seconds = time.perf_counter() - update_start

        # loss = -(advantages * seq_logp).mean()
        # self._optimizer.zero_grad()
        # loss.backward()
        # torch.nn.utils.clip_grad_norm_(self._trainable_params, 1.0)
        # self._optimizer.step()

        answer_lengths = answer_only_mask.sum(dim=1)

        metrics = {
            "train/loss": float(total_loss),
            "train/answer_len_mean": float(answer_lengths.mean().item()),
            "train/frac_hit_token_cap": float((answer_lengths >= MAX_NEW_TOKENS).float().mean().item()),
            "train/update_seconds": float(update_seconds),
            "train/reward_mean": float(rewards.mean().item()),
            "train/reward_std_in_group": float(std.mean().item()),
            "train/frac_zero_std_groups": float((std.squeeze(1) == 0).float().mean().item()),
            "train/gen_seconds": float(gen_seconds),
            "train/score_seconds": float(score_seconds),
        }

        for outcome in OUTCOMES:
            metrics[f"train/frac_{outcome}"] = outcomes[outcome] / N

        self.metric_logger.log(metrics)

    def load_file(self, file_name: Path | str) -> list[_ScoringEntry]:
        with Path(file_name).open(encoding="utf-8") as f:
            data: list[_ScoringEntry] = json.load(f)

        # generate unique IDs for each entry
        for idx, entry in enumerate(data):
            entry["id"] = idx

        return data

    def evaluate(self, val_file = "data/val.json", sample_size: int | None = None, sampled: bool = False, resume: Path | str | None = None,) -> None:
        # The validation split is committed and fixed; never regenerate it here.
        val_data = self.load_file(val_file)

        if resume is not None:
            resume = Path(resume)
            train_steps, _ = self.load_checkpoint(resume)
            self._logger.info(f"Resumed from {resume} at step {train_steps}")

        if sample_size is not None:
            # A fresh generator keeps the subset identical on every call
            val_data = random.Random(SEED).sample(val_data, sample_size)

        for entry in val_data:
            schema = self.get_schema(entry["db_id"])
            entry["schema"] = schema

        results = []
        batch = []

        run = wandb.run
        stamp = time.strftime("%Y%m%d-%H%M%S")
        run_tag = f"{stamp}-{run.id}" if run else stamp
        out_dir = Path("results") / run_tag
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{Path(val_file).stem}.jsonl"

        for idx, entry in enumerate(val_data):
            self._logger.debug(f"Processing entry {idx + 1}/{len(val_data)}: DB {entry['db_id']}, Query {entry['query']}")
            schema = self.get_schema(entry["db_id"])
            entry["schema"] = schema
            batch.append(entry)
            if len(batch) >= self.eval_batch_size or idx == len(val_data) - 1:
                result = self.evaluate_batch(batch, sampled=sampled)

                results.extend(result)
                self._logger.info(f"Evaluated {idx + 1}/{len(val_data)} questions")

                # Process the batch here
                batch = []

        df = pd.DataFrame(results)
        df.to_csv(out_dir / f"{Path(val_file).stem}.csv", index=False)

        greedy = df[df["run_type"] == "greedy"]
        sampled_rows = df[df["run_type"] == "sampled"]

        self.total = df["id"].nunique()
        self.pass1 = greedy.groupby("id")["reward"].max().ge(1).mean()

        metric = {
            "eval/total": self.total,
            "eval/pass1": self.pass1,
        }
        if not sampled_rows.empty:
            self.pass8 = sampled_rows.groupby("id")["reward"].max().ge(1).mean()
            metric["eval/pass8"] = self.pass8

        self.metric_logger.log(metric)

        rich.print(metric)

    def find_bad_gold(self, entries: list[_ScoringEntry]) -> list[dict]:
        """Entries whose gold query does not score as correct against itself."""
        bad = []
        for entry in entries:
            gold = entry["query"]
            reward, outcome, error = self.score_entry(entry["db_id"], gold, f"<sql>{gold}</sql>")
            if outcome != "correct_result":
                bad.append({"id": entry["id"], "db_id": entry["db_id"], "query": gold,
                            "outcome": outcome, "error": error})
        return bad

    def check_gold(self, files: list[Path | str], out_dir: Path | str = "data") -> None:
        """Score every gold query against itself and list the ones that should be excluded."""
        for file in files:
            entries = self.load_file(file)
            bad = self.find_bad_gold(entries)

            out_path = Path(out_dir) / f"bad_gold_{Path(file).stem}.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", encoding="utf-8") as f:
                json.dump(bad, f, indent=2, ensure_ascii=False)

            self._logger.info(
                f"{file}: {len(entries) - len(bad)}/{len(entries)} gold queries score 1.0; "
                f"excluded {dict(Counter(item['outcome'] for item in bad))}, listed in {out_path}"
            )

    def first_valid_gold(self, entries: list[_ScoringEntry], n: int) -> list[_ScoringEntry]:
        """The first n entries whose gold query scores as correct against itself."""
        valid = []
        for entry in entries:
            if len(valid) >= n:
                break
            if not self.find_bad_gold([entry]):
                valid.append(entry)
        return valid

    def find_solved(self, questions: list[_ScoringEntry]) -> list[int]:
        """IDs of questions where every sampled answer is correct; they give no learning signal."""
        solved = []
        for start in range(0, len(questions), self.eval_batch_size):
            batch = questions[start:start + self.eval_batch_size]
            for entry in batch:
                entry["schema"] = self.get_schema(entry["db_id"])
            sampled, *_ = self.generate(self.build_prompts(batch), self.SAMPLED)
            for entry, completions in zip(batch, sampled):
                outcomes = [self.score_entry(entry["db_id"], entry["query"], c)[1] for c in completions]
                if all(outcome == "correct_result" for outcome in outcomes):
                    solved.append(entry["id"])
            self._logger.info(f"Checked {min(start + len(batch), len(questions))}/{len(questions)} questions")
        return solved

    def save_checkpoint(self, directory: Path, step: int, order: list[int]) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self._model.save_pretrained(directory)
        torch.save(self._optimizer.state_dict(), directory / "optimizer.pt")
        with (directory / "state.json").open("w") as f:
            json.dump({"step": step, "order": order}, f)

    def load_checkpoint(self, directory: Path) -> tuple[int, list[int]]:
        set_peft_model_state_dict(self._model, load_file(directory / "adapter_model.safetensors"))
        if self.training:
            self._optimizer.load_state_dict(torch.load(directory / "optimizer.pt"))
        with (directory / "state.json").open() as f:
            state = json.load(f)
        return state["step"], state["order"]

    def train(
        self,
        train_file = "dataset/spider_data/train_spider.json",
        val_file = "data/val.json",
        sample_size: int | None = None,
        train_size: int = 512,
        solved_file: Path | str | None = None,
        resume: Path | str | None = None,
        epochs: int = 1,
    ) -> None:
        """Train on the first train_size questions that have a working gold query."""

        train_data = self.first_valid_gold(self.load_file(train_file), train_size)
        self._logger.info(f"Selected {len(train_data)} training questions with a valid gold query")

        if solved_file is not None and Path(solved_file).exists():
            with Path(solved_file).open() as f:
                solved_ids = set(json.load(f)["ids"])
            train_data = [q for q in train_data if q["id"] not in solved_ids]
            self._logger.info(f"{len(train_data)} questions left after dropping ones solved in every sample")
        elif solved_file is not None:
            self._logger.warning(f"{solved_file} not found; training on questions the base model already solves")

        by_id = {q["id"]: q for q in train_data}

        if resume is not None:
            resume = Path(resume)
            train_steps, order = self.load_checkpoint(resume)
            checkpoint_path = resume.parent
            order = [i for i in order if i in by_id]
            self._logger.info(f"Resumed from {resume} at step {train_steps}")
        else:
            checkpoint_path = self.root_path / "checkpoint"
            checkpoint_path.mkdir(parents=True, exist_ok=True)

            run = wandb.run
            stamp = time.strftime("%Y%m%d-%H%M%S")
            run_tag = f"{stamp}-{run.id}" if run else stamp
            checkpoint_path = checkpoint_path / run_tag
            checkpoint_path.mkdir(parents=True, exist_ok=True)

            train_steps = 0
            self._random.shuffle(train_data)
            order = [q["id"] for q in train_data]

        for epoch in range(epochs):
            self._logger.info(f"Starting epoch {epoch + 1}/{epochs}")
            total_steps = len(order) // self.train_batch_size
            self._logger.info(f"Training for {total_steps} steps, starting at step {train_steps}")

            while train_steps < total_steps:
                idx = train_steps * self.train_batch_size
                train_batch = [by_id[i] for i in order[idx:idx + self.train_batch_size]]

                for entry in train_batch:
                    schema = self.get_schema(entry["db_id"])
                    entry["schema"] = schema

                self.train_step(train_batch)
                train_steps += 1

                self._logger.info(f"Completed {train_steps}/{total_steps} training steps")

                if train_steps % EVAL_EVERY == 0 or train_steps == total_steps:
                    self._logger.info(f"Evaluating after {train_steps} training steps")
                    self.evaluate(val_file, sample_size, sampled=False)
                    self.save_checkpoint(checkpoint_path / f"epoch_{epoch}_step_{train_steps}", train_steps, order)

    def score_all(self, file_name: str, sample_size: int | None = None) -> None:
        """Score the dataset or a random sample and replace the previous totals."""
        self.json_data = self.load_file(file_name)

        questions = self.json_data
        if sample_size is not None:
            self._logger.info(f"Total questions before sampling: {len(questions)}")
            questions = self._random.sample(questions, sample_size)
            self._logger.info(f"Total questions after sampling: {len(questions)}")

        entries = iter(questions)

        run = wandb.run
        stamp = time.strftime("%Y%m%d-%H%M%S")
        run_tag = f"{stamp}-{run.id}" if run else stamp
        out_dir = Path("results") / run_tag
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{Path(file_name).stem}.jsonl"

        batch = []

        results = []

        with out_path.open("w", encoding="utf-8") as out:
            for idx, entry in enumerate(entries):
                self._logger.debug(f"Processing entry {idx + 1}/{len(questions)}: DB {entry['db_id']}, Query {entry['query']}")
                schema = self.get_schema(entry["db_id"])
                entry["schema"] = schema
                batch.append(entry)
                if len(batch) >= self.eval_batch_size or idx == len(questions) - 1:
                    result = self.evaluate_batch(batch)

                    results.extend(result)
                    self._logger.info(f"Evaluated {idx + 1}/{len(questions)} questions")
                    for entry in result:
                        out.write(json.dumps(entry,  ensure_ascii=False) + "\n")
                        out.flush()

                    # Process the batch here
                    batch = []

        df = pd.DataFrame(results)
        df.to_csv(out_dir / f"{Path(file_name).stem}.csv", index=False)

        self.total = df["id"].nunique()

        self.pass1 = df[df["run_type"] == "greedy"]["reward"].ge(1).mean()

        metric = {"total": self.total, "pass1": self.pass1}
        self.metric_logger.log(metric)

        rich.print(metric)
