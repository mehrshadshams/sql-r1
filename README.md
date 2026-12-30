# SQL-R1

SQL-R1 generates SQLite queries from questions and scores them by comparing
their results with the reference queries.

## Setup

Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Place the dataset JSON file and its SQLite databases under
`dataset/spider_data/`.

## Run

Score the default `dev.json` dataset:

```bash
uv run sql-r1
```

Choose a dataset file or score a random sample:

```bash
uv run sql-r1 --file dev.json --sample-size 10
```

Results are written under `results/`. On Windows, set this before running tests:

```powershell
$env:USE_HUB_KERNELS=0
uv run pytest
```
