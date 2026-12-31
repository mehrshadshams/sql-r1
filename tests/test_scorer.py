from sql_r1 import scorer
import pytest
import json
from pathlib import Path

scorer = scorer.Scorer(root_path=Path(__file__).parent / "fixtures")


def load_test_cases():
    data_path = Path(__file__).parent / "reward_test_cases.json"
    with data_path.open() as f:
        return json.load(f)["cases"]


@pytest.mark.parametrize(
    "case",
    load_test_cases(),
    ids=lambda c: c["id"],  # Uses the 'id' key from each JSON object as the test ID
)
def test_from_json(case):
    result, *_ = scorer.score_entry(case["db_id"], case["gold_sql"], case["model_output"])
    assert (
        result == case["expected_reward"]
    ), f"Expected {case['expected_reward']}, got {result}"
