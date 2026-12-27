"""Unit tests for src/rewards.py on the small singer table.
Run from the repo folder:  python -m pytest tests -q"""

import sqlite3

import pytest

from src import rewards
from src.evaluate import (CORRECT, GOLD_ERROR, NO_SQL, SYNTAX, TIMEOUT, UNKNOWN_NAME,
                          WRONG_RESULT, grade_one)

GOLD = "SELECT COUNT(*) FROM singer WHERE country = 'France'"      # returns 2


def block(sql):
    return f"```sql\n{sql}\n```"


@pytest.fixture
def paths(tmp_path):
    folder = tmp_path / "spider" / "singers"
    folder.mkdir(parents=True)
    con = sqlite3.connect(folder / "singers.sqlite")
    con.execute("CREATE TABLE singer (name TEXT, country TEXT, age INTEGER)")
    con.executemany("INSERT INTO singer VALUES (?, ?, ?)",
                    [("Ana", "France", 25), ("Ben", "USA", 41), ("Chloe", "France", 32), ("Dev", "India", 52)])
    con.commit()
    con.close()
    return {"spider": {"db_dir": str(tmp_path / "spider")}}


@pytest.fixture
def db(paths):
    return paths["spider"]["db_dir"] + "/singers/singers.sqlite"


@pytest.mark.parametrize("answer, reward, outcome", [
    (block(GOLD), 1.0, CORRECT),
    (block("SELECT COUNT(name) FROM singer WHERE country = 'France'"), 1.0, CORRECT),   # other wording
    (block("SELECT name FROM singer WHERE country = 'France'"), 0.1, WRONG_RESULT),
    (block("SELECT COUNT(*) FROM singer"), 0.1, WRONG_RESULT),
    (block("SELECT COUNT(*) FROM singer WHERE nation = 'France'"), 0.0, UNKNOWN_NAME),
    (block("SELEC COUNT(*) FROM singer"), 0.0, SYNTAX),
    (block("SELECT 1"), 0.0, rewards.NO_TABLE),        # the "playing safe" trick
    (block("SELECT 2"), 0.0, rewards.NO_TABLE),        # guesses the right value
    (GOLD, 0.9, CORRECT),                              # right rows, block missing
    ("", -0.1, NO_SQL),
    (block("DROP TABLE singer"), 0.0, "other error"),  # the database is read-only
])
def test_scores(db, answer, reward, outcome):
    assert rewards.score_one(db, answer, GOLD) == (reward, outcome)


def test_lucky_match_still_gets_full_reward(db):
    """A known limit, not a feature: the rows match by luck and nobody checks the logic."""
    lucky = block("SELECT COUNT(*) FROM singer WHERE age < 40")
    assert rewards.score_one(db, lucky, GOLD) == (1.0, CORRECT)
    assert grade_one(db, lucky, GOLD)["correct"]       # the exam is fooled too


def test_row_order_is_ignored(db):
    answer = block("SELECT name FROM singer ORDER BY age DESC")
    assert rewards.score_one(db, answer, "SELECT name FROM singer")[0] == 1.0


def test_slow_query_times_out(db, monkeypatch):
    monkeypatch.setattr(rewards, "REWARD_TIMEOUT_S", 0.2)
    slow = block("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) "
                 "SELECT COUNT(*) FROM n, singer")
    assert rewards.score_one(db, slow, GOLD) == (0.0, TIMEOUT)


def test_broken_gold_gives_the_whole_group_the_same_reward(db):
    bad_gold = "SELECT nope FROM singer"
    assert rewards.score_one(db, block(GOLD), bad_gold) == (0.0, GOLD_ERROR)
    assert rewards.score_one(db, "no block", bad_gold) == (0.0, GOLD_ERROR)


def test_called_the_way_trl_calls_it(paths):
    """One list per argument, chat-format answers, extra arguments we don't use."""
    answers = [block(GOLD), block("SELECT name FROM singer WHERE country = 'France'"),
               block("SELECT COUNT(*) FROM singer"),
               block("SELECT COUNT(*) FROM singer WHERE nation = 'France'")]
    logged, charts = {}, {}
    reward = rewards.make_sql_reward(paths)
    scores = reward(prompts=["q"] * 4, completions=[[{"role": "assistant", "content": a}] for a in answers],
                    source=["spider"] * 4, db_id=["singers"] * 4, gold_sql=[GOLD] * 4,
                    completion_ids=[[0]] * 4, trainer_state=None,
                    log_extra=logged.__setitem__, log_metric=charts.__setitem__)
    assert scores == [1.0, 0.1, 0.1, 0.0]
    assert logged["outcome"][0] == CORRECT
    assert charts[f"outcome/{CORRECT}"] == 0.25