"""
Phase 4.1 — The reward function for GRPO: turns each generated answer into one number.

  1.0   returns the same rows as the gold SQL
  0.1   runs on real tables, but returns different rows
  0.0   error, timeout, no SQL, or a query that never reads a table (SELECT 1, SELECT 2)
 -0.1   added on top if the answer is not inside a ```sql block

It uses the exam's own code (extract_sql, run_sql, same_result), so the exam and the
reward agree on what "same rows" means. Like the exam, it only compares rows: it does
NOT judge whether the query makes sense. It is stricter than the exam in two ways:
a query that reads no table gets nothing even if it guesses the right value, and the
time limit is shorter.

Training use (Kaggle):
    from src.train_dbs import unpack_dbs
    from src.rewards import make_sql_reward
    reward = make_sql_reward(unpack_dbs())
    GRPOTrainer(..., reward_funcs=[reward])
The training dataset needs the columns: source, db_id, gold_sql.
"""

import re
from collections import Counter
from functools import lru_cache

from src.data_prep import db_path
from src.evaluate import (CORRECT, GOLD_ERROR, NO_SQL, WRONG_RESULT,
                          extract_sql, run_sql, same_result)

R_CORRECT = 1.0
R_RUNS = 0.1
R_FAIL = 0.0
FORMAT_PENALTY = 0.1
REWARD_TIMEOUT_S = 5     # shorter than the exam's 30 s: the GPU waits while queries run

NO_TABLE = "reads no table"   # extra outcome label, used only for rewards


def has_sql_block(text):
    """True if the answer holds a complete ```sql ... ``` block, as the prompt asks."""
    return re.search(r"```sql\s.*?```", text, re.S | re.I) is not None


def reads_a_table(db_file, sql):
    """True if SQLite would open at least one table to answer this query.
    EXPLAIN lists the query's internal steps without running it; reading a table
    always needs an 'OpenRead' step. SELECT 1 has none."""
    steps, error, _ = run_sql(db_file, "EXPLAIN " + sql, REWARD_TIMEOUT_S)
    return not error and any(step[1] == "OpenRead" for step in steps)


@lru_cache(maxsize=256)
def _gold_rows(db_file, gold_sql):
    """Run the gold SQL once and remember it: every attempt in a group needs the same rows."""
    return run_sql(db_file, gold_sql, REWARD_TIMEOUT_S)


def score_one(db_file, text, gold_sql):
    """Score one answer. Returns (reward, outcome label)."""
    text = text or ""
    gold, gold_error, _ = _gold_rows(str(db_file), gold_sql)
    if gold_error:
        # Not the model's fault. The whole group gets the same 0.0, so every
        # advantage is 0 and the model learns nothing from this question.
        return 0.0, GOLD_ERROR

    sql = extract_sql(text)
    if not sql:
        reward, outcome = R_FAIL, NO_SQL
    else:
        rows, error, _ = run_sql(db_file, sql, REWARD_TIMEOUT_S)
        if error:
            reward, outcome = R_FAIL, error
        elif not reads_a_table(db_file, sql):
            reward, outcome = R_FAIL, NO_TABLE
        elif same_result(rows, gold):
            reward, outcome = R_CORRECT, CORRECT
        else:
            reward, outcome = R_RUNS, WRONG_RESULT

    if not has_sql_block(text):
        reward -= FORMAT_PENALTY
    return round(reward, 2), outcome


def make_sql_reward(paths):
    """Build the function TRL calls. paths comes from train_dbs.unpack_dbs()."""

    def sql_reward(completions, source, db_id, gold_sql, log_extra=None, log_metric=None, **kwargs):
        """TRL passes one list per argument, with one entry per answer."""
        results = []
        for completion, src, db, gold in zip(completions, source, db_id, gold_sql):
            # chat-format prompts give [{"role": "assistant", "content": "..."}]; plain prompts a string
            text = completion if isinstance(completion, str) else completion[-1]["content"]
            results.append(score_one(db_path({"source": src, "db_id": db}, paths), text, gold))

        outcomes = [outcome for _, outcome in results]
        if log_extra:                       # adds a column to the logged table of answers
            log_extra("outcome", outcomes)
        if log_metric:                      # adds charts: share of each outcome (watched in 4.3)
            counts = Counter(outcomes)
            for name in (CORRECT, WRONG_RESULT, NO_TABLE, GOLD_ERROR):
                log_metric(f"outcome/{name}", counts[name] / len(outcomes))
        return [reward for reward, _ in results]

    return sql_reward