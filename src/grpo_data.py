"""
Phase 4.1 — Choose the questions GRPO will practice on.

make_candidates(rows, paths, tokenizer) starts from sft_train.jsonl (so no validation
or test question can get in) and keeps questions that suit GRPO:

  1. the database is in the Kaggle pack (100 MB or smaller)
  2. the gold SQL runs quickly, because the GPU waits while queries run
  3. the gold SQL returns rows, or any broken filter would score 1.0
  4. the gold result is not a single 0, 1 or empty value: too easy to match by luck
  5. the prompt is short enough for several attempts to fit in GPU memory
  6. the same SQL on the same database is used only once

Then it draws a varied sample: mostly BIRD, with a maximum per database.

Kaggle use (CPU is enough):
    candidates = make_candidates(rows, unpack_dbs(), tokenizer)
"""

import random
from collections import Counter

from src.data_prep import SEED, db_path
from src.evaluate import extract_sql, run_sql
from src.rewards import reads_a_table

HF_CANDIDATES = "grpo/candidates.jsonl"
MAX_GOLD_SECONDS = 1
MAX_PROMPT_TOKENS = 3072    # 4 attempts x (3,072 + 256) tokens is below what SFT fitted (2 x 8,192)
EASY_VALUES = (None, 0, 1, "")


def easy_to_match_by_luck(rows):
    """True for results a wrong query could easily return: nothing but NULLs, or one lone 0, 1 or ''."""
    if all(value is None for row in rows for value in row):
        return True
    return len(rows) == 1 and len(rows[0]) == 1 and rows[0][0] in EASY_VALUES


def prompt_tokens(messages, tokenizer):
    """Length of the prompt exactly as the model reads it (chat template included)."""
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def make_candidates(rows, paths, tokenizer, n=3000, bird_share=0.7, max_per_db=60, seed=SEED):
    """Filter sft_train rows and return about n candidates in the format GRPOTrainer reads."""
    dropped, seen, pool = Counter(), set(), []
    for i, r in enumerate(rows, 1):
        if i % 2000 == 0:
            print(f"  checked {i}/{len(rows)}")
        gold = extract_sql(r["messages"][-1]["content"])
        key = (r["source"], r["db_id"], " ".join(gold.lower().split()))
        db = db_path(r, paths) if r["source"] in paths else None

        if db is None or not db.exists():
            dropped["database not packed"] += 1
            continue
        if key in seen:
            dropped["same SQL already used"] += 1
            continue
        result, error, _ = run_sql(db, gold, MAX_GOLD_SECONDS)
        if error:
            dropped["gold slow or failed"] += 1
        elif not result:
            dropped["gold returns no rows"] += 1
        elif easy_to_match_by_luck(result) or not reads_a_table(db, gold):
            dropped["easy to match by luck"] += 1
        elif (length := prompt_tokens(r["messages"][:-1], tokenizer)) > MAX_PROMPT_TOKENS:
            dropped["prompt too long"] += 1
        else:
            seen.add(key)
            pool.append({"id": r["id"], "source": r["source"], "db_id": r["db_id"],
                         "prompt": r["messages"][:-1],      # system + user; the gold answer is left out
                         "gold_sql": gold,                  # only the reward function sees this
                         "prompt_tokens": length})

    print(f"\n{len(rows)} questions in, {len(pool)} suitable")
    for reason, k in dropped.most_common():
        print(f"  dropped {k:>5}  {reason}")

    random.Random(seed).shuffle(pool)
    target = {"bird_train": round(n * bird_share)}
    target["spider"] = n - target["bird_train"]
    chosen, per_db, per_source = [], Counter(), Counter()
    for c in pool:
        db = (c["source"], c["db_id"])
        if per_source[c["source"]] < target[c["source"]] and per_db[db] < max_per_db:
            chosen.append(c)
            per_db[db] += 1
            per_source[c["source"]] += 1

    lengths = sorted(c["prompt_tokens"] for c in chosen)
    print(f"\n✓ {len(chosen)} candidates {dict(per_source)} from {len(per_db)} databases")
    if lengths:
        print(f"  prompt tokens: middle {lengths[len(lengths) // 2]}, longest {lengths[-1]}")
    return chosen