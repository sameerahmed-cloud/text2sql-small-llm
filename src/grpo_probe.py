"""
Phase 4.1 (3b) — Let the SFT model try each candidate question several times.

GRPO learns only from questions where some attempts score better than others. This finds them:

  1. GPU:  generate 8 attempts per question, with randomness (temperature 1.0, TRL's default)
        python -m src.grpo_probe --model <merged model folder> \
            --candidates /tmp/candidates.jsonl --out /tmp/attempts.jsonl
  2. CPU:  score every attempt with the GRPO reward function
        scored = score_attempts(candidates, attempts, paths)
        report(scored)
  3. CPU:  keep the questions the model is unsure about
        final = choose_final(candidates, scored)
"""

import argparse
import time
from collections import Counter

from src.data_prep import SEED, db_path, read_jsonl, write_jsonl
from src.evaluate import CORRECT
from src.rewards import score_one

HF_ATTEMPTS = "grpo/attempts_sft-r64.jsonl"
HF_SCORED = "grpo/scored_sft-r64.jsonl"
HF_FINAL = "grpo/grpo_train.jsonl"       # the questions step 4.2 trains on
ATTEMPTS = 8


def generate_attempts(llm, candidates, out_file, n=ATTEMPTS, temperature=1.0):
    """Write one line per question: {"id": ..., "attempts": [n answers]}."""
    from vllm import SamplingParams
    from src.generate import MAX_NEW_TOKENS

    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template(c["prompt"], tokenize=False, add_generation_prompt=True)
               for c in candidates]
    start = time.time()
    outs = llm.generate(prompts, SamplingParams(n=n, temperature=temperature,
                                                max_tokens=MAX_NEW_TOKENS, seed=SEED))
    write_jsonl([{"id": c["id"], "attempts": [a.text for a in o.outputs]}
                 for c, o in zip(candidates, outs)], out_file)
    print(f"✓ {len(outs)} questions x {n} attempts in {(time.time() - start) / 60:.1f} min -> {out_file}")


def score_attempts(candidates, attempts, paths):
    """Score every attempt. Identical answers to one question are run only once."""
    answers = {a["id"]: a["attempts"] for a in attempts}
    scored, start = [], time.time()
    for i, c in enumerate(candidates, 1):
        db, cache, results = db_path(c, paths), {}, []
        for text in answers[c["id"]]:
            if text not in cache:
                cache[text] = score_one(db, text, c["gold_sql"])
            results.append(cache[text])
        scored.append({"id": c["id"], "source": c["source"], "db_id": c["db_id"],
                       "rewards": [reward for reward, _ in results],
                       "outcomes": [outcome for _, outcome in results],
                       "n_correct": sum(outcome == CORRECT for _, outcome in results)})
        if i % 500 == 0:
            print(f"  scored {i}/{len(candidates)} questions ({(time.time() - start) / 60:.1f} min)")
    return scored


def report(scored):
    """How many questions are always wrong, mixed, or always right?"""
    n = len(scored[0]["rewards"])
    print(f"{'':12} {'questions':>9} {'always wrong':>13} {'mixed':>7} {'always right':>13}")
    for name in ("bird_train", "spider", "all"):
        group = [s for s in scored if name in ("all", s["source"])]
        wrong = sum(s["n_correct"] == 0 for s in group)
        right = sum(s["n_correct"] == n for s in group)
        print(f"{name:12} {len(group):>9} {wrong:>13} {len(group) - wrong - right:>7} {right:>13}")

    print(f"\nCorrect attempts out of {n}  ->  number of questions")
    counts = Counter(s["n_correct"] for s in scored)
    for k in range(n + 1):
        print(f"  {k}: {counts[k]:>5}")

    outcomes = Counter(o for s in scored for o in s["outcomes"])
    total = sum(outcomes.values())
    print("\nAll attempts by outcome")
    for outcome, k in outcomes.most_common():
        print(f"  {outcome:24} {k:>6}  {100 * k / total:.1f}%")


def choose_final(candidates, scored, min_correct=2, max_correct=6):
    """Keep questions with 2 to 6 correct attempts out of 8.
    0 and 8: every attempt is wrong or every attempt is right, so little or nothing to compare.
    1 and 7: a small training group would often have no mix, and a single hit may be luck."""
    n_correct = {s["id"]: s["n_correct"] for s in scored}
    final = [{**c, "n_correct": n_correct[c["id"]]} for c in candidates
             if min_correct <= n_correct[c["id"]] <= max_correct]
    lengths = sorted(c["prompt_tokens"] for c in final)
    print(f"✓ {len(final)} GRPO questions {dict(Counter(c['source'] for c in final))} "
          f"from {len({(c['source'], c['db_id']) for c in final})} databases")
    print(f"  prompt tokens: middle {lengths[len(lengths) // 2]}, longest {lengths[-1]}")
    return final


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="local merged-model folder")
    p.add_argument("--candidates", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0, help="only the first N questions (quick test)")
    a = p.parse_args()

    from src.generate import load_model
    rows = read_jsonl(a.candidates)
    if a.limit:
        rows = rows[: a.limit]
    generate_attempts(load_model(a.model), rows, a.out)