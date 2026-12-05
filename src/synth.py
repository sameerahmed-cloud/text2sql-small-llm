"""
Phase 2.3 — Synthetic training data.

The 7B model (our comparison model) writes NEW question/SQL pairs for the
TRAINING databases. Only pairs that pass three checks are kept:

  1. it runs     the SQL runs read-only, fast (<10 s), and returns real rows
                 (not empty, not just NULL)                       -> filter_candidates
  2. it's new    not a copy of another synthetic pair or of a real training
                 question (same SQL or same question text)        -> filter_candidates
  3. it agrees   "round trip": the 7B answers the new QUESTION alone, with the
                 normal exam prompt; we keep the pair only if that answer
                 returns the same rows as the pair's SQL          -> grade_round_trip
                 This is a check that the question and the SQL say the same thing,
                 which "it runs" can't tell us.

Workflow (GPU only where needed, no databases needed on the GPU):
  CPU  make_gen_prompts(paths, tok)          -> gen_prompts.jsonl
  GPU  generate_texts(llm, gen_prompts...)   -> gen_outputs.jsonl
  CPU  filter_candidates(paths, tok)         -> candidates.jsonl + roundtrip_prompts.jsonl
  GPU  generate_texts(llm, roundtrip...)     -> roundtrip_outputs.jsonl
  CPU  grade_round_trip(paths)               -> synth.jsonl (+ synth_summary.json)
  CPU  build_train_plus_synth()              -> train_plus_synth.jsonl, then
       data_prep.make_chat_files(paths, splits=("train_plus_synth",))

Synthetic pairs are written only for training databases (never val or test),
so the 1.2 split rules still hold.
"""

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from src.data_prep import (DRIVE_PROCESSED, SEED, TRAIN_EXCLUDE_DBS, db_path, read_jsonl,
                           tidy_sql, write_jsonl)

DRIVE_SYNTH = Path("/content/drive/MyDrive/text2sql/data/synthetic")
GEN_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct-AWQ"

PAIRS_PER_CALL = 10       # pairs requested in one answer
CALLS_PER_DB = 3          # 3 answers per database, each shown different example questions
N_STYLE_EXAMPLES = 5      # real questions shown as style examples (questions only, no SQL)
GEN_MAX_TOKENS = 1500     # room for ~10 pairs
MAX_MODEL_LEN = 8192      # same limit as the baselines (fits the 7B AWQ on a T4)
SYNTH_TIMEOUT_S = 10      # stricter than the exam's 30 s: we don't want slow lessons
CAP_PER_DB = 40           # keeps one big database from dominating
CAP_TOTAL = 5000

GEN_SYSTEM = ("You are an expert data analyst. You write realistic questions people would ask "
              "about a database, each with one correct SQLite query that answers it.")


# ---------------------------------------------------------------- step 1: prompts (CPU)
def _gen_user_message(schema, style_questions, is_bird):
    hint_rule = (
        '"evidence" is a short hint that explains any formula, coded value or domain term the '
        'question needs (like "eligible rate = Free Meal Count / Enrollment"), or "" if none.'
        if is_bird else 'Always set "evidence" to "".')
    examples = "\n".join(f"- {q}" for q in style_questions)
    return f"""Database schema:
{schema}

Examples of questions people ask about this database:
{examples}

Write {PAIRS_PER_CALL} NEW questions about this database, different from the examples, each with one correct SQLite query.
Rules:
- Mix difficulty: a few simple ones (one table, a filter), several joining 2-3 tables, several with GROUP BY / aggregation, ORDER BY with LIMIT, or a subquery.
- Use only tables and columns that exist in the schema. Use real values from the sample values in filters.
- SQLite syntax only: strftime() for dates (not YEAR()), CAST(x AS REAL) before dividing, text values in single quotes.
- Every question must have a clear, single correct answer.
- {hint_rule}
Output only JSON Lines: one object per line with keys "question", "evidence", "sql". No numbering, no explanation, no code fences."""


def training_dbs(train_records):
    """(source, db_id) of every database the model may learn from."""
    return sorted({(r["source"], r["db_id"]) for r in train_records
                   if r["db_id"] not in TRAIN_EXCLUDE_DBS})


def make_gen_prompts(paths, tokenizer, in_dir=DRIVE_PROCESSED, out_dir=DRIVE_SYNTH):
    """Build CALLS_PER_DB generation prompts per training database, as final text
    (chat template applied), so the GPU session needs no databases."""
    from src.prompts import get_schema

    train = read_jsonl(Path(in_dir) / "train.jsonl")
    by_db = defaultdict(list)
    for r in train:
        by_db[(r["source"], r["db_id"])].append(r["question"])

    rng = random.Random(SEED)
    rows, skipped = [], []
    for source, db in training_dbs(train):
        schema = get_schema(str(db_path({"source": source, "db_id": db}, paths)))
        for call in range(CALLS_PER_DB):
            qs = rng.sample(by_db[(source, db)], min(N_STYLE_EXAMPLES, len(by_db[(source, db)])))
            messages = [{"role": "system", "content": GEN_SYSTEM},
                        {"role": "user", "content": _gen_user_message(schema, qs, source.startswith("bird"))}]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            n_tokens = len(tokenizer(text)["input_ids"])
            if n_tokens + GEN_MAX_TOKENS > MAX_MODEL_LEN:
                skipped.append(db)
                break  # schema too long for this database: skip it entirely
            rows.append({"key": f"{source}|{db}|{call}", "source": source, "db_id": db,
                         "call": call, "tokens": n_tokens, "text": text})

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(rows, out_dir / "gen_prompts.jsonl")
    print(f"✓ {len(rows)} prompts for {len(rows) // CALLS_PER_DB} databases -> {out_dir / 'gen_prompts.jsonl'}")
    print(f"  skipped (schema too long): {len(skipped)} {sorted(skipped)}")
    return rows


# ---------------------------------------------------------------- GPU: run any prompts
def generate_texts(llm, in_file, out_file, temperature, max_tokens):
    """Answer every prompt in in_file (rows with "key" and "text"); save {key, output}.

    temperature > 0 for writing new pairs (we want variety); 0 for the round trip
    (the same greedy answering as the exam). Each prompt gets its own seed so a
    re-run gives the same outputs.
    """
    import time
    from vllm import SamplingParams

    rows = read_jsonl(in_file)
    params = [SamplingParams(temperature=temperature, top_p=0.95 if temperature else 1.0,
                             max_tokens=max_tokens, seed=SEED + i) for i in range(len(rows))]
    start = time.time()
    outputs = llm.generate([r["text"] for r in rows], params)
    print(f"Generated {len(rows)} answers in {(time.time() - start) / 60:.1f} min")
    write_jsonl([{"key": r["key"], "output": o.outputs[0].text} for r, o in zip(rows, outputs)], out_file)
    print(f"Saved {out_file}")


# ---------------------------------------------------------------- step 2: filter (CPU)
def parse_pairs(text):
    """Pull {"question", "evidence", "sql"} objects out of the model's text.

    Works whether the model wrote one object per line or spread each object over
    several lines (the 7B does the latter): it scans for each '{' and lets the JSON
    decoder read one whole object from there. Broken or cut-off objects (e.g. the
    last one when the answer hit the token limit) are skipped.
    """
    decoder = json.JSONDecoder()
    pairs, i = [], 0
    while True:
        i = text.find("{", i)
        if i == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1            # not a valid object here: keep looking
            continue
        i = end
        if not isinstance(obj, dict):
            continue
        q, sql = str(obj.get("question", "")).strip(), str(obj.get("sql", "")).strip()
        if q and sql:
            pairs.append({"question": q, "evidence": str(obj.get("evidence") or "").strip(), "sql": sql})
    return pairs


def _norm_q(q):
    return " ".join(q.lower().split()).rstrip("?. ")


def _norm_sql(sql):
    return tidy_sql(sql).lower()


def _real_result(rows):
    """True if the result has at least one row with at least one non-NULL value.
    'SELECT SUM(x) ... WHERE <nothing matches>' returns [(None,)]: not a useful lesson."""
    return bool(rows) and any(v is not None for row in rows for v in row)


def filter_candidates(paths, tokenizer, in_dir=DRIVE_PROCESSED, synth_dir=DRIVE_SYNTH):
    """Parse the 7B's outputs; keep pairs that run, return real rows and are new.
    Writes candidates.jsonl and roundtrip_prompts.jsonl (exam prompts for the new questions)."""
    from src.evaluate import run_sql
    from src.prompts import build_prompt

    synth_dir = Path(synth_dir)
    meta = {r["key"]: r for r in read_jsonl(synth_dir / "gen_prompts.jsonl")}
    outputs = read_jsonl(synth_dir / "gen_outputs.jsonl")
    train = read_jsonl(Path(in_dir) / "train.jsonl")

    # what already exists, per database: real questions and real SQL
    seen_q = {(r["source"], r["db_id"], _norm_q(r["question"])) for r in train}
    seen_sql = {(r["source"], r["db_id"], _norm_sql(r["gold_sql"])) for r in train}

    counts = Counter()
    kept, checks = [], []
    for o in outputs:
        m = meta[o["key"]]
        pairs = parse_pairs(o["output"])
        counts["parsed"] += len(pairs)
        for k, p in enumerate(pairs):
            db_key = (m["source"], m["db_id"])
            if not re.match(r"^\s*(select|with)\b", p["sql"], re.I):
                counts["not a SELECT"] += 1
                continue
            if db_key + (_norm_q(p["question"]),) in seen_q:
                counts["duplicate question"] += 1
                continue
            if db_key + (_norm_sql(p["sql"]),) in seen_sql:
                counts["duplicate SQL"] += 1
                continue
            rec = {"id": f"synth-{m['source']}-{m['db_id']}-{m['call']}-{k}", "source": m["source"],
                   "orig_split": "synth", "db_id": m["db_id"], "question": p["question"],
                   "evidence": p["evidence"], "gold_sql": tidy_sql(p["sql"]), "difficulty": ""}
            rows, label, msg = run_sql(db_path(rec, paths), rec["gold_sql"], SYNTH_TIMEOUT_S)
            checks.append({"id": rec["id"], "ok": label is None, "outcome": label or "ok", "error": msg,
                           "rows": len(rows) if rows is not None else None, "seconds": None})
            if label:
                counts[f"failed: {label}"] += 1
                continue
            if not _real_result(rows):
                counts["empty or NULL result"] += 1
                continue
            # mark as seen only once it's kept, so the first good copy wins
            seen_q.add(db_key + (_norm_q(p["question"]),))
            seen_sql.add(db_key + (_norm_sql(p["sql"]),))
            kept.append(rec)
    counts["kept"] = len(kept)

    write_jsonl(kept, synth_dir / "candidates.jsonl")
    # the gold-check cache for these, in the same format as 2.2 (reused by build_train_plus_synth)
    write_jsonl([c for c in checks if c["ok"]], synth_dir / "gold_check_synth.jsonl")

    # exam prompts for the round trip: the frozen prompt, exactly as in the baselines
    rt = []
    for r in kept:
        text = build_prompt(db_path(r, paths), r["question"], r["evidence"], tokenizer)
        rt.append({"key": r["id"], "text": text})
    write_jsonl(rt, synth_dir / "roundtrip_prompts.jsonl")

    print(f"Outputs: {len(outputs)} | pairs parsed: {counts['parsed']}")
    for k, v in counts.most_common():
        if k != "parsed":
            print(f"  {k:28} {v:>6}")
    return dict(counts)


# ---------------------------------------------------------------- step 3: round trip (CPU)
def grade_round_trip(paths, synth_dir=DRIVE_SYNTH, out_file=None):
    """Keep a pair only if the 7B, given just the question, wrote SQL with the same result.
    Then cap per database and in total. Writes synth.jsonl and synth_summary.json."""
    from src.evaluate import grade_one, TIMEOUT_S

    synth_dir = Path(synth_dir)
    cands = read_jsonl(synth_dir / "candidates.jsonl")
    answers = {r["key"]: r["output"] for r in read_jsonl(synth_dir / "roundtrip_outputs.jsonl")}

    from src.evaluate import run_sql

    agree, outcomes = [], Counter()
    for i, r in enumerate(cands, 1):
        g = grade_one(db_path(r, paths), answers.get(r["id"], ""), r["gold_sql"], SYNTH_TIMEOUT_S)
        outcomes[g["outcome"]] += 1
        if g["correct"]:
            # An answer of just 0 (e.g. COUNT that matches nothing) is like an empty
            # result: many wrong queries also return 0, so agreeing proves little.
            rows, _, _ = run_sql(db_path(r, paths), r["gold_sql"], SYNTH_TIMEOUT_S)
            if rows is not None and len(rows) == 1 and list(rows[0]) in ([0], [0.0]):
                outcomes["agree, but answer is just 0 (dropped)"] += 1
                continue
            # Spider questions never have hints; the 7B sometimes wrote one anyway
            # (even one giving away the answer), so blank it to match Spider's style.
            if r["source"] == "spider":
                r = {**r, "evidence": ""}
            agree.append(r)
        if i % 500 == 0:
            print(f"  graded {i}/{len(cands)}")

    # caps: at most CAP_PER_DB per database, CAP_TOTAL overall (random but fixed choice)
    rng = random.Random(SEED)
    by_db = defaultdict(list)
    for r in agree:
        by_db[(r["source"], r["db_id"])].append(r)
    capped = []
    for key in sorted(by_db):
        group = by_db[key]
        capped += rng.sample(group, min(CAP_PER_DB, len(group)))
    if len(capped) > CAP_TOTAL:
        capped = rng.sample(capped, CAP_TOTAL)
    capped.sort(key=lambda r: r["id"])

    out_file = Path(out_file or synth_dir / "synth.jsonl")
    write_jsonl(capped, out_file)
    summary = {"candidates": len(cands), "round_trip_outcomes": dict(outcomes.most_common()),
               "agreed": len(agree), "kept_after_caps": len(capped),
               "databases": len({(r["source"], r["db_id"]) for r in capped}),
               "by_source": dict(Counter(r["source"] for r in capped)),
               "caps": {"per_db": CAP_PER_DB, "total": CAP_TOTAL}}
    (synth_dir / "synth_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"✓ Round trip: {len(agree)}/{len(cands)} agree ({100 * len(agree) / max(1, len(cands)):.0f}%) "
          f"-> {len(capped)} kept after caps, {summary['databases']} databases -> {out_file}")
    print("  round-trip outcomes:", summary["round_trip_outcomes"])
    return summary


def show_samples(n=30, synth_file=None, seed=SEED):
    """Print n random synthetic pairs for checking by hand (plan: spot-check 30)."""
    rows = read_jsonl(synth_file or DRIVE_SYNTH / "synth.jsonl")
    for i, r in enumerate(random.Random(seed).sample(rows, min(n, len(rows))), 1):
        print(f"\n[{i}] {r['source']}/{r['db_id']}  ({r['id']})")
        print(f"  Q: {r['question']}")
        if r["evidence"]:
            print(f"  Hint: {r['evidence']}")
        print(f"  SQL: {r['gold_sql']}")


# ---------------------------------------------------------------- step 4: combine (CPU)
def build_train_plus_synth(in_dir=DRIVE_PROCESSED, synth_dir=DRIVE_SYNTH):
    """Write train_plus_synth.jsonl (real train + synthetic) and a ready-made gold-check
    cache for it, so make_chat_files(paths, splits=("train_plus_synth",)) re-runs nothing."""
    in_dir, synth_dir = Path(in_dir), Path(synth_dir)
    train = read_jsonl(in_dir / "train.jsonl")
    synth = read_jsonl(synth_dir / "synth.jsonl")
    write_jsonl(train + synth, in_dir / "train_plus_synth.jsonl")

    synth_ids = {r["id"] for r in synth}
    cache = read_jsonl(in_dir / "gold_check_train.jsonl") + \
        [c for c in read_jsonl(synth_dir / "gold_check_synth.jsonl") if c["id"] in synth_ids]
    write_jsonl(cache, in_dir / "gold_check_train_plus_synth.jsonl")
    print(f"✓ train_plus_synth.jsonl: {len(train)} real + {len(synth)} synthetic = {len(train) + len(synth)}")