# Data card

Training and evaluation data for **text2sql-small-llm**: teaching a small model
(Qwen2.5-Coder-1.5B-Instruct) to turn English questions into SQLite queries.
Every number below comes from a script in `src/` and a receipt file in `data/processed/`.

## Sources

| Dataset | Used for | Questions | Databases | License |
| --- | --- | --- | --- | --- |
| BIRD train | training / validation | 9,428 | 69 | CC BY-SA 4.0 |
| BIRD dev | **main test set** (`test_bird`) | 1,534 | 11 | CC BY-SA 4.0 |
| Spider train | training / validation | 7,000 | 140 | CC BY-SA 4.0 |
| Spider dev | second test set (`test_spider`) | 1,034 | 20 | CC BY-SA 4.0 |

Downloaded from the official sources; sizes and SHA-256 checksums are in
[`raw_manifest.json`](raw_manifest.json). Each question comes with a real SQLite
database, so every SQL query can be executed and checked.

## Splits (step 1.2, `data_prep.make_splits`)

**Rule: every database is in exactly one split**, so the model is always tested on
databases it has never seen.

- **Test:** the official dev sets, never changed.
- **Leak removal:** training databases that duplicate a test database were removed:
  same name, schema similarity (Jaccard over `table.column`) ≥ 0.5, or containment ≥ 0.8.
  Removed: `bird_train/world` (= `spider/world_1`), `spider/formula_1` (= `bird_dev/formula_1`),
  `spider/soccer_1` (a cut-down copy of `bird_dev/european_football_2`).
- **Validation:** whole training databases held out, ~10% of questions, chosen separately
  for BIRD and Spider (seed 42).

| Split | Questions | Databases |
| --- | --- | --- |
| train | 14,601 | 181 |
| val | 1,634 | 25 |
| test_bird | 1,534 | 11 |
| test_spider | 1,034 | 20 |

Receipt: [`processed/split_summary.json`](processed/split_summary.json).

## Training files (steps 2.1–2.2, `data_prep.make_chat_files`)

Each example is a chat conversation: **system** + **user** (the frozen exam prompt from
`src/prompts.py`: schema with sample values, BIRD hint, question, instruction) +
**assistant** (the gold SQL in a ```sql block). The training text starts with exactly the
prompt the model sees at test time (checked with `check_chat_file`).

Filtering, in order:

| Step | train | val |
| --- | --- | --- |
| Questions in | 14,601 | 1,634 |
| Excluded databases: `works_cycles` (schema ~22k tokens, can't fit) | −474 | 0 |
| Excluded databases: `retail_world` (gold SQL uses tables/columns the database file doesn't have: `Order Details`, `Territories`, `CompanyName`…; 330 of 373 fail) | −373 | 0 |
| Gold SQL fails (run read-only, 30 s limit, the exam's own `run_sql`): 11 unknown table/column, 2 other errors, 23 timeouts (train); 6 timeouts (val) | −36 | −6 |
| **Final** | **13,718** | **1,628** |

- Gold SQL that **runs but returns no rows** is kept (448 train, 60 val): it's valid SQL.
- **Tidying:** runs of spaces/newlines outside quotes squashed into one space, trailing `;`
  dropped (4,978 train queries changed). Checked: 200 random tidied queries per file return
  exactly the same rows as the originals.
- **Not checked:** whether each gold query is *correct* for its question. That can't be
  checked automatically; some label noise from the source datasets remains.

Files (on Drive, rebuilt by the scripts): `sft_train.jsonl` (73 MB), `sft_val.jsonl` (10 MB).
Receipt: [`processed/sft_summary.json`](processed/sft_summary.json), listing every dropped question.

## Synthetic data (step 2.3, `src/synth.py`)

Extra question/SQL pairs written by **Qwen2.5-Coder-7B-Instruct-AWQ** for the
**training databases only** (never validation or test).

1. **Generate:** 3 prompts per training database (schema + 5 real questions as style
   examples, no SQL), 10 pairs each, temperature 0.9. 178 databases (`baseball_1` skipped:
   schema too long). 534 prompts → 5,059 pairs parsed.
2. **It runs and is new:** SQL run read-only with a 10 s limit; dropped if it errors
   (325 unknown table/column, 66 other, 41 syntax, 41 timeout), returns no rows or only
   NULL (626), or duplicates a real or synthetic question/SQL (87) → **3,873**.
3. **Round trip:** the 7B answers each new question from scratch with the normal exam
   prompt (greedy). A pair is kept only if both SQL queries return the same rows
   (the exam grader's rule): 3,057 agree (79%). Then dropped if the answer is just `0`
   (many wrong queries also return 0) → **2,812 pairs, 177 databases**. Hints removed from
   Spider pairs (Spider has no hints). Cap: 40 per database (not reached).
4. **Hand check:** 30 random pairs read by hand: **2 wrong** (wrong column used; only part of
   the asked-for answer returned), 1 correct SQL with a hint that gave away the answer
   (Spider hints were removed afterwards). Known limit: the same model writes and checks
   each pair, so it can make the same mistake twice.

Files: `data/synthetic/synth.jsonl` (Drive) and `sft_train_plus_synth.jsonl`
(13,718 real + 2,812 synthetic = **16,530** examples, 83 MB).
Released under CC BY-SA 4.0, like the databases they are built on.

## Leakage check (step 2.4, `data_prep.check_leakage`)

Run on the exact training files before every training run.

- Databases shared between training/validation and test: **0**
- Databases shared between training and validation: **0**
- Questions worded identically to a test question: **6** (e.g. "How many players are there?"),
  all on *different* databases, so with different tables and answers. Near-identical
  (TF-IDF similarity ≥ 0.9): **0**.

Receipt: [`processed/leakage_report.json`](processed/leakage_report.json).

## How to rebuild

```python
from src.get_data import download_all, unpack_all     # 1.1
from src.data_prep import make_splits, make_chat_files, check_leakage
paths = unpack_all(include_bird_train=True)
make_splits(paths)                                      # 1.2
make_chat_files(paths)                                  # 2.1 + 2.2
# 2.3: see notebooks/02_synthetic.ipynb (CPU, Colab) + 02_synthetic_kaggle.ipynb (GPU, Kaggle)
check_leakage()                                         # 2.4
```