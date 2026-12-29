"""Unit test for src/grpo_probe.py: attempts are counted correctly on the singer table."""

import sqlite3

from src.grpo_probe import choose_final, report, score_attempts


def test_counts_right_and_wrong_attempts(tmp_path, capsys):
    folder = tmp_path / "spider" / "singers"
    folder.mkdir(parents=True)
    con = sqlite3.connect(folder / "singers.sqlite")
    con.execute("CREATE TABLE singer (name TEXT, country TEXT, age INTEGER)")
    con.executemany("INSERT INTO singer VALUES (?, ?, ?)",
                    [("Ana", "France", 25), ("Ben", "USA", 41), ("Chloe", "France", 32), ("Dev", "India", 52)])
    con.commit()
    con.close()

    gold = "SELECT COUNT(*) FROM singer WHERE country = 'France'"
    right = f"```sql\n{gold}\n```"
    wrong = "```sql\nSELECT COUNT(*) FROM singer\n```"
    broken = "```sql\nSELECT nation FROM singer\n```"
    groups = {"mixed": [right, wrong, broken, right], "easy": [right] * 4, "hard": [wrong] * 3 + [broken]}
    candidates = [{"id": i, "source": "spider", "db_id": "singers", "gold_sql": gold} for i in groups]
    attempts = [{"id": i, "attempts": a} for i, a in groups.items()]

    scored = score_attempts(candidates, attempts, {"spider": {"db_dir": str(tmp_path / "spider")}})
    by_id = {s["id"]: s for s in scored}
    assert by_id["mixed"]["rewards"] == [1.0, 0.1, 0.0, 1.0]
    assert {i: s["n_correct"] for i, s in by_id.items()} == {"mixed": 2, "easy": 4, "hard": 0}

    report(scored)
    line = next(l for l in capsys.readouterr().out.splitlines() if l.startswith("spider"))
    assert line.split()[1:] == ["3", "1", "1", "1"]     # questions, always wrong, mixed, always right


def test_final_set_keeps_only_2_to_6_correct():
    candidates = [{"id": k, "source": "spider", "db_id": "singers", "prompt_tokens": 10} for k in range(9)]
    scored = [{"id": k, "n_correct": k} for k in range(9)]        # question k was right k times out of 8
    assert [c["id"] for c in choose_final(candidates, scored)] == [2, 3, 4, 5, 6]