"""Unit tests for src/grpo_data.py on the small singer table."""

import sqlite3

from src.grpo_data import easy_to_match_by_luck, make_candidates


class FakeTokenizer:
    """Counts words, so the test needs no download."""
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return " ".join(m["content"] for m in messages)

    def __call__(self, text, add_special_tokens):
        return {"input_ids": text.split()}


def row(i, sql, question="q", db_id="singers"):
    return {"id": f"q{i}", "source": "spider", "db_id": db_id, "messages": [
        {"role": "system", "content": "s"}, {"role": "user", "content": question},
        {"role": "assistant", "content": f"```sql\n{sql}\n```"}]}


def test_keeps_only_suitable_questions(tmp_path):
    folder = tmp_path / "spider" / "singers"
    folder.mkdir(parents=True)
    con = sqlite3.connect(folder / "singers.sqlite")
    con.execute("CREATE TABLE singer (name TEXT, country TEXT, age INTEGER)")
    con.executemany("INSERT INTO singer VALUES (?, ?, ?)",
                    [("Ana", "France", 25), ("Ben", "USA", 41), ("Chloe", "France", 32), ("Dev", "India", 52)])
    con.commit()
    con.close()

    rows = [
        row(0, "SELECT name FROM singer WHERE country = 'France'"),                       # keep
        row(1, "SELECT  name  FROM singer WHERE country = 'France'"),                     # same SQL
        row(2, "SELECT name FROM singer WHERE country = 'Japan'"),                        # no rows
        row(3, "SELECT COUNT(*) FROM singer WHERE country = 'Japan'"),                    # a lone 0
        row(4, "SELECT nope FROM singer"),                                                # fails
        row(5, "SELECT age FROM singer", question="word " * 4000),                        # too long
        row(6, "SELECT name FROM singer", db_id="not_packed"),                            # no database
        row(7, "SELECT COUNT(*) FROM singer WHERE country = 'France'"),                   # keep
    ]
    got = make_candidates(rows, {"spider": {"db_dir": str(tmp_path / "spider")}}, FakeTokenizer(), n=100)
    assert {c["id"] for c in got} == {"q0", "q7"}
    assert all([m["role"] for m in c["prompt"]] == ["system", "user"] for c in got)   # no gold answer inside


def test_easy_results():
    assert easy_to_match_by_luck([(0,)]) and easy_to_match_by_luck([(1,)])
    assert easy_to_match_by_luck([(None,), (None,)])
    assert not easy_to_match_by_luck([(2,)])
    assert not easy_to_match_by_luck([("Ana",), ("Chloe",)])
    assert not easy_to_match_by_luck([(0, "Ana")])