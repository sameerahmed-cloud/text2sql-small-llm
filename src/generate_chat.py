"""Generate SQL answers from a chat-format file whose prompts are already built
(e.g. sft_val.jsonl), so no databases are needed. Use it on Kaggle.

    python -m src.generate_chat --model /kaggle/working/models/sft-r16-merged \
        --chat-file /kaggle/working/data/processed/sft_val.jsonl \
        --out /kaggle/working/preds/sft-r16-val.json

Why this exists: src/generate.py builds each prompt from the SQLite database,
and the databases live on Colab, not Kaggle. The prompts inside sft_val.jsonl
were built in Phase 2 with the same build_messages() the exam uses, so we
reuse them. Settings match the baselines: vLLM, float16, greedy (temperature 0),
256 new tokens, 8,192-token limit. Output format matches generate.py:
a JSON object {question id: answer text}, ready for evaluate.evaluate().
"""
import argparse
import json
import time
from pathlib import Path

from src.generate import MAX_NEW_TOKENS, load_model


def generate_from_chat(llm, rows, out_file=None, max_new_tokens=MAX_NEW_TOKENS):
    from vllm import SamplingParams

    tok = llm.get_tokenizer()
    prompts = []
    for r in rows:
        msgs = r["messages"]
        assert msgs[-1]["role"] == "assistant", "expected the gold answer as the last message"
        # Everything except the gold answer + the 'assistant' header: what the model sees.
        prompts.append(tok.apply_chat_template(msgs[:-1], tokenize=False,
                                               add_generation_prompt=True))

    # Same safety check as generate.py: fail before generating if a prompt is too long.
    limit = getattr(llm, "t2s_max_len", 8192)
    longest = max(len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts)
    print(f"[generate] {len(prompts)} prompts, longest {longest} tokens, limit {limit}")
    if longest + max_new_tokens > limit:
        raise ValueError(f"Longest prompt ({longest}) + {max_new_tokens} new tokens > {limit}")

    t0 = time.time()
    outs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=max_new_tokens))
    preds = {r["id"]: o.outputs[0].text for r, o in zip(rows, outs)}
    print(f"[generate] {len(preds)} answers in {(time.time() - t0) / 60:.1f} min")

    if out_file:
        Path(out_file).parent.mkdir(parents=True, exist_ok=True)
        Path(out_file).write_text(json.dumps(preds, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"[generate] saved {out_file}")
    return preds


if __name__ == "__main__":
    from src.data_prep import read_jsonl

    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="HF model id or local merged-model folder")
    p.add_argument("--chat-file", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0, help="only the first N rows (quick test)")
    a = p.parse_args()

    rows = read_jsonl(a.chat_file)
    if a.limit:
        rows = rows[: a.limit]
    llm = load_model(a.model)
    generate_from_chat(llm, rows, a.out)