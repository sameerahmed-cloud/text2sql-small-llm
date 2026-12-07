"""Supervised fine-tuning (SFT) with Unsloth QLoRA + TRL SFTTrainer.

One script for every SFT run in Phase 3:
  python -m src.train_sft --debug                 # 3.1 smoke run (0.5B, 200 examples, 40 steps)
  python -m src.train_sft --probe --model Qwen/Qwen2.5-Coder-1.5B-Instruct --max-seq-length 8192
                                                  # 3.1 memory probe: does the longest example fit?
  python -m src.train_sft --config configs/sft_r16.yaml   # 3.2 real run

Run it from the repo root on Kaggle (GPU T4). It expects the chat files from
Phase 2 in --data-dir (pull them from the HF bridge repo first; see notebook 03).

Design choices (why the code looks like this):
- We tokenize ourselves and build `labels` with -100 on the prompt, so the loss
  is computed ONLY on the assistant's SQL. We don't depend on library defaults
  for this, and `check_masking()` proves it on a real batch before training.
- Examples longer than max_seq_length are SKIPPED, never truncated (a cut-off
  SQL answer would teach the model to stop mid-query).
- Checkpoints are uploaded to a private HF model repo after every save, so a
  dead Kaggle session can resume with --resume.
"""
import os

# Kaggle gives two T4s. Unsloth trains on one GPU; hiding the second avoids
# accidental multi-GPU (DataParallel) errors. Must happen before torch is imported.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import dataclasses
import json
import math
import random
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------- settings
# Defaults = the plan's 3.2 starting settings. --debug and --probe override some.
DEFAULTS = {
    "model": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "train_file": "sft_train.jsonl",
    "val_file": "sft_val.jsonl",
    "data_dir": "/kaggle/working/data/processed",
    "out_dir": "/kaggle/working/runs",
    "run_name": "sft-r16",
    "hub_repo": "text2sql-sft-runs",      # private model repo; one folder per run
    "max_seq_length": 8192,
    "lora_r": 16,
    "lora_alpha": 16,
    "lr": 2e-4,
    "epochs": 1,
    "max_steps": -1,                      # -1 = use epochs
    "batch_size": 2,
    "grad_accum": 8,
    "warmup_ratio": 0.03,
    "save_steps": 200,
    "eval_steps": 200,
    "logging_steps": 10,
    "train_limit": 0,                     # 0 = all examples
    "val_limit": 400,                     # eval loss on a fixed subset (full val is slow)
    "seed": 42,
}
DEBUG = {
    "model": "Qwen/Qwen2.5-Coder-0.5B-Instruct",
    "run_name": "debug",
    "train_limit": 200,
    "val_limit": 50,
    "max_steps": 40,
    "grad_accum": 4,
    "save_steps": 20,
    "eval_steps": 10,
    "logging_steps": 1,
}
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",   # attention
                "gate_proj", "up_proj", "down_proj"]      # MLP


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="YAML file whose keys override the defaults")
    p.add_argument("--debug", action="store_true", help="tiny smoke run (0.5B, 200 examples)")
    p.add_argument("--probe", action="store_true",
                   help="memory test: a few steps on the LONGEST examples that fit, no saving")
    p.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    p.add_argument("--resume", action="store_true",
                   help="continue from the latest checkpoint (local first, else the Hub)")
    p.add_argument("--from-hub", action="store_true", help="with --resume: always use the Hub copy")
    p.add_argument("--stop-after", type=int, default=0,
                   help="simulate a crash after this step (to test --resume)")
    p.add_argument("--skip-leak-check", action="store_true", help="only for --probe")
    # Any default can be overridden on the command line, e.g. --max-seq-length 6144
    for key, value in DEFAULTS.items():
        p.add_argument("--" + key.replace("_", "-"), type=type(value), default=None)
    args = p.parse_args()

    cfg = dict(DEFAULTS)
    if args.debug:
        cfg.update(DEBUG)
    if args.config:
        import yaml
        cfg.update(yaml.safe_load(Path(args.config).read_text()) or {})
    for key in DEFAULTS:                      # command line wins over everything
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
    if args.probe:
        cfg.update(run_name=cfg["run_name"] + f"-probe{cfg['max_seq_length']}",
                   grad_accum=1, max_steps=4, val_limit=0)
    return args, cfg


# ---------------------------------------------------------------- data
def tokenize_example(tokenizer, messages):
    """Turn one chat example into input_ids + labels.

    labels = -100 for every prompt token (system + user + the 'assistant' header),
    so the loss only measures how well the model writes the SQL answer and the
    end-of-turn token <|im_end|> (which teaches it when to STOP).
    """
    prompt_text = tokenizer.apply_chat_template(messages[:-1], tokenize=False,
                                                add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(messages, tokenize=False)
    if not full_text.startswith(prompt_text):
        raise ValueError("Chat template: prompt is not a prefix of the full conversation")

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("Tokens of the prompt changed when the answer was added")

    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}


def load_split(path, tokenizer, max_len, limit=0, seed=42, longest=0, name="train"):
    """Read a chat JSONL, tokenize, and SKIP (never truncate) examples over max_len.

    limit>0  : keep a random sample of `limit` examples that fit (debug / val subset)
    longest>0: keep the `longest` longest examples that fit (memory probe)
    Returns (examples, stats).
    """
    from src.data_prep import read_jsonl
    rows = read_jsonl(path)
    if limit and not longest:
        # Tokenizing 13k long prompts takes a while; for a small sample,
        # shuffle first and only tokenize what we need (2x to allow for skips).
        random.Random(seed).shuffle(rows)
        rows = rows[: limit * 2]

    examples, lengths = [], []
    for r in rows:
        ex = tokenize_example(tokenizer, r["messages"])
        n = len(ex["input_ids"])
        lengths.append(n)
        if n <= max_len:
            ex["id"] = r.get("id")
            examples.append(ex)

    if longest:
        examples = sorted(examples, key=lambda e: len(e["input_ids"]), reverse=True)[:longest]
    elif limit:
        examples = examples[:limit]

    lengths.sort()
    stats = {
        "file": str(path), "read": len(rows), "kept": len(examples),
        "skipped_over_limit": sum(n > max_len for n in lengths),
        "p50": lengths[len(lengths) // 2] if lengths else 0,
        "p95": lengths[int(len(lengths) * 0.95)] if lengths else 0,
        "max": lengths[-1] if lengths else 0,
        "over_4096": sum(n > 4096 for n in lengths),
        "over_6144": sum(n > 6144 for n in lengths),
        "over_8192": sum(n > 8192 for n in lengths),
    }
    print(f"[data] {name}: read {stats['read']}, kept {stats['kept']}, "
          f"skipped {stats['skipped_over_limit']} over {max_len} tokens | "
          f"length p50 {stats['p50']} / p95 {stats['p95']} / max {stats['max']}")
    return examples, stats


class PadCollator:
    """Pad a batch to its longest sequence. Labels are padded with -100 (ignored)."""

    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        import torch
        width = max(len(b["input_ids"]) for b in batch)
        def pad(key, value):
            return torch.tensor([b[key] + [value] * (width - len(b[key])) for b in batch])
        return {"input_ids": pad("input_ids", self.pad_id),
                "attention_mask": pad("attention_mask", 0),
                "labels": pad("labels", -100)}


def check_masking(trainer, tokenizer, raw_example):
    """Prove the loss is on the SQL answer only, using a REAL batch from the trainer.

    If a library version ignored our labels and trained on the whole prompt,
    this fails loudly before any GPU time is spent.
    """
    ex = raw_example
    answer = tokenizer.decode([t for t in ex["labels"] if t != -100])
    print(f"[mask] trained part of example 1:\n{answer!r}")
    assert answer.lstrip().startswith("```sql"), "Trained part should start with the ```sql answer"
    assert "<|im_start|>user" not in answer, "Prompt tokens leaked into the loss"

    batch = next(iter(trainer.get_train_dataloader()))
    trained = int((batch["labels"] != -100).sum())
    total = int(batch["attention_mask"].sum())
    print(f"[mask] real batch: {trained} of {total} tokens carry loss ({trained / total:.1%})")
    assert 0 < trained < total * 0.5, "Masking looks wrong: the loss covers too much of the prompt"
    print("✓ Loss is on the SQL answer only")


# ---------------------------------------------------------------- hub helpers
def hub_repo_id(name):
    from huggingface_hub import HfApi
    from src.hub import hf_token
    api = HfApi(token=hf_token())
    repo_id = name if "/" in name else f"{api.whoami()['name']}/{name}"
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    return repo_id


def upload_folder(local, repo_id, path_in_repo):
    """Blocking upload, so a crash right after a save can't lose the checkpoint."""
    from huggingface_hub import HfApi
    from src.hub import hf_token
    HfApi(token=hf_token()).upload_folder(folder_path=str(local), repo_id=repo_id,
                                          path_in_repo=path_in_repo, repo_type="model")


def find_resume_checkpoint(out_dir, repo_id, run_name, from_hub):
    """Latest local checkpoint-N folder, else the Hub's <run>/last-checkpoint."""
    local = sorted(Path(out_dir).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    if local and not from_hub:
        print(f"[resume] using local {local[-1]}")
        return str(local[-1])
    from huggingface_hub import snapshot_download
    from src.hub import hf_token
    dest = Path(out_dir) / "hub_resume"
    snapshot_download(repo_id, repo_type="model", token=hf_token(), local_dir=str(dest),
                      allow_patterns=[f"{run_name}/last-checkpoint/*"])
    ckpt = dest / run_name / "last-checkpoint"
    if (ckpt / "trainer_state.json").exists():
        step = json.loads((ckpt / "trainer_state.json").read_text())["global_step"]
        print(f"[resume] using Hub checkpoint at step {step}: {repo_id}/{run_name}/last-checkpoint")
        return str(ckpt)
    print("[resume] no checkpoint found; starting from scratch")
    return None


def make_config(cls, **kwargs):
    """Build SFTConfig, dropping arguments this library version doesn't know
    (argument names change between TRL releases), and say which were dropped."""
    known = {f.name for f in dataclasses.fields(cls)}
    dropped = sorted(set(kwargs) - known)
    if dropped:
        print(f"⚠ this TRL version ignores: {dropped}")
    return cls(**{k: v for k, v in kwargs.items() if k in known})


# ---------------------------------------------------------------- main
def main():
    args, cfg = parse_args()
    data_dir = Path(cfg["data_dir"])
    out_dir = Path(cfg["out_dir"]) / cfg["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    print("[config]", json.dumps(cfg, indent=1))

    # 1. Leak check first: refuse to train if test data leaked into training data.
    if not (args.probe and args.skip_leak_check):
        from src.data_prep import check_leakage
        check_leakage(train_files=(cfg["train_file"],), val_file=cfg["val_file"],
                      data_dir=data_dir, show=3)

    # 2. Model in 4-bit + LoRA adapter. Unsloth must be imported before transformers/trl.
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel, is_bfloat16_supported
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    gpu = torch.cuda.get_device_properties(0)
    print(f"[gpu] {gpu.name}, {gpu.total_memory / 1e9:.1f} GB")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["model"], max_seq_length=cfg["max_seq_length"],
        load_in_4bit=True, dtype=None)            # dtype=None → float16 on T4
    model = FastLanguageModel.get_peft_model(
        model, r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=0,
        target_modules=LORA_TARGETS, bias="none",
        use_gradient_checkpointing="unsloth",     # trades compute for memory on long prompts
        random_state=cfg["seed"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 3. Data
    max_len = cfg["max_seq_length"]
    if args.probe:
        n = cfg["batch_size"] * cfg["max_steps"]
        train, train_stats = load_split(data_dir / cfg["train_file"], tokenizer, max_len,
                                        longest=n, name="train (longest)")
        print(f"[probe] training on the {len(train)} longest examples "
              f"({len(train[-1]['input_ids'])}–{len(train[0]['input_ids'])} tokens)")
    else:
        train, train_stats = load_split(data_dir / cfg["train_file"], tokenizer, max_len,
                                        limit=cfg["train_limit"], seed=cfg["seed"], name="train")
    val, val_stats = ([], None)
    if cfg["val_limit"]:
        val, val_stats = load_split(data_dir / cfg["val_file"], tokenizer, max_len,
                                    limit=cfg["val_limit"], seed=cfg["seed"], name="val")
    cols = ["input_ids", "attention_mask", "labels"]
    train_ds = Dataset.from_list([{k: e[k] for k in cols} for e in train])
    val_ds = Dataset.from_list([{k: e[k] for k in cols} for e in val]) if val else None

    # 4. Trainer
    # Warmup as a number of steps (newer TRL ignores warmup_ratio): first 3% of steps.
    per_step = cfg["batch_size"] * cfg["grad_accum"]
    total_steps = cfg["max_steps"] if cfg["max_steps"] > 0 else \
        math.ceil(len(train_ds) / per_step) * cfg["epochs"]
    warmup_steps = math.ceil(cfg["warmup_ratio"] * total_steps)
    print(f"[schedule] {total_steps} steps of {per_step} examples, warmup {warmup_steps} steps")
    repo_id = None if args.probe else hub_repo_id(cfg["hub_repo"])
    if args.wandb:
        os.environ.setdefault("WANDB_PROJECT", "text2sql")
    sft_args = make_config(
        SFTConfig,
        output_dir=str(out_dir), run_name=cfg["run_name"], seed=cfg["seed"],
        per_device_train_batch_size=cfg["batch_size"], per_device_eval_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"],
        learning_rate=cfg["lr"], lr_scheduler_type="linear", warmup_steps=warmup_steps,
        num_train_epochs=cfg["epochs"], max_steps=cfg["max_steps"],
        optim="adamw_8bit", weight_decay=0.0,
        fp16=not is_bfloat16_supported(), bf16=is_bfloat16_supported(),
        logging_steps=cfg["logging_steps"],
        eval_strategy="steps" if val_ds is not None else "no", eval_steps=cfg["eval_steps"],
        save_strategy="no" if args.probe else "steps", save_steps=cfg["save_steps"],
        save_total_limit=2,
        report_to="wandb" if args.wandb else "none",
        remove_unused_columns=False,
        dataset_kwargs={"skip_prepare_dataset": True},   # we already tokenized + masked
    )

    class HubCheckpoint(TrainerCallback):
        """After every save, upload checkpoint-N to <repo>/<run>/last-checkpoint."""
        def on_save(self, a, state, control, **kw):
            ckpt = out_dir / f"checkpoint-{state.global_step}"
            t = time.time()
            upload_folder(ckpt, repo_id, f"{cfg['run_name']}/last-checkpoint")
            print(f"[hub] step {state.global_step} checkpoint uploaded ({time.time() - t:.0f} s)")

    class StopAfter(TrainerCallback):
        """Simulated crash for the resume test."""
        def on_step_end(self, a, state, control, **kw):
            if args.stop_after and state.global_step >= args.stop_after:
                control.should_training_stop = True

    trainer = SFTTrainer(
        model=model, processing_class=tokenizer, args=sft_args,
        train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=PadCollator(tokenizer.pad_token_id),
        callbacks=[] if args.probe else [HubCheckpoint(), StopAfter()],
    )
    check_masking(trainer, tokenizer, train[0])

    # 5. Train
    resume = find_resume_checkpoint(out_dir, repo_id, cfg["run_name"], args.from_hub) \
        if args.resume else None
    resumed_from = json.loads((Path(resume) / "trainer_state.json").read_text())["global_step"] \
        if resume else 0
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    try:
        trainer.train(resume_from_checkpoint=resume)
    except torch.cuda.OutOfMemoryError:
        peak = torch.cuda.max_memory_reserved() / 1e9
        print(f"\n✗ OUT OF MEMORY at max_seq_length {max_len} (peak {peak:.1f} GB). "
              f"Try a smaller --max-seq-length or --batch-size 1 with double --grad-accum.")
        sys.exit(2)
    minutes = (time.time() - t0) / 60
    peak = torch.cuda.max_memory_reserved() / 1e9
    if args.resume:
        print(f"\n[resume] RESULT: started at step {resumed_from}, "
              f"trained {trainer.state.global_step - resumed_from} steps in this session")
    print(f"\n[done] {trainer.state.global_step} steps in {minutes:.1f} min, "
          f"peak GPU memory {peak:.2f} of {gpu.total_memory / 1e9:.1f} GB")

    if args.probe:
        print(f"✓ FITS: max_seq_length {max_len}, batch {cfg['batch_size']}, peak {peak:.2f} GB")
        return
    if args.stop_after:
        print(f"⏹ Simulated crash after step {trainer.state.global_step}. "
              f"Re-run the same command with --resume (add --from-hub to test the Hub copy).")
        return

    # 6. Save the final adapter and a run summary (numbers for the plan)
    final = out_dir / "adapter"
    model.save_pretrained(str(final))
    tokenizer.save_pretrained(str(final))
    logs = trainer.state.log_history
    train_losses = [l["loss"] for l in logs if "loss" in l]
    eval_losses = [(l["step"], round(l["eval_loss"], 4)) for l in logs if "eval_loss" in l]
    summary = {
        "run_name": cfg["run_name"], "config": cfg, "steps": trainer.state.global_step,
        "resumed_from_step": resumed_from, "warmup_steps": warmup_steps,
        "minutes": round(minutes, 1), "peak_gpu_gb": round(peak, 2), "gpu": gpu.name,
        "train_loss_first": train_losses[0] if train_losses else None,
        "train_loss_last": train_losses[-1] if train_losses else None,
        "eval_loss": eval_losses, "train_data": train_stats, "val_data": val_stats,
        "versions": {m: __import__(m).__version__ for m in
                     ["torch", "transformers", "trl", "peft", "unsloth"]},
    }
    (final / "run_summary.json").write_text(json.dumps(summary, indent=2))
    upload_folder(final, repo_id, f"{cfg['run_name']}/adapter")
    print(f"[hub] adapter + run_summary.json → {repo_id}/{cfg['run_name']}/adapter")
    print(json.dumps({k: summary[k] for k in
                      ["steps", "resumed_from_step", "minutes", "peak_gpu_gb", "train_loss_first",
                       "train_loss_last", "eval_loss"]}, indent=1))

    # 7. Eyeball test: does the trained model answer in the right format?
    from src.data_prep import read_jsonl
    from src.evaluate import extract_sql
    FastLanguageModel.for_inference(model)
    rows = read_jsonl(data_dir / cfg["val_file"])
    for r in random.Random(cfg["seed"]).sample(rows, 3):
        prompt = tokenizer.apply_chat_template(r["messages"][:-1], tokenize=False,
                                               add_generation_prompt=True)
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
        if ids["input_ids"].shape[1] > max_len:
            continue
        out = model.generate(**ids, max_new_tokens=256, do_sample=False)
        text = tokenizer.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"\n--- {r.get('db_id')} ---\nPRED: {extract_sql(text)}\n"
              f"GOLD: {extract_sql(r['messages'][-1]['content'])}")


if __name__ == "__main__":
    main()