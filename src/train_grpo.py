"""
Phase 4.2 — Train the SFT model further with GRPO (TRL GRPOTrainer).

  python -m src.train_grpo --config configs/grpo_r64.yaml --test            # 10 steps: memory + speed
  python -m src.train_grpo --config configs/grpo_r64.yaml --wandb --resume  # the real run

Each step: the model writes several answers to a few questions, rewards.py scores them,
and TRL makes the better answers slightly more likely.

Design choices:
- Training CONTINUES the sft-r64 adapter, so the result is one adapter that
  src/merge_lora.py can merge exactly like an SFT run.
- The base model is loaded in 16-bit, not 4-bit: that is how the exam runs it.
- Every answer is saved with its reward to a samples file, to read for reward hacking (4.3).
"""
import os

# Kaggle gives two T4s, but GRPOTrainer refuses to run on two from one script.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import json
import sys
import time
from pathlib import Path

DEFAULTS = {
    "model": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "start_from": "sft-r64",
    "run_name": "grpo-r64",
    "hub_repo": "text2sql-sft-runs",
    "train_file": "/tmp/grpo_train.jsonl",
    "out_dir": "/kaggle/working/runs",
    "num_generations": 4,
    "questions_per_step": 4,
    "max_completion_length": 256,
    "temperature": 1.0,
    "lr": 5e-6,
    "warmup_steps": 10,
    "epochs": 1,
    "max_steps": -1,              # -1 = use epochs
    "scale_rewards": "none",
    "save_steps": 25,
    "logging_steps": 1,
    "seed": 42,
}
TEST_STEPS = 10


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="YAML file whose keys override the defaults")
    p.add_argument("--test", action="store_true",
                   help=f"{TEST_STEPS} steps, longest prompts first; nothing is uploaded")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--resume", action="store_true", help="continue from the latest checkpoint, if any")
    p.add_argument("--from-hub", action="store_true", help="with --resume: use the Hub copy")
    for key, value in DEFAULTS.items():
        p.add_argument("--" + key.replace("_", "-"), type=type(value), default=None)
    args = p.parse_args()
    cfg = dict(DEFAULTS)
    if args.config:
        import yaml
        cfg.update(yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {})
    cfg.update({k: getattr(args, k) for k in DEFAULTS if getattr(args, k) is not None})
    if args.test:
        cfg.update(run_name=cfg["run_name"] + "-test", max_steps=TEST_STEPS)
    return args, cfg


def order_for_test(rows, questions_per_step):
    """Longest prompts for the first half of the test (does it fit?),
    middle-length prompts for the second half (how fast is a normal step?)."""
    half = TEST_STEPS // 2 * questions_per_step
    by_length = sorted(rows, key=lambda r: r["prompt_tokens"], reverse=True)
    middle = (len(by_length) - half) // 2
    return by_length[:half] + by_length[max(middle, half):][:half]


def with_samples(reward, path):
    """Wrap the reward function so every answer and its score are also written to a file."""
    def sql_reward(completions, **kwargs):
        scores = reward(completions=completions, **kwargs)
        step = kwargs["trainer_state"].global_step
        with open(path, "a", encoding="utf-8") as f:
            for i, (completion, score) in enumerate(zip(completions, scores)):
                f.write(json.dumps({"step": step, "id": kwargs["id"][i], "db_id": kwargs["db_id"][i],
                                    "reward": score, "answer": completion[-1]["content"],
                                    "gold_sql": kwargs["gold_sql"][i]}, ensure_ascii=False) + "\n")
        return scores
    return sql_reward


def train(cfg, model, tokenizer, rows, paths, repo_id=None, test=False, wandb=False, resume=None):
    """Run GRPO and return (trainer, seconds per step). The model already has its adapter attached."""
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer
    from src.rewards import make_sql_reward
    from src.train_sft import upload_folder

    out_dir = Path(cfg["out_dir"]) / cfg["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    # One samples file per session, so a resumed run never overwrites the earlier answers
    first_step = json.loads((Path(resume) / "trainer_state.json").read_text())["global_step"] if resume else 0
    samples = out_dir / f"samples_from_step_{first_step}.jsonl"
    samples.unlink(missing_ok=True)
    on_gpu = torch.cuda.is_available()

    columns = ["id", "source", "db_id", "prompt", "gold_sql"]     # all but "prompt" go to the reward
    data = Dataset.from_list([{c: r[c] for c in columns} for r in rows])

    args = GRPOConfig(
        output_dir=str(out_dir), run_name=cfg["run_name"], seed=cfg["seed"],
        # One question's group of answers at a time on the GPU; weights change after several groups
        per_device_train_batch_size=cfg["num_generations"], num_generations=cfg["num_generations"],
        gradient_accumulation_steps=cfg["questions_per_step"],
        max_completion_length=cfg["max_completion_length"], temperature=cfg["temperature"],
        scale_rewards=cfg["scale_rewards"], beta=0.0,
        learning_rate=cfg["lr"], lr_scheduler_type="constant_with_warmup",
        warmup_steps=0 if test else cfg["warmup_steps"],
        num_train_epochs=cfg["epochs"], max_steps=cfg["max_steps"], shuffle_dataset=not test,
        fp16=on_gpu, bf16=False, gradient_checkpointing=True, max_grad_norm=1.0,
        logging_steps=cfg["logging_steps"],
        save_strategy="no" if test else "steps", save_steps=cfg["save_steps"], save_total_limit=2,
        report_to="wandb" if wandb else "none",
    )

    class Progress(TrainerCallback):
        """Time every step, and upload each checkpoint so a dead session loses little."""
        seconds = []

        def on_step_begin(self, a, state, control, **kw):
            self.start = time.time()

        def on_step_end(self, a, state, control, **kw):
            self.seconds.append(time.time() - self.start)
            peak = torch.cuda.max_memory_reserved() / 1e9 if on_gpu else 0
            print(f"[step {state.global_step}] {self.seconds[-1]:.0f} s, peak GPU memory {peak:.1f} GB", flush=True)

        def on_save(self, a, state, control, **kw):
            if repo_id:
                upload_folder(out_dir / f"checkpoint-{state.global_step}", repo_id,
                              f"{cfg['run_name']}/last-checkpoint")
                upload_samples()

    def upload_samples():
        from huggingface_hub import HfApi
        from src.hub import hf_token
        HfApi(token=hf_token()).upload_file(path_or_fileobj=str(samples), repo_id=repo_id,
                                            path_in_repo=f"{cfg['run_name']}/samples/{samples.name}")

    progress = Progress()
    trainer = GRPOTrainer(model=model, processing_class=tokenizer, args=args, train_dataset=data,
                          reward_funcs=[with_samples(make_sql_reward(paths), samples)],
                          callbacks=[progress])
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    print(f"[train] {len(data)} questions, {trainable / 1e6:.1f}M trainable weights")
    if trainable == 0:
        raise RuntimeError("Nothing to train: the adapter was loaded frozen")
    trainer.train(resume_from_checkpoint=resume)
    return trainer, progress.seconds


def main():
    args, cfg = parse_args()
    print("[config]", json.dumps(cfg, indent=1))

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.data_prep import read_jsonl
    from src.grpo_probe import HF_FINAL
    from src.hub import hf_token, pull
    from src.train_dbs import unpack_dbs
    from src.train_sft import find_resume_checkpoint, hub_repo_id, upload_folder

    # 1. Databases + questions, with a leak check before any GPU work
    paths = unpack_dbs()
    rows = read_jsonl(pull(HF_FINAL, cfg["train_file"]))
    dbs = {r["db_id"].lower() for r in rows}
    for name in ("sft_val", "test_bird", "test_spider"):
        shared = dbs & {r["db_id"].lower() for r in read_jsonl(pull(f"processed/{name}.jsonl", f"/tmp/{name}.jsonl"))}
        if shared:
            raise RuntimeError(f"LEAK with {name}: {sorted(shared)}")
    print(f"✓ {len(rows)} questions, no database shared with validation or test")
    if args.test:
        rows = order_for_test(rows, cfg["questions_per_step"])

    # 2. Base model in 16-bit + the SFT adapter, loaded so that it can keep learning
    repo_id = hub_repo_id(cfg["hub_repo"])
    folder = snapshot_download(repo_id, token=hf_token(), local_dir="/tmp/adapters",
                               allow_patterns=[f"{cfg['start_from']}/adapter/*"])
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=torch.float16).to("cuda")
    model = PeftModel.from_pretrained(model, f"{folder}/{cfg['start_from']}/adapter", is_trainable=True)

    # 3. Train
    out_dir = Path(cfg["out_dir"]) / cfg["run_name"]
    resume = find_resume_checkpoint(out_dir, repo_id, cfg["run_name"], args.from_hub) if args.resume else None
    if args.wandb:
        os.environ.setdefault("WANDB_PROJECT", "text2sql")
    start = time.time()
    try:
        trainer, seconds = train(cfg, model, tokenizer, rows, paths, None if args.test else repo_id,
                                 args.test, args.wandb, resume)
    except torch.cuda.OutOfMemoryError:
        print(f"\n✗ OUT OF MEMORY (peak {torch.cuda.max_memory_reserved() / 1e9:.1f} GB). Paste this in the chat.")
        sys.exit(2)
    peak = torch.cuda.max_memory_reserved() / 1e9
    rewards = [round(l["reward"], 3) for l in trainer.state.log_history if "reward" in l]

    if args.test:
        normal = seconds[len(seconds) // 2:]
        per_step = sum(normal) / len(normal)
        total = 1336 // cfg["questions_per_step"]
        print(f"\n✓ TEST FINISHED: peak GPU memory {peak:.1f} GB")
        print(f"  normal step: {per_step:.0f} s -> {total} steps would take about {per_step * total / 3600:.1f} h")
        print(f"  average reward per step: {rewards}")
        return

    # 4. Save the adapter where merge_lora.py looks for it, plus the numbers for the plan
    final = out_dir / "adapter"
    trainer.model.save_pretrained(str(final))
    tokenizer.save_pretrained(str(final))
    summary = {"run_name": cfg["run_name"], "config": cfg, "questions": len(rows),
               "steps": trainer.state.global_step, "minutes_this_session": round((time.time() - start) / 60, 1),
               "peak_gpu_gb": round(peak, 2), "rewards": rewards,
               "versions": {m: __import__(m).__version__ for m in ("torch", "transformers", "trl", "peft")}}
    (final / "run_summary.json").write_text(json.dumps(summary, indent=2))
    upload_folder(final, repo_id, f"{cfg['run_name']}/adapter")
    print(f"✓ {summary['steps']} steps done; adapter saved to {repo_id}/{cfg['run_name']}/adapter")


if __name__ == "__main__":
    main()