"""Merge a trained LoRA adapter into the base model, so vLLM can load it like any normal model.

    python -m src.merge_lora --run sft-r16 --out /kaggle/working/models/sft-r16-merged

What "merge" means: for every layer, LoRA's extra numbers (the "detour") are added
into the frozen 16-bit weights once, and the result is saved as an ordinary model
folder. The merged model gives the same answers as base + adapter, but needs no
LoRA support from the serving engine. (Plan step 6.1 does the same for the final model.)

Runs on CPU (a 1.5B model needs ~3 GB of RAM), so it doesn't use GPU time.
"""
import argparse
from pathlib import Path

BASE = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
RUNS_REPO = "text2sql-sft-runs"


def merge(run, out_dir, base=BASE, repo=RUNS_REPO):
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.hub import hf_token

    token = hf_token()
    repo_id = repo if "/" in repo else f"{HfApi(token=token).whoami()['name']}/{repo}"

    # 1. Download only this run's adapter folder from the HF runs repo
    local = snapshot_download(repo_id, repo_type="model", token=token,
                              allow_patterns=[f"{run}/adapter/*"],
                              local_dir=str(Path(out_dir).parent / "adapters"))
    adapter_dir = Path(local) / run / "adapter"
    assert (adapter_dir / "adapter_config.json").exists(), f"No adapter found at {repo_id}/{run}/adapter"
    print(f"[merge] adapter: {repo_id}/{run}/adapter")

    # 2. Load the ORIGINAL 16-bit base model (not the 4-bit copy used in training)
    try:
        model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float16)
    except TypeError:                                   # older transformers name
        model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float16)

    # 3. Attach the adapter, then fold its numbers into the weights
    model = PeftModel.from_pretrained(model, str(adapter_dir))
    model = model.merge_and_unload()

    # 4. Save as a normal model folder. The tokenizer comes from the base model,
    #    so the chat template is exactly the one the baselines used.
    model.save_pretrained(out_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(base).save_pretrained(out_dir)
    size = sum(f.stat().st_size for f in Path(out_dir).glob("*.safetensors")) / 1e9
    print(f"✓ merged model saved to {out_dir} ({size:.1f} GB)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="run name in the HF runs repo, e.g. sft-r16")
    p.add_argument("--out", required=True, help="folder for the merged model")
    p.add_argument("--base", default=BASE)
    p.add_argument("--repo", default=RUNS_REPO)
    a = p.parse_args()
    merge(a.run, a.out, a.base, a.repo)