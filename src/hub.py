"""
Move files between Colab (Google Drive) and Kaggle via your private Hugging Face
dataset repo. Colab does the CPU work (databases, SQL, grading); Kaggle does the
GPU work; this file is the bridge between them.

Works on both platforms: finds HF_TOKEN in Colab secrets, Kaggle secrets, or the
environment.

    from src.hub import push, pull
    push("/content/drive/.../gen_prompts.jsonl", "synthetic/gen_prompts.jsonl")   # upload
    pull("synthetic/gen_outputs.jsonl", "/content/drive/.../gen_outputs.jsonl")    # download
"""

import os
import shutil
from pathlib import Path

HF_REPO = "Sameer-ahmed/text2sql-raw"   # private dataset repo (also holds bird_train.zip)


def hf_token():
    """HF_TOKEN from the environment, Colab secrets, or Kaggle secrets (first one found)."""
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    try:
        from google.colab import userdata
        return userdata.get("HF_TOKEN")
    except ImportError:
        pass
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except ImportError:
        pass
    raise RuntimeError("HF_TOKEN not found: add it as a Colab or Kaggle secret")


def push(local_path, repo_path, repo_id=HF_REPO):
    """Upload one file to the HF repo (replaces the file there if it exists)."""
    from huggingface_hub import HfApi
    HfApi(token=hf_token()).upload_file(path_or_fileobj=str(local_path), path_in_repo=repo_path,
                                        repo_id=repo_id, repo_type="dataset")
    size_mb = Path(local_path).stat().st_size / 1e6
    print(f"✓ pushed {local_path} -> hf:{repo_id}/{repo_path} ({size_mb:.1f} MB)")


def pull(repo_path, local_path, repo_id=HF_REPO):
    """Download one file from the HF repo to local_path (e.g. on Drive or /kaggle/working)."""
    from huggingface_hub import hf_hub_download
    cached = hf_hub_download(repo_id, repo_path, repo_type="dataset", token=hf_token(),
                             force_download=True)   # always the newest version
    Path(local_path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(cached, local_path)
    print(f"✓ pulled hf:{repo_id}/{repo_path} -> {local_path}")
    return str(local_path)