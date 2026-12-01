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
    """HF_TOKEN from the environment, Kaggle secrets, or Colab secrets.

    Decides the platform from environment variables each platform sets, not from
    which packages import: Kaggle has the google.colab package installed too, but
    Colab's secrets only work inside Colab.
    """
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    if "KAGGLE_KERNEL_RUN_TYPE" in os.environ:          # set on Kaggle
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("HF_TOKEN")
    elif "COLAB_RELEASE_TAG" in os.environ:             # set on Colab
        from google.colab import userdata
        token = userdata.get("HF_TOKEN")
    else:
        raise RuntimeError("HF_TOKEN not found: set it as an environment variable or a Colab/Kaggle secret")
    os.environ["HF_TOKEN"] = token                      # remember it for the rest of the session
    return token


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