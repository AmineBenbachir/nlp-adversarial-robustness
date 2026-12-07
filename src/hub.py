"""Share trained runs through the Hugging Face Hub (transformer weights are too big for GitHub).

GitHub refuses files over 100 MB, and a fine-tuned DistilBERT is ~255 MB. Small runs (CNN, BiLSTM)
are committed directly in ``models/checkpoints/``; transformer runs are uploaded to the Hub once
and downloaded by anyone who clones the repository.

Usage:
    huggingface-cli login                                                    # once, with a write token
    python -m src.hub upload --run distilbert_sst2_seed42 --repo <hf-user>/distilbert-sst2-robustness
    python -m src.hub download --repo <hf-user>/distilbert-sst2-robustness --run distilbert_sst2_seed42
"""

from __future__ import annotations

import argparse
from pathlib import Path

CKPT_DIR = Path(__file__).resolve().parents[1] / "models" / "checkpoints"


def upload(run: str, repo_id: str, private: bool = False) -> str:
    """Upload ``models/checkpoints/<run>`` (weights, tokenizer, metrics, config) to a Hub model repo."""
    from huggingface_hub import HfApi

    folder = CKPT_DIR / run
    if not (folder / "meta.json").exists():
        raise FileNotFoundError(f"{folder} is not a trained run (meta.json missing)")
    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type="model",
                      ignore_patterns=["eval/*"], commit_message=f"Upload run {run}")
    return f"https://huggingface.co/{repo_id}"


def download(repo_id: str, run: str) -> Path:
    """Download a run uploaded with :func:`upload` into ``models/checkpoints/<run>``."""
    from huggingface_hub import snapshot_download

    target = CKPT_DIR / run
    snapshot_download(repo_id=repo_id, repo_type="model", local_dir=str(target))
    return target


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    up = sub.add_parser("upload")
    up.add_argument("--run", required=True)
    up.add_argument("--repo", required=True)
    up.add_argument("--private", action="store_true")
    down = sub.add_parser("download")
    down.add_argument("--repo", required=True)
    down.add_argument("--run", required=True)
    args = parser.parse_args()
    if args.cmd == "upload":
        print(upload(args.run, args.repo, args.private))
    else:
        print(download(args.repo, args.run))


if __name__ == "__main__":
    main()
