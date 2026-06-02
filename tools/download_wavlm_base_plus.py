from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.runtime_env import configure_runtime_env


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="pretrained/wavlm-base-plus")
    parser.add_argument("--repo_id", type=str, default="microsoft/wavlm-base-plus")
    args = parser.parse_args()

    configure_runtime_env()
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit(
            "huggingface_hub is not installed. Run: python -m pip install -U huggingface_hub"
        ) from exc

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=args.repo_id,
        local_dir=str(output_dir),
        local_dir_use_symlinks=False,
    )
    print(f"Downloaded {args.repo_id} to {path}")


if __name__ == "__main__":
    main()
