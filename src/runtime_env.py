from __future__ import annotations

import os


def _valid_positive_int(value: str | None) -> bool:
    if value is None:
        return False
    try:
        return int(str(value).strip()) > 0
    except (TypeError, ValueError):
        return False


def configure_runtime_env() -> None:
    """Set safe defaults before torch/transformers are imported."""
    if not _valid_positive_int(os.environ.get("OMP_NUM_THREADS")):
        os.environ["OMP_NUM_THREADS"] = "4"
    if not _valid_positive_int(os.environ.get("MKL_NUM_THREADS")):
        os.environ["MKL_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"]
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
