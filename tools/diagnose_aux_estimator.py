from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import WavLMConfig

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.iemocap_dataset import IemocapDataset
from src.data.noise import ManifestNoisyPairDataset, NoiseAdder, noisy_collate_fn
from src.models.ser_models import WavLMSERStudent, _compute_feature_mask
from src.runtime_env import configure_runtime_env
from src.training.utils import get_device, load_metadata_df, load_yaml, set_seed, split_train_val_test


configure_runtime_env()


def _parse_layer(value: str) -> str | int:
    value = str(value).strip().lower()
    if value == "last":
        return value
    try:
        layer_idx = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--condition-layer must be 'last' or an integer") from exc
    if layer_idx < 0:
        raise argparse.ArgumentTypeError("--condition-layer must be >= 0")
    return layer_idx


def _parse_layers(value: Optional[str], fallback: str | int) -> List[str | int]:
    if value is None or str(value).strip() == "":
        return [fallback]
    return [_parse_layer(part) for part in str(value).split(",") if str(part).strip()]


def _reset_parameters(module: torch.nn.Module) -> None:
    for child in module.modules():
        reset = getattr(child, "reset_parameters", None)
        if callable(reset):
            reset()


def _load_student(checkpoint: Path, device: torch.device) -> WavLMSERStudent:
    ckpt = torch.load(str(checkpoint), map_location="cpu")
    model_cfg = WavLMConfig(**ckpt["model_config"])
    model_meta = ckpt.get("model_meta", {})
    if not isinstance(model_meta, dict):
        model_meta = {}
    model = WavLMSERStudent(config=model_cfg, num_classes=4, model_args=model_meta)
    load_result = model.load_state_dict(ckpt["model_state"], strict=False)
    missing = list(getattr(load_result, "missing_keys", []))
    unexpected = list(getattr(load_result, "unexpected_keys", []))
    if missing or unexpected:
        print(f"Checkpoint load_state_dict(non-strict) | missing={len(missing)} unexpected={len(unexpected)}")
    if model.raw_condition_estimator is None:
        raise RuntimeError("Checkpoint/model config does not contain RawConditionEstimator.")
    return model.to(device)


def _select_hidden(outputs: Any, condition_layer: str | int) -> torch.Tensor:
    if condition_layer == "last":
        return outputs.last_hidden_state
    hidden_states = outputs.hidden_states
    idx = int(condition_layer)
    if idx >= len(hidden_states):
        raise ValueError(
            f"Requested condition layer {idx}, but WavLM returned {len(hidden_states)} hidden states. "
            "Use 0 for embeddings, 1..12 for encoder layers, or 'last'."
        )
    return hidden_states[idx]


def _select_hidden_multi(
    outputs: Any,
    condition_layers: List[str | int],
    adapter: Optional[torch.nn.Module],
) -> torch.Tensor:
    selected = [_select_hidden(outputs, layer) for layer in condition_layers]
    if len(selected) == 1:
        return selected[0]
    hidden = torch.cat(selected, dim=-1)
    if adapter is None:
        raise RuntimeError("Internal error: multi-layer condition input requires an adapter.")
    return adapter(hidden)


def _select_hidden_inputs(outputs: Any, condition_layers: List[str | int]) -> List[torch.Tensor]:
    return [_select_hidden(outputs, layer) for layer in condition_layers]


def _make_manifest(
    *,
    clean_count: int,
    noise_adder: NoiseAdder,
    max_samples: int,
    seed: int,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    noise_types = list(noise_adder.noise_types)
    snrs = [float(x) for x in noise_adder.snr_levels]
    conditions = [(ntype, snr) for ntype in noise_types for snr in snrs]
    if not conditions:
        raise RuntimeError("No noise/SNR conditions configured.")

    manifest: List[Dict[str, Any]] = []
    for sample_idx in range(max_samples):
        clean_index = sample_idx % max(1, clean_count)
        ntype, snr = conditions[sample_idx % len(conditions)]
        noise_path = rng.choice(noise_adder.noise_files[str(ntype)])
        manifest.append(
            {
                "clean_index": clean_index,
                "noise_type": str(ntype),
                "snr_db": float(snr),
                "noise_source_path": noise_path,
                "noise_offset": rng.randint(0, 10_000_000),
            }
        )
    rng.shuffle(manifest)
    return manifest


def _build_overfit_loader(
    *,
    config: Dict[str, Any],
    metadata_csv: str,
    fold_speaker: Optional[str],
    max_samples: int,
    seed: int,
    batch_size: int,
    num_workers: int,
) -> DataLoader:
    df = load_metadata_df(metadata_csv)
    data_cfg = dict(config.get("data", {}))
    train_df, _, _ = split_train_val_test(
        df,
        split_mode=str(data_cfg.get("split_mode", "loso")),
        seed=int(config.get("train", {}).get("seed", seed)),
        fold_speaker=fold_speaker,
        val_ratio=float(data_cfg.get("val_ratio", config.get("train", {}).get("val_split", 0.1))),
        test_ratio=float(data_cfg.get("test_ratio", 0.0)),
    )
    if train_df.empty:
        raise RuntimeError("Training split is empty.")

    clean_n = min(max_samples, len(train_df))
    subset_df = train_df.sample(n=clean_n, random_state=seed).reset_index(drop=True)
    audio_cfg = config["audio"]
    clean_dataset = IemocapDataset(
        subset_df,
        sample_rate=audio_cfg["sample_rate"],
        max_seconds=audio_cfg.get("max_seconds"),
        is_train=False,
        eval_clip=audio_cfg.get("eval_clip", True),
    )
    noise_adder = NoiseAdder(
        noise_root=config["paths"]["noise_root"],
        noise_types=config["noise"]["types"],
        snr_levels=config["noise"]["snrs"],
        sample_rate=audio_cfg["sample_rate"],
    )
    manifest = _make_manifest(
        clean_count=len(clean_dataset),
        noise_adder=noise_adder,
        max_samples=max_samples,
        seed=seed,
    )
    dataset = ManifestNoisyPairDataset(clean_dataset, noise_adder, manifest)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=noisy_collate_fn,
        pin_memory=True,
    )


def _grad_norm(parameters: Iterable[torch.nn.Parameter]) -> float:
    total = 0.0
    for param in parameters:
        if param.grad is None:
            continue
        value = float(param.grad.detach().float().norm(2).item())
        total += value * value
    return total ** 0.5


def _module_grad_norm(module: Optional[torch.nn.Module]) -> float:
    if module is None:
        return 0.0
    return _grad_norm(module.parameters())


def _trainable_parameters(*modules: Optional[torch.nn.Module]) -> List[torch.nn.Parameter]:
    params: List[torch.nn.Parameter] = []
    for module in modules:
        if module is None:
            continue
        params.extend([p for p in module.parameters() if p.requires_grad])
    return params


def _accuracy(logits: Optional[torch.Tensor], labels: torch.Tensor) -> tuple[int, int]:
    if logits is None:
        return 0, 0
    pred = torch.argmax(logits.detach(), dim=-1)
    return int((pred == labels).sum().item()), int(labels.numel())


def _plot_curves(csv_path: Path, png_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Skipping plot because matplotlib is unavailable: {exc!r}")
        return

    rows: List[Dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return

    epochs = [int(row["epoch"]) for row in rows]
    snr_acc = [float(row["snr_acc"]) * 100.0 for row in rows]
    noise_acc = [float(row["noise_acc"]) * 100.0 for row in rows]
    loss = [float(row["loss"]) for row in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)
    axes[0].plot(epochs, snr_acc, label="SNR", color="#2563eb", linewidth=2.0, marker="o")
    axes[0].plot(epochs, noise_acc, label="Noise type", color="#f97316", linewidth=2.0, marker="s")
    axes[0].set_title("Auxiliary Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(0, 105)
    axes[0].grid(True, color="#d4d4d8", linewidth=0.8, alpha=0.7)
    axes[0].legend(frameon=False)

    axes[1].plot(epochs, loss, label="CE loss", color="#16a34a", linewidth=2.0, marker="o")
    axes[1].set_title("Auxiliary Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, color="#d4d4d8", linewidth=0.8, alpha=0.7)
    axes[1].legend(frameon=False)

    fig.suptitle("Raw Condition Estimator Overfit Diagnostic", fontsize=14)
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Overfit-test RawConditionEstimator on a small noisy subset."
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--metadata_csv", type=str, default=None)
    parser.add_argument("--fold_speaker", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--condition-layer", type=_parse_layer, default="last")
    parser.add_argument(
        "--condition-layers",
        type=str,
        default=None,
        help="Comma-separated WavLM layers, e.g. '3,6,9,last'. Overrides --condition-layer.",
    )
    parser.add_argument("--task", choices=["both", "snr", "noise"], default="both")
    parser.add_argument("--reset-estimator", action="store_true")
    args = parser.parse_args()

    set_seed(int(args.seed))
    config = load_yaml(args.config)
    metadata_csv = args.metadata_csv or config["paths"]["metadata_csv"]
    batch_size = int(args.batch_size or config.get("train", {}).get("batch_size", 8))
    output_dir = Path(
        args.output_dir
        or Path(args.checkpoint).resolve().parent / "aux_estimator_diagnostic"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    model = _load_student(Path(args.checkpoint), device)
    estimator = model.raw_condition_estimator
    assert estimator is not None
    condition_layers = _parse_layers(args.condition_layers, args.condition_layer)

    if args.reset_estimator:
        _reset_parameters(estimator)
        print("Reset RawConditionEstimator parameters before diagnostic training.")

    for param in model.parameters():
        param.requires_grad = False
    for param in estimator.parameters():
        param.requires_grad = True

    adapter: Optional[torch.nn.Module] = None
    if len(condition_layers) > 1:
        hidden_size = int(model.backbone.config.hidden_size)
        adapter = torch.nn.Sequential(
            torch.nn.LayerNorm(hidden_size * len(condition_layers)),
            torch.nn.Linear(hidden_size * len(condition_layers), hidden_size),
            torch.nn.GELU(),
            torch.nn.LayerNorm(hidden_size),
        ).to(device)
        print(
            "Using multi-layer condition input: "
            f"{condition_layers} -> adapter {hidden_size * len(condition_layers)}->{hidden_size}"
        )

    model.backbone.eval()
    model.classifier.eval()
    estimator.train()

    loader = _build_overfit_loader(
        config=config,
        metadata_csv=metadata_csv,
        fold_speaker=args.fold_speaker,
        max_samples=int(args.max_samples),
        seed=int(args.seed),
        batch_size=batch_size,
        num_workers=int(args.num_workers),
    )

    optimizer = torch.optim.AdamW(
        _trainable_parameters(estimator, adapter),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )

    csv_path = output_dir / "overfit_history.csv"
    summary_path = output_dir / "summary.json"
    png_path = output_dir / "overfit_curves.png"
    rows: List[Dict[str, Any]] = []
    first_grad: Optional[Dict[str, float]] = None
    start = time.perf_counter()

    for epoch in range(1, int(args.epochs) + 1):
        estimator.train()
        total_loss = 0.0
        total_count = 0
        snr_correct = 0
        snr_total = 0
        noise_correct = 0
        noise_total = 0

        for batch_idx, batch in enumerate(loader):
            noisy = batch["noisy_input_values"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            snr_ids = batch["snr_ids"].to(device)
            noise_ids = batch["noise_type_ids"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                outputs = model.backbone(
                    noisy,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                    return_dict=True,
                )
                hidden_inputs = _select_hidden_inputs(outputs, condition_layers)
                feature_mask = _compute_feature_mask(
                    model.backbone, attention_mask, hidden_inputs[0].shape[1]
                )

            if len(hidden_inputs) == 1:
                hidden = hidden_inputs[0]
            else:
                if adapter is None:
                    raise RuntimeError("Internal error: multi-layer condition input requires an adapter.")
                hidden = adapter(torch.cat(hidden_inputs, dim=-1))

            out = estimator(hidden, feature_mask)
            losses: List[torch.Tensor] = []
            if args.task in {"both", "snr"}:
                if out.get("snr_logits") is None:
                    raise RuntimeError("SNR head is missing. Check use_aux_snr/num_snr_classes.")
                losses.append(F.cross_entropy(out["snr_logits"], snr_ids))
            if args.task in {"both", "noise"}:
                if out.get("noise_logits") is None:
                    raise RuntimeError(
                        "Noise head is missing. Check use_aux_noise/num_noise_classes."
                    )
                losses.append(F.cross_entropy(out["noise_logits"], noise_ids))
            loss = sum(losses)
            loss.backward()

            if first_grad is None:
                first_grad = {
                    "temporal": _module_grad_norm(estimator.temporal),
                    "attn": _module_grad_norm(estimator.attn),
                    "shared": _module_grad_norm(estimator.shared),
                    "cond_proj": _module_grad_norm(estimator.cond_proj),
                    "layer_head": _module_grad_norm(estimator.layer_head),
                    "snr_head": _module_grad_norm(estimator.snr_head),
                    "noise_head": _module_grad_norm(estimator.noise_head),
                    "multi_layer_adapter": _module_grad_norm(adapter),
                }

            optimizer.step()

            batch_n = int(noisy.shape[0])
            total_loss += float(loss.detach().item()) * batch_n
            total_count += batch_n
            ok, n = _accuracy(out.get("snr_logits"), snr_ids)
            snr_correct += ok
            snr_total += n
            ok, n = _accuracy(out.get("noise_logits"), noise_ids)
            noise_correct += ok
            noise_total += n

        row = {
            "epoch": epoch,
            "loss": total_loss / max(1, total_count),
            "snr_acc": snr_correct / max(1, snr_total),
            "noise_acc": noise_correct / max(1, noise_total),
            "samples": total_count,
        }
        rows.append(row)
        print(
            f"epoch={epoch:03d} loss={row['loss']:.4f} "
            f"snr_acc={row['snr_acc'] * 100.0:.2f}% "
            f"noise_acc={row['noise_acc'] * 100.0:.2f}%"
        )

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "loss", "snr_acc", "noise_acc", "samples"])
        writer.writeheader()
        writer.writerows(rows)

    _plot_curves(csv_path, png_path)

    summary = {
        "checkpoint": str(Path(args.checkpoint)),
        "condition_layer": args.condition_layer,
        "condition_layers": [str(x) for x in condition_layers],
        "task": args.task,
        "reset_estimator": bool(args.reset_estimator),
        "max_samples": int(args.max_samples),
        "epochs": int(args.epochs),
        "batch_size": batch_size,
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "first_batch_grad_norms": first_grad or {},
        "last_epoch": rows[-1] if rows else {},
        "elapsed_s": time.perf_counter() - start,
        "outputs": {
            "history_csv": str(csv_path),
            "curve_png": str(png_path),
        },
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved history to {csv_path}")
    print(f"Saved plot to {png_path}")
    print(f"Saved summary to {summary_path}")
    print("First-batch gradient norms:")
    for key, value in (first_grad or {}).items():
        print(f"  {key}: {value:.6g}")


if __name__ == "__main__":
    main()
