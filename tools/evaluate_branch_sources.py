from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.noise import noisy_collate_fn
from src.training.metrics import confusion_matrix, unweighted_accuracy
from tools.analyze_gate_enhancement import _build_dataset, _get_device_local, _load_student, _load_yaml_local


BRANCHES = ("noisy_raw", "enhanced", "gate_fused")


def _branch_logits(model: torch.nn.Module, outputs: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    logits: Dict[str, torch.Tensor] = {"gate_fused": outputs["logits"]}
    if "raw_pooled" not in outputs or "enh_pooled" not in outputs:
        raise RuntimeError("Model output does not contain raw_pooled/enh_pooled; branch comparison requires a dual-path student.")
    logits["noisy_raw"] = model.classifier(outputs["raw_pooled"])
    logits["enhanced"] = model.classifier(outputs["enh_pooled"])
    return logits


def _metrics(labels: Sequence[int], preds: Sequence[int], num_classes: int) -> Dict[str, Any]:
    cm = confusion_matrix(list(labels), list(preds), num_classes)
    total = int(cm.sum())
    acc = float(np.trace(cm) / max(1, total))
    ua = unweighted_accuracy(cm)
    recalls = []
    for idx in range(num_classes):
        denom = int(cm[idx].sum())
        recalls.append(float(cm[idx, idx] / denom) if denom > 0 else 0.0)
    return {
        "count": total,
        "acc": acc,
        "ua": ua,
        "recalls": recalls,
        "confusion_matrix": cm.tolist(),
    }


def _mcnemar(raw_correct: Sequence[bool], enh_correct: Sequence[bool]) -> Dict[str, Any]:
    raw_only = 0
    enhanced_only = 0
    for raw_ok, enh_ok in zip(raw_correct, enh_correct):
        if raw_ok and not enh_ok:
            raw_only += 1
        elif enh_ok and not raw_ok:
            enhanced_only += 1
    discordant = raw_only + enhanced_only
    if discordant == 0:
        chi2 = 0.0
        p_value = 1.0
    else:
        chi2 = (abs(raw_only - enhanced_only) - 1.0) ** 2 / float(discordant)
        p_value = math.erfc(math.sqrt(chi2 / 2.0))
    return {
        "raw_only_correct": raw_only,
        "enhanced_only_correct": enhanced_only,
        "discordant": discordant,
        "mcnemar_chi2_cc": chi2,
        "mcnemar_p_approx": p_value,
    }


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _build_loader(args: argparse.Namespace, config: Dict[str, Any]) -> torch.utils.data.DataLoader:
    manifest_path = Path(args.manifest).resolve() if args.manifest else Path(args.checkpoint).resolve().parent / "full_val_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")
    dataset, _ = _build_dataset(
        test_df=None,
        config=config,
        manifest_path=manifest_path,
        eval_seed=int(config.get("training", {}).get("seed", 1234)),
        audio_root=args.audio_root,
    )
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        collate_fn=noisy_collate_fn,
    )


def _write_sample_predictions(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    fieldnames = [
        "speaker_id",
        "utt_id",
        "noise_type",
        "snr_db",
        "label",
        "gate",
        "noisy_raw_pred",
        "enhanced_pred",
        "gate_fused_pred",
        "noisy_raw_correct",
        "enhanced_correct",
        "gate_fused_correct",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _write_condition_table(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    fieldnames = [
        "noise_type",
        "snr_db",
        "count",
        "noisy_raw_ua",
        "enhanced_ua",
        "gate_fused_ua",
        "enhanced_minus_noisy_raw_ua",
        "gate_fused_minus_noisy_raw_ua",
        "noisy_raw_acc",
        "enhanced_acc",
        "gate_fused_acc",
        "mean_gate",
        "raw_only_correct",
        "enhanced_only_correct",
        "mcnemar_p_approx",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _condition_rows(samples: Sequence[Dict[str, Any]], num_classes: int) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, float], List[Dict[str, Any]]] = {}
    for row in samples:
        grouped.setdefault((str(row["noise_type"]), float(row["snr_db"])), []).append(row)

    rows: List[Dict[str, Any]] = []
    for noise_type, snr_db in sorted(grouped.keys(), key=lambda x: (x[0], x[1])):
        items = grouped[(noise_type, snr_db)]
        labels = [int(x["label"]) for x in items]
        branch_metrics = {
            branch: _metrics(labels, [int(x[f"{branch}_pred"]) for x in items], num_classes)
            for branch in BRANCHES
        }
        pair = _mcnemar(
            [bool(x["noisy_raw_correct"]) for x in items],
            [bool(x["enhanced_correct"]) for x in items],
        )
        rows.append(
            {
                "noise_type": noise_type,
                "snr_db": snr_db,
                "count": len(items),
                "noisy_raw_ua": branch_metrics["noisy_raw"]["ua"],
                "enhanced_ua": branch_metrics["enhanced"]["ua"],
                "gate_fused_ua": branch_metrics["gate_fused"]["ua"],
                "enhanced_minus_noisy_raw_ua": branch_metrics["enhanced"]["ua"] - branch_metrics["noisy_raw"]["ua"],
                "gate_fused_minus_noisy_raw_ua": branch_metrics["gate_fused"]["ua"] - branch_metrics["noisy_raw"]["ua"],
                "noisy_raw_acc": branch_metrics["noisy_raw"]["acc"],
                "enhanced_acc": branch_metrics["enhanced"]["acc"],
                "gate_fused_acc": branch_metrics["gate_fused"]["acc"],
                "mean_gate": float(np.mean([float(x["gate"]) for x in items])),
                **pair,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare emotion recognition from noisy/raw, enhanced, and gate-fused branches.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--audio_root", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--num_classes", type=int, default=4)
    parser.add_argument("--max_samples", type=int, default=None, help="Optional cap for a quick representative pass.")
    args = parser.parse_args()

    config = _load_yaml_local(args.config)
    checkpoint_path = Path(args.checkpoint).resolve()
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else checkpoint_path.parent / "analysis" / "branch_emotion_compare"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device) if args.device else _get_device_local()
    model = _load_student(checkpoint_path, device=device)
    loader = _build_loader(args, config)

    sample_rows: List[Dict[str, Any]] = []
    for batch_idx, batch in enumerate(loader, start=1):
        inputs = batch["noisy_input_values"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        outputs = model(inputs, attention_mask=attention_mask, condition_source="predicted")
        logits = _branch_logits(model, outputs)
        preds = {branch: torch.argmax(branch_logits, dim=-1).detach().cpu().tolist() for branch, branch_logits in logits.items()}
        label_list = labels.detach().cpu().tolist()
        gate = outputs["gate"].detach().float().reshape(labels.shape[0], -1).mean(dim=1).cpu().tolist()

        for idx, label in enumerate(label_list):
            if args.max_samples is not None and len(sample_rows) >= int(args.max_samples):
                break
            row: Dict[str, Any] = {
                "speaker_id": str(batch["speaker_ids"][idx]),
                "utt_id": str(batch["utt_ids"][idx]),
                "noise_type": str(batch["noise_types"][idx]),
                "snr_db": float(batch["snr_db"][idx]),
                "label": int(label),
                "gate": float(gate[idx]),
            }
            for branch in BRANCHES:
                pred = int(preds[branch][idx])
                row[f"{branch}_pred"] = pred
                row[f"{branch}_correct"] = int(pred == int(label))
            sample_rows.append(row)

        if batch_idx % 100 == 0:
            print(f"processed batches: {batch_idx}", flush=True)
        if args.max_samples is not None and len(sample_rows) >= int(args.max_samples):
            break

    labels = [int(x["label"]) for x in sample_rows]
    overall = {
        branch: _metrics(labels, [int(x[f"{branch}_pred"]) for x in sample_rows], int(args.num_classes))
        for branch in BRANCHES
    }
    overall["enhanced_vs_noisy_raw_mcnemar"] = _mcnemar(
        [bool(x["noisy_raw_correct"]) for x in sample_rows],
        [bool(x["enhanced_correct"]) for x in sample_rows],
    )
    overall["gate_fused_vs_noisy_raw_mcnemar"] = _mcnemar(
        [bool(x["noisy_raw_correct"]) for x in sample_rows],
        [bool(x["gate_fused_correct"]) for x in sample_rows],
    )
    overall["mean_gate"] = float(np.mean([float(x["gate"]) for x in sample_rows])) if sample_rows else 0.0

    condition_rows = _condition_rows(sample_rows, int(args.num_classes))
    _write_sample_predictions(output_dir / "sample_predictions.csv", sample_rows)
    _write_condition_table(output_dir / "condition_branch_ua.csv", condition_rows)
    (output_dir / "overall_branch_metrics.json").write_text(json.dumps(overall, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "samples": len(sample_rows),
                "noisy_raw_ua": overall["noisy_raw"]["ua"],
                "enhanced_ua": overall["enhanced"]["ua"],
                "gate_fused_ua": overall["gate_fused"]["ua"],
                "enhanced_minus_noisy_raw_ua": overall["enhanced"]["ua"] - overall["noisy_raw"]["ua"],
                "gate_fused_minus_noisy_raw_ua": overall["gate_fused"]["ua"] - overall["noisy_raw"]["ua"],
                "mean_gate": overall["mean_gate"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
