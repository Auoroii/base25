from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.noise import noisy_collate_fn
from tools.analyze_gate_enhancement import (
    _build_dataset,
    _build_test_df,
    _get_device_local,
    _load_student,
    _load_yaml_local,
    _snr_db,
)


def _safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in str(value)).strip("_")


def _svg_wrap(width: int, height: int, body: list[str]) -> str:
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="#ffffff"/>',
            *body,
            "</svg>",
        ]
    )


def _draw_signal_panel(
    body: list[str],
    *,
    x: int,
    y: int,
    w: int,
    h: int,
    title: str,
    samples: np.ndarray,
    sample_rate: int,
    color: str,
) -> None:
    body.append(
        f'<text x="{x}" y="{y - 16}" font-size="20" font-family="Segoe UI, Arial, sans-serif" font-weight="700" fill="#111827">{title}</text>'
    )
    body.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="white" stroke="#374151" stroke-width="1.2"/>')
    body.append(f'<line x1="{x}" y1="{y + h / 2:.1f}" x2="{x + w}" y2="{y + h / 2:.1f}" stroke="#d1d5db" stroke-width="1"/>')
    body.append(
        f'<text x="{x - 8}" y="{y + h / 2 + 4:.1f}" text-anchor="end" font-size="11" font-family="Segoe UI, Arial, sans-serif" fill="#6b7280">0</text>'
    )
    body.append(
        f'<text x="{x - 8}" y="{y + 12:.1f}" text-anchor="end" font-size="11" font-family="Segoe UI, Arial, sans-serif" fill="#6b7280">1</text>'
    )
    body.append(
        f'<text x="{x - 8}" y="{y + h - 4:.1f}" text-anchor="end" font-size="11" font-family="Segoe UI, Arial, sans-serif" fill="#6b7280">-1</text>'
    )

    if samples.size == 0:
        return

    xs = np.linspace(x, x + w, num=samples.size, endpoint=True)
    ys = y + (1.0 - np.clip(samples, -1.0, 1.0)) * 0.5 * h
    points = " ".join(f"{px:.2f},{py:.2f}" for px, py in zip(xs, ys))
    body.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.1" points="{points}"/>')

    duration_s = samples.size / max(sample_rate, 1)
    for tick_idx in range(6):
        frac = tick_idx / 5
        tick_x = x + frac * w
        value = duration_s * frac
        body.append(f'<line x1="{tick_x:.1f}" y1="{y + h}" x2="{tick_x:.1f}" y2="{y + h + 5}" stroke="#374151" stroke-width="1"/>')
        body.append(
            f'<text x="{tick_x:.1f}" y="{y + h + 20}" text-anchor="middle" font-size="11" font-family="Segoe UI, Arial, sans-serif" fill="#6b7280">{value:.2f}s</text>'
        )


def _plot_waveforms_svg(
    clean: np.ndarray,
    noisy: np.ndarray,
    enhanced: np.ndarray,
    *,
    sample_rate: int,
    output_path: Path,
    title: str,
) -> None:
    width = 1320
    height = 980
    left = 110
    top = 90
    panel_w = 1120
    panel_h = 220
    gap = 65
    body: list[str] = [
        f'<text x="{left}" y="42" font-size="28" font-family="Segoe UI, Arial, sans-serif" font-weight="700" fill="#111827">{title}</text>',
        f'<text x="{left}" y="66" font-size="13" font-family="Segoe UI, Arial, sans-serif" fill="#4b5563">Sample rate: {sample_rate} Hz | Duration: {len(noisy) / max(sample_rate, 1):.2f} s</text>',
    ]
    panels = [
        ("Clean Reference", clean, "#2563eb"),
        ("Noisy Input", noisy, "#dc2626"),
        ("Enhanced Output", enhanced, "#059669"),
        ("Enhanced - Noisy", enhanced - noisy, "#7c3aed"),
    ]
    for idx, (name, samples, color) in enumerate(panels):
        panel_y = top + idx * (panel_h + gap)
        _draw_signal_panel(
            body,
            x=left,
            y=panel_y,
            w=panel_w,
            h=panel_h,
            title=name,
            samples=samples,
            sample_rate=sample_rate,
            color=color,
        )

    output_path.write_text(_svg_wrap(width, height, body), encoding="utf-8")


def _load_sample_metrics_row(sample_metrics: Path, rank: int) -> Dict[str, str]:
    with sample_metrics.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"sample_metrics is empty: {sample_metrics}")
    rank = max(1, int(rank))
    if rank > len(rows):
        raise IndexError(f"rank {rank} exceeds sample_metrics row count {len(rows)}")
    return rows[rank - 1]


def _matches(batch: Dict[str, Any], idx: int, args: argparse.Namespace) -> bool:
    if args.speaker_id and str(batch["speaker_ids"][idx]) != args.speaker_id:
        return False
    if args.utt_id and str(batch["utt_ids"][idx]) != args.utt_id:
        return False
    if args.noise_type and str(batch["noise_types"][idx]) != args.noise_type:
        return False
    if args.snr_db is not None and abs(float(batch["snr_db"][idx]) - float(args.snr_db)) > 1e-6:
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Export clean/noisy/enhanced waveform comparison for one sample.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--metadata_csv", type=str, default=None)
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--fold_speaker", type=str, default=None)
    parser.add_argument("--audio_root", type=str, default=None)
    parser.add_argument("--speaker_id", type=str, default=None)
    parser.add_argument("--utt_id", type=str, default=None)
    parser.add_argument("--noise_type", type=str, default=None)
    parser.add_argument("--snr_db", type=float, default=None)
    parser.add_argument("--sample_metrics", type=str, default=None)
    parser.add_argument("--sample_rank", type=int, default=1)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    if args.sample_metrics:
        row = _load_sample_metrics_row(Path(args.sample_metrics).resolve(), args.sample_rank)
        args.speaker_id = row["speaker_id"]
        args.utt_id = row["utt_id"]
        args.noise_type = row["noise_type"]
        args.snr_db = float(row["snr_db"])

    if not any([args.sample_metrics, args.speaker_id, args.utt_id, args.noise_type, args.snr_db is not None]):
        raise ValueError("Provide either --sample_metrics/--sample_rank or explicit sample keys.")

    config = _load_yaml_local(args.config)
    metadata_csv = args.metadata_csv or config["paths"]["metadata_csv"]
    checkpoint_path = Path(args.checkpoint).resolve()
    device = torch.device(args.device) if args.device else _get_device_local()
    model = _load_student(checkpoint_path, device=device)

    manifest_path: Optional[Path] = None
    if args.manifest:
        manifest_path = Path(args.manifest).resolve()
    else:
        candidate = checkpoint_path.parent / "full_val_manifest.json"
        if candidate.is_file():
            manifest_path = candidate

    test_df = None
    if manifest_path is None:
        test_df = _build_test_df(config, metadata_csv=metadata_csv, fold_speaker=args.fold_speaker)

    dataset, _ = _build_dataset(
        test_df=test_df,
        config=config,
        manifest_path=manifest_path,
        eval_seed=int(config.get("training", {}).get("seed", 1234)),
        audio_root=args.audio_root,
    )

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=noisy_collate_fn,
    )

    match: Optional[Dict[str, Any]] = None
    sample_rate = int(config["audio"]["sample_rate"])
    with torch.no_grad():
        for batch in loader:
            if not _matches(batch, 0, args):
                continue
            inputs = batch["noisy_input_values"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(inputs, attention_mask=attention_mask, condition_source="predicted")
            length = int(attention_mask[0].sum().item())
            clean = batch["clean_input_values"][0, :length].float().cpu()
            noisy = batch["noisy_input_values"][0, :length].float().cpu()
            enhanced = outputs["enhanced_wav"][0, :length].detach().cpu().float()
            gate = float(outputs["gate"].view(-1)[0].item())
            match = {
                "clean": clean.numpy(),
                "noisy": noisy.numpy(),
                "enhanced": enhanced.numpy(),
                "speaker_id": batch["speaker_ids"][0],
                "utt_id": batch["utt_ids"][0],
                "noise_type": str(batch["noise_types"][0]),
                "snr_db": float(batch["snr_db"][0]),
                "gate": gate,
                "input_snr_db": _snr_db(clean, noisy),
                "enhanced_snr_db": _snr_db(clean, enhanced),
            }
            break

    if match is None:
        raise RuntimeError("Sample not found. Check speaker_id/utt_id/noise_type/snr_db.")

    sample_name = "_".join(
        [
            _safe_name(match["speaker_id"]),
            _safe_name(match["utt_id"]),
            _safe_name(match["noise_type"]),
            _safe_name(f"{match['snr_db']:.1f}dB"),
        ]
    )
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else (ROOT / "analysis" / "waveform_compare" / checkpoint_path.parent.name / sample_name).resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    sf.write(output_dir / "clean.wav", match["clean"], sample_rate)
    sf.write(output_dir / "noisy_input.wav", match["noisy"], sample_rate)
    sf.write(output_dir / "enhanced_output.wav", match["enhanced"], sample_rate)

    meta = {
        "speaker_id": match["speaker_id"],
        "utt_id": match["utt_id"],
        "noise_type": match["noise_type"],
        "snr_db": match["snr_db"],
        "gate": match["gate"],
        "input_snr_db": match["input_snr_db"],
        "enhanced_snr_db": match["enhanced_snr_db"],
        "delta_snr_db": match["enhanced_snr_db"] - match["input_snr_db"],
        "sample_rate": sample_rate,
        "num_samples": int(len(match["noisy"])),
    }
    (output_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    title = (
        f"{match['speaker_id']} | {match['utt_id']} | {match['noise_type']} @ {match['snr_db']:.1f} dB | "
        f"gate={match['gate']:.3f} | delta_snr={meta['delta_snr_db']:.3f} dB"
    )
    _plot_waveforms_svg(
        match["clean"],
        match["noisy"],
        match["enhanced"],
        sample_rate=sample_rate,
        output_path=output_dir / "waveform_compare.svg",
        title=title,
    )

    print(json.dumps({"output_dir": str(output_dir), **meta}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
