from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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


def _read_wav(path: Path, sample_rate: int, max_seconds: Optional[float]) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"audio file not found: {path}")
    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = np.mean(np.asarray(wav, dtype=np.float32), axis=1)
    if int(sr) != int(sample_rate):
        duration = wav.shape[0] / float(sr)
        target_len = max(1, int(round(duration * int(sample_rate))))
        old_x = np.linspace(0.0, duration, num=wav.shape[0], endpoint=False)
        new_x = np.linspace(0.0, duration, num=target_len, endpoint=False)
        wav = np.interp(new_x, old_x, wav).astype(np.float32)
    if max_seconds is not None:
        max_len = int(round(float(max_seconds) * int(sample_rate)))
        wav = wav[:max_len]
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 1.0:
        wav = wav / peak
    return wav.astype(np.float32, copy=False)


def _match_length(wav: np.ndarray, length: int) -> np.ndarray:
    if wav.shape[0] >= length:
        return wav[:length]
    if wav.size == 0:
        return np.zeros(length, dtype=np.float32)
    repeats = int(np.ceil(length / wav.shape[0]))
    return np.tile(wav, repeats)[:length].astype(np.float32, copy=False)


def _mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    noise = _match_length(noise, clean.shape[0])
    clean_power = float(np.mean(clean * clean)) + 1e-12
    noise_power = float(np.mean(noise * noise)) + 1e-12
    target_noise_power = clean_power / (10.0 ** (float(snr_db) / 10.0))
    scaled_noise = noise * np.sqrt(target_noise_power / noise_power)
    mixed = clean + scaled_noise
    peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    if peak > 1.0:
        mixed = mixed / peak
    return mixed.astype(np.float32, copy=False)


def _infer_enhanced(model: torch.nn.Module, noisy: np.ndarray, device: torch.device) -> Tuple[np.ndarray, Optional[float]]:
    wav = torch.from_numpy(noisy).float().unsqueeze(0).to(device)
    attention_mask = torch.ones_like(wav, dtype=torch.long, device=device)
    with torch.no_grad():
        outputs = model(wav, attention_mask=attention_mask, condition_source="predicted")
    enhanced = outputs["enhanced_wav"][0, : noisy.shape[0]].detach().cpu().float().numpy()
    gate_tensor = outputs.get("gate")
    gate = None
    if gate_tensor is not None and gate_tensor.numel() > 0:
        gate = float(gate_tensor.detach().float().reshape(-1)[0].cpu().item())
    return enhanced.astype(np.float32, copy=False), gate


def _load_manifest_sample(args: argparse.Namespace, config: Dict[str, Any], device: torch.device, model: torch.nn.Module) -> Dict[str, Any]:
    metadata_csv = args.metadata_csv or config["paths"]["metadata_csv"]
    checkpoint_path = Path(args.checkpoint).resolve()
    manifest_path: Optional[Path] = Path(args.manifest).resolve() if args.manifest else None
    if manifest_path is None:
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
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=noisy_collate_fn)

    with torch.no_grad():
        for batch in loader:
            if not _matches(batch, 0, args):
                continue
            inputs = batch["noisy_input_values"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(inputs, attention_mask=attention_mask, condition_source="predicted")
            length = int(attention_mask[0].sum().item())
            clean = batch["clean_input_values"][0, :length].float().cpu().numpy()
            noisy = batch["noisy_input_values"][0, :length].float().cpu().numpy()
            enhanced = outputs["enhanced_wav"][0, :length].detach().cpu().float().numpy()
            gate = outputs.get("gate")
            gate_value = None
            if gate is not None and gate.numel() > 0:
                gate_value = float(gate.detach().float().reshape(-1)[0].cpu().item())
            return {
                "clean": clean,
                "noisy": noisy,
                "enhanced": enhanced,
                "speaker_id": str(batch["speaker_ids"][0]),
                "utt_id": str(batch["utt_ids"][0]),
                "noise_type": str(batch["noise_types"][0]),
                "snr_db": float(batch["snr_db"][0]),
                "gate": gate_value,
            }

    raise RuntimeError("Sample not found. Check speaker_id/utt_id/noise_type/snr_db.")


def _build_manifest_loader(args: argparse.Namespace, config: Dict[str, Any]) -> torch.utils.data.DataLoader:
    metadata_csv = args.metadata_csv or config["paths"]["metadata_csv"]
    checkpoint_path = Path(args.checkpoint).resolve()
    manifest_path: Optional[Path] = Path(args.manifest).resolve() if args.manifest else None
    if manifest_path is None:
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
    return torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=noisy_collate_fn)


def _match_from_batch(batch: Dict[str, Any], model: torch.nn.Module, device: torch.device) -> Dict[str, Any]:
    inputs = batch["noisy_input_values"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    with torch.no_grad():
        outputs = model(inputs, attention_mask=attention_mask, condition_source="predicted")
    length = int(attention_mask[0].sum().item())
    clean = batch["clean_input_values"][0, :length].float().cpu().numpy()
    noisy = batch["noisy_input_values"][0, :length].float().cpu().numpy()
    enhanced = outputs["enhanced_wav"][0, :length].detach().cpu().float().numpy()
    gate = outputs.get("gate")
    gate_value = None
    if gate is not None and gate.numel() > 0:
        gate_value = float(gate.detach().float().reshape(-1)[0].cpu().item())
    return {
        "clean": clean,
        "noisy": noisy,
        "enhanced": enhanced,
        "speaker_id": str(batch["speaker_ids"][0]),
        "utt_id": str(batch["utt_ids"][0]),
        "noise_type": str(batch["noise_types"][0]),
        "snr_db": float(batch["snr_db"][0]),
        "gate": gate_value,
    }


def _spectrogram_db(wav: np.ndarray, sample_rate: int, n_fft: int, hop_length: int, win_length: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    tensor = torch.from_numpy(np.asarray(wav, dtype=np.float32))
    window = torch.hann_window(win_length)
    spec = torch.stft(
        tensor,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        return_complex=True,
    )
    mag = spec.abs().clamp_min(1e-8)
    db = 20.0 * torch.log10(mag)
    freqs = np.linspace(0.0, sample_rate / 2.0, db.shape[0])
    times = np.arange(db.shape[1], dtype=np.float32) * hop_length / float(sample_rate)
    return db.numpy(), times, freqs


def _plot_spectrograms(
    panels: Sequence[Tuple[str, np.ndarray]],
    *,
    sample_rate: int,
    n_fft: int,
    hop_length: int,
    win_length: int,
    output_path: Path,
    title: str,
) -> None:
    import matplotlib.pyplot as plt

    specs = []
    for name, wav in panels:
        db, times, freqs = _spectrogram_db(wav, sample_rate, n_fft, hop_length, win_length)
        specs.append((name, db, times, freqs))
    vmax = max(float(np.max(db)) for _, db, _, _ in specs)
    vmin = vmax - 80.0

    fig_h = max(3.0, 2.8 * len(specs))
    fig, axes = plt.subplots(len(specs), 1, figsize=(13.5, fig_h), constrained_layout=True)
    if len(specs) == 1:
        axes = [axes]
    fig.suptitle(title, fontsize=13)
    image = None
    for ax, (name, db, times, freqs) in zip(axes, specs):
        t_max = float(times[-1]) if times.size else 0.0
        image = ax.imshow(
            db,
            origin="lower",
            aspect="auto",
            extent=[0.0, t_max, float(freqs[0]), float(freqs[-1])],
            cmap="magma",
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_title(name, loc="left", fontsize=11)
        ax.set_ylabel("Frequency (Hz)")
        ax.set_ylim(0, sample_rate / 2.0)
    axes[-1].set_xlabel("Time (s)")
    if image is not None:
        fig.colorbar(image, ax=axes, location="right", shrink=0.86, label="Magnitude (dB)")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _sample_name(match: Dict[str, Any]) -> str:
    sample_name_parts = [
        _safe_name(match["speaker_id"]),
        _safe_name(match["utt_id"]),
        _safe_name(match["noise_type"]),
    ]
    if match["snr_db"] is not None:
        sample_name_parts.append(_safe_name(f"{float(match['snr_db']):.1f}dB"))
    return "_".join(part for part in sample_name_parts if part)


def _title_and_snr(match: Dict[str, Any]) -> Tuple[str, Optional[float], Optional[float], Optional[float]]:
    input_snr = None
    enhanced_snr = None
    delta_snr = None
    if match["clean"] is not None:
        clean_t = torch.from_numpy(match["clean"]).float()
        input_snr = _snr_db(clean_t, torch.from_numpy(match["noisy"]).float())
        enhanced_snr = _snr_db(clean_t, torch.from_numpy(match["enhanced"]).float())
        delta_snr = enhanced_snr - input_snr

    title_bits = [f"{match['speaker_id']} | {match['utt_id']} | {match['noise_type']}"]
    if match["snr_db"] is not None:
        title_bits.append(f"{float(match['snr_db']):.1f} dB")
    if match["gate"] is not None:
        title_bits.append(f"gate={float(match['gate']):.3f}")
    if delta_snr is not None:
        title_bits.append(f"delta_snr={delta_snr:.3f} dB")
    return " | ".join(title_bits), input_snr, enhanced_snr, delta_snr


def _save_match_outputs(
    match: Dict[str, Any],
    *,
    output_dir: Path,
    sample_rate: int,
    n_fft: int,
    hop_length: int,
    win_length: int,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    sf.write(output_dir / "noisy_input.wav", match["noisy"], sample_rate)
    sf.write(output_dir / "enhanced_output.wav", match["enhanced"], sample_rate)
    panels = []
    if match["clean"] is not None:
        sf.write(output_dir / "clean.wav", match["clean"], sample_rate)
        panels.append(("Clean Reference", match["clean"]))
    panels.extend([("Noisy Input", match["noisy"]), ("Enhanced Output", match["enhanced"])])

    title, input_snr, enhanced_snr, delta_snr = _title_and_snr(match)
    _plot_spectrograms(
        panels,
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        output_path=output_dir / "spectrogram_compare.png",
        title=title,
    )
    _plot_spectrograms(
        [("Enhanced Output", match["enhanced"])],
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        output_path=output_dir / "enhanced_spectrogram.png",
        title=title,
    )

    meta = {
        "speaker_id": match["speaker_id"],
        "utt_id": match["utt_id"],
        "noise_type": match["noise_type"],
        "snr_db": match["snr_db"],
        "gate": match["gate"],
        "input_snr_db": input_snr,
        "enhanced_snr_db": enhanced_snr,
        "delta_snr_db": delta_snr,
        "sample_rate": sample_rate,
        "num_samples": int(len(match["noisy"])),
        "n_fft": n_fft,
        "hop_length": hop_length,
        "win_length": win_length,
        "output_dir": str(output_dir),
    }
    (output_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def _write_summary_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "speaker_id",
        "utt_id",
        "noise_type",
        "snr_db",
        "gate",
        "input_snr_db",
        "enhanced_snr_db",
        "delta_snr_db",
        "sample_rate",
        "num_samples",
        "n_fft",
        "hop_length",
        "win_length",
        "output_dir",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name) for name in fieldnames})


def _export_eval_batch(
    args: argparse.Namespace,
    *,
    config: Dict[str, Any],
    model: torch.nn.Module,
    device: torch.device,
    output_root: Path,
    sample_rate: int,
    n_fft: int,
    hop_length: int,
    win_length: int,
) -> List[Dict[str, Any]]:
    loader = _build_manifest_loader(args, config)
    max_per_condition = max(1, int(args.max_per_condition))
    max_samples = int(args.max_samples) if args.max_samples is not None else None
    condition_counts: Dict[Tuple[str, float], int] = {}
    rows: List[Dict[str, Any]] = []
    with torch.no_grad():
        for batch in loader:
            noise_type = str(batch["noise_types"][0])
            snr_db = float(batch["snr_db"][0])
            key = (noise_type, snr_db)
            if condition_counts.get(key, 0) >= max_per_condition:
                continue
            match = _match_from_batch(batch, model, device)
            condition_counts[key] = condition_counts.get(key, 0) + 1
            sample_dir = output_root / _sample_name(match)
            rows.append(
                _save_match_outputs(
                    match,
                    output_dir=sample_dir,
                    sample_rate=sample_rate,
                    n_fft=n_fft,
                    hop_length=hop_length,
                    win_length=win_length,
                )
            )
            print(f"saved {len(rows)}: {sample_dir}", flush=True)
            if max_samples is not None and len(rows) >= max_samples:
                break
    _write_summary_csv(output_root / "summary.csv", rows)
    (output_root / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Export enhanced speech spectrograms from a trained SER enhancement checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--input_wav", type=str, default=None, help="Noisy input wav to enhance directly.")
    parser.add_argument("--clean_wav", type=str, default=None, help="Optional clean reference wav for comparison.")
    parser.add_argument("--noise_wav", type=str, default=None, help="Optional noise wav to mix with input_wav before enhancement.")
    parser.add_argument("--mix_snr_db", type=float, default=None, help="SNR used when --noise_wav is provided.")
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
    parser.add_argument("--batch_eval", action="store_true", help="Export representative samples from the evaluation manifest.")
    parser.add_argument("--max_per_condition", type=int, default=1, help="Samples per (noise_type, snr_db) in --batch_eval mode.")
    parser.add_argument("--max_samples", type=int, default=None, help="Optional total sample cap in --batch_eval mode.")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--n_fft", type=int, default=None)
    parser.add_argument("--hop_length", type=int, default=None)
    parser.add_argument("--win_length", type=int, default=None)
    args = parser.parse_args()

    if args.sample_metrics:
        row = _load_sample_metrics_row(Path(args.sample_metrics).resolve(), args.sample_rank)
        args.speaker_id = row["speaker_id"]
        args.utt_id = row["utt_id"]
        args.noise_type = row["noise_type"]
        args.snr_db = float(row["snr_db"])

    config = _load_yaml_local(args.config)
    sample_rate = int(config["audio"]["sample_rate"])
    max_seconds = config.get("audio", {}).get("max_seconds")
    checkpoint_path = Path(args.checkpoint).resolve()
    device = torch.device(args.device) if args.device else _get_device_local()
    model = _load_student(checkpoint_path, device=device)

    if args.input_wav:
        clean = _read_wav(Path(args.input_wav).resolve(), sample_rate, max_seconds)
        noisy = clean
        noise_type = None
        snr_value = None
        if args.noise_wav:
            if args.mix_snr_db is None:
                raise ValueError("--mix_snr_db is required when --noise_wav is provided.")
            noise = _read_wav(Path(args.noise_wav).resolve(), sample_rate, max_seconds)
            noisy = _mix_at_snr(clean, noise, args.mix_snr_db)
            noise_type = Path(args.noise_wav).stem
            snr_value = float(args.mix_snr_db)
        elif args.clean_wav:
            clean = _read_wav(Path(args.clean_wav).resolve(), sample_rate, max_seconds)
            noisy = _read_wav(Path(args.input_wav).resolve(), sample_rate, max_seconds)
            length = min(clean.shape[0], noisy.shape[0])
            clean = clean[:length]
            noisy = noisy[:length]
        enhanced, gate = _infer_enhanced(model, noisy, device)
        match = {
            "clean": clean if (args.clean_wav or args.noise_wav) else None,
            "noisy": noisy,
            "enhanced": enhanced,
            "speaker_id": "input",
            "utt_id": Path(args.input_wav).stem,
            "noise_type": noise_type or "direct",
            "snr_db": snr_value,
            "gate": gate,
        }
    else:
        if args.batch_eval:
            match = None
        elif not any([args.sample_metrics, args.speaker_id, args.utt_id, args.noise_type, args.snr_db is not None]):
            raise ValueError("Provide --input_wav, or provide manifest sample keys such as --utt_id/--noise_type/--snr_db.")
        else:
            match = _load_manifest_sample(args, config, device, model)

    n_fft = int(args.n_fft or config["model"].get("enhancement_fft_size", 512))
    hop_length = int(args.hop_length or config["model"].get("enhancement_hop_length", 128))
    win_length = int(args.win_length or config["model"].get("enhancement_win_length", 512))

    if args.batch_eval:
        output_root = (
            Path(args.output_dir).resolve()
            if args.output_dir
            else (ROOT / "analysis" / "spectrogram_compare" / checkpoint_path.parent.name / "eval_representative").resolve()
        )
        rows = _export_eval_batch(
            args,
            config=config,
            model=model,
            device=device,
            output_root=output_root,
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
        )
        print(json.dumps({"output_dir": str(output_root), "num_exported": len(rows)}, ensure_ascii=False, indent=2))
        return

    if match is None:
        raise RuntimeError("Internal error: no sample was selected.")

    sample_name = _sample_name(match)
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else (ROOT / "analysis" / "spectrogram_compare" / checkpoint_path.parent.name / sample_name).resolve()
    )
    meta = _save_match_outputs(
        match,
        output_dir=output_dir,
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
    )
    print(json.dumps({"output_dir": str(output_dir), **meta}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
