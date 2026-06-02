from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENTS = {
    "resunet": Path(r"E:\桌面\训练数据\base14\A5_resunet"),
    "se_resunet": Path(r"E:\桌面\训练数据\base13\A5_se_resunet"),
}
DEFAULT_OUTPUT = ROOT / "analysis" / "resunet_vs_se_resunet_plots"


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _safe_float(value: str | None) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None
    return float(text)


def _safe_int(value: str | None) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None
    return int(float(text))


def _latest_epoch_csv(folder: Path) -> Path:
    epoch_files = sorted(folder.glob("epoch_*.csv"))
    if not epoch_files:
        raise FileNotFoundError(f"No epoch_*.csv found in {folder}")
    return epoch_files[-1]


def _epoch_from_path(path: Path) -> int:
    stem = path.stem
    return int(stem.split("_")[-1])


def _compute_acc(rows: Sequence[Dict[str, str]], true_key: str, pred_key: str) -> float:
    total = len(rows)
    if total == 0:
        return 0.0
    correct = 0
    for row in rows:
        if row[true_key] == row[pred_key]:
            correct += 1
    return correct / total


def _confusion_matrix(
    rows: Sequence[Dict[str, str]],
    true_key: str,
    pred_key: str,
    labels: Sequence[int],
) -> List[List[int]]:
    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]
    for row in rows:
        true_label = int(row[true_key])
        pred_label = int(row[pred_key])
        matrix[label_to_idx[true_label]][label_to_idx[pred_label]] += 1
    return matrix


def _bin_hist(values: Sequence[float], bins: int = 10) -> Tuple[List[str], List[int]]:
    counts = [0 for _ in range(bins)]
    for value in values:
        idx = min(bins - 1, max(0, int(value * bins)))
        counts[idx] += 1
    labels = []
    for idx in range(bins):
        left = idx / bins
        right = (idx + 1) / bins
        labels.append(f"{left:.1f}-{right:.1f}")
    return labels, counts


def _json_loads(text: str | None) -> Dict[str, float]:
    if not text:
        return {}
    return {str(k): float(v) for k, v in json.loads(text).items()}


def _mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate training/evaluation plots from SER experiment folders."
    )
    parser.add_argument(
        "--exp",
        action="append",
        default=[],
        help="Experiment in the form label=path. Can be passed multiple times.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT),
        help="Directory where plot subfolders will be written.",
    )
    return parser.parse_args()


def _resolve_experiments(items: Sequence[str]) -> Dict[str, Path]:
    if not items:
        return dict(DEFAULT_EXPERIMENTS)
    experiments: Dict[str, Path] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid --exp value: {item}. Expected label=path.")
        label, raw_path = item.split("=", 1)
        label = label.strip()
        raw_path = raw_path.strip()
        if not label or not raw_path:
            raise ValueError(f"Invalid --exp value: {item}. Expected label=path.")
        experiments[label] = Path(raw_path)
    return experiments


def _svg_header(width: int, height: int) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<style>',
        "text { font-family: Arial, sans-serif; fill: #222; }",
        ".title { font-size: 18px; font-weight: 700; }",
        ".axis { font-size: 11px; }",
        ".legend { font-size: 12px; }",
        ".small { font-size: 10px; }",
        "</style>",
    ]


def _svg_footer(lines: List[str]) -> str:
    lines.append("</svg>")
    return "\n".join(lines)


def _nice_range(values: Sequence[float]) -> Tuple[float, float]:
    finite = [float(v) for v in values if v is not None]
    if not finite:
        return 0.0, 1.0
    y_min = min(finite)
    y_max = max(finite)
    if math.isclose(y_min, y_max):
        pad = 1.0 if y_min == 0 else abs(y_min) * 0.1
        return y_min - pad, y_max + pad
    pad = (y_max - y_min) * 0.08
    return y_min - pad, y_max + pad


def _color(idx: int) -> str:
    palette = [
        "#1f77b4",
        "#d62728",
        "#2ca02c",
        "#ff7f0e",
        "#9467bd",
        "#8c564b",
        "#17becf",
        "#bcbd22",
    ]
    return palette[idx % len(palette)]


def _line_plot_svg(
    title: str,
    x_label: str,
    y_label: str,
    series: Sequence[Tuple[str, Sequence[Tuple[float, float]]]],
    width: int = 960,
    height: int = 540,
) -> str:
    left, right, top, bottom = 70, 30, 55, 60
    plot_w = width - left - right
    plot_h = height - top - bottom
    all_x = [x for _, pts in series for x, _ in pts]
    all_y = [y for _, pts in series for _, y in pts]
    x_min, x_max = min(all_x), max(all_x)
    y_min, y_max = _nice_range(all_y)

    def sx(x: float) -> float:
        if math.isclose(x_min, x_max):
            return left + plot_w / 2
        return left + (x - x_min) / (x_max - x_min) * plot_w

    def sy(y: float) -> float:
        if math.isclose(y_min, y_max):
            return top + plot_h / 2
        return top + (y_max - y) / (y_max - y_min) * plot_h

    lines = _svg_header(width, height)
    lines.append(f'<text class="title" x="{width / 2}" y="28" text-anchor="middle">{title}</text>')
    lines.append(
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="white" stroke="#444" stroke-width="1"/>'
    )

    for tick_idx in range(6):
        frac = tick_idx / 5
        y = top + frac * plot_h
        value = y_max - frac * (y_max - y_min)
        lines.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#ddd" stroke-width="1"/>'
        )
        lines.append(
            f'<text class="axis" x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{value:.3f}</text>'
        )

    x_ticks = sorted(set(int(x) for x in all_x))
    if len(x_ticks) > 12:
        stride = math.ceil(len(x_ticks) / 12)
        x_ticks = x_ticks[::stride]
        if x_max not in x_ticks:
            x_ticks.append(int(x_max))
    for value in x_ticks:
        x = sx(float(value))
        lines.append(
            f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + plot_h}" stroke="#eee" stroke-width="1"/>'
        )
        lines.append(
            f'<text class="axis" x="{x:.1f}" y="{top + plot_h + 18}" text-anchor="middle">{value}</text>'
        )

    for idx, (name, pts) in enumerate(series):
        color = _color(idx)
        pts = sorted(pts, key=lambda item: item[0])
        poly = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
        lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{poly}"/>'
        )
        for x, y in pts:
            lines.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3" fill="{color}"/>')

    legend_x = left + 10
    legend_y = height - 20
    for idx, (name, _) in enumerate(series):
        x = legend_x + idx * 180
        color = _color(idx)
        lines.append(f'<line x1="{x}" y1="{legend_y}" x2="{x + 18}" y2="{legend_y}" stroke="{color}" stroke-width="3"/>')
        lines.append(f'<text class="legend" x="{x + 24}" y="{legend_y + 4}">{name}</text>')

    lines.append(f'<text class="axis" x="{width / 2}" y="{height - 15}" text-anchor="middle">{x_label}</text>')
    lines.append(
        f'<text class="axis" x="18" y="{height / 2}" text-anchor="middle" transform="rotate(-90 18 {height / 2})">{y_label}</text>'
    )
    return _svg_footer(lines)


def _histogram_svg(
    title: str,
    x_label: str,
    y_label: str,
    labels: Sequence[str],
    series: Sequence[Tuple[str, Sequence[int]]],
    width: int = 960,
    height: int = 540,
) -> str:
    left, right, top, bottom = 70, 30, 55, 90
    plot_w = width - left - right
    plot_h = height - top - bottom
    max_count = max(max(vals) for _, vals in series) if series else 1
    max_count = max(max_count, 1)
    group_count = len(labels)
    bar_group_w = plot_w / max(group_count, 1)
    bar_w = bar_group_w / max(len(series) + 1, 2)

    lines = _svg_header(width, height)
    lines.append(f'<text class="title" x="{width / 2}" y="28" text-anchor="middle">{title}</text>')
    lines.append(f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="white" stroke="#444"/>')

    for tick_idx in range(6):
        frac = tick_idx / 5
        y = top + frac * plot_h
        value = round(max_count - frac * max_count)
        lines.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#ddd"/>')
        lines.append(f'<text class="axis" x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{value}</text>')

    for idx, label in enumerate(labels):
        group_x = left + idx * bar_group_w
        for s_idx, (_, counts) in enumerate(series):
            count = counts[idx]
            h = 0 if max_count == 0 else (count / max_count) * plot_h
            x = group_x + s_idx * bar_w + 8
            y = top + plot_h - h
            lines.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w - 12:.1f}" height="{h:.1f}" fill="{_color(s_idx)}" opacity="0.85"/>'
            )
        label_x = group_x + bar_group_w / 2
        lines.append(
            f'<text class="small" x="{label_x:.1f}" y="{top + plot_h + 16}" text-anchor="end" transform="rotate(-45 {label_x:.1f} {top + plot_h + 16})">{label}</text>'
        )

    legend_x = left + 10
    legend_y = height - 24
    for idx, (name, _) in enumerate(series):
        x = legend_x + idx * 180
        lines.append(f'<rect x="{x}" y="{legend_y - 10}" width="18" height="10" fill="{_color(idx)}"/>')
        lines.append(f'<text class="legend" x="{x + 24}" y="{legend_y}">{name}</text>')

    lines.append(f'<text class="axis" x="{width / 2}" y="{height - 10}" text-anchor="middle">{x_label}</text>')
    lines.append(
        f'<text class="axis" x="18" y="{height / 2}" text-anchor="middle" transform="rotate(-90 18 {height / 2})">{y_label}</text>'
    )
    return _svg_footer(lines)


def _heatmap_svg(
    title: str,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    matrix: Sequence[Sequence[int]],
    width: int = 720,
    height: int = 720,
) -> str:
    left, right, top, bottom = 130, 40, 80, 120
    plot_w = width - left - right
    plot_h = height - top - bottom
    rows = len(row_labels)
    cols = len(col_labels)
    cell_w = plot_w / max(cols, 1)
    cell_h = plot_h / max(rows, 1)
    max_val = max(max(row) for row in matrix) if matrix else 1
    max_val = max(max_val, 1)

    lines = _svg_header(width, height)
    lines.append(f'<text class="title" x="{width / 2}" y="32" text-anchor="middle">{title}</text>')
    lines.append(f'<text class="axis" x="{width / 2}" y="{height - 20}" text-anchor="middle">Predicted</text>')
    lines.append(f'<text class="axis" x="24" y="{height / 2}" text-anchor="middle" transform="rotate(-90 24 {height / 2})">True</text>')

    for r_idx, row in enumerate(matrix):
        for c_idx, value in enumerate(row):
            frac = value / max_val
            shade = int(255 - frac * 170)
            fill = f"rgb({shade},{shade},{255})"
            x = left + c_idx * cell_w
            y = top + r_idx * cell_h
            lines.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell_w:.1f}" height="{cell_h:.1f}" fill="{fill}" stroke="#bbb"/>'
            )
            text_color = "#111" if frac < 0.45 else "white"
            lines.append(
                f'<text x="{x + cell_w / 2:.1f}" y="{y + cell_h / 2 + 4:.1f}" text-anchor="middle" fill="{text_color}" font-size="12">{value}</text>'
            )

    for idx, label in enumerate(col_labels):
        x = left + idx * cell_w + cell_w / 2
        y = top + plot_h + 18
        lines.append(
            f'<text class="small" x="{x:.1f}" y="{y:.1f}" text-anchor="end" transform="rotate(-35 {x:.1f} {y:.1f})">{label}</text>'
        )
    for idx, label in enumerate(row_labels):
        y = top + idx * cell_h + cell_h / 2 + 4
        lines.append(f'<text class="small" x="{left - 8}" y="{y:.1f}" text-anchor="end">{label}</text>')

    return _svg_footer(lines)


def _summaries(experiment_dir: Path) -> Dict[str, object]:
    train_log = _read_csv(experiment_dir / "train_log.csv")
    aux_summary = _read_csv(experiment_dir / "aux_estimator_logs" / "train_epoch_summary.csv")
    gate_log = _read_csv(experiment_dir / "gate_log.csv")
    full_val_dir = experiment_dir / "aux_estimator_logs" / "full_val"
    latest_full_val = _latest_epoch_csv(full_val_dir)
    full_val_rows = _read_csv(latest_full_val)

    full_val_epoch_metrics = []
    for path in sorted(full_val_dir.glob("epoch_*.csv")):
        rows = _read_csv(path)
        full_val_epoch_metrics.append(
            {
                "epoch": _epoch_from_path(path),
                "noise_acc": _compute_acc(rows, "true_noise_type_id", "pred_noise_type_id"),
                "snr_acc": _compute_acc(rows, "true_snr_id", "pred_snr_id"),
            }
        )

    noise_labels = sorted({int(row["true_noise_type_id"]) for row in full_val_rows})
    noise_names = {}
    for row in full_val_rows:
        noise_names[int(row["true_noise_type_id"])] = row["true_noise_type"]
    snr_labels = sorted({int(row["true_snr_id"]) for row in full_val_rows})
    snr_names = {}
    for row in full_val_rows:
        snr_names[int(row["true_snr_id"])] = f'{float(row["true_snr_db"]):.0f}dB'

    noise_cm = _confusion_matrix(full_val_rows, "true_noise_type_id", "pred_noise_type_id", noise_labels)
    snr_cm = _confusion_matrix(full_val_rows, "true_snr_id", "pred_snr_id", snr_labels)

    noise_correct = [float(row["pred_noise_conf"]) for row in full_val_rows if row["true_noise_type_id"] == row["pred_noise_type_id"]]
    noise_wrong = [float(row["pred_noise_conf"]) for row in full_val_rows if row["true_noise_type_id"] != row["pred_noise_type_id"]]
    snr_correct = [float(row["pred_snr_conf"]) for row in full_val_rows if row["true_snr_id"] == row["pred_snr_id"]]
    snr_wrong = [float(row["pred_snr_conf"]) for row in full_val_rows if row["true_snr_id"] != row["pred_snr_id"]]

    return {
        "train_log": train_log,
        "aux_summary": aux_summary,
        "gate_log": gate_log,
        "full_val_epoch_metrics": full_val_epoch_metrics,
        "latest_epoch": _epoch_from_path(latest_full_val),
        "noise_cm": noise_cm,
        "noise_labels": [noise_names[idx] for idx in noise_labels],
        "snr_cm": snr_cm,
        "snr_labels": [snr_names[idx] for idx in snr_labels],
        "noise_hist": _bin_hist(noise_correct) + _bin_hist(noise_wrong),
        "snr_hist": _bin_hist(snr_correct) + _bin_hist(snr_wrong),
    }


def _plot_experiment(name: str, experiment_dir: Path, output_dir: Path) -> None:
    data = _summaries(experiment_dir)
    _mkdir(output_dir)

    train_rows = [row for row in data["train_log"] if row["split"] == "train"]
    proxy_rows = [row for row in data["train_log"] if row["split"] == "proxy_val"]
    full_rows = [row for row in data["train_log"] if row["split"] == "full_val"]

    loss_series = [
        ("train_total", [(int(row["epoch"]), float(row["total"])) for row in train_rows]),
        ("proxy_val_total", [(int(row["epoch"]), float(row["total"])) for row in proxy_rows]),
        ("full_val_total", [(int(row["epoch"]), float(row["total"])) for row in full_rows]),
    ]
    _write_text(
        output_dir / "loss_curves.svg",
        _line_plot_svg(
            title=f"{name} train/validation loss",
            x_label="Epoch",
            y_label="Loss",
            series=loss_series,
        ),
    )

    aux_rows = data["aux_summary"]
    val_rows = data["full_val_epoch_metrics"]
    acc_series = [
        ("train_noise_acc", [(int(row["epoch"]), float(row["train_noise_acc"])) for row in aux_rows]),
        ("val_noise_acc", [(int(row["epoch"]), float(row["noise_acc"])) for row in val_rows]),
        ("train_snr_acc", [(int(row["epoch"]), float(row["train_snr_acc"])) for row in aux_rows]),
        ("val_snr_acc", [(int(row["epoch"]), float(row["snr_acc"])) for row in val_rows]),
    ]
    _write_text(
        output_dir / "condition_accuracy_curves.svg",
        _line_plot_svg(
            title=f"{name} condition-estimator accuracy",
            x_label="Epoch",
            y_label="Accuracy",
            series=acc_series,
        ),
    )

    _write_text(
        output_dir / "noise_confusion_matrix.svg",
        _heatmap_svg(
            title=f"{name} noise confusion matrix (epoch {data['latest_epoch']})",
            row_labels=data["noise_labels"],
            col_labels=data["noise_labels"],
            matrix=data["noise_cm"],
        ),
    )
    _write_text(
        output_dir / "snr_confusion_matrix.svg",
        _heatmap_svg(
            title=f"{name} SNR confusion matrix (epoch {data['latest_epoch']})",
            row_labels=data["snr_labels"],
            col_labels=data["snr_labels"],
            matrix=data["snr_cm"],
        ),
    )

    noise_labels, noise_correct_bins, _, noise_wrong_bins = data["noise_hist"]
    _write_text(
        output_dir / "noise_confidence_histogram.svg",
        _histogram_svg(
            title=f"{name} noise confidence histogram (correct vs wrong)",
            x_label="Predicted confidence bin",
            y_label="Count",
            labels=noise_labels,
            series=[("correct", noise_correct_bins), ("wrong", noise_wrong_bins)],
        ),
    )

    snr_labels, snr_correct_bins, _, snr_wrong_bins = data["snr_hist"]
    _write_text(
        output_dir / "snr_confidence_histogram.svg",
        _histogram_svg(
            title=f"{name} SNR confidence histogram (correct vs wrong)",
            x_label="Predicted confidence bin",
            y_label="Count",
            labels=snr_labels,
            series=[("correct", snr_correct_bins), ("wrong", snr_wrong_bins)],
        ),
    )

    gate_rows = data["gate_log"]
    gate_series = [
        ("gate_mean", [(int(row["epoch"]), float(row["gate_mean"])) for row in gate_rows]),
        ("gate_min", [(int(row["epoch"]), float(row["gate_min"])) for row in gate_rows]),
        ("gate_max", [(int(row["epoch"]), float(row["gate_max"])) for row in gate_rows]),
    ]
    _write_text(
        output_dir / "gate_coefficients.svg",
        _line_plot_svg(
            title=f"{name} gate coefficients",
            x_label="Epoch",
            y_label="Gate value",
            series=gate_series,
        ),
    )

    snr_keys = sorted(
        {key for row in gate_rows for key in _json_loads(row.get("gate_by_snr_json")).keys()},
        key=lambda item: float(item),
    )
    gate_by_snr_series = []
    for snr_key in snr_keys:
        pts = []
        for row in gate_rows:
            gate_by_snr = _json_loads(row.get("gate_by_snr_json"))
            if snr_key in gate_by_snr:
                pts.append((int(row["epoch"]), gate_by_snr[snr_key]))
        gate_by_snr_series.append((f"SNR {snr_key}", pts))
    _write_text(
        output_dir / "gate_by_snr.svg",
        _line_plot_svg(
            title=f"{name} gate-by-SNR curves",
            x_label="Epoch",
            y_label="Gate mean",
            series=gate_by_snr_series,
        ),
    )

    summary = {
        "experiment_dir": str(experiment_dir),
        "latest_full_val_epoch": data["latest_epoch"],
        "plots": sorted(path.name for path in output_dir.glob("*.svg")),
    }
    _write_text(output_dir / "summary.json", json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> None:
    args = _parse_args()
    experiments = _resolve_experiments(args.exp)
    output_root = Path(args.output_dir)
    _mkdir(output_root)
    for name, exp_dir in experiments.items():
        if not exp_dir.is_dir():
            raise FileNotFoundError(f"Experiment directory not found: {exp_dir}")
        _plot_experiment(name, exp_dir, output_root / name)
    print(f"Saved plots to {output_root}")


if __name__ == "__main__":
    main()
