from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: Sequence[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _latest_epoch_csv(folder: Path) -> Path:
    files = sorted(folder.glob("epoch_*.csv"))
    if not files:
        raise FileNotFoundError(f"No epoch_*.csv found in {folder}")
    return files[-1]


def _epoch_num(path: Path) -> int:
    return int(path.stem.split("_")[-1])


def _safe_float(text: str) -> float:
    return float(str(text).strip())


def _compute_acc(rows: Sequence[Dict[str, str]], true_key: str, pred_key: str) -> float:
    if not rows:
        return 0.0
    correct = sum(1 for row in rows if row[true_key] == row[pred_key])
    return correct / len(rows)


def _count_by_label(rows: Sequence[Dict[str, str]], true_key: str, pred_key: str, label_key: str) -> List[Dict[str, object]]:
    labels = []
    seen = set()
    for row in rows:
        label = row[label_key]
        if label not in seen:
            labels.append(label)
            seen.add(label)
    out = []
    for label in labels:
        group = [row for row in rows if row[label_key] == label]
        correct = sum(1 for row in group if row[true_key] == row[pred_key])
        wrong = len(group) - correct
        out.append(
            {
                "label": label,
                "correct": correct,
                "wrong": wrong,
                "total": len(group),
                "error_rate": wrong / len(group) if group else 0.0,
            }
        )
    return out


def _confusion_matrix(
    rows: Sequence[Dict[str, str]],
    true_key: str,
    pred_key: str,
    label_id_key: str,
    label_name_key: str,
) -> Tuple[List[str], List[List[int]]]:
    pairs = []
    seen = set()
    for row in rows:
        label_id = int(row[label_id_key])
        label_name = row[label_name_key]
        if label_id not in seen:
            pairs.append((label_id, label_name))
            seen.add(label_id)
    pairs.sort(key=lambda item: item[0])
    labels = [name for _, name in pairs]
    idx_map = {label_id: idx for idx, (label_id, _) in enumerate(pairs)}
    matrix = [[0 for _ in labels] for _ in labels]
    for row in rows:
        t = idx_map[int(row[true_key])]
        p = idx_map[int(row[pred_key])]
        matrix[t][p] += 1
    return labels, matrix


def _svg_wrap(width: int, height: int, body: List[str]) -> str:
    head = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]
    return "\n".join(head + body + ["</svg>"])


def _draw_line_panel(
    body: List[str],
    *,
    x: int,
    y: int,
    w: int,
    h: int,
    title: str,
    epochs: Sequence[int],
    values: Sequence[float],
    color: str,
) -> None:
    body.append(f'<text x="{x}" y="{y - 22}" font-size="22" font-family="Segoe UI, Arial, sans-serif" font-weight="700" fill="#111827">{title}</text>')
    for idx in range(6):
        frac = idx / 5
        gy = y + frac * h
        value = 1.0 - frac
        body.append(f'<line x1="{x}" y1="{gy:.1f}" x2="{x + w}" y2="{gy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        body.append(f'<text x="{x - 10}" y="{gy + 5:.1f}" text-anchor="end" font-size="12" font-family="Segoe UI, Arial, sans-serif" fill="#6b7280">{value:.1f}</text>')
    tick_epochs = [epochs[0], epochs[min(len(epochs) - 1, 10)], epochs[min(len(epochs) - 1, 20)], epochs[min(len(epochs) - 1, 30)], epochs[min(len(epochs) - 1, 40)], epochs[min(len(epochs) - 1, 50)]]
    tick_epochs = sorted(set(tick_epochs))
    for epoch in tick_epochs:
        frac = 0.0 if epochs[-1] == epochs[0] else (epoch - epochs[0]) / (epochs[-1] - epochs[0])
        gx = x + frac * w
        body.append(f'<line x1="{gx:.1f}" y1="{y}" x2="{gx:.1f}" y2="{y + h}" stroke="#f3f4f6" stroke-width="1"/>')
        body.append(f'<text x="{gx:.1f}" y="{y + h + 24}" text-anchor="middle" font-size="12" font-family="Segoe UI, Arial, sans-serif" fill="#6b7280">{epoch}</text>')
    body.append(f'<line x1="{x}" y1="{y}" x2="{x}" y2="{y + h}" stroke="#374151" stroke-width="1.5"/>')
    body.append(f'<line x1="{x}" y1="{y + h}" x2="{x + w}" y2="{y + h}" stroke="#374151" stroke-width="1.5"/>')
    pts = []
    for epoch, value in zip(epochs, values):
        px = x if epochs[-1] == epochs[0] else x + (epoch - epochs[0]) / (epochs[-1] - epochs[0]) * w
        py = y + (1.0 - value) * h
        pts.append((px, py))
    poly = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
    body.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{poly}"/>')
    for px, py in pts:
        body.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{color}"/>')


def _make_aux_accuracy_svg(experiment_name: str, rows: Sequence[Dict[str, object]]) -> str:
    epochs = [int(row["epoch"]) for row in rows]
    noise_acc = [float(row["noise_acc"]) for row in rows]
    snr_acc = [float(row["snr_acc"]) for row in rows]
    body: List[str] = [
        '<text x="60" y="52" font-size="32" font-family="Segoe UI, Arial, sans-serif" font-weight="700" fill="#111827">Aux Classifier Accuracy Over Epochs</text>',
        f'<text x="60" y="84" font-size="16" font-family="Segoe UI, Arial, sans-serif" fill="#4b5563">{experiment_name} experiment, derived from aux_estimator_logs sample-level CSV files</text>',
    ]
    _draw_line_panel(body, x=90, y=150, w=1160, h=250, title="Noise Classifier Accuracy", epochs=epochs, values=noise_acc, color="#2563eb")
    _draw_line_panel(body, x=90, y=520, w=1160, h=250, title="SNR Classifier Accuracy", epochs=epochs, values=snr_acc, color="#dc2626")
    return _svg_wrap(1380, 860, body)


def _draw_loss_panel(
    body: List[str],
    *,
    x: int,
    y: int,
    w: int,
    h: int,
    title: str,
    epochs: Sequence[int],
    series: Sequence[Tuple[str, Sequence[Tuple[int, float]], str]],
) -> None:
    all_vals = [float(v) for _, pts, _ in series for _, v in pts]
    y_min = min(all_vals) if all_vals else 0.0
    y_max = max(all_vals) if all_vals else 1.0
    if y_max <= y_min:
        y_max = y_min + 1.0
    pad = (y_max - y_min) * 0.08
    y_min -= pad
    y_max += pad

    body.append(f'<text x="{x}" y="{y - 22}" font-size="22" font-family="Segoe UI, Arial, sans-serif" font-weight="700" fill="#111827">{title}</text>')
    for idx in range(6):
        frac = idx / 5
        gy = y + frac * h
        value = y_max - frac * (y_max - y_min)
        body.append(f'<line x1="{x}" y1="{gy:.1f}" x2="{x + w}" y2="{gy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        body.append(f'<text x="{x - 10}" y="{gy + 5:.1f}" text-anchor="end" font-size="12" font-family="Segoe UI, Arial, sans-serif" fill="#6b7280">{value:.3f}</text>')

    tick_epochs = [epochs[0], epochs[min(len(epochs) - 1, 10)], epochs[min(len(epochs) - 1, 20)], epochs[min(len(epochs) - 1, 30)], epochs[min(len(epochs) - 1, 40)], epochs[min(len(epochs) - 1, 50)]]
    tick_epochs = sorted(set(tick_epochs))
    for epoch in tick_epochs:
        frac = 0.0 if epochs[-1] == epochs[0] else (epoch - epochs[0]) / (epochs[-1] - epochs[0])
        gx = x + frac * w
        body.append(f'<line x1="{gx:.1f}" y1="{y}" x2="{gx:.1f}" y2="{y + h}" stroke="#f3f4f6" stroke-width="1"/>')
        body.append(f'<text x="{gx:.1f}" y="{y + h + 24}" text-anchor="middle" font-size="12" font-family="Segoe UI, Arial, sans-serif" fill="#6b7280">{epoch}</text>')

    body.append(f'<line x1="{x}" y1="{y}" x2="{x}" y2="{y + h}" stroke="#374151" stroke-width="1.5"/>')
    body.append(f'<line x1="{x}" y1="{y + h}" x2="{x + w}" y2="{y + h}" stroke="#374151" stroke-width="1.5"/>')

    for label, points_raw, color in series:
        points = []
        for epoch, value in points_raw:
            px = x if epochs[-1] == epochs[0] else x + (epoch - epochs[0]) / (epochs[-1] - epochs[0]) * w
            py = y + (y_max - float(value)) / (y_max - y_min) * h
            points.append((px, py))
        poly = " ".join(f"{px:.1f},{py:.1f}" for px, py in points)
        body.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{poly}"/>')
        for px, py in points:
            body.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{color}"/>')

    legend_y = y + h + 52
    legend_x = x
    for idx, (label, _, color) in enumerate(series):
        lx = legend_x + idx * 250
        body.append(f'<line x1="{lx}" y1="{legend_y}" x2="{lx + 20}" y2="{legend_y}" stroke="{color}" stroke-width="4"/>')
        body.append(f'<text x="{lx + 28}" y="{legend_y + 5}" font-size="13" font-family="Segoe UI, Arial, sans-serif" fill="#374151">{label}</text>')


def _make_loss_svg(experiment_name: str, rows: Sequence[Dict[str, object]]) -> str:
    epochs = [int(row["epoch"]) for row in rows]
    def series(field: str) -> List[Tuple[int, float]]:
        return [
            (int(row["epoch"]), float(row[field]))
            for row in rows
            if str(row[field]).strip() != ""
        ]

    panels = [
        ("Total Loss", series("train_total"), series("proxy_val_total"), series("full_val_total")),
        ("Cross-Entropy Loss", series("train_loss_ce"), series("proxy_val_loss_ce"), series("full_val_loss_ce")),
        ("KL Loss", series("train_loss_kl"), series("proxy_val_loss_kl"), series("full_val_loss_kl")),
        ("Feature MSE Loss", series("train_loss_mse"), series("proxy_val_loss_mse"), series("full_val_loss_mse")),
        ("Enhancement Loss", series("train_loss_enh"), series("proxy_val_loss_enh"), series("full_val_loss_enh")),
        ("SNR Classification Loss", series("train_loss_snr"), series("proxy_val_loss_snr"), series("full_val_loss_snr")),
        ("Noise Classification Loss", series("train_loss_noise"), series("proxy_val_loss_noise"), series("full_val_loss_noise")),
        ("SNR Regression Loss", series("train_loss_snr_reg"), series("proxy_val_loss_snr_reg"), series("full_val_loss_snr_reg")),
    ]

    width, height = 1480, 1520
    body: List[str] = [
        '<text x="60" y="52" font-size="32" font-family="Segoe UI, Arial, sans-serif" font-weight="700" fill="#111827">Train / Validation Loss Over Epochs</text>',
        f'<text x="60" y="84" font-size="16" font-family="Segoe UI, Arial, sans-serif" fill="#4b5563">{experiment_name} experiment, derived from train_log.csv</text>',
    ]
    panel_w = 600
    panel_h = 230
    left0 = 90
    top0 = 150
    x_gap = 100
    y_gap = 140
    for idx, (title, train_pts, proxy_pts, full_pts) in enumerate(panels):
        row_idx = idx // 2
        col_idx = idx % 2
        x = left0 + col_idx * (panel_w + x_gap)
        y = top0 + row_idx * (panel_h + y_gap)
        _draw_loss_panel(
            body,
            x=x,
            y=y,
            w=panel_w,
            h=panel_h,
            title=title,
            epochs=epochs,
            series=[
                ("train", train_pts, "#2563eb"),
                ("proxy_val", proxy_pts, "#dc2626"),
                ("full_val", full_pts, "#059669"),
            ],
        )
    return _svg_wrap(width, height, body)


def _make_correct_wrong_svg(title: str, subtitle: str, rows: Sequence[Dict[str, object]]) -> str:
    width, height = 1280, 760
    left, top, plot_h = 110, 120, 480
    max_total = max(int(row["total"]) for row in rows) if rows else 1
    bar_pair_w = 132
    gap = 90
    body: List[str] = [
        f'<text x="110" y="52" font-size="30" font-family="Segoe UI, Arial, sans-serif" font-weight="700" fill="#111827">{title}</text>',
        f'<text x="110" y="82" font-size="16" font-family="Segoe UI, Arial, sans-serif" fill="#4b5563">{subtitle}</text>',
    ]
    for idx in range(6):
        frac = idx / 5
        gy = top + frac * plot_h
        value = round(max_total * (1.0 - frac))
        body.append(f'<line x1="{left}" y1="{gy:.1f}" x2="1220" y2="{gy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        body.append(f'<text x="{left - 12}" y="{gy + 5:.1f}" text-anchor="end" font-size="13" font-family="Segoe UI, Arial, sans-serif" fill="#6b7280">{value}</text>')
    body.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#374151" stroke-width="1.5"/>')
    body.append(f'<line x1="{left}" y1="{top + plot_h}" x2="1220" y2="{top + plot_h}" stroke="#374151" stroke-width="1.5"/>')
    for idx, row in enumerate(rows):
        group_x = left + 45 + idx * (bar_pair_w + gap)
        correct = int(row["correct"])
        wrong = int(row["wrong"])
        ch = correct / max_total * plot_h
        wh = wrong / max_total * plot_h
        cx, wx = group_x, group_x + 76
        cy, wy = top + plot_h - ch, top + plot_h - wh
        label = str(row["label"])
        err = float(row["error_rate"])
        body.append(f'<rect x="{cx:.1f}" y="{cy:.1f}" width="56" height="{ch:.1f}" rx="4" fill="#10b981"/>')
        body.append(f'<rect x="{wx:.1f}" y="{wy:.1f}" width="56" height="{wh:.1f}" rx="4" fill="#ef4444"/>')
        body.append(f'<text x="{cx + 28:.1f}" y="{cy - 8:.1f}" text-anchor="middle" font-size="12" font-family="Segoe UI, Arial, sans-serif" fill="#065f46">{correct}</text>')
        body.append(f'<text x="{wx + 28:.1f}" y="{wy - 8:.1f}" text-anchor="middle" font-size="12" font-family="Segoe UI, Arial, sans-serif" fill="#991b1b">{wrong}</text>')
        lx = group_x + 66
        body.append(f'<text x="{lx:.1f}" y="628" text-anchor="end" transform="rotate(-28 {lx:.1f},628)" font-size="14" font-family="Segoe UI, Arial, sans-serif" fill="#111827">{label}</text>')
        body.append(f'<text x="{lx:.1f}" y="658" text-anchor="middle" font-size="12" font-family="Segoe UI, Arial, sans-serif" fill="#6b7280">err={err * 100:.1f}%</text>')
    return _svg_wrap(width, height, body)


def _make_confusion_svg(title: str, subtitle: str, labels: Sequence[str], matrix: Sequence[Sequence[int]]) -> str:
    width, height = 980, 900
    left, top = 180, 130
    cell = 120
    max_val = max(max(row) for row in matrix) if matrix else 1
    body: List[str] = [
        f'<text x="180" y="52" font-size="30" font-family="Segoe UI, Arial, sans-serif" font-weight="700" fill="#111827">{title}</text>',
        f'<text x="180" y="82" font-size="16" font-family="Segoe UI, Arial, sans-serif" fill="#4b5563">{subtitle}</text>',
    ]
    for r, row in enumerate(matrix):
        for c, value in enumerate(row):
            frac = value / max_val if max_val > 0 else 0.0
            shade = int(255 - frac * 170)
            fill = f"rgb({shade},{shade},{255})"
            x = left + c * cell
            y = top + r * cell
            body.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{fill}" stroke="#d1d5db"/>')
            text_fill = "#111827" if frac < 0.45 else "#ffffff"
            body.append(f'<text x="{x + cell / 2}" y="{y + cell / 2 + 6}" text-anchor="middle" font-size="18" font-family="Segoe UI, Arial, sans-serif" fill="{text_fill}">{value}</text>')
    for idx, label in enumerate(labels):
        x = left + idx * cell + cell / 2
        y = top + len(labels) * cell + 20
        body.append(f'<text x="{x}" y="{y}" text-anchor="end" transform="rotate(-30 {x},{y})" font-size="14" font-family="Segoe UI, Arial, sans-serif" fill="#111827">{label}</text>')
    for idx, label in enumerate(labels):
        y = top + idx * cell + cell / 2 + 6
        body.append(f'<text x="{left - 12}" y="{y}" text-anchor="end" font-size="14" font-family="Segoe UI, Arial, sans-serif" fill="#111827">{label}</text>')
    body.append(f'<text x="{left + len(labels) * cell / 2}" y="{top + len(labels) * cell + 80}" text-anchor="middle" font-size="18" font-family="Segoe UI, Arial, sans-serif" fill="#374151">Predicted</text>')
    body.append(f'<text x="60" y="{top + len(labels) * cell / 2}" text-anchor="middle" transform="rotate(-90 60 {top + len(labels) * cell / 2})" font-size="18" font-family="Segoe UI, Arial, sans-serif" fill="#374151">True</text>')
    return _svg_wrap(width, height, body)


def _analysis_for_experiment(exp_dir: Path) -> None:
    exp_name = exp_dir.name
    analysis_dir = exp_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    train_log_rows = _read_csv(exp_dir / "train_log.csv")
    split_by_epoch: Dict[int, Dict[str, Dict[str, str]]] = {}
    for row in train_log_rows:
        epoch = int(row["epoch"])
        split_by_epoch.setdefault(epoch, {})[row["split"]] = row

    loss_rows = []
    for epoch in sorted(split_by_epoch):
        group = split_by_epoch[epoch]
        train_row = group.get("train", {})
        proxy_row = group.get("proxy_val", {})
        full_row = group.get("full_val", {})
        loss_rows.append(
            {
                "epoch": epoch,
                "train_total": train_row.get("total", ""),
                "proxy_val_total": proxy_row.get("total", ""),
                "full_val_total": full_row.get("total", ""),
                "train_loss_ce": train_row.get("loss_ce", ""),
                "proxy_val_loss_ce": proxy_row.get("loss_ce", ""),
                "full_val_loss_ce": full_row.get("loss_ce", ""),
                "train_loss_kl": train_row.get("loss_kl", ""),
                "proxy_val_loss_kl": proxy_row.get("loss_kl", ""),
                "full_val_loss_kl": full_row.get("loss_kl", ""),
                "train_loss_mse": train_row.get("loss_mse", ""),
                "proxy_val_loss_mse": proxy_row.get("loss_mse", ""),
                "full_val_loss_mse": full_row.get("loss_mse", ""),
                "train_loss_enh": train_row.get("loss_enh", ""),
                "proxy_val_loss_enh": proxy_row.get("loss_enh", ""),
                "full_val_loss_enh": full_row.get("loss_enh", ""),
                "train_loss_snr": train_row.get("loss_snr", ""),
                "proxy_val_loss_snr": proxy_row.get("loss_snr", ""),
                "full_val_loss_snr": full_row.get("loss_snr", ""),
                "train_loss_noise": train_row.get("loss_noise", ""),
                "proxy_val_loss_noise": proxy_row.get("loss_noise", ""),
                "full_val_loss_noise": full_row.get("loss_noise", ""),
                "train_loss_snr_reg": train_row.get("loss_snr_reg", ""),
                "proxy_val_loss_snr_reg": proxy_row.get("loss_snr_reg", ""),
                "full_val_loss_snr_reg": full_row.get("loss_snr_reg", ""),
            }
        )
    _write_csv(
        analysis_dir / "loss_by_epoch.csv",
        loss_rows,
        [
            "epoch",
            "train_total",
            "proxy_val_total",
            "full_val_total",
            "train_loss_ce",
            "proxy_val_loss_ce",
            "full_val_loss_ce",
            "train_loss_kl",
            "proxy_val_loss_kl",
            "full_val_loss_kl",
            "train_loss_mse",
            "proxy_val_loss_mse",
            "full_val_loss_mse",
            "train_loss_enh",
            "proxy_val_loss_enh",
            "full_val_loss_enh",
            "train_loss_snr",
            "proxy_val_loss_snr",
            "full_val_loss_snr",
            "train_loss_noise",
            "proxy_val_loss_noise",
            "full_val_loss_noise",
            "train_loss_snr_reg",
            "proxy_val_loss_snr_reg",
            "full_val_loss_snr_reg",
        ],
    )
    (analysis_dir / "loss_over_epochs.svg").write_text(
        _make_loss_svg(exp_name, loss_rows),
        encoding="utf-8",
    )

    full_val_dir = exp_dir / "aux_estimator_logs" / "full_val"
    epoch_files = sorted(full_val_dir.glob("epoch_*.csv"))
    if not epoch_files:
        raise FileNotFoundError(f"No full_val epoch files found in {full_val_dir}")

    aux_rows = []
    for path in epoch_files:
        rows = _read_csv(path)
        aux_rows.append(
            {
                "split": "full_val",
                "epoch": _epoch_num(path),
                "samples": len(rows),
                "noise_acc": _compute_acc(rows, "true_noise_type_id", "pred_noise_type_id"),
                "snr_acc": _compute_acc(rows, "true_snr_id", "pred_snr_id"),
            }
        )

    _write_csv(
        analysis_dir / "aux_classifier_accuracy_by_epoch.csv",
        aux_rows,
        ["split", "epoch", "samples", "noise_acc", "snr_acc"],
    )
    (analysis_dir / "aux_classifier_accuracy_over_epochs.svg").write_text(
        _make_aux_accuracy_svg(exp_name, aux_rows),
        encoding="utf-8",
    )

    latest_path = epoch_files[-1]
    latest_epoch = _epoch_num(latest_path)
    rows = _read_csv(latest_path)

    noise_summary = _count_by_label(
        rows,
        true_key="true_noise_type_id",
        pred_key="pred_noise_type_id",
        label_key="true_noise_type",
    )
    snr_rows_for_summary = []
    for item in _count_by_label(
        rows,
        true_key="true_snr_id",
        pred_key="pred_snr_id",
        label_key="true_snr_db",
    ):
        item["label"] = f"{int(float(str(item['label'])))}"
        snr_rows_for_summary.append(item)

    summary_rows = []
    for item in noise_summary:
        summary_rows.append(
            {
                "classifier": "noise",
                "label": item["label"],
                "correct": item["correct"],
                "wrong": item["wrong"],
                "total": item["total"],
                "error_rate": item["error_rate"],
            }
        )
    for item in snr_rows_for_summary:
        summary_rows.append(
            {
                "classifier": "snr",
                "label": item["label"],
                "correct": item["correct"],
                "wrong": item["wrong"],
                "total": item["total"],
                "error_rate": item["error_rate"],
            }
        )
    _write_csv(
        analysis_dir / f"classifier_correct_wrong_summary_epoch{latest_epoch:03d}.csv",
        summary_rows,
        ["classifier", "label", "correct", "wrong", "total", "error_rate"],
    )

    (analysis_dir / f"noise_classifier_correct_wrong_full_val_epoch{latest_epoch:03d}.svg").write_text(
        _make_correct_wrong_svg(
            "Noise Classifier Correct vs Wrong Counts",
            "Grouped by true noise type on latest full validation epoch",
            noise_summary,
        ),
        encoding="utf-8",
    )
    (analysis_dir / f"snr_classifier_correct_wrong_full_val_epoch{latest_epoch:03d}.svg").write_text(
        _make_correct_wrong_svg(
            "SNR Classifier Correct vs Wrong Counts",
            "Grouped by true SNR on latest full validation epoch",
            snr_rows_for_summary,
        ),
        encoding="utf-8",
    )

    noise_labels, noise_cm = _confusion_matrix(
        rows,
        true_key="true_noise_type_id",
        pred_key="pred_noise_type_id",
        label_id_key="true_noise_type_id",
        label_name_key="true_noise_type",
    )
    snr_labels, snr_cm = _confusion_matrix(
        rows,
        true_key="true_snr_id",
        pred_key="pred_snr_id",
        label_id_key="true_snr_id",
        label_name_key="true_snr_db",
    )
    snr_labels = [f"{int(float(label))}" for label in snr_labels]

    noise_cm_csv = [{"true\\pred": noise_labels[r], **{noise_labels[c]: noise_cm[r][c] for c in range(len(noise_labels))}} for r in range(len(noise_labels))]
    _write_csv(
        analysis_dir / f"noise_confusion_matrix_epoch{latest_epoch:03d}.csv",
        noise_cm_csv,
        ["true\\pred", *noise_labels],
    )
    snr_cm_csv = [{"true\\pred": snr_labels[r], **{snr_labels[c]: snr_cm[r][c] for c in range(len(snr_labels))}} for r in range(len(snr_labels))]
    _write_csv(
        analysis_dir / f"snr_confusion_matrix_epoch{latest_epoch:03d}.csv",
        snr_cm_csv,
        ["true\\pred", *snr_labels],
    )

    (analysis_dir / f"noise_confusion_matrix_full_val_epoch{latest_epoch:03d}.svg").write_text(
        _make_confusion_svg(
            "Noise Confusion Matrix",
            "Latest full validation epoch",
            noise_labels,
            noise_cm,
        ),
        encoding="utf-8",
    )
    (analysis_dir / f"snr_confusion_matrix_full_val_epoch{latest_epoch:03d}.svg").write_text(
        _make_confusion_svg(
            "SNR Confusion Matrix",
            "Latest full validation epoch",
            snr_labels,
            snr_cm,
        ),
        encoding="utf-8",
    )

    wrong_noise = [row for row in rows if row["true_noise_type_id"] != row["pred_noise_type_id"]]
    wrong_noise.sort(key=lambda row: float(row["pred_noise_conf"]), reverse=True)
    wrong_snr = [row for row in rows if row["true_snr_id"] != row["pred_snr_id"]]
    wrong_snr.sort(key=lambda row: float(row["pred_snr_conf"]), reverse=True)

    top_noise = []
    for rank, row in enumerate(wrong_noise[:50], start=1):
        top_noise.append(
            {
                "rank": rank,
                "confidence": row["pred_noise_conf"],
                "utt_id": row["utt_id"],
                "speaker_id": row["speaker_id"],
                "true_noise_type": row["true_noise_type"],
                "pred_noise_type_name": row["pred_noise_type_name"],
                "pred_noise_conf": row["pred_noise_conf"],
                "true_snr_db": row["true_snr_db"],
                "pred_snr_db": row["pred_snr_db"],
                "pred_snr_conf": row["pred_snr_conf"],
                "true_snr_value": row["true_snr_value"],
                "pred_snr_value": row["pred_snr_value"],
            }
        )
    _write_csv(
        analysis_dir / f"top50_high_conf_wrong_noise_epoch{latest_epoch:03d}.csv",
        top_noise,
        [
            "rank",
            "confidence",
            "utt_id",
            "speaker_id",
            "true_noise_type",
            "pred_noise_type_name",
            "pred_noise_conf",
            "true_snr_db",
            "pred_snr_db",
            "pred_snr_conf",
            "true_snr_value",
            "pred_snr_value",
        ],
    )

    top_snr = []
    for rank, row in enumerate(wrong_snr[:50], start=1):
        top_snr.append(
            {
                "rank": rank,
                "confidence": row["pred_snr_conf"],
                "utt_id": row["utt_id"],
                "speaker_id": row["speaker_id"],
                "true_noise_type": row["true_noise_type"],
                "pred_noise_type_name": row["pred_noise_type_name"],
                "pred_noise_conf": row["pred_noise_conf"],
                "true_snr_db": row["true_snr_db"],
                "pred_snr_db": row["pred_snr_db"],
                "pred_snr_conf": row["pred_snr_conf"],
                "true_snr_value": row["true_snr_value"],
                "pred_snr_value": row["pred_snr_value"],
            }
        )
    _write_csv(
        analysis_dir / f"top50_high_conf_wrong_snr_epoch{latest_epoch:03d}.csv",
        top_snr,
        [
            "rank",
            "confidence",
            "utt_id",
            "speaker_id",
            "true_noise_type",
            "pred_noise_type_name",
            "pred_noise_conf",
            "true_snr_db",
            "pred_snr_db",
            "pred_snr_conf",
            "true_snr_value",
            "pred_snr_value",
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate analysis files in the reference A5_convtasnet style.")
    parser.add_argument("--exp", action="append", required=True, help="Experiment directory. Pass multiple times.")
    args = parser.parse_args()

    for raw_exp in args.exp:
        exp_dir = Path(raw_exp)
        if not exp_dir.is_dir():
            raise FileNotFoundError(f"Experiment directory not found: {exp_dir}")
        _analysis_for_experiment(exp_dir)
        print(f"Generated analysis for {exp_dir}")


if __name__ == "__main__":
    main()
