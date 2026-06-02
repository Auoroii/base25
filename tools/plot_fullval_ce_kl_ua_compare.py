from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "A5_resunet": ROOT / "exp" / "fold_Ses01F" / "A5_resunet" / "train_log.csv",
    "A5_resunet_gatev2": ROOT / "exp" / "fold_Ses01F" / "A5_resunet_gatev2" / "train_log.csv",
}
OUTPUT = ROOT / "analysis" / "fullval_ce_kl_ua_compare.svg"


def _read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _svg_wrap(width: int, height: int, body: List[str]) -> str:
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="#ffffff"/>',
            *body,
            "</svg>",
        ]
    )


def _draw_panel(
    body: List[str],
    *,
    x: int,
    y: int,
    w: int,
    h: int,
    title: str,
    y_label: str,
    series: Sequence[Tuple[str, Sequence[Tuple[int, float]], str]],
) -> None:
    xs = [epoch for _, pts, _ in series for epoch, _ in pts]
    ys = [value for _, pts, _ in series for _, value in pts]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    if y_max <= y_min:
        y_max = y_min + 1.0
    pad = (y_max - y_min) * 0.1
    y_min -= pad
    y_max += pad

    body.append(f'<text x="{x}" y="{y - 20}" font-size="22" font-family="Segoe UI, Arial, sans-serif" font-weight="700" fill="#111827">{title}</text>')
    for idx in range(6):
        frac = idx / 5
        gy = y + frac * h
        value = y_max - frac * (y_max - y_min)
        body.append(f'<line x1="{x}" y1="{gy:.1f}" x2="{x + w}" y2="{gy:.1f}" stroke="#e5e7eb"/>')
        body.append(f'<text x="{x - 10}" y="{gy + 5:.1f}" text-anchor="end" font-size="12" font-family="Segoe UI, Arial, sans-serif" fill="#6b7280">{value:.3f}</text>')
    for epoch in sorted(set(xs)):
        gx = x if x_max == x_min else x + (epoch - x_min) / (x_max - x_min) * w
        body.append(f'<line x1="{gx:.1f}" y1="{y}" x2="{gx:.1f}" y2="{y + h}" stroke="#f3f4f6"/>')
        body.append(f'<text x="{gx:.1f}" y="{y + h + 18}" text-anchor="middle" font-size="12" font-family="Segoe UI, Arial, sans-serif" fill="#6b7280">{epoch}</text>')
    body.append(f'<line x1="{x}" y1="{y}" x2="{x}" y2="{y + h}" stroke="#374151" stroke-width="1.5"/>')
    body.append(f'<line x1="{x}" y1="{y + h}" x2="{x + w}" y2="{y + h}" stroke="#374151" stroke-width="1.5"/>')

    for label, points, color in series:
        poly = []
        for epoch, value in points:
            px = x if x_max == x_min else x + (epoch - x_min) / (x_max - x_min) * w
            py = y + (y_max - value) / (y_max - y_min) * h
            poly.append((px, py))
        body.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{" ".join(f"{px:.1f},{py:.1f}" for px, py in poly)}"/>'
        )
        for px, py in poly:
            body.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{color}"/>')

    legend_y = y + h + 44
    for idx, (label, _, color) in enumerate(series):
        lx = x + idx * 230
        body.append(f'<line x1="{lx}" y1="{legend_y}" x2="{lx + 20}" y2="{legend_y}" stroke="{color}" stroke-width="4"/>')
        body.append(f'<text x="{lx + 28}" y="{legend_y + 5}" font-size="13" font-family="Segoe UI, Arial, sans-serif" fill="#374151">{label}</text>')
    body.append(f'<text x="{x + w / 2}" y="{y + h + 70}" text-anchor="middle" font-size="13" font-family="Segoe UI, Arial, sans-serif" fill="#4b5563">Epoch</text>')
    body.append(f'<text x="{x - 52}" y="{y + h / 2}" text-anchor="middle" transform="rotate(-90 {x - 52} {y + h / 2})" font-size="13" font-family="Segoe UI, Arial, sans-serif" fill="#4b5563">{y_label}</text>')


def main() -> None:
    run_data: Dict[str, Dict[str, List[Tuple[int, float]]]] = {}
    colors = {
        "A5_resunet": "#2563eb",
        "A5_resunet_gatev2": "#dc2626",
    }
    for name, path in RUNS.items():
        rows = [row for row in _read_rows(path) if row["split"] == "full_val"]
        run_data[name] = {
            "ce": [(int(row["epoch"]), float(row["loss_ce"])) for row in rows],
            "kl": [(int(row["epoch"]), float(row["loss_kl"])) for row in rows],
            "ua": [(int(row["epoch"]), float(row["full_mean_UA"])) for row in rows],
        }

    body: List[str] = [
        '<text x="60" y="48" font-size="32" font-family="Segoe UI, Arial, sans-serif" font-weight="700" fill="#111827">Full-Validation CE / KL / UA Comparison</text>',
        '<text x="60" y="80" font-size="16" font-family="Segoe UI, Arial, sans-serif" fill="#4b5563">A5_resunet vs A5_resunet_gatev2, derived from train_log.csv full_val rows</text>',
    ]
    _draw_panel(
        body,
        x=90,
        y=140,
        w=1220,
        h=210,
        title="Validation Cross-Entropy Loss",
        y_label="CE",
        series=[(name, run_data[name]["ce"], colors[name]) for name in RUNS],
    )
    _draw_panel(
        body,
        x=90,
        y=470,
        w=1220,
        h=210,
        title="Validation KL Loss",
        y_label="KL",
        series=[(name, run_data[name]["kl"], colors[name]) for name in RUNS],
    )
    _draw_panel(
        body,
        x=90,
        y=800,
        w=1220,
        h=210,
        title="Validation Full Mean UA",
        y_label="UA",
        series=[(name, run_data[name]["ua"], colors[name]) for name in RUNS],
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(_svg_wrap(1400, 1110, body), encoding="utf-8")
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
