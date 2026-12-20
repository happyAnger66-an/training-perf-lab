"""Render the single-operation and profiler results on independent axes."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def render(src, dest):
    with (src / "profile.csv").open() as f:
        rows = list(csv.DictReader(f))
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1020 634" role="img">',
        "<title>H200 and ZW-M890P BF16 performance by input rows</title>",
        '<rect width="1020" height="634" fill="#f6f9fc"/>',
        '<g font-family="system-ui,sans-serif" fill="#193651">',
    ]

    def label(x, y, s, size=14, color="#193651", align="start", weight="normal"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{align}" font-weight="{weight}">{s}</text>'
        )

    def rect(x, y, w, h, fill):
        svg.append(
            f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" fill="{fill}"/>'
        )

    blue, orange, teal = "#2859ad", "#b34424", "#08675e"
    label(30, 42, "BF16 projection   /   H200 vs. ZW-M890P", 25, weight="bold")
    label(
        30,
        70,
        "K = N = 4096    ·    64 warmups    ·    5 rounds × 100 events    ·    Separate kernel traces",
    )
    rect(30, 91, 12, 12, blue)
    label(49, 103, "H200", 14, blue)
    rect(122, 91, 12, 12, orange)
    label(141, 103, "ZW-M890P", 14, orange)
    label(72, 145, "M", 14, align="end", weight="bold")
    label(103, 145, "Throughput (TFLOP/s)", 14, weight="bold")
    label(554, 145, "H200 / PPU", 14, weight="bold")
    label(726, 116, "Separate reduction kernel", 15, weight="bold")
    label(744, 145, "H200", 14, blue)
    label(867, 145, "ZW-M890P", 14, orange)
    for i, r in enumerate(rows):
        y = 174 + 42 * i
        if i % 2 == 0:
            rect(23, y - 19, 974, 40, "#eaf0f6")
        label(72, y + 5, r["m"], align="end")
        for key, color, offset, tx in [
            ("h200", blue, -10, 764),
            ("ppu", orange, 3, 909),
        ]:
            value = float(r[key + "_tf"])
            width = value * 0.515
            rect(103, y + offset, width, 8, color)
            label(111 + width, y + offset + 8, f"{value:.1f}", 12, color)
            us = float(r[key + "_reduce_us"])
            label(
                tx,
                y + 5,
                f"{us:.2f} μs" if us else "—",
                14,
                color if us else "#8095a3",
                "middle",
            )
        label(
            597, y + 5, f"{float(r['h200_over_ppu']):.2f}×", 16, teal, "middle", "bold"
        )
    label(
        30,
        605,
        "—  No separate reduction observed. Kernel time and event latency were sampled independently.",
        14,
    )
    svg.append("</g></svg>")
    dest.parent.mkdir(exist_ok=True)
    dest.write_text("\n".join(svg) + "\n")


if __name__ == "__main__":
    render(ROOT / "reports", ROOT / "figures/profile.svg")
