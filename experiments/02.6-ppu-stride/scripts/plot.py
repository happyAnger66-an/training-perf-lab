"""Illustrate four output tiles at one K step and the measured whole-GEMM latency."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def plot(src, dest):
    with (src / "reuse.csv").open() as f:
        ms = {r["kernel"]: float(r["median_ms"]) for r in csv.DictReader(f)}
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 535" role="img">',
        "<title>四块输出的 WMMA 输入复用与 PPU 实测延迟</title>",
        '<rect width="940" height="535" fill="#f6f9fc"/>',
        '<g font-family="Noto Sans CJK SC, sans-serif">',
    ]
    ink = "#163450"
    blue = "#2358a8"
    rust = "#a44824"
    green = "#05695b"

    def label(x, y, s, size=16, c=ink, bold=False, align="middle"):
        weight = "bold" if bold else "normal"
        lines.append(
            f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" font-weight="{weight}" text-anchor="{align}">{s}</text>'
        )

    def box(x, y, w, h, color):
        lines.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{color}"/>'
        )

    def tile(x, y, s, a):
        box(x, y, 55, 32, "#dceafe" if a else "#fce7db")
        label(x + 27, y + 22, s, 16, blue if a else rust, True)

    label(36, 40, "相同的 4 块输出，输入块要加载几次？", 24, ink, True, "start")
    label(
        36,
        71,
        "每个小块为 16 × 16。示意图只看 K 方向的一步，每步推进 16 个元素。",
        16,
        ink,
        False,
        "start",
    )
    box(32, 92, 425, 278, "#ffffff")
    box(483, 92, 425, 278, "#ffffff")
    label(244, 127, "原版 V4  ·  4 个 warp 各算 1 块", 19, ink, True)
    label(696, 127, "2 × 2 复用  ·  1 个 warp 算 4 块", 19, green, True)
    for i in range(4):
        y = 143 + 43 * i
        label(101, y + 22, f"warp {i}", 15)
        tile(151, y, f"A{i // 2}", True)
        label(221, y + 22, "×")
        tile(236, y, f"B{i % 2}", False)
        label(313, y + 22, "→")
        label(365, y + 22, f"C{i // 2}{i % 2}", 17, ink, True)
    for i in range(2):
        tile(565, 201 + 55 * i, f"A{i}", True)
        tile(663 + 98 * i, 153, f"B{i}", False)
        for j in range(2):
            box(651 + 98 * j, 195 + 55 * i, 79, 44, "#e1f4ee")
            label(690 + 98 * j, 224 + 55 * i, f"C{i}{j}", 17, green, True)
    label(244, 345, "4 次 A + 4 次 B = 8 次加载", 17, ink, True)
    label(696, 345, "2 次 A + 2 次 B = 4 次加载", 17, green, True)
    label(37, 405, "ZW-M890P  ·  4096³ 完整 GEMM 耗时", 17, ink, True, "start")
    for i, (key, title, color) in enumerate(
        [("tensor16", "原版 V4", blue), ("2x2", "2 × 2 复用", green)]
    ):
        y = 425 + 45 * i
        label(142, y + 18, title, 16, ink, False, "end")
        width = round(ms[key] / ms["tensor16"] * 475, 2)
        box(163, y, width, 22, color)
        label(174 + width, y + 18, f"{ms[key]:.2f} ms", 16, color, True, "start")
    label(823, 463, f"{ms['tensor16'] / ms['2x2']:.2f}×", 30, green, True)
    label(823, 489, "实测加速比", 15)
    lines.append("</g></svg>")
    dest.parent.mkdir(exist_ok=True)
    dest.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    plot(ROOT / "reports", ROOT / "figures/reuse.svg")
