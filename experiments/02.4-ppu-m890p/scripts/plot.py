"""Plot empirical roofs and measured fixed-weight GEMMs, without dependencies."""

import csv
from math import log2
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def render(report, out):
    with (report / "single.csv").open() as f:
        rows = list(csv.DictReader(f))
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 490" role="img">',
        "<title>BF16 empirical Roofline and four fixed-weight GEMMs</title>",
        '<rect width="900" height="490" fill="#f7f9fc"/>',
        '<g font-family="system-ui,sans-serif" font-size="14" fill="#20344b">',
        '<text x="44" y="39" font-weight="bold" font-size="23">BF16 throughput vs. arithmetic intensity</text>',
        '<text x="44" y="66">K = N = 4096 · Fixed weights · Dashed lines use 1 GiB copy and 8192 GEMM</text>',
        '<text x="42" y="98">TFLOP/s</text>',
    ]

    def x(a):
        return 88 + 122 * (log2(a) - 5)

    def y(p):
        return 409 - p * 0.365

    for v in range(0, 801, 200):
        svg.append(
            f'<path d="M88 {y(v)} H820" stroke="#d3deea"/><text x="72" y="{y(v) + 5}" text-anchor="end">{v}</text>'
        )
    for v in (32, 64, 128, 256, 512, 1024, 2048):
        svg.append(f'<text x="{x(v)}" y="431" text-anchor="middle">{v}</text>')
    svg.append(
        '<text x="450" y="467" text-anchor="middle">Arithmetic intensity (FLOP/byte, log₂)</text>'
    )
    for name, color, label, legend in [
        ("h200", "#2455ae", "H200", 552),
        ("ppu", "#b34322", "ZW-M890P", 690),
    ]:
        b = float(
            next(r[name] for r in rows if r["case"] == "copy" and r["size"] == "1024")
        )
        p = float(next(r[name] for r in rows if r["case"] == "compute"))
        svg.append(
            f'<path d="M88 {y(32 * b)} L{x(p / b):.2f} {y(p):.2f} H820" stroke="{color}" fill="none" stroke-width="2.4" stroke-dasharray="6 5"/>'
        )
        svg.append(
            f'<circle cx="{legend}" cy="93" r="5" fill="{color}"/><text x="{legend + 12}" y="98" fill="{color}">{label}</text>'
        )
        for r in rows:
            if r["case"] == "reuse":
                a = x(float(r["flop_per_byte"]))
                h = y(float(r[name]))
                offset = -12 if name == "h200" else 22
                if name == "h200" and r["size"] == "1024":
                    offset = 22
                svg.append(
                    f'<circle cx="{a:.2f}" cy="{h:.2f}" r="5" fill="{color}"/><text x="{a:.2f}" y="{h + offset:.2f}" text-anchor="middle" fill="{color}">M={r["size"]}</text>'
                )
    svg.append("</g></svg>")
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(svg) + "\n")


if __name__ == "__main__":
    render(ROOT / "reports", ROOT / "figures/roofline.svg")
