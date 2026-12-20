"""Generate an offline comparison directly from the extended run."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def plot(src, dst):
    rows = list(csv.DictReader(src.read_text().splitlines()))
    best = max(rows, key=lambda row: float(row["tflops"]))
    navy, dim, green, orange = "#122e49", "#52687d", "#007464", "#ac430d"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="618" viewBox="0 0 1040 618">',
           '<title>ZW-M890P 单卡 BF16 GEMM，吞吐在 4×4 达到本次最高值</title>',
           '<rect width="1040" height="618" fill="#f6f9fc"/>',
           '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">']

    def label(x, y, value, size=17, color=navy, weight=500, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{value}</text>')

    label(32, 45, "每个 warp 算多少块，吞吐最高？", 28, navy, 750)
    label(32, 80, "ZW-M890P    /    4096³ GEMM    /    BF16 输入，FP32 累加与输出    /    扩展组，两种子分层中位数", 16, dim)
    for x, name in [(32, "分块"), (126, "实测吞吐  TFLOP/s"), (560, "输入强度"), (692, "寄存器"), (790, "驻留上限"), (908, "局部内存")]:
        label(x, 125, name, 16, dim, 650)
    for i, row in enumerate(rows):
        y = 164 + i * 48
        local = int(row["local_B"])
        speed = float(row["tflops"])
        color = green if row == best else orange if local else "#3864b4"
        shade = "#daf2ed" if row == best else "#ffede1" if local else "#ffffff"
        width = 336 * speed / float(best["tflops"])
        svg.append(f'<rect x="18" y="{y-25}" width="1004" height="44" fill="{shade}" rx="6"/>')
        svg.append(f'<rect x="126" y="{y-12}" width="{width:.1f}" height="20" rx="4" fill="{color}"/>')
        label(32, y+4, row["tile"].replace("x", "×"), 18, color, 700)
        label(round(137+width), y+4, f"{speed:.2f}", 17, color, 700)
        label(598, y+4, f'{float(row["input_AI"]):.2f}', anchor="middle")
        label(716, y+4, row["vregs"], anchor="middle")
        label(825, y+4, f'{float(row["runtime_limit_pct"]):g}%', anchor="middle")
        label(942, y+4, f"{local} B", 17, color if local else dim, 650, "middle")
    label(32, 558, "输入强度只计 WMMA 输入片段，单位 FLOP/B。寄存器与局部内存均按线程列出。", 16, dim)
    label(32, 588, "驻留上限来自运行时接口。末三项同为 25%，橙色两项出现私有栈读写迹象，吞吐下降。", 16, dim)
    svg.append("</g></svg>")
    dst.write_text("\n".join(svg)+"\n")


if __name__ == "__main__":
    plot(ROOT / "reports/extended.csv", ROOT / "figures/tiling.svg")
