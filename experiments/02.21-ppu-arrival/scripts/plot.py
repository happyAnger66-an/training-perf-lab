"""Draw two model timelines using the archived event intervals."""
from analyze import ROOT, costs, finish


def render(runs):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 565" width="1000" height="565">',
             '<title>Modeled dW completion at two release intervals</title>',
             '<rect width="1000" height="565" fill="#f8fafc"/>',
             '<g font-family="sans-serif" font-size="15" fill="#172b4d">']

    def label(x, y, s, size=15, weight=400, color="#172b4d"):
        parts.append(f'<text x="{x:.1f}" y="{y}" font-weight="{weight}" fill="{color}" font-size="{size}">{s}</text>')

    label(25, 35, "When does waiting for all four microbatches pay off?", 23, 700)
    label(25, 62, "Single-stream model · T = 1024, H = 4096, O = 8192 · dashed lines mark input releases · time in µs")
    scale = .30
    for gap, y in [(200, 103), (500, 330)]:
        times = [gap*i for i in range(4)]
        label(25, y, f"Input gap   {gap} µs", 17, 700)
        for t in range(0, 2501, 500):
            x = 125+t*scale
            parts.append(f'<path d="M{x} {y+34} v145" stroke="#e2e8f0"/>')
            label(x-7, y+27, t, 13)
        for t in times:
            x = 125+t*scale
            parts.append(f'<path d="M{x} {y+34} v145" stroke="#64748b" stroke-dasharray="4,4"/>')
        for j, (plan, title, color) in enumerate([("1111", "1+1+1+1", "#475569"),
                                                 ("22", "2+2", "#0e766e"), ("4", "4", "#b45309")]):
            yy = y+42+j*48
            label(25, yy+21, title, 16, 600)
            svc = runs["both", (1024,4096,8192), plan][1:]
            count, done = 0, 0
            for d, cost in zip(plan, svc):
                count += int(d)
                start = max(done, times[count-1])
                x = 125+start*scale
                parts.append(f'<rect x="{x:.2f}" y="{yy}" width="{cost*scale:.2f}" height="31" rx="4" fill="{color}" stroke="white"/>')
                label(x+cost*scale/2-12, yy+21, round(cost), 14, 600, "white")
                done = start + cost
            assert done == finish(plan, svc, times)
            label(135+done*scale, yy+21, f"{done:.1f}", 15, 700, color)
    label(25, 545, "Each bar includes required copies and one GEMM. No shared-resource interference is modeled.", 14)
    return "\n".join(parts+["</g></svg>"])+"\n"


if __name__ == "__main__":
    (ROOT/"reports/timeline.svg").write_text(render(costs(ROOT/"data")))
