# 02.26 · 既要及时交付 dX，又要尽早完成 dW

[02.24](../02.24-ppu-direct/reports/results.md) 测了生产 G 和更新 dW。这里给同一线性层补上 dX。每批 U[T,L] 乘 Q[L,O] 产生 G[T,O]，继而用 W[O,H] 计算 dX=GW，再由四批 G 和 X 算 dW=ΣGᵢᵀXᵢ。dX 可以直接交给前一层，dW 则用于更新参数。两者的就绪时刻可能有不同价值。

[预设方案](plan.md) · [调度策略](scripts/bench.cu) · [计时和正确性](scripts/backward.cuh) · [数据结论](reports/results.md)

- beta 在每批 dX 后紧跟一次 dW。defer 先按批交付 dX，最后合并 dW。
- pairs、head、full 只改变 dX 的分组，依次为 2+2、1+3、4。w_first 反转 full 的两个梯度顺序。
- saved 表示 X 原本连续。split 表示四批分散，合批时要显式拼接，逐批 beta 直接使用原输入。上游总是直接写入 G 的对应切片。

原始每窗从生产起始事件计时，七个数依次为 G1～G4、首个 dX、全部 dX、全部 dW 就绪的时间（μs）。以最后两项的较大值作为完成时间。两个 dX 标记若对应同一核，仍需连续记录两次事件。每条记录的 checked_dx、checked_dw 分别是完整比对的元素数。

## 复算及复测

在本目录执行 `python3 -B scripts/analyze.py`，使用 Python 3.10+ 标准库、保留 02.22 的分析依赖。设备复测依赖 02.3、02.5、02.17、02.18 的头文件及环境。确认原分配的 ZW-M890P 卡 7 空闲并使用新目录。

```bash
set -e
mkdir -p new/data new/reports
bash scripts/run.sh new/data/measure
bash scripts/run.sh new/data/replicate repeat
python3 -B -c 'from pathlib import Path as P; from scripts.analyze import analyze; analyze(P("new/data"),P("new/reports"))'
```

生成时间对照图用 `python3 -B scripts/plot.py`。
