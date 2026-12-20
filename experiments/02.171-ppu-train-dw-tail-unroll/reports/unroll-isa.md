# 02.171 补充 · 请求展开 16 次时首条 FMA 前只有两条输入加载

对两次常规构建原有的 `trace.so` 分别用 SDK 的 `hgobjdump --dump-isa` 读取 `last_outer<48,U>`。两个版本提取出的设备指令文本完全一致。只检查静态排列，不执行新计时。对应 [02.172 的局部范数核耗时](../../02.172-ppu-train-dw-tail-unroll-trace/reports/summary.csv)。

|U|静态指令行|G 与 X 加载指令|首条 FMA 前的 G 与 X 加载|首个写回前 s.wait|局部核 μs|
|---:|---:|---:|---:|---:|---:|
|1|116|2|2|3|15.932|
|4|162|8|8|7|6.996|
|8|223|16|16|12|5.908|
|16|371|32|2|32|23.027|
|48|825|96|19|56|5.534|

这里把 `vmem.ld.b16*` 与 `vmem.ld.b32x2*` 计为 G 和 X，排除 dW 的四元素 FP32 读取。按函数静态指令顺序计数，首个存储前的条件跳转在 U=1、4、8、16 时各出现一次，在 U=48 时为零。各版本 FMA 静态总数都是 4U+2，包含平方和运算。

U=16 确实生成了对应 16 行的输入加载，但只有一对放在首个 FMA 之前。U=8 的 16 条加载均位于首个 FMA 之前。**请求展开次数不能替代对指令排列的检查。** 这支持下一轮对显式预取的检验。以上计数不等于动态发射数，无法单独证明等待周期、缓存命中率或流水线利用率。

[原始静态指令](../data/unroll-isa.txt) · [计数](unroll-isa.csv) · [提取](../scripts/isa.sh) · [复算](../scripts/isa.py)

在本课目录运行 `python3 -B scripts/isa.py | cmp - reports/unroll-isa.csv`。若要复测，先按 README 生成两个新构建，再执行 `bash scripts/isa.sh new/data > new/isa.txt` 和 `python3 -B scripts/isa.py new/isa.txt`。
