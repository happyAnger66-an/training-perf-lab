# 02.96 · 合并偏差校正每步少发射一次，查表本身不改变发射数

对 [02.95](../../02.95-ppu-adamw-coeff/reports/results.md) 的全部轨迹逐步验证。每条序列固定 128 步，两种初态、两个构建结果一致。每步都包含 dW GEMM 和两级范数归约。

|路径|末级核|独立偏差校正|每步事件|序列事件|
|---|---|---|---:|---:|
|base|finish_clip|bias_step|5|640|
|both|finish_clip|precise_bias|5|640|
|join|finish_step&lt;false&gt;|无|4|512|
|table|finish_clip|table_step|5|640|
|combo|finish_step&lt;true&gt;|无|4|512|

合并后末级归约同时更新步数与系数。查表本身并不减少设备事件，其收益需要对照未追踪计时。20 组中 19 组跨度偏差超 5%，A/B 各自最大 31.70% / 26.90%，只用追踪核对结构。

ZW-M890P 卡 7、SDK 2.2.1-184ee6、库 130000。独立构建 42/142，各预热一个完整序列，再重置并连续追踪 128 步。20 次终点核验、2560 步、11776 个事件。每步时间包括至下一步首核之前的间隙。终点与预热序列相同，权重误差和 BF16 差异数与无追踪复算一致。

[计划](../plan.md) · [原始数据](../data/) · [逐步调用](calls.csv) · [各段均值](summary.csv) · [相对 both](attribution.csv)。
