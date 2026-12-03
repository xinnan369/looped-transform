# LC-015B · SHB 官方集固定消融筛查

执行 [Issue #83](https://github.com/xinnan369/looped-transform/issues/83)。#82 的 SHA 计划已被替代。基线为已审阅的 PR #79 结果提交 `36e6dd10878f3d695f2e57a9a5919085a7a20d0b`，历史官方结果来自 PR #75。SHA 训练及官方集继续封存。SHB 官方集此次作为一次性的模型筛选基准，结果不能作独立泛化确认。

## 六个固定模型

| 行 | 模型 | 权重 | 官方评分 |
|---|---|---|---|
| M0 | Shared-4 | 一次新训 E40 EMA | 一次 |
| M1 | Shifted-Shared-4 | LC-007I | 一次 |
| M2 | Shifted-Shared-4-LN | LC-007L | 一次 |
| M3 | Shifted-Shared-4-LN-HQR | LC-009A | 一次 |
| M4 | Full QP-LCU | LC-009E | 复用 LC-012A 封存预测 |
| U | Shifted-Unshared-4 | LC-007K | 复用 LC-012A 封存预测 |

五个历史 checkpoint 的 SHA-256、resolved recipe、E40/EMA 7200、共同初始化张量、逐 epoch 图像/crop/LR/曝光与原生评价设置逐项核对。M0 仅将 M1 的 variant 改为 `shared_4`。搜索到的 SHB M0 LC-007E 权重使用 512 crop，故排除。历史比较使用配对的配置与曝光，不代表同期随机试验。[冻结证据](freeze.json)

M0 独立从既有 ImageNet 缓存初始化。固定 SHB 360/40、seed42、batch2、768 crop、BF16、EMA .99、early .25、40 epochs、180 更新/epoch，完成后才允许进入官方 sweep。训练期每 epoch 绑定已核对的采样、坐标、有效像素、slot 数和 LR 轨迹，遇到不匹配、漏更新、非有限值或 OOM 即停止。权重在任何新官方前向前全部绑定，包括 M0 训练产出的实际 SHA，无占位 checkpoint。

CPU 检验含 legacy 架构、M0/M1 初始张量、M0 合成反向、现有 EMA 参数与 BN buffer 重建及 final-only 输出一致性。20 项重点测试通过。训练与评估无需新增下载、环境或依赖。历史同 batch/crop 的训练约 17–22 分钟，LC-012A 两臂每个 sweep 约 26–28 秒。估计一次 M0 训练加四个 sweep 约 20–27 分钟，CPU Bootstrap、逐文件核验与上传另计。CUDA 资源门限为无其他计算任务、BF16 与至少 8 GiB 空闲，保留图形/编码工作负载启动快照。

## 冻结评价与解释

四个新 sweep 固定 M0→M1→M2→M3，最多 1,264 个模型–图像前向。严格复用 LC-012A 原生 BF16、512 tile / overlap 128，ownership 与 score >.30，原始候选导出 floor .05。固定同序 316 图，原始 39,208 GT、清洗 39,121 GT。原始越界坐标计入原始计数，原始 GAME(1–3) 保持空。清洗口径重算 GAME(0–3)、逐图计数与本项目 local nAP，原始和清洗使用同一预测。报告固定 E40 和内部 E36–40 均值，报告每个前缀的相邻差、相对差和对 U 的差；使用 2,000 次配对图像抽样，seed 2000，对每个样本重组 pooled local AP。

候选仅 M0–M4 五个现有前缀，报告 Pareto、三项是否均胜 U、差异区间和复杂度。预先约定优先考虑同时降低两项原始误差并保留 local nAP 的前缀；若须权衡，呈现 Pareto 结果并按 MAE、RMSE、参数给出待审候选及折衷理由。此推荐不自动触发训练。完成此轮后重新封存 SHB，两套官方集不再用于调整任何模型。

后续 SHA 确认须单独立项和技术复核，冻结一个既有前缀、U768、完整训练配方和 checkpoint/score 规则，先核验 182 图历史官方模型评分暴露；在允许且完全冻结后每臂最多一次。优先使用既定 270/30，或在见到官方结果之前明确授权双方同用 300 训练图。这个设计评价不同数据集独立训练的架构表现，无零样本迁移结论。
