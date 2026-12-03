# LC-016A · SHB 双因素消融

依据 [Issue #85](https://github.com/xinnan369/looped-transform/issues/85)，在同一 360/40 SHB development 划分中分别移除 Shifted 和 HQR。A 为已核对的历史 LC-009E E40 EMA，B 移除 Shifted，C 移除整个 HQR，D 移除两者。每臂保留 shared attention/FFN、四次执行、四组 LoopNorm、QP-LCU、截断 ResNet18、双 slot 和 0.25 中间监督。U768 作为历史背景行。两套官方测试封存，后续 SHA 确认需要独立审阅和授权。

## CPU 证明

HQR 关闭时移除坐标残差头和排名监督，QP-LCU 接收普通点头的最终输出并继续使用原全场景 GT/spacing/空间索引、anchor 元数据与严格条件。未更改 QP 权重、阈值、坐标约束或负样本规则。旧 A 的 forward、目标、损失、梯度、有效 QP 筛选与运行诊断，同基线提交逐字节一致。M0–M4/U 的 CPU 合成四阶段与最终输出、模型状态、参数和 resolved config 哈希一致。B/D 各四次均不 shift，四组 LN 的参数存储独立并具有非零梯度。B/C/D 的 QP 路径通过强制有效负样本的梯度测试，同时保留正 logit 和坐标从该项独立的梯度分离。

39 项重点 CPU 测试通过。合成测试覆盖全场景查询、原 GT/overflow/outside、严格边界、冲突与空目标，以及新 schema 的 E40 EMA 候选采集和 checkpoint seal。实际 SHB 仅核对 development 的文件与元数据，未读取官方图像和标注。冻结文件含 400 张 development 文件哈希、历史 A E40 权重与候选账本绑定、四臂初始化/RNG/配置哈希、nominal FLOPs 和 40 个 epoch 轨迹。[冻结证据](freeze.json)

| 臂 | 参数 | 单 512 tile final-only GFLOPs | 四阶段 GFLOPs |
|---|---:|---:|---:|
| A | 1,599,706 | 55.690 | 84.770 |
| B | 1,599,706 | 54.942 | 84.021 |
| C | 1,598,918 | 41.144 | 84.744 |
| D | 1,598,918 | 40.395 | 83.995 |

统一使用仓库的 dense 卷积、线性和 attention 计数钩子，均含四次 loop。表中为名义计算量，未测部署延迟。

每组同一核对过的 seed42、batch2、native crop768、BF16、梯度 checkpointing 关闭、EMA .99、固定 40 epoch、180 updates/epoch、AdamW lr2e-4 wd.01、warmup cosine min2e-5/warmup .05。验证按既有 tile512/128、count >.30、local nAP floor .05。新训练仅 B→C→D，共 21,600 次成功更新。历史同 recipe 训练约 17–22 分钟/臂、峰值 reserved 约 1.66 GiB，三组估计约 50–70 分钟，复算和上传另计。8 GiB 空闲显存、BF16、无其他 GPU 计算任务是启动条件。出现轨迹错误、漏更新、非有限值或 OOM 时停止，不重跑。按授权在草稿创建后启动，训练后技术审阅。

## 归档与解释

E40 EMA 为主，E36–40 均值为次。完成后从同序 40 张 SHB 内部验证图的 native ledger 重算 MAE、RMSE、GAME(0–3)、计数偏差、TP/FP/FN 与 pooled local nAP，同时给出密度分组。按 2,000 次配对图像重抽样、seed 2000 报告 B−A、C−A、D−B、D−C、D−A、交互 D−B−C+A 和两个平均边际效应。边际效应仅对固定 LN/QP-LCU、单训练种子及这批 development 图有效。只在两项计数误差下降且 nAP 不下降时作为简化候选，Pareto 和置信区间同时报告。区间跨零表示证据不足。结果不会自动触发新训练或官方测试。
