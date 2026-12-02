# LC-014A · SHA 独立训练与固定增强配对筛查

## 数据与历史暴露

在本地逐一核对原始 SHA 官方训练目录的 300 张图及 MAT 标注，以历史 seed 42 划分获得互斥的 270 train / 30 val。清洗 GT 分别为 148,236 / 14,177。官方训练目录的 294 个历史越界点与排除日志一致。两套 development ID 顺序、每张图及标注的哈希已记录。182 个官方测试 ID 仅从现有 manifest 核对数量和 disjointness，本次未打开其图像或官方标注文件。SHA 官方测试标签曾用于 LC-001 数据审计；LC-002 的两 epoch 主项目 pilot、checkpoint 评估及 P2PNet smoke 采用内部 development 划分，已检查的归档中未发现 SHA 官方测试模型评分。当前仍不将它当成已经获准使用的独立测试集。SHA 与 SHB 官方测试均不进入本次执行。[LC-001 数据审计](../LC-001/shanghaitech_a_audit.md) · [LC-002 历史实验](../LC-002/status.md) · [逐图 SHA-256](freeze.json)

## 冻结配置

A 为原截断 ResNet18 QP-LCU，B 为历史 U768 配方，C 和 D 分别为同一模型加固定 photometric 增强。参数量分别为 1,599,706 和 2,931,206，同架构的增强开关不改推理图和参数。比较对象为两套研究系统，无法将差异单独归因于权重共享。

每 crop 以 SHA-256 对紧凑 UTF-8 JSON `[policy,seed,epoch,dataset,image_id]` 哈希，前 12 字节按大端解释为三个 uint32。第一个除以 2³² 后小于 0.8 时启用。后两个按 `0.85 + 0.30 × value / 2³²` 映射亮度和对比度。先以有效像素逐通道 RGB 均值为中心调整对比度，再乘亮度并裁剪到 [0,1]，最后做既有归一化。填充继续为归一化零值。逐 epoch 按 loader 顺序记录小端 int64 draw 哈希和实际开启数量。计算独立于采样器 RNG 和 worker。仅 training crop 使用此策略。

统一 seed 43、batch 2、40 epoch、135 次更新/epoch，顺序 A→B→C→D；总上限 21,600 次成功更新。原生 768 crop，验证 tile 512/128，AdamW 2e-4 / 1e-2，warmup-cosine 最小 2e-5、warmup 0.05，BF16，EMA .99，BN train，严格 count score >.30，local nAP floor .05。无额外数据、调参、自动重试或扩展。CPU 独立生成四臂逐 epoch crop/采样/LR 轨迹，C/D 的增强轨迹逐项相同。每组计划 4,726,282,680 有效像素、1,643,816,520 填充像素。4,901,694 个采样点中 overflow 1,955。C/D 各 8,585 / 10,800 crop 启用增强。

## 资源与验收

训练量每臂由 SHB 历史 batch-2 的 7,200 更新减至 5,400，crop 和训练张量尺寸不变。SHA 单训练图有最多 3,138 GT，示例高密 crop 有 2,678 GT，最大 QP bin 宽度 27，最大原图 QP 索引约 290 KiB。训练密度分位点约 546 与 1,081 人/百万像素。精确时长仍由运行时记录。历史 LC-009E 为 16m43s，归档 CUDA reserved 峰值约 1.66 GiB，LC-013A 的更重 FPN 约 3.54 GiB。为 SHA 更高 GT 和分组评价留余量，启动门要求 8 GiB 空闲显存及 BF16 支持。按历史单组约 17–22 分钟和更拥挤 SHA 场景规划，四组留约 1.5–3 小时；这是排程估计，未在 SHA 上实测，不是训练时限。统一用进程单调时钟记各臂和全程，日历时间单列。发生非有限值、OOM、少更新、数据/增强轨迹不符时停止，保留中途证据。[LC-009E](../LC-009E/training_results.md) · [LC-013A 资源记录](https://github.com/xinnan369/looped-transform/blob/83ea3e99da4b8b09781f457ea8851ef3c03e466c/reports/LC-013A/results.md)

20 项 CPU 重点回归通过，包括像素、padding、worker、跨臂 draws、目标和场景元数据、两套模型合成反向及旧路径、推理和更新 guard。CPU 自检验证四臂、160 个 epoch 绑定、manifest、运行时与缓存权重。授权顺序为 CPU 通过→草稿 PR→后台 GPU，技术验收在训练后进行。[Owner 最新指令](https://github.com/xinnan369/looped-transform/issues/78#issuecomment-7350942233)

主结果为同一 30 图的 E40 EMA MAE/RMSE、local nAP 和 GAME(0–3)。报告 A−B、C−D、C−A、D−B、差分之差及种子 2000 的 2,000 次逐图配对区间，含密度分组和 bias/TP/FP/FN。E36–40 的 MAE、RMSE 和 local nAP 为次要结果；原生坐标只冻结在 E40。最终判定按 Issue #78 的两个 C 门槛，单 seed 内部验证结果不能证明泛化已经解决。
