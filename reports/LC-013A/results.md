# LC-013A · ResNet18-FPN 配对训练结果

**COMPLETE / READY_FOR_REVIEW。** 在这次同配置、同种子的 40 张内部验证筛查中，Unshared 的 MAE、RMSE 和项目 local nAP 点估计均优于 Shared。Shared 在此 backbone 下少 **1,332,288** 个参数（**9.57%**）。结果用于探索性比较，未进行官方测试或独立泛化验证。

| 内部验证 EMA final | 模型 | MAE ↓ | RMSE ↓ | local nAP ↑ | Owned TP | Owned FP | Owned FN |
|---|---|---:|---:|---:|---:|---:|---:|
| E36–40 均值 | Shared | 22.310 | 29.936 | 0.390650 | 3,375.4 | 1,729.2 | 919.6 |
| E36–40 均值 | Unshared | 20.975 | 26.405 | 0.395517 | 3,393.8 | 1,660.2 | 901.2 |
| E40 | Shared | 22.375 | 30.104 | 0.389193 | 3,376 | 1,738 | 919 |
| E40 | Unshared | 20.400 | 25.459 | 0.399025 | 3,411 | 1,616 | 884 |

E36–40 的 MAE 相对 E31–35 由 23.955 降至 22.310（Shared），由 23.480 降至 20.975（Unshared）。两组 E40 都比 E39 略有回升，后期均值改善，单个 epoch 仍有波动。固定 40 epoch 收尾。

## 执行和证据

2026-12-02 北京时间 19:58:16 启动，20:44:44 以状态 0 结束。先 Shared 后 Unshared。每组 40 epoch、7,200 次成功更新、零 AMP 跳步，并与冻结的逐 epoch 图像顺序、crop 顺序、有效像素、GT/slot 数及学习率 SHA-256 一致。GPU 训练峰值 allocated 分别为 3.218 / 3.235 GiB，reserved 为 3.506 / 3.537 GiB。宿主开始/结束时钟给出总用时 46 分 28 秒；各 epoch 的进程单调计时原值另存于 CSV。

冻结执行提交为 `a0ca4a3c2e942714b59c877100282805ecd62f68`。按照用户在告知验收缺口后再次发出的启动指令执行，启动时没有独立验收记录。保留原草稿 PR 等待技术复核。使用已有数据和预训练缓存，零新增下载。官方测试集没有用于训练、调参或评估。

CPU 归档校验了两组共 80 份逐 epoch 原始图像指标 JSON、25,600 条逐图记录、所有阶段和密度分组的计数汇总，以及两个 E40 checkpoint 的 SHA-256。local nAP 来自运行时保存的评价汇总，逐图计数记录不足以离线重算 AP。训练启动脚本、压缩原始日志、历史指标、逐图数据和 SHA-256 索引均已随本次提交。两个 checkpoint 分别为 202,272,811 和 223,576,211 字节，原件保存在 WSL 运行目录，仓库记录其路径、大小及哈希。

- [Shared 逐图记录](results/shared/per_image.csv) · [验证指标](results/shared/validation_metrics.csv) · [训练资源](results/shared/training_epochs.csv)
- [Unshared 逐图记录](results/unshared/per_image.csv) · [验证指标](results/unshared/validation_metrics.csv) · [训练资源](results/unshared/training_epochs.csv)
- [原始训练日志](results/training.log.gz) · [归档证据和哈希索引](results/evidence.json) · [冻结协议](protocol.md)
