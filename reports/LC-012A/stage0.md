# LC-012A · ShanghaiTech Part B 本机预检

CPU 预检通过。P2PNet 的固定版本、初始化权重、现有 WSL 环境和内部验证适配器均已核对。官方测试指标须等模型和阈值冻结后的测试输出。

## 数据与标签

逐张重新读取本地发布版 JPEG 和 MATLAB 标注，核对图像 ID、宽高、坐标顺序、原始标注数量和排除日志。已证明现有 manifest 等于从原始数据按 seed 42 和零基坐标重建的清洗清单，且顺序一致。[完整数据审核](data_audit.json)

| 划分 | 图像 | 原始标注 | 日志记录的越界点 | 清洗后标注 |
|---|---:|---:|---:|---:|
| 训练 | 360 | 44,974 | 118 | 44,856 |
| 内部验证 | 40 | 4,306 | 11 | 4,295 |
| 官方测试 | 316 | 39,208 | 87 | 39,121 |

Manifest SHA-256 为 `de60892266c08bce96a3ea07e884c86eec8d05e0a9d31c0949bcff9e925fe482`。清洗口径主表用于统一比较原图空间计数，原始标注口径单独报告，以保留可与历史计数口径对账的原始头数。原始口径的 GAME(0) 保留全部头数。有越界标注的图无法在原图网格内计算原始口径 GAME(1–3)，受影响的汇总报告为不可用，原值及原因保留在日志中。

## 指标与坐标

MAE 为逐图绝对误差的均值。表中 MSE 使用人群计数惯例 `sqrt(mean((pred_count - gt_count)**2))`，即 RMSE。逐图重算 E36–40 五个 epoch 后取均值，QP-LCU 的内部验证 MAE / RMSE 为 17.435 / 23.662085622，U768 为 19.160 / 25.973794356。每个 epoch 与归档一致，GAME(0) 等于 MAE，绝对容差为 1e-12。这些数值属于 40 张内部验证图像。数据、计数单位、聚合和标签审核未发现不一致，发表值的差距仍须通过官方测试量化。[逐 epoch 核对](data_audit.json)

LoopCrowd 的计数路径为先筛 tile 归属，再用严格的 0.30 阈值，候选在原图坐标中拼接。P2PNet 保留上游 ImageNet 归一化、随机缩放、128 像素 crop、翻转、批次和右下 padding。模型输出已在输入像素坐标上，验证及测试没有图像缩放。导出保留所有原始坐标、分数及原图内标记。统一空间主表统计原图内且达到严格阈值的候选，另记录上游所有候选的固定 0.50 计数指标及越界预测数。密度适配器按原图像素面积积分，保持总质量。

项目 `nap_local_v1` 以 GT 邻居距离归一化，按分数排序并通过逐图一对一匹配构建精确率包络。固定的 P2PNet checkout 没有论文 nAP 的可执行评价器，现有验证只覆盖本地指标，因此本阶段不比较两者的 nAP。[项目评价协议](../../docs/DATA_AND_EVAL_PROTOCOL.md)

## 模型与资源

| 模型 | 状态 | 本机证据或缺失资产 |
|---|---|---|
| QP-LCU | READY_LOCAL | LC-009E E40 `last.pt` 与运行清单 SHA-256 一致。原始候选配置为 `configs/lc009e_qp_lcu.json`。 |
| U768 | READY_LOCAL | LC-007K seed 42 E40 `last.pt` 与运行清单 SHA-256 一致。 |
| P2PNet | READY_LOCAL | 固定上游源码归档、原始许可文件、VGG16-BN 权重和环境已校验。SHB 360/40 loader 及 CPU 前向通过。 |
| PET | NEEDS_APPROVED_MIRROR | 未找到官方 checkout 与 SHB checkpoint。官方源码和 checkpoint 入口见 [PET](https://github.com/cxliu0/PET)。 |
| STEERER | NEEDS_APPROVED_MIRROR | 未找到官方 checkout、SHHB 配置及 checkpoint。官方入口见 [STEERER](https://github.com/taohan10200/STEERER)。 |
| mPrompt | NEEDS_APPROVED_MIRROR | 未找到官方 checkout 与 SHB 模型权重。官方入口见 [mPrompt](https://github.com/csguomy/mPrompt)。 |
| EBC-ZIP | NEEDS_APPROVED_MIRROR | 未找到官方 checkout 与 SHB Base 或 Small checkpoint。官方入口见 [ZIP](https://github.com/Yiming-M/ZIP)。 |
| CSRNet | BLOCKED | 未找到原作者 SHB 权重及可复现本地训练资产。[CSRNet](https://github.com/leeyeehoo/CSRNet) |
| DM-Count | BLOCKED | 未找到原作者 SHB 权重及可复现本地训练资产。[DM-Count](https://github.com/cvlab-stonybrook/DM-Count) |
| HIRNet | BLOCKED | Issue #74 未确认作者公开实现及 checkpoint，保留为论文参考。[HIRNet](https://doi.org/10.1145/3805622.3810809) |

对于缺失资产，文件大小、最终端点、发布校验值及国内镜像均未验证。本阶段未授权或发起新增传输。历史 P2PNet 的 Part A 单 epoch smoke 权重没有用作 Part B 初始化或正式实验。P2PNet 源码归档 SHA-256 为 `d4c8207d4bdf25ac51169bf10c7b4cb943149cde7dc347dd1db2f6a4b05cfc97`，归档根目录标记 revision `5c91a81ca062b1c7fd3db3ad1c55b1c21f0a7455`，本地缓存没有 Git 元数据。VGG16-BN 权重 SHA-256 为 `6c64b3138f2f4fcb3bcc4cafde11619c4f440eb1631787e93a682fd88305888a`。沿用上游学术研究许可，不分发上游源码、权重或数据集。

本地对照清单核验的 checkpoint SHA-256：

- QP-LCU `236a6f71a920f3076e8ebaf49a18eb8b434cf9172cc49277df82f57e2e0f45a6`
- U768 `aeb8771f1de6b8178e9217c3e427c968d698e583780db9aee7bee8f6292575f8`

## 首项受控训练配置

按项目上游指南运行 P2PNet 的 3,500 epoch、seed 42、batch 8、Adam、学习率 0.0001（backbone 0.00001）及 LR drop 3500。内部验证以原版严格 0.50 计数规则选择 checkpoint，并在该 checkpoint 的同一 40 张验证图像上选择统一原图计数阈值。阈值固定搜索 0.30–0.70，步长 0.05，先按 MAE，再按 RMSE、与 0.50 的距离、阈值本身排序。冻结后测试集才进入模型前向。测试导出两套标签结果，保留每张图的坐标预测 SHA-256 和资源指标。

本地适配器和 GAME 回归测试共 11 项通过。P2PNet 前向在 CPU 环境 Python 3.11.11、PyTorch 2.2.2+cu121、torchvision 0.17.2+cu121、NumPy 1.26.4、OpenCV 4.9.0、tensorboardX 2.6.5 通过。完整环境锁、源码兼容修正、命令、运行日志与检查点保存在独立 WSL 运行目录。

## 启动条件与待测结果

Stage 0 已完成。Stage 1 暂缓启动。启动前单次 Windows GPU 计数器采样显示 `GameViewerServer.exe` 正在使用 RTX 3090 的 3D 引擎（28.79%）和视频编码引擎（3.83%）。按 Issue #74 的 GPU 不争用要求，本次没有启动训练或测试。

CPU 预检运行根目录为 `/home/xinnan/loopcrowd-lc012a-p2pnet.nuH6Ij`。其中 `preflight.log`、`environment.txt`、`upstream_compat.diff` 的 SHA-256 分别如下。后续运行使用冻结的 benchmark 源码、该目录的已验证准备结果和同一 WSL Python 环境。

- `573811490f551369d7571221e095ed61c09f7225f6091cf4dd8847db5bf4b743`
- `0ee877dea0d62bd97684700a117886a941c7e3fc379a3c88afc839017c24a61b`
- `85ac565d7187845638c4954b583a1afeb3def103b3e8ca97e01d8a49f32aa14d`

官方 checkpoint 复现和 360/40 受控训练的测试结果均待运行。当前可保留以下 Issue #74 列出的文献参考，MAE 和 RMSE 与本项目内部验证数值分开。

| 论文参考 | 文献 MAE | 文献 RMSE |
|---|---:|---:|
| ZIP Base | 5.51 | 8.63 |
| ZIP Small | 5.83 | 9.21 |
| HIRNet | 5.6 | 9.4 |

现阶段还没有同一官方测试协议下的 QP-LCU、U768 和 P2PNet 成绩可用于模型排序。[Issue #74](https://github.com/xinnan369/looped-transform/issues/74)
