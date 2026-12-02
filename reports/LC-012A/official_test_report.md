# LC-012A · ShanghaiTech Part B 官方测试结果

**实验与数值验收通过。** 在同一批 316 张官方测试图上，U768 的计数和空间计数误差点估计均低于 QP-LCU。QP-LCU 的参数少 45.4%，两组的全图中位延迟相近。

## 官方原始标注主表

| E40 EMA | 图像 | 原始 GT 总数 | 预测总数 | MAE | RMSE（开平方 MSE） |
|---|---:|---:|---:|---:|---:|
| QP-LCU | 316 | 39,208 | 43,446 | 21.013 | 29.107 |
| U768 | 316 | 39,208 | 42,900 | 19.905 | 27.004 |
| QP-LCU − U768 | | | +546 | +1.108 | +2.102 |

官方原始标签的 GAME(0) 等于该表 MAE。87 个原始 GT 坐标超出图像边界，保留原始计数；依赖原图网格的原始 GAME(1–3) 汇总留空。

## 清洗标注与空间计数

| E40 EMA | 清洗 GT 总数 | MAE = GAME(0) | RMSE | GAME(1) | GAME(2) | GAME(3) |
|---|---:|---:|---:|---:|---:|---:|
| QP-LCU | 39,121 | 21.130 | 29.230 | 26.889 | 34.351 | 45.991 |
| U768 | 39,121 | 20.016 | 27.083 | 25.016 | 32.592 | 44.579 |
| QP-LCU − U768 | | +1.114 | +2.148 | +1.873 | +1.759 | +1.411 |

两套标注使用完全相同的预测池。逐图 CSV 和按固定密度分组的 JSON 见 [QP-LCU](official_test/QP-LCU) 和 [U768](official_test/U768)。

## 参数与效率

| 参数分项 | QP-LCU 总计 / 可训练 | U768 总计 / 可训练 |
|---|---:|---:|
| ResNet18 截断至 layer2 | 683,072 / 683,072 | 683,072 / 683,072 |
| Projection / fusion | 467,520 / 467,520 | 467,520 / 467,520 |
| Loop blocks，除 LN | 444,096 / 444,096 | 1,776,384 / 1,776,384 |
| LayerNorm | 3,072 / 3,072 | 3,072 / 3,072 |
| 点头和坐标更新器 | 1,946 / 1,946 | 1,158 / 1,158 |
| **合计** | **1,599,706 / 1,599,706** | **2,931,206 / 2,931,206** |

共享 loop block 按唯一张量计一次，可训练参数统计按构建模型的 `requires_grad`。EMA shadow 和优化器状态不计入部署参数。历史 QPR 同为 1,599,706 参数，仅作架构注释。

| 资源 | QP-LCU | U768 |
|---|---:|---:|
| 同一 512×512 tile、final-only nominal dense GFLOPs | 55.690 | 41.144 |
| 同一 tile、四阶段读出 nominal dense GFLOPs | 84.770 | 84.744 |
| 官方测试全图 batch-1 中位延迟（ms） | 72.915 | 72.804 |
| 官方测试全图 batch-1 P95 延迟（ms） | 95.169 | 96.647 |
| 排除每组首图后，中位延迟（ms） | 72.890 | 72.780 |
| 排除每组首图后，P95 延迟（ms） | 94.353 | 96.659 |
| 峰值 CUDA allocated（MiB） | 182.98 | 177.79 |
| 峰值 CUDA reserved（MiB） | 216.00 | 220.00 |
| 单组 sweep 墙钟时间，含导出（s） | 27.344 | 25.740 |

RTX 3090，PyTorch 2.2.2+cu121，原生 BF16 推理。紧密相邻的两组顺序运行。计时含图像解码、tiling、原图坐标恢复和计数候选筛选；预测落盘、指标汇总与加载模型不计入逐图延迟。Nominal FLOPs 使用仓库的卷积、线性和 attention 钩子，和上述全图时间具有不同统计范围。

QP-LCU 和 U768 首图分别为 1,497.5 和 80.4 ms，包含不同程度的首次调用开销。排除首图的分位数从已归档的逐图时间复算。Sweep 墙钟时间同时受首轮初始化和导出影响，仅供记录，速度比较以逐图中位数与 P95 为参考。QP-LCU 的 final-only nominal FLOPs 高约 35.4%，四阶段读出计算量和实测全图中位延迟均接近。

## 结论与复核

本次比较的是完整的 QP-LCU（Shifted-Shared-4 + LoopNorm + HQR + QP-LCU）和历史 U768（Shifted-Unshared-4）。模型组件的差异使本次结果无法单独归因于权重共享。两者的官方计数误差均高于表列文献参考。表列参考中，作者发布的 ZIP Base MAE 最低（5.51），STEERER-HRNet RMSE 最低（8.5）。这些是同测试划分的文献横向参考，训练数量、额外监督、增强和预算随各模型协议变化。项目使用 360 张图训练、40 张内部验证，此处是固定 E40 的结果。[文献参考和参数来源](literature_shb.md)

这批 316 张图的官方测试结果已封存。后续开发使用内部验证集，新的最终泛化验证使用独立测试集。[验收意见](https://github.com/xinnan369/looped-transform/pull/75#pullrequestreview-6147964424)

执行 commit `b6d7dce22ed4088d853a0992595df1f28bd6d263`。两组各执行一次 GPU sweep，退出状态 0，零训练更新和零新增实验资源下载。632 个原始预测 NPZ 已核对 SHA-256、字节数和图像顺序，并从已保存的坐标和 ownership 重算两种标签下的逐图及整体指标。原始 NPZ 和权重保留在 WSL，逐图 CSV、逐文件哈希、日志、冻结配置和运行资源已归档。11 项 CPU 回归测试通过。[执行记录](official_test/execution.json) · [模型冻结及参数分项](official_test/cpu_preflight.json) · [归档索引](official_test/archive.json)

执行命令（从冻结仓库根目录启动，输出目录提前存有 CPU 阶段生成的 `cpu_preflight.json`）：

```sh
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
/home/xinnan/.venvs/sigma-r1-cu121/bin/python -u -m scripts.eval_lc012a_loopcrowd gpu \
  --output /home/xinnan/loopcrowd-lc012a-official.TY6LTU/results \
  --manifest /home/xinnan/loopcrowd-lc002/shanghaitech_b.jsonl \
  --commit b6d7dce22ed4088d853a0992595df1f28bd6d263
```
