# LC-012A 官方测试冻结协议

遵循 [Issue #74 最新决定](https://github.com/xinnan369/looped-transform/issues/74#issuecomment-7337108457)。外部模型只引用文献。此前 P2PNet 启动留下本地中途记录，最后训练日志为上游零基 epoch 682，无正常退出记录、无正式测试结果和无存活训练进程。既有文件保留。

QP-LCU（LC-009E）后接 U768（LC-007K），单进程、每组按冻结顺序处理官方 316 图一次。两组均固定 seed 42、batch 2 训练的 E40、7,200 步 EMA shadow 参数与原 checkpoint live buffers。严格绑定各自历史 run manifest、完整 config、`last.pt` 和 E40 EMA 状态。推理使用原生 BF16、512 tile、128 overlap、原 tile ownership、严格分数 >0.30；原生候选导出保留 0.05 以上同一坐标池。CPU 检查 final-only 和四阶段读出的 final 张量一致。显卡门通过后单次执行，失败保留 partial。

官方主表保留 39,208 个原始标注，清洗表使用既有排除日志得到的 39,121 个标注。RMSE 为逐图计数误差平方和均值的平方根。两套标签共享同一预测；不裁剪原始越界 GT，因此有越界记录的原始空间 GAME(1–3) 汇总留空。清洗口径计算 GAME(0–3)。测试集不用于阈值、epoch 或配置选择。

参数按唯一部署张量计数。相同 1×3×512×512 输入测 final-only 和四阶段的 nominal dense FLOPs。真实 batch-1 延迟含原图解码、tiling、候选恢复和计数后处理，排除落盘及指标汇总。外部论文数值与实测结果分开，资料缺失留空。
