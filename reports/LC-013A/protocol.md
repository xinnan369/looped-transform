# LC-013A · ResNet18-FPN 配对容量筛查

CPU 实现、测试和配置冻结完成，待技术验收。后续 GPU 训练须另行授权。本次零下载、零真实图像前向、零训练更新、零设备查询，无 hosted CI。

## 改动范围

默认保留截断 ResNet18、原 stride-8 loop 输入和原 checkpoint 键。显式配置 `backbone_variant=resnet18_fpn` 后，ResNet18 的 C2–C5 分别以 1×1 卷积投影到 192 通道，由 C5 向 C2 逐级最近邻上采样并相加。最终只将实际使用的 P2 以 3×3 卷积平滑，送入 stride-4 loop stack。保留原 decoder fusion 的 C2 跳连、点头和 stride-4 坐标接口，FPN 使用 PyTorch Conv2d 默认初始化，既有模块沿用原初始化。

两臂均启用相同的 HQR、QP-LCU 和四次 shifted loop。Shared 在四次调用中复用 attention/FFN，以 LoopNorm 提供四组独立归一化参数。Unshared 的四个 WindowBlock 初始值来自同一份复制，各自保存独立 attention/FFN 和 norm。两臂以相同种子初始化所有公共权重，包括本地 ImageNet checkpoint 的四个 stage。Shared 相对 LC-009E 仅增加 backbone 选项，Unshared 相对 Shared 仅变更 `variant` 和 `loop_norm`，两份配置经自动校验。[Shared 配置](../../configs/lc013a_shared.json) · [Unshared 配置](../../configs/lc013a_unshared.json)

## 参数与计算量

| 分项 | Shared 总量 / 可训练 | Unshared 总量 / 可训练 |
|---|---:|---:|
| ResNet18 stem 和四个 stage，不含分类器 | 11,176,512 / 11,176,512 | 11,176,512 / 11,176,512 |
| FPN | 517,056 / 517,056 | 517,056 / 517,056 |
| Decoder fusion | 442,752 / 442,752 | 442,752 / 442,752 |
| Loop attention / FFN | 444,096 / 444,096 | 1,776,384 / 1,776,384 |
| LayerNorm | 3,072 / 3,072 | 3,072 / 3,072 |
| 点头与 HQR 坐标更新器 | 1,946 / 1,946 | 1,946 / 1,946 |
| **合计** | **12,585,434 / 12,585,434** | **13,917,722 / 13,917,722** |

唯一参数张量按 `named_parameters` 计数，包含冻结参数的部署总量，排除 EMA、优化器和 buffer。两组在同一 512×512 tile 上都是 **122.313 GFLOPs**（final-only）和 **151.392 GFLOPs**（四阶段读出）。两个值均含四次 loop 调用，final-only 也包含 HQR 所需的中间坐标计算。采用仓库 `scripts/profile.py` 的 dense FLOPs 钩子，覆盖卷积、线性与 attention，未计入归一化、插值、逐元素加法和图像预处理。实际吞吐与峰值显存待后续实测。[参数和计量原值](freeze.json)

## CPU 证据

- 使用既有 WSL Python 及 PyTorch 2.2.2+cu121，在 CPU 完成 23 项测试。覆盖奇偶尺寸下 C2–C5 和 P2 形状、四阶段初始输出、独立参数存储、HQR/QP-LCU 梯度到 C4/C5 和 FPN、参数量、旧 checkpoint 格式严格读取及缺失/错误权重拒绝。
- 从已核验的本地预训练权重实例化两组。公共 backbone、FPN、decoder 和头的初始化哈希一致；四阶段 synthetic logits、offsets 和 HQR 原始/残差输出的最大绝对差均为 0。初始化后的 CPU RNG 状态相同。
- 对比基线代码和新代码的默认旧模型。相同种子的 legacy LC-009E 合成检查中，完整初始化状态 SHA-256 同为 `8fce755f20991fb7b655bc2966199fd418c3c1d6f8249f21f242a18a76fdfb43`，四阶段输出字节 SHA-256 同为 `2528ef120a5ebe7cbb67243a286bfe95df0bc8203c138e928d5d85d24a7f4999`。未读取或重放历史训练 checkpoint。

CPU 复现命令在仓库根目录运行，输出为新文件：

```sh
export CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export TORCH_HOME=/home/xinnan/loopcrowd-lc002/torch
PY=/home/xinnan/.venvs/sigma-r1-cu121/bin/python
"$PY" -m pytest -q tests/test_lc013a.py tests/test_lc009e.py
"$PY" -m scripts.prepare_lc013a \
  --manifest /home/xinnan/loopcrowd-lc002/shanghaitech_b.jsonl \
  --output /tmp/lc013a-freeze.json --code-commit c707fa4d3f3df737a6467bc7b0a6234c3a463159
```

## 待授权训练计划

依次从同一初始化规则启动 Shared、Unshared，每组独立目录，保持相同 360 张训练和 40 张内部验证。固定 seed 42、batch 2、40 epoch、每组 7,200 次成功更新，AdamW、LR 2e-4、weight decay 1e-2、warmup-cosine、最小 LR 2e-5、warmup 0.05。训练原生 768 crop，验证 tile 512/overlap 128，BF16、EMA 0.99、BN train、严格 score >0.30，gradient checkpointing 关闭。

CPU 用实际 sampler、crop origin 和学习率调度代码独立生成两组 40 个 epoch 的顺序，逐项完全一致，总计每组 8,493,465,600 个有效 crop 像素。训练时以这些 epoch 哈希约束实际采样、裁剪和学习率，记录相应日志。遇到 OOM、非有限值、漏更新或轨迹不符时停止并保留中途证据。若 E40 仍在改善，只记录趋势。内部验证用于探索性比较，LC-012A 的 316 张官方测试集继续封存。

基线 `a3a875e1c5fb624e832e4d054b43485d0422aebc`，实现 `c707fa4d3f3df737a6467bc7b0a6234c3a463159`。完整配置哈希、预训练权重 SHA-256、数据 manifest SHA-256、参数分项和逐 epoch 配对轨迹见 [冻结证据](freeze.json)。[Issue #76](https://github.com/xinnan369/looped-transform/issues/76)
