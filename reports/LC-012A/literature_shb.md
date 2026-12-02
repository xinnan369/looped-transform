# ShanghaiTech Part B 文献参考

以下为作者论文或作者发布页的 SHB 结果，以及已注明出处的第三方参数测量。本项目外部模型没有重训、下载或本地推理。两者评测均基于 SHB 官方测试划分，但项目模型训练只用 360 张图，另外 40 张独立保留作内部验证。文献的训练规模、额外监督、预处理和预算按各自协议。

| 模型及版本 | 文献 MAE | 文献 RMSE | 参数量（M） | 数据来源 |
|---|---:|---:|---:|---|
| CSRNet | 10.6 | 16.0 | 16.26 | [原论文 §4.2 和 Part B 结果](https://openaccess.thecvf.com/content_cvpr_2018/papers/Li_CSRNet_Dilated_Convolutional_CVPR_2018_paper.pdf) |
| DM-Count | 7.4 | 11.8 | 21.50 | [原论文](https://arxiv.org/abs/2009.13077) · [第三方参数表](https://www.zjujournals.com/eng/article/2027/1008-973X/zjdxgxb-2027-1-142/T1.html) |
| P2PNet | 6.25 | 9.90 | 21.6 | [PET ICCV 2023 列出的基线成绩及测量，Tables 1/7](https://openaccess.thecvf.com/content/ICCV2023/papers/Liu_Point-Query_Quadtree_for_Crowd_Counting_Localization_and_More_ICCV_2023_paper.pdf) |
| CLTR | 6.5 | 10.6 | 43.4 | [PET ICCV 2023，Tables 1/7](https://openaccess.thecvf.com/content/ICCV2023/papers/Liu_Point-Query_Quadtree_for_Crowd_Counting_Localization_and_More_ICCV_2023_paper.pdf) |
| PET | 6.19 | 9.69 | 20.9 | [原论文 Tables 1/7](https://openaccess.thecvf.com/content/ICCV2023/papers/Liu_Point-Query_Quadtree_for_Crowd_Counting_Localization_and_More_ICCV_2023_paper.pdf) |
| STEERER-HRNet | 5.8 | 8.5 | — | [原论文 Table 2](https://openaccess.thecvf.com/content/ICCV2023/papers/Han_STEERER_Resolving_Scale_Variations_for_Counting_and_Localization_via_Selective_ICCV_2023_paper.pdf) |
| mPrompt‡ | 5.8 | 9.6 | — | [原论文 Table 1](https://openaccess.thecvf.com/content/CVPR2024/papers/Guo_Regressor-Segmenter_Mutual_Prompt_Learning_for_Crowd_Counting_CVPR_2024_paper.pdf) |
| ZIP Small | 5.83 | 9.21 | 33.60 | [作者发布结果](https://github.com/Yiming-M/ZIP#results) |
| ZIP Base | 5.51 | 8.63 | 105.60 | [作者发布结果](https://github.com/Yiming-M/ZIP#results) |
| HIRNet | 5.6 | 9.4 | 22.04 | [原论文 SHB 结果及迭代头参数分析](https://doi.org/10.1145/3805622.3810809) |

Issue 提到的 STEERER 64.64M 属于[第三方测量](https://pmc.ncbi.nlm.nih.gov/articles/PMC13211107/)，测量配置和论文 SHB 变体的对应关系尚未验证，因此参数列留空。mPrompt 论文的 backbone 参数表不等于完整部署模型，参数列留空。表中不配对异硬件延迟、异定义 FLOPs 或未验证口径的定位指标。
