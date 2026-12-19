# MineLab 曝光、域适配和安全帽检测追加实验

2026-12-19。工程起点 6218780。所有新实验均位于服务器 /root/duty/MineLab/research/exposure_v1。原模型、原报告和原检测器检查点保留。

## 结论

1. 36 次增强训练共 36,900 个分支优化步。内部平均分选模时，R2 全局曝光和 R3 局部曝光的真实 PSNR 分别为 22.2802、22.2713 dB，低于 R0 的 22.4520 dB。稳健规则全部保留第 0 步。R1 的感知距离改善伴随保真度下降，R7 增加小波后的真实集 PSNR 相对 R3 仅变化约 −0.0002 dB。
2. 固定阈值从 632 张验证图确定，预算为每百图不超过 5 个未戴类误报框。首批 668 张上的 D0 原图路线 mAP50 为 0.8067，未戴召回为 63.53%，误报为每百张 10.33 个。新增 542 张上的 D0 未戴召回仅为 1.91%。新增组的 3,622 个未戴框有 3,426 个集中在 MHDD 5300–5399。框级结果不能代替按人或按事件统计。
3. 同批量 2 下，原图 480、960、1440 长边的新增组未戴召回分别为 1.91%、5.47%、17.45%，每百图误报为 1.66、3.32、14.39。首批对应召回分别为 63.68%、52.53%、29.09%。高分辨率适合辅助人工复核。本研究没有足够证据支持自动告警。
4. 外部测试已被反复查看。高分辨率复核、整图回归和残差滤波均属于探索性分析。应补充独立矿区、相机和时段的密集小目标数据，冻结阈值后开展新盲测。

## 快速查阅

- release/compare.html 可离线切换评测集、指标、检查点选择规则、检测输入和集中段。只读取内嵌数值。
- release/supplement.pdf 为八页追加实验。release/paper-v2.pdf 与 release/design-v2.pdf 分别为论文和设计报告增补版，原版内容原样保留。完整版文稿由服务器原项目的 docs 生成。
- release/effects.csv、picks.csv、curves.csv、training.csv 分别保存配对统计、选模、学习曲线和训练记录。detectors.csv、blocks.csv、concentration.csv、sensitivity.csv 分别记录检测结果、编号分组、集中段和逐组留出敏感性。
- det/fit_raw、det/fit_official、det/fit_mix 下的 weights/best.pt 是三个独立 YOLOv8n 检查点。D0、D1 复用第一个，D2 使用第二个，D3 两种视图复用第三个。小目标判据为折算到长边 480 后面积小于 32×32。检测类别 0 是 no-helmet。
- 增强模型仅保存增量参数。R0 为 RetinexMamba/pretrained_weights/LOL_v2_real.pth。R1–R4 在 s42、s43、s44 下。R5、R6、R7 分别在 r5、r6、r7 的同名种子子目录。按记录中的检查点加载，不能把单个增量文件当作完整网络。R6 选模结果包含第 0 步，矿井场景质量另用末步评估。
- 统计包不含原始图像、视频、训练权重、论文全文缓存或任何连接信息。保留原服务器项目数据和环境才能从头运行。研究文献题录位于相邻的 lit_20261219/references.bib。

## 复算

在 MineLab 根目录激活原环境后进入本目录。校验程序读取现有实验，重新生成 release 内的汇总表，不训练模型。

```bash
cd /root/duty/MineLab
source /usr/local/miniconda3/etc/profile.d/conda.sh
conda activate mine_mamba
cd research/exposure_v1
sha256sum -c protected.sha256
sha256sum -c det/trained.sha256
python verify_results.py
python build_report.py
python dashboard.py
python package_study.py
```

如需重新训练，使用保留原工程层级、上游依赖和实验配置的独立工作副本，移除副本中的已完成标记与旧缓存或从新的实验目录开始。训练入口会写同名结果。逐阶段运行，无需同时占用 GPU。

| 顺序 | 程序 | 内容 |
|---|---|---|
| 1 | runner.py、paired_eval.py | R0–R4 冻结特征共享，分支参数与优化独立 |
| 2 | stage5.py | 模拟比例、噪声域、窗口损失和均值漂移 |
| 3 | detail_check.py | 映射残差逐通道与局部滤波 |
| 4 | frame_features.py、frame_select.py | 621 对全图统计拟合和内部选模 |
| 5 | ema.py | 固定教师和指数滑动平均教师 |
| 6 | wave_train.py | 与 R3 同种子同裁块的小波重训 |
| 7 | views.py、detector.py | 三种检测训练视图及五条推理路线 |
| 8 | resolution.py | 核对标注并从源图生成三个输入尺寸的匹配批量对照 |

训练预检发现大批量合算 LPIPS 产生微小数值差异，最终改为按分支原始批量独立计算。检测器训练结束后的首次评测因 pandas 同名方法冲突退出，修复后直接加载原权重继续。实验过程中服务器发生重启，恢复后已核对原始权重及三套检测器摘要。检测外部阈值均在相应验证集确定。本轮增强和检测权重没有替换演示服务中的模型。

