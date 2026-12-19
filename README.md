# MineLab 井下影像增强与安全帽复核

## GitHub 归档版 · 2026-12-19

井下低照度增强、域适配、小波重训与安全帽检测。基于原项目 6218780，新增 36 次增强训练与三套 YOLOv8n 检测器。保留原始数据划分、训练轨迹、最终权重和中间检查点。模型仅供研究与人工复核，未达到生产安全告警要求。

[增补论文](docs/paper-v2.pdf) · [增补设计报告](docs/design-v2.pdf) · [实验摘要](docs/supplement.pdf) · [实验与复算指南](research/exposure_v1/README.md) · [全部权重索引](weights.csv)

### 获取代码和模型

在包含 NVIDIA 驱动的 Linux 环境使用 Git 克隆，子模块固定到 RetinexMamba 的 2ba2ba54214f0762db091601c06a1de74eae98ff。项目训练权重直接纳入 Git，无需 LFS。下载 GitHub 的源码压缩包时不会自动包含子模块内容。

```bash
git clone --recurse-submodules https://github.com/HUMORKA/MineLab.git
cd MineLab
sha256sum -c weights.sha256
python scripts/link_upstream.py
```

| 文件或目录 | 用途 |
|---|---|
| [logs](logs) 与 [results](results) | 首轮与扩展训练日志、逐步 CSV、评估与检查点 |
| [results/expanded](results/expanded) | 三种子和从零训练的对照，interrupted_301 为中断存档 |
| [results/helmet2](results/helmet2) | 原检测器的 best、last、TensorBoard 事件和参数 |
| [research/exposure_v1](research/exposure_v1) | R1–R7 增量权重、训练代码、日志、验证、阈值和复算表 |
| [research/exposure_v1/det](research/exposure_v1/det) | fit_raw、fit_official、fit_mix 内的 weights 与日志 |
| [research/lit_20261219](research/lit_20261219) | 参考文献、误差分解与分组诊断 |

[权重校验清单](weights.sha256) 包括 200 个项目权重和 2 个外部对照模型。另有 3 个官方预训练权重由上游子模块提供。增量权重须配合对应主干和各阶段代码加载。日志含原服务器的路径和训练时的目录名称，异机复现请调整绝对路径。TensorBoard 事件文件已去掉机器名，事件内容不变。

原始数据集、原视频、逐帧预测图目录、离线安装包及下载缓存未纳入仓库。文稿中保留项目原有的示例图。复现实验需按下文说明备齐数据并遵守上游代码、模型和数据集的许可。下文列出的服务器历史目录不一定存在于本次克隆中。完整安装说明以 configs/environment.lock 和 configs/installed.txt 为准。


项目运行在服务器 /root/duty/MineLab。它包含官方检查点复核、受控微调、真实场景适配、补充训练、独立评测和一个只监听回环地址的 Vue 3 工作台。所有数字以对应的逐图或逐轮记录为准。

## 快速查看

- 在 VS Code 的端口面板转发远端 7868，访问 [工作台](http://127.0.0.1:7868/)。[论文](http://127.0.0.1:7868/reports/paper.pdf) 和 [课程设计报告](http://127.0.0.1:7868/reports/design.pdf) 使用同一个端口。
- [论文源文](docs/paper.txt) 和 [设计报告源文](docs/design.txt) 使用 UTF-8。docs 中的 PDF 为 Typst 版，docs/latex 中的 PDF 由 XeLaTeX 编译。两种版本使用相同的表格和图片。
- 先看原图与增强图的局部差异，再决定是否启用检测和无参考评分。网页预览保持纵横比并缩小到 960×640 以内。网页报告增强前向耗时，整帧速度单独见 docs/speed.csv。
- 当前模型没有实证支持将增强串接为强制安全检测前处理。保留原始视频与原始检测结果，人工复核类别变化。演示系统未接入生产控制设备。

## 环境与入口

```bash
cd /root/duty/MineLab
source /usr/local/miniconda3/etc/profile.d/conda.sh
conda activate mine_mamba
python -m pip check
python scripts/link_upstream.py
python core.py
curl -fs http://127.0.0.1:7868/capabilities
```

如果云主机重启且服务已经退出，可以用以下命令在工程目录启动一个实例。请勿重复启动占用相同端口的服务。

```bash
nohup python -m uvicorn web:app --host 127.0.0.1 --port 7868 >> logs/server.log 2>&1 </dev/null &
echo $! > logs/server.pid
```

scripts/service.sh 用于重新加载服务，重启前核对 PID、进程命令与工作目录。MINELAB_RTSP 可通过服务器进程环境指定一个可信采集源，未配置时不显示抽帧入口。不应把带凭据的地址写进脚本、论文或仓库。网页每秒至多触发一次取帧。MP4 输入按视频时间轴每秒取样，取样间隔和推理吞吐量是两个不同的量。

命令行可保留源分辨率。输出路径须为新 PNG 文件，避免覆盖已有结果。运行 1080p 前确认 GPU 空闲，模型本身的峰值已分配显存约 18 GB。

    python infer.py data/real/Test/Input/00690.png results/example.png --model Full

## 数据与依赖

上游仓库为 [RetinexMamba](https://github.com/YhuoyuH/RetinexMamba)，提交 2ba2ba54214f0762db091601c06a1de74eae98ff。框架源码与权重单独保留，工程通过 core.py 导入所需模块。上游 basicsr/models/archs/MineRetinexMamba_arch.py 链接到根目录的同名文件。app 链接到本工程前端。新增代码、脚本、配置、文稿、图表与摘要在项目 Git 中管理。

Python 3.10.16、torch 2.1.2+cu118、torchvision 0.16.2+cu118、causal-conv1d 1.2.0.post2、mamba-ssm 1.2.0.post1、pyiqa 0.1.13 和 ultralytics 8.3.40 共享单一环境。configs/environment.lock 为实际安装版本。configs/base.txt、full.txt、constraints.txt、installed.txt 是构建期间的中间记录，以最终清单为准。二进制扩展使用 wheels 中适配 cp310、cu118、torch2.1、ABI FALSE 的版本。排版工具解包在 sources/tex 内，浏览器运行库位于 sources/ui-deps。

| 目录 | 来源与用途 |
|---|---|
| data/paired | CHXD-Liquidity/lol-v2 中的 LOL-v1、LOL-v2 发布包。scripts/ranges.py 按发布摘要验证 sources/verified-LOL-v1.zip 和 verified-LOL-v2.zip。scripts/paired_tree.py 生成上游兼容目录。仅使用 verified 文件 |
| data/real | okhater/lolv2-real 的训练前 80 对及全部测试 100 对。已和完整包对应内容逐文件比对 |
| data/MineHazeData | [CUMT-AIPR-Lab](https://github.com/CUMT-AIPR-Lab/CUMT-AIPR-Lab) 的五个场景。S01–03 适配，S04–05 留出 |
| data/DsLMF、data/sim | [DsLMF+](https://doi.org/10.6084/m9.figshare.22654945) 的 4,800 张 CRC 校验图。calibrate.py 生成 200 对训练和 100 对测试数据。连续帧有相关性，灰度范围 124–167，未作为真实暗光集 |
| data/Helmet、data/detection2 | SEMHAQ/CUMT-Helmet-Dataset 可恢复子集及按组去重的 1,797/632/668 张训练、验证、测试拆分。检测任务使用 mixed.py，早期 helmet.py 和 data/detection 不参与最终结论 |
| data/incoming、results/audit | 用户提供的原始归档与服务器审计记录。scripts/audit.py 只解释媒体和记录条目，scripts/origin.py 核对检测子集与归档来源。BelT 为独立皮带异物数据 |
| data/CMUID | 原包 HR 600 张，按文件 SHA-256 去重后 599 张。排除 X2、X4、X8，没有参与训练、选模和融合拟合。目录名含 Train 表示原超分辨率任务的用途 |
| sources/methods | Zero-DCE Epoch99 及 SCI medium 的官方推理权重，见 compare.py。来源为 Li-Chongyi/Zero-DCE 和 vis-opt-group/SCI |

模型、原始数据和测试样本服从各自许可，未向外部仓库发布。docs/source.zip 提供工程代码、说明、文稿和统计表，不含原始数据与模型权重。复算需保留服务器上的数据、模型、上游代码和环境。evidence 收录逐图数值表与检测结果，源码包不含运行模型所需的全部资源。

## 实验运行顺序

下列命令用于在已备齐依赖和数据的工作副本中复算。训练和汇总会写同名输出，现有结果直接查看即可。切勿把训练中生成的半写入权重加载进演示服务。高分辨率速度测试应在单独的空闲 GPU 上运行。

```bash
python scripts/paired_tree.py
python official_protocol.py
python train.py
python adapt.py
python calibrate.py
python benchmark.py real v1 mine
python extra.py sim syn real v1 mine
python quality.py real v1 mine sim syn
python references.py
python mixed.py train
python detect_test.py
python ablate_detect.py
python speed.py
python flops.py
python expanded.py train
python expanded.py test
python ablate_detect.py --expanded
python scripts/audit.py
python scripts/origin.py
python external.py cmuid
python external.py dshold
python new_helmet.py prep infer
```

train.py 依 configs/train.yml 训练 Control、A、B。adapt.py 以 B 为教师生成 Full。calibrate.py 使用冻结网络拟合 Blend。扩展实验依 configs/expanded.yml 训练种子 42、43、44 及随机初始化短程对照。resume_expansion.py 跳过训练记录完整的组，备份不完整的记录后从对应种子起点重算。扩展模型采用监督阶段 B 的结构，未再做无参考适配。external.py 保存每批明细，断点复用只适用于同一清单、相同代码与权重。若输入变化，应使用新的结果目录。

## 服务测试与排版

```bash
python scripts/test_api.py
bash scripts/fronttest.sh
python tables.py
python compare.py
python supplement.py
python paired_stats.py
python scene_stats.py
python region.py
python diagrams.py
python assemble.py
python publish.py
bash scripts/latex.sh
python scripts/verify.py --core --hash
```

前两项需要服务在线。Playwright 在服务器使用无头 Chromium。docs/api.csv 记录四个客户端提交六次请求的实际耗时，含检测及无参考评分的请求单独标明。未提供现场摄像头，真实 RTSP 链路未实测。源文件一旦修改，需重新运行汇总和排版。论文正文按 paper1.txt 至 paper3.txt、appendix.txt 与补充章节组装，assemble.py 同步引用勘误。若额外编译 LaTeX，在 docs 下使用 XeLaTeX 和 xeCJK，缺少 sources/CJK.otf 时使用 Fandol。

## 证据链与复核限制

- results 下有逐步损失、验证曲线、逐图比较表、检测 JSON、速度和接口记录。results/expanded/manifest.csv 固定扩大训练的拆分，results/split.txt 记录首轮内部拆分。
- 日志包括 logs/train.log、adapt.log、cal2.log、expanded.log、resume.log、float.log、mixed2.log、dtest.log、ablate_detect.log、detect_expanded.log、field.log、api-final.log 和 media.log。首次种子 44 因服务器重启在 300 步中断，原记录保存在 results/expanded/interrupted_301。恢复后只重算中断组和未启动的随机初始化组。
- 完整训练需考虑数据顺序、软硬件版本与 GPU 数值差异。随机种子不能单独保证逐位复现。配对重采样区间仅对应当前样本，重复的工作场景可能让区间偏窄。
- 官方权重复核与原论文误差见 docs/reproduction.csv。首轮有参考结果为 docs/real.csv、v1.csv、syn.csv、sim.csv。扩大训练的比较为 docs/expanded.csv、paired_ext.csv。主检测表为 docs/det.csv，对照消融见 docs/ablation.csv。论文和设计报告中的负面结果保留在表格与结论中。


## 用户原包核验与补充评估

HelmeT 的 6,421 张图和同名 XML 按 SHA-256 与标准化换行核对。首轮划分中的 3,097 张图全部命中。额外的 2,797 个文件名位于 MHDD 组。new_helmet.py 只评估与首轮一致的测试编号段，剔除重复文件和没有有效目标的图，固定使用 results/helmet2/weights/best.pt。新增 542 张的结果见 docs/new_detection.csv，原 668 张上的扩展训练结果见 results/expanded_detection.json。

CMUID 仅以原分辨率目录下的图像为源，清单在 data/CMUID/manifest.csv。按固定尺寸评估的九种输出见 results/cmuid/scores.csv。未额外暗化的 DsLMF+ 对照放在 results/dshold。下载后续 DsLMF+ 数据块时网络中断，已下载的额外分块未混入统计。BelT 含 4,800 张图，其中 235 个文件与先前条目重复。原训练与测试之间有一组相同摘要，不能把这组样本作为独立证据。

在工作区干净且已完成实验的服务器上，运行 python scripts/package.py --catalogue 刷新校验清单。确认发布版本已经纳入 Git 后，运行 python scripts/package.py 生成 docs/source.zip，最后运行 python scripts/verify.py --hash 检查归档、指标、两套 PDF、接口返回内容与源码包。脚本不执行 git push。
