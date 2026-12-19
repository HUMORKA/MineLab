#let sea=rgb("#00756e")
#set page(paper:"a4", margin:(x:20mm,top:22mm,bottom:20mm),
header: [#text(size:8pt,fill:sea)[MINE LAB  /  RESEARCH PAPER] #h(1fr) #text(size:8pt)[RETINEXMAMBA   +   GPU 3090] #line(length:100%,stroke:0.55pt+sea)],
footer: [#text(fill:rgb("#587384"),size:8pt)[UNDERGROUND IMAGING     /     2026] #h(1fr) #context counter(page).display("01")])
#set text(font:("Noto Sans CJK SC","Libertinus Serif"),size:10.2pt,lang:"zh",fill:rgb("#193349"))
#set par(leading:0.63em,justify:true,spacing:0.82em)
#show heading.where(level:1): it=>block(below:13pt)[#text(size:19pt,weight:700)[#it.body]]
#show heading.where(level:2): it=>block(above:10pt,below:5pt)[#text(size:12pt,weight:700,fill:sea)[#it.body]]


= 矿井低照度图像增强的收益与代价

#block(width:100%,inset:9pt,fill:rgb("#ebf5f3"),radius:3pt)[#text(size:9pt)[基于 RetinexMamba 的色彩与光照解耦、小波去噪和跨场景适配实验　｜　研究论文初稿]]

== 摘要

低照度图像的亮度恢复、明暗关系保持与安全帽识别可能要求不同的处理方式。本文以同一套 LOL-v2-Real 预训练权重为起点，比较仅更新输出层、加入曝光门控、增加小波状态空间残差以及利用独立井下场景适配四个阶段，并训练按图像混合原图和两种增强结果的校准器。实验保留真实井下图像作为无参考样本，另从 DsLMF+ 取样合成配对退化，以区分受控条件的复原能力与实际场景的表现。

两阶段模型在模拟矿井测试集上比原模型提高 1.8154 dB，在真实 LOL-v2 测试集上降低 1.9605 dB。固定检测器对原图、两阶段增强、校准融合的 mAP\@0.5 分别为 0.8112、0.7676、0.8009。从模拟退化中得到的收益没有稳定迁移到真实图像和检测任务。扩大训练覆盖后，三个种子的真实集平均 PSNR 为 21.74 dB，仍低于原模型的 22.45 dB，LPIPS 则从 0.1740 降至 0.1697。在 599 张独立矿井图上，原模型的 NIQE 最低，扩展模型的 BRISQUE 最低。另在 542 张新增图上，原图仍取得最高 AP50。实际复核应保留原始帧。

#block(width:100%,inset:9pt,fill:rgb("#ebf5f3"),radius:3pt)[#text(size:9pt)[关键词　低照度增强　选择性状态空间模型　曝光门控　Haar 小波　跨场景评估]]

== Abstract

A brighter image can change the cues used by a hard-hat detector. We evaluate exposure gating and wavelet-domain filtering under a fixed RetinexMamba initialization. Two-stage adaptation improved reconstruction on simulated mine images by 1.82 dB, but reduced PSNR on LOL-v2-Real by 1.96 dB. Training with broader scene coverage reduced the average LPIPS distance from 0.1740 to 0.1697 across three seeds. The frozen detector achieved its highest AP50 on raw frames in the initial test. These findings support retaining the original frame for inspection.

== 1　研究问题

井下监控的可见性受光源分布、煤尘散射及传感器噪声共同影响。针对暗区的统一增益会同时放大噪声，也可能使灯具边缘饱和。本文分别检验三个问题。第一，增加门控与小波残差能否超过相同预算的输出层微调。第二，模拟矿井与真实低照度基准的变化方向是否一致。第三，增强能否提高固定安全帽检测器的识别性能。

== 2　相关工作与实验定位

Retinex 分解以照明和反射解释图像，LOL 提供了配对低照度学习的基准 [1,2]。Retinexformer 用照明信息引导特征交互 [3]，RetinexMamba 在图像复原中引入选择性状态空间建模 [4,5]。HVI 工作强调暗部颜色表示的稳定性 [6]。本文使用自定义正交色度投影与强度门控，未直接复刻标准 HVI 变换。

已有预训练权重方便评估小规模适配，但不足以证明从头训练的可复现性。因此主要估计量是固定权重起点下的逐图差值。图像质量、检测效用和吞吐量分开报告。附录 A、B 给出统一输入比较及复现结果，附录 C 检验扩大训练覆盖的效果，附录 D 至 F 分别检验矿井原图、新增检测样本及亮度充足场景。

#pagebreak()

= 3　模型与损失

#align(center)[#image("network.svg",width:98%)]

图示　主干特征先经瓶颈，频域残差重新注入解码器的输入。图中上下两条附加路径分别表示色彩与曝光处理、频域处理。

== 3.1　强度和正交色度

将输入 RGB 归一化到单位区间，强度 I 取三通道最大值。色度平面由相互正交且垂直于灰轴的两个单位向量张成。用可学习的指数 p 对色度归一化，偏置 0.02 限制极暗区分母。

$ I=max(R,G,B), quad p=sigma(theta), quad U=(R-G)/(sqrt(2)(I+0.02)^p), quad V=(R+G-2B)/(sqrt(6)(I+0.02)^p)  $

用局部均值残差的绝对值 D 近似强度变化。以 I、U、V、原网络输出亮度和 D 为输入，预测经双曲正切限幅的强度残差 a 及两个色度系数，后者映射回 RGB 得到 C。对于原网络预测 Y 和输入 X，增强输出为

$ M=sigma(W [I,D]+10(I-0.7)), quad Z=Y+(1-M)(0.4a Y+0.1C)-M max(Y-X,0)  $

当 M 接近 1 时，正向增益趋于零。该约束无法恢复输入中已经被截断的颜色，也可能压低本应提亮的白色物体。

== 3.2　瓶颈处的频域残差

在原网络编码器瓶颈输出 F 上执行正交 Haar 变换。低频 L 从 160 通道投影到 24 通道，经过状态维数为 8 的 SS2D 后投回。高频 H 拼接三个细节子带。通道门控由绝对高频全局均值给出，空间门控来自光照特征和高频能量。两者相加并经 sigmoid 得到噪声权重 Q。

$ F'=F+s dot "IWT"(P_2 "SS2D"(P_1 L),-Q H)  $

残差尺度 s 初值 0.02。Haar 正逆变换在随机张量上的最大重建误差为 1.79×10⁻⁷。该检查只验证数值实现。

== 3.3　分阶段训练

监督阶段令 e 为输出与参考图之差，优化 Charbonnier 均值与正交归一化实数二维 FFT 后的复数残差幅值均值之和，频域权重 0.05。此实现没有加入额外感知损失，LPIPS 只用于评估。第二阶段冻结原网络主体，训练输出映射和附加分支，具体约束见下一页。

#pagebreak()

= 4　数据、训练与评测协议

== 4.1　数据独立性

LOL-v2-Real 从公开镜像的 Train 目录按文件名选前 80 对，用种子 42 洗牌，64 对参与微调，16 对用于每 50 步的内部选模。官方预训练过程可能覆盖这些内部样本。100 对 Test 图像单独评估。LOL-v1 的 15 对和 LOL-v2-Synthetic 的 100 对用于迁移分析，专用权重另列。

真实场景采用 CUMT-AIPR-Lab 公开的 MineHazeData [8]。S01 至 S03 共 168 张用于域适配，S04 和 S05 共 132 张用于测试，适配与留出图像间未检出相同 SHA-256。两个留出场景统一缩放到 480×320。该数据反映矿井尘雾环境，不能替代 CUMT-CMUID，也没有逐像素真值。

DsLMF+ [9] 归档包第一数据块经 CRC 校验得到 4,800 张连续图像，平均灰度范围约 124–167。前 3,000 张每隔 15 张取一张作模拟训练源，末 800 张每隔 8 张取一张作测试源。中间空出 1,000 张。无相同文件跨组，仍可能存在相似连续帧。取样受压缩块顺序影响，并非矿区总体随机样本。

== 4.2　矿井模拟退化

将参考图 J 调整到 240×160。用三阶插值放大随机深度场，透射率 t 由负指数衰减给出。在暗化和散射之后叠加一盏高斯灯斑，再施加计数噪声与独立读出噪声。

$ Z=alpha(J^gamma t+A(1-t))+G, quad X="clip"("Poisson"(q Z)/q+epsilon,0,1)  $

照度系数均匀取 0.15 至 0.45，伽马值取 1.5 至 3，散射系数取 0.1 至 0.65，环境光取 0.2 至 0.55，计数尺度取 100 至 500，高斯噪声标准差取 0.002 至 0.015。灯斑峰值取 0.1 至 0.95，归一化宽度取 0.02 至 0.12。这里 J 是已拍摄图像，不是无噪辐射真值。

== 4.3　训练细节

统一使用 AdamW、批量 4 和 128×128 随机裁块。每批三对为原始配对，一对从同批参考图在线生成。监督阶段运行 300 步，学习率从 0.0002 余弦降到 0.00001。根据内部验证 PSNR 选择权重。域适配阶段以 0.00002 更新 150 步，原始监督阶段模型作为冻结教师。

无参考适配以亮度增量总变差、32 像素分块曝光误差、均值色差、加噪翻转教师一致性、原图教师锚定五项构成，权重依次为 0.1、1、0.25、0.5、0.5，曝光目标 0.46。教师锚定限制漂移，不能保证保留所有局部细节。

#pagebreak()

= 5　有参考评测与消融

== 5.1　真实低照度测试集

表 1　LOL-v2-Real，100 对。PSNR 单位为 dB，PSNR 和 SSIM 越高越好，LPIPS 越低越好。表内按显示精度标注最优和次优。所有输出先裁剪到单位区间并量化为 8 位 RGB，整图同尺寸比较，不裁边，不做目标亮度匹配。

#block(width:100%)[#set align(center)
#set text(size:8.7pt)
#table(columns: 4,align: center,inset: (x:7pt,y:4pt),stroke:none,fill: (_,y)=>if y==0 {rgb("#d9eceb")} else if calc.odd(y){rgb("#f2f6f8")},[*Method*],[*psnr*],[*ssim*],[*lpips*],[Raw],[9.7182],[0.1989],[0.5194],[Gamma],[15.7910],[0.6139],[0.3017],[Official],[#text(fill: sea, weight: 700)[22.4520]],[#text(fill: sea, weight: 700)[0.8445]],[#text(fill: sea, weight: 700)[0.1740]],[Control],[#underline[20.6460]],[0.8207],[0.1819],[A],[20.6119],[#underline[0.8209]],[#underline[0.1818]],[B],[20.6110],[#underline[0.8209]],[#underline[0.1818]],[Full],[20.4914],[0.8173],[0.1825],[Blend],[20.4914],[0.8173],[0.1825])]


Raw 为原图，Gamma 为平方根提亮。Official 固定使用真实集官方权重，Control 只更新输出映射，A 增加曝光门控，B 继续增加小波残差，Full 表示两阶段训练，Blend 表示另行拟合的亮度校准。SSIM 按通道使用标准差 1.5 的高斯窗，LPIPS 采用 pyiqa 的 AlexNet 感知距离 [7]。

== 5.2　控制变量与误差诊断

#align(center)[#image("curve.svg",width:100%)]

图 1　左图为 20 步移动平均训练损失，右图为每 50 步的内部验证 PSNR。三条轨迹大部分重合。三组最佳验证值分别为 25.8139、25.8171、25.8172 dB，差异远小于内部验证与外部测试间的落差。

从 Control 到 A、B，测试 PSNR 没有随模块累加提升。Full 相比 Official 的平均输出亮度从 0.404 上升至 0.451，感知距离同时变差。这个现象与过度提亮的解释一致，但不足以单独定位原因。选取前 80 对带来的场景偏倚及仅更新部分参数也可能影响泛化。

#align(center)[#image("real.png",width:94%)]

图 2　每组从左到右均为原图、Official、Full、Blend。使用文件名排序首图和相同红框区域，底行展示局部放大。样例用于解释误差形态，统计结果以全体图像为准。

#pagebreak()

= 6　迁移与模拟矿井恢复

== 6.1　同一权重起点的跨域比较

表 2　LOL-v1，15 对。下表中的 Official 仍使用真实 LOL-v2 权重，以便与微调组使用同一起点。

#block(width:100%)[#set align(center)
#set text(size:8.7pt)
#table(columns: 4,align: center,inset: (x:7pt,y:4pt),stroke:none,fill: (_,y)=>if y==0 {rgb("#d9eceb")} else if calc.odd(y){rgb("#f2f6f8")},[*Method*],[*psnr*],[*ssim*],[*lpips*],[Raw],[7.7733],[0.1952],[0.5596],[Gamma],[12.3288],[0.5626],[0.3424],[Official],[21.8309],[#text(fill: sea, weight: 700)[0.8269]],[0.1615],[Control],[#underline[22.3667]],[0.8090],[#underline[0.1614]],[A],[22.3644],[#underline[0.8093]],[#text(fill: sea, weight: 700)[0.1611]],[B],[22.3652],[#underline[0.8093]],[#text(fill: sea, weight: 700)[0.1611]],[Full],[#text(fill: sea, weight: 700)[22.3673]],[0.8064],[0.1616],[Blend],[#text(fill: sea, weight: 700)[22.3673]],[0.8064],[0.1616])]


表 3　LOL-v2-Synthetic，100 对。Full 的 PSNR 优于相同起点基线，简单伽马提亮的感知距离更低。按单一指标排序会改变结论。

#block(width:100%)[#set align(center)
#set text(size:8.7pt)
#table(columns: 4,align: center,inset: (x:7pt,y:4pt),stroke:none,fill: (_,y)=>if y==0 {rgb("#d9eceb")} else if calc.odd(y){rgb("#f2f6f8")},[*Method*],[*psnr*],[*ssim*],[*lpips*],[Raw],[11.2209],[0.4526],[0.3792],[Gamma],[#text(fill: sea, weight: 700)[16.6549]],[#text(fill: sea, weight: 700)[0.7880]],[#text(fill: sea, weight: 700)[0.1945]],[Official],[15.5718],[0.7091],[0.2758],[Full],[#underline[16.5308]],[0.7379],[0.2604],[Blend],[16.5162],[#underline[0.7436]],[#underline[0.2435]])]


表 4　DsLMF+ 模拟退化，100 对。Full 的 PSNR 增益为 1.8154 dB，LPIPS 从 0.3560 降到 0.3425。模拟器与监督训练时使用同一类算子，结果反映对已知退化族的适配。

#block(width:100%)[#set align(center)
#set text(size:8.7pt)
#table(columns: 4,align: center,inset: (x:7pt,y:4pt),stroke:none,fill: (_,y)=>if y==0 {rgb("#d9eceb")} else if calc.odd(y){rgb("#f2f6f8")},[*Method*],[*psnr*],[*ssim*],[*lpips*],[Raw],[6.0341],[0.2147],[0.5962],[Gamma],[10.3513],[0.4984],[0.4244],[Official],[#underline[12.1940]],[#underline[0.6091]],[#underline[0.3560]],[Full],[#text(fill: sea, weight: 700)[14.0094]],[#text(fill: sea, weight: 700)[0.6212]],[#text(fill: sea, weight: 700)[0.3425]],[Blend],[#text(fill: sea, weight: 700)[14.0094]],[#text(fill: sea, weight: 700)[0.6212]],[#text(fill: sea, weight: 700)[0.3425]])]


#align(center)[#image("sim.png",width:96%)]

图 3　按同一顺序展示模拟退化图与三种恢复结果。暗部整体变亮并不意味着灯斑区域的原始纹理已经恢复。对裁剪后丢失的细节，不宜将恢复外观解释为新的现场证据。

== 6.2　校准模型

观察首轮过度提亮后进行探索性修正。由输入均值、对数均值、标准差、最大通道均值，以及两种输出的均值和标准差构成 8 维向量。经 16 单元隐层和 softmax 得到三个非负混合系数，对原图、Official 与 Full 作凸组合。

使用 64 对真实训练图和 200 对模拟图，并将 200 张未退化源图作为恒等样本。固定增强器，仅优化混合系数网络 601 次，目标是逐图对数均方误差均值。校准属于看过首轮结果后的探索实验，需在新矿区再次检验。

#pagebreak()

= 7　无参考质量与安全帽识别

== 7.1　真实矿井留出场景

表 5　MineHazeData 的 S04、S05。NIQE 和 BRISQUE 按自然场景统计计算，值越低越好。LOE 在 32×24 最大通道亮度图上逐对比较像素相对次序，报告每个像素的平均逆序计数。clip 为最大通道不低于 254 的像素比例，用于独立观察高亮裁切。

#block(width:100%)[#set align(center)
#set text(size:8.7pt)
#table(columns: 5,align: center,inset: (x:7pt,y:4pt),stroke:none,fill: (_,y)=>if y==0 {rgb("#d9eceb")} else if calc.odd(y){rgb("#f2f6f8")},[*Method*],[*niqe*],[*brisque*],[*loe*],[*clip*],[Raw],[6.1028],[31.5788],[#text(fill: sea, weight: 700)[0.0000]],[0.0081],[Gamma],[6.0552],[30.2119],[#underline[8.9976]],[0.0111],[Official],[#text(fill: sea, weight: 700)[3.7830]],[#text(fill: sea, weight: 700)[14.8572]],[37.7854],[0.0027],[Control],[6.9637],[63.9880],[88.2659],[0.0002],[A],[6.7941],[61.3561],[88.0356],[0.0000],[B],[6.7623],[61.1782],[87.8872],[0.0000],[Full],[#underline[5.4785]],[#underline[24.4359]],[93.3682],[0.0000],[Blend],[5.9364],[27.2768],[16.4150],[0.0042])]


Full 相对原图降低了 NIQE 和 BRISQUE，但均逊于 Official。Full 的 LOE 为 93.37，校准后降为 16.42，亮度顺序更接近输入。原图与自身比较的 LOE 恒为零，任意偏暗的恒等映射也能取得这一数值，因此不能仅靠 LOE 选模。

#align(center)[#image("mine.png",width:93%)]

图 4　真实矿井图像及其局部。两种无参考指标来自自然图像统计先验，对煤壁纹理、烟尘及单色场景可能存在偏差。

== 7.2　固定检测器检验

表 6　同一 YOLOv8n 在 668 张混合场景测试图上评估。AP50 与 AP50-95 为两类均值，后两列分别为未佩戴和佩戴类别在 0.50 至 0.95 阈值下的平均精度。Recall 为验证工具返回的平均召回率。

#block(width:100%)[#set align(center)
#set text(size:8.7pt)
#table(columns: 6,align: center,inset: (x:7pt,y:4pt),stroke:none,fill: (_,y)=>if y==0 {rgb("#d9eceb")} else if calc.odd(y){rgb("#f2f6f8")},[*Method*],[*AP50*],[*AP50-95*],[*Recall*],[*No helmet*],[*Helmet*],[Raw],[#text(fill: sea, weight: 700)[0.8112]],[#text(fill: sea, weight: 700)[0.5156]],[#text(fill: sea, weight: 700)[0.7212]],[#text(fill: sea, weight: 700)[0.4705]],[#text(fill: sea, weight: 700)[0.5607]],[Official],[0.7883],[0.4942],[0.6893],[0.4485],[0.5400],[Full],[0.7676],[0.4801],[0.6770],[0.4355],[0.5246],[Blend],[#underline[0.8009]],[#underline[0.5080]],[#underline[0.7211]],[#underline[0.4618]],[#underline[0.5541]])]


采用 CUMT-HelmeT 公开整理版的可校验子集 [10]。去除无对应标注、无明确类别框或重复的样本，日期组按拍摄日划分，MHDD 组按连续百号块划分。训练、验证和测试各 1,797、632 和 668 张。检测器使用原图训练 8 轮，长边 480，批量 12，按验证集选择权重。所有测试分支使用相同缩放、PNG 编码与检测参数。

Full 的平均召回率从 0.7212 降至 0.6770，融合后为 0.7211，仍无明确提升。增强可能改变检测器所依赖的颜色和边缘。不能据此认定去噪能降低漏检，也不能将混合场景的结果当作井下现场安全验证。

#pagebreak()

= 8　不确定性与运行开销

== 8.1　差值分析

表 7　以图像为单位计算 Full 减 Official 的 PSNR 差，再有放回抽取等量图像 10,000 次。P2.5 与 P97.5 为重采样均值的分位数，Wins 为差值大于零的图像数量。

#block(width:100%)[#set align(center)
#set text(size:8.7pt)
#table(columns: 6,align: center,inset: (x:7pt,y:4pt),stroke:none,fill: (_,y)=>if y==0 {rgb("#d9eceb")} else if calc.odd(y){rgb("#f2f6f8")},[*Data*],[*N*],[*Delta*],[*P2.5*],[*P97.5*],[*Wins*],[real],[100],[-1.9605],[-2.4911],[-1.4111],[20],[sim],[100],[1.8154],[1.7311],[1.9004],[100],[syn],[100],[0.9589],[0.5666],[1.3225],[79],[v1],[15],[0.5364],[-1.2739],[2.4169],[8])]


真实集 real 的差值区间全为负，模拟矿井 sim 为正。标准合成集 syn 的提升也建立在真实集预训练模型迁移的前提下。v1 只有 15 对，区间跨零。相邻帧、同场景及相同退化程序会引入相关性，逐图重采样低估场景层面的不确定性。区间仅描述当前样本，未涵盖随机训练种子差异。

== 8.2　专用权重与真值校正

表 8　使用与各数据集一一对应的官方权重。前两列直接评价，后两列把输出按目标灰度均值比例缩放后重新评估。后者为量化图像上的诊断值，推理时无法取得参考亮度。

#block(width:100%)[#set align(center)
#set text(size:8.7pt)
#table(columns: 5,align: center,inset: (x:7pt,y:4pt),stroke:none,fill: (_,y)=>if y==0 {rgb("#d9eceb")} else if calc.odd(y){rgb("#f2f6f8")},[*Data*],[*PSNR*],[*SSIM*],[*GT PSNR*],[*GT SSIM*],[real],[22.4520],[0.8445],[27.7704],[0.8650],[v1],[24.0232],[0.8267],[26.3563],[0.8398],[syn],[25.8836],[0.9346],[29.4425],[0.9435])]


在合成 LOL-v2 上，专用权重达到 25.88 dB，远高于从真实集迁移的 Full。更换权重域或使用真值校正会显著改变排名。按原作者脚本复核的浮点结果见附录 B。短程随机初始化对照和上游完整训练日程的预算不同。

== 8.3　实时性与复杂度

表 9　RTX 3090，FP32，批量 1，预热 3 次后每个分辨率同步测量 10 次。ms 为中位数，FPS 为平均耗时的倒数，GB 为 PyTorch 峰值已分配显存。未计入传输、解码和检测。

#block(width:100%)[#set align(center)
#set text(size:8.7pt)
#table(columns: 6,align: center,inset: (x:7pt,y:4pt),stroke:none,fill: (_,y)=>if y==0 {rgb("#d9eceb")} else if calc.odd(y){rgb("#f2f6f8")},[*Model*],[*Height*],[*M params*],[*ms*],[*FPS*],[*GB*],[Official],[720],[4.5890],[932.7183],[1.0712],[7.9943],[Official],[1080],[4.5890],[2182.3083],[0.4581],[17.9466],[Full],[720],[4.6039],[941.6895],[1.0618],[8.0055],[Full],[1080],[4.6039],[2202.8553],[0.4539],[17.9683])]


以 256×256 输入计算，THOP 可识别层的乘加量分别约为 45.93 和 46.02 GMAC，未覆盖自定义选择性扫描，不能作为模型完整 FLOPs。小波分支参数增加约 1.49 万。1080p 的推理速度不足 0.5 FPS，当前实现适合抽帧复核，不满足实时联动要求。

#pagebreak()

= 9　结论与复现边界

当前实验不支持把增强作为检测前的强制步骤。以单一真实集检查点为起点，短程适配有助于合成退化下的重建，却使真实配对集质量下降。在安全帽任务上，原始画面对应的固定检测器表现最好。校准融合降低了部分负面影响，不能替代原始画面的独立判断。三个种子的扩展实验缩小了与基线的真实集 PSNR 差距，LPIPS 平均降低 0.0042。在 599 张矿井原图与 542 张新增检测图上的复核也表明，画质指标与检测效果应分开判断。

== 9.1　局限与可检验的后续问题

首轮训练子集偏小且只使用一个随机种子。应重新按照明强度、设备和帧间相似性分层，扩大训练集，预先固定停止规则后在新矿区验证。曝光门控与小波残差是串行消融，仍缺少仅加入小波分支的独立组。真实场景无干净参考，退化模拟不能验证信号级去噪能力。

当前模拟集只从一个归档块抽取，且源图灰度并不极低。真实严重欠曝、彩色警示灯和运动模糊需要单独标注。现有模型以单帧推理为主，无法保证连续帧亮度稳定。现场使用前需独立开展误报、漏报、时序一致性及人工复核试验。

== 9.2　资料与复现入口

实验环境为 Python 3.10.16、PyTorch 2.1.2、CUDA 11.8、Mamba 1.2.0.post1，种子 42。原作者仓库提交为 2ba2ba54（短版本号）。模型、逐图表、图示与复算脚本由项目说明文件索引。真实图像与模型参数遵循各自来源的使用条件。

== 参考文献与数据来源

[1] Wei C, Wang W, Yang W, Liu J. Deep Retinex Decomposition for Low-Light Enhancement. BMVC, 2018.

[2] Yang W et al. Sparse Gradient Regularized Deep Retinex Network for Robust Low-Light Image Enhancement. IEEE TIP 30, 2072–2086, 2021.

[3] Cai Y et al. Retinexformer: One-stage Retinex-based Transformer for Low-light Image Enhancement. ICCV, 2023.

[4] Gu A, Dao T. Mamba: Linear-Time Sequence Modeling with Selective State Spaces. COLM, 2024.

[5] Bai J, Yin Y, He Q, Li Y, Zhang X. RetinexMamba: Retinex-based Mamba for Low-light Image Enhancement. arXiv 2405.03349v2, 2024. github.com/YhuoyuH/RetinexMamba.

[6] Yan Q et al. HVI: A New Color Space for Low-light Image Enhancement. CVPR, 2025.

[7] Zhang R et al. The Unreasonable Effectiveness of Deep Features as a Perceptual Metric. CVPR, 2018.

[8] CUMT-AIPR-Lab. MineHazeData 与矿井数据索引。github.com/CUMT-AIPR-Lab/CUMT-AIPR-Lab.

[9] DsLMF+. Figshare, DOI 10.6084/m9.figshare.22654945. 数据包文件编号 40215118。

[10] SEMHAQ/CUMT-Helmet-Dataset. GitHub 公开整理版。检测框使用 XML 中的 helmet 和 no-helmet 类别。

[11] Guo C et al. Zero-Reference Deep Curve Estimation for Low-Light Image Enhancement. CVPR, 2020. github.com/Li-Chongyi/Zero-DCE.

[12] Ma L, Ma T, Liu R, Fan X, Luo Z. Toward Fast, Flexible, and Robust Low-Light Image Enhancement. CVPR, 2022. github.com/vis-opt-group/SCI.

#pagebreak()

= 附录 A　统一输入的跨方法复核

额外比较全局直方图均衡 HE、局部对比度限制均衡 CLAHE、Zero-DCE [11] 和 SCI [12]。两种均衡方法只处理 YCrCb 的 Y 通道。CLAHE 的分块为 8×8，裁剪阈值为 2。Zero-DCE 使用 Epoch99，SCI 使用 medium。卷积和曲线变换根据公开实现重建，只读取推理所需的权重。所有测试均保留完整视场，禁止使用目标图亮度校正输出。不同方法使用各自的预训练数据，下表比较现成模型在指定输入上的表现。

表 A1　LOL-v2-Real，100 对。各表均按 PSNR 和 SSIM 越高、LPIPS 越低排名。

#block(width:100%)[#set align(center)
#set text(size:8.7pt)
#table(columns: 4,align: center,inset: (x:7pt,y:4pt),stroke:none,fill: (_,y)=>if y==0 {rgb("#d9eceb")} else if calc.odd(y){rgb("#f2f6f8")},[*Method*],[*psnr*],[*ssim*],[*lpips*],[Raw],[9.7182],[0.1989],[0.5194],[Gamma],[15.7910],[0.6139],[0.3017],[HE],[12.9819],[0.4177],[0.5506],[CLAHE],[12.1385],[0.4665],[0.3955],[Zero-DCE],[18.0588],[0.5736],[0.3125],[SCI],[17.3619],[0.5362],[0.3073],[Official],[#text(fill: sea, weight: 700)[22.4520]],[#text(fill: sea, weight: 700)[0.8445]],[#text(fill: sea, weight: 700)[0.1740]],[Full],[#underline[20.4914]],[#underline[0.8173]],[#underline[0.1825]],[Blend],[#underline[20.4914]],[#underline[0.8173]],[#underline[0.1825]])]


表 A2　LOL-v1，15 对。Full 的 PSNR 最好，但 SSIM 与 LPIPS 没有同时优于 Official。

#block(width:100%)[#set align(center)
#set text(size:8.7pt)
#table(columns: 4,align: center,inset: (x:7pt,y:4pt),stroke:none,fill: (_,y)=>if y==0 {rgb("#d9eceb")} else if calc.odd(y){rgb("#f2f6f8")},[*Method*],[*psnr*],[*ssim*],[*lpips*],[Raw],[7.7733],[0.1952],[0.5596],[Gamma],[12.3288],[0.5626],[0.3424],[HE],[14.2356],[0.4194],[0.5915],[CLAHE],[9.6272],[0.4031],[0.4733],[Zero-DCE],[14.8607],[0.5588],[0.3351],[SCI],[14.8538],[0.5239],[0.3389],[Official],[#underline[21.8309]],[#text(fill: sea, weight: 700)[0.8269]],[#text(fill: sea, weight: 700)[0.1615]],[Full],[#text(fill: sea, weight: 700)[22.3673]],[#underline[0.8064]],[#underline[0.1616]],[Blend],[#text(fill: sea, weight: 700)[22.3673]],[#underline[0.8064]],[#underline[0.1616]])]


表 A3　LOL-v2-Synthetic，100 对。该表使用统一的真实集权重起点。若换用合成集专用 RetinexMamba，基准为 25.88 dB，见正文表 8。

#block(width:100%)[#set align(center)
#set text(size:8.7pt)
#table(columns: 4,align: center,inset: (x:7pt,y:4pt),stroke:none,fill: (_,y)=>if y==0 {rgb("#d9eceb")} else if calc.odd(y){rgb("#f2f6f8")},[*Method*],[*psnr*],[*ssim*],[*lpips*],[Raw],[11.2209],[0.4526],[0.3792],[Gamma],[#underline[16.6549]],[#underline[0.7880]],[#underline[0.1945]],[HE],[15.7284],[0.7401],[0.3021],[CLAHE],[12.8818],[0.5983],[0.3358],[Zero-DCE],[#text(fill: sea, weight: 700)[17.7564]],[#text(fill: sea, weight: 700)[0.8163]],[#text(fill: sea, weight: 700)[0.1681]],[SCI],[15.4290],[0.7499],[0.2329],[Official],[15.5718],[0.7091],[0.2758],[Full],[16.5308],[0.7379],[0.2604],[Blend],[16.5162],[0.7436],[0.2435])]


#pagebreak()

= 附录 B　检查点复现与跨任务消融

== B.1　复核原作者的推理口径

表 B1　对照 Bai 等 [5] 的表 1 和消融表。使用上游 Enhancement/utils.py 中的浮点 PSNR 和 8 位 RGB SSIM，按 4 的倍数反射填充和裁回。没有执行自集成和目标亮度校正。Abs. diff 为 PSNR 绝对误差，单位 dB。

#block(width:100%)[#set align(center)
#set text(size:8.7pt)
#table(columns: 6,align: center,inset: (x:7pt,y:4pt),stroke:none,fill: (_,y)=>if y==0 {rgb("#d9eceb")} else if calc.odd(y){rgb("#f2f6f8")},[*Set*],[*N*],[*Paper dB*],[*FP32 dB*],[*Abs. diff*],[*SSIM*],[real],[100],[22.453],[22.45335],[0.00035],[0.84448],[v1],[15],[24.025],[24.02535],[0.00035],[0.8267],[syn],[100],[25.887],[25.88735],[0.00035],[0.9346])]


三项 PSNR 复核偏差均低于 0.001 dB。与正文表 8 的细小差异来自计算 PSNR 之前是否量化输出。此结果通过了方案中检查点推理偏差不超过 0.2 dB 的要求，不能据此推断相同数据上重新训练必然得到同一权重。

== B.2　同一模型在不同任务中的表现

表 B2　PSNR 对应 LOL-v2-Real，Haze NIQE 对应 MineHazeData 留出场景。AP 和召回率来自固定的 668 张安全帽测试图。NIQE 越低越好，其他列越高越好。

#block(width:100%)[#set align(center)
#set text(size:8.7pt)
#table(columns: 7,align: center,inset: (x:7pt,y:4pt),stroke:none,fill: (_,y)=>if y==0 {rgb("#d9eceb")} else if calc.odd(y){rgb("#f2f6f8")},[*Model*],[*psnr*],[*Haze NIQE*],[*CMUID NIQE*],[*AP50*],[*AP50-95*],[*Recall*],[Official],[#text(fill: sea, weight: 700)[22.4520]],[#text(fill: sea, weight: 700)[3.7830]],[#text(fill: sea, weight: 700)[4.2295]],[#underline[0.7883]],[#underline[0.4942]],[#underline[0.6893]],[Control],[#underline[20.6460]],[6.9637],[5.7380],[0.7701],[0.4800],[0.6859],[A],[20.6119],[6.7941],[5.6026],[0.7712],[0.4822],[0.6831],[B],[20.6110],[6.7623],[5.5977],[0.7713],[0.4822],[0.6837],[Full],[20.4914],[#underline[5.4785]],[#underline[4.9278]],[0.7676],[0.4801],[0.6770],[Blend],[20.4914],[5.9364],[5.0916],[#text(fill: sea, weight: 700)[0.8009]],[#text(fill: sea, weight: 700)[0.5080]],[#text(fill: sea, weight: 700)[0.7211]])]


门控和小波分支在该检测器下得到的 AP50 分别为 0.7712 和 0.7713，差值太小，无法据此作出稳定性判断。B 到 Full 的域适配降低了尘雾场景的 NIQE，同时使 AP50 降到 0.7676。不同列之间的变化方向并不一致。

== B.3　主要运算量估计

表 B3　以十亿次浮点运算为单位。Conv+MM 统计卷积、矩阵乘法和批量矩阵乘法，乘加按两次运算计。Scan 根据直接递推式单列估算。Est. 为两项之和。

#block(width:100%)[#set align(center)
#set text(size:8.7pt)
#table(columns: 5,align: center,inset: (x:7pt,y:4pt),stroke:none,fill: (_,y)=>if y==0 {rgb("#d9eceb")} else if calc.odd(y){rgb("#f2f6f8")},[*Model*],[*Height*],[*Conv+MM G*],[*Scan G*],[*Est. G*],[Official],[720],[1287.82],[364.66],[1652.48],[Official],[1080],[2897.6],[820.48],[3718.08],[Full],[720],[1290.28],[364.74],[1655.02],[Full],[1080],[2903.13],[820.66],[3723.79])]


状态维数为 N 时，每个方向、通道及空间位置的递推按 7N+1 次乘加分解后的标量运算计。该计数包含参数乘法、状态更新、输出投影及跳连，不含指数、激活、归一化、数据搬移及并行扫描的额外实现开销。三种等比例小尺寸实测满足像素数线性关系后外推至整帧。该值适合比较主要算子，不能视为硬件实际执行指令数。

#pagebreak()

= 附录 C　扩大训练覆盖与重复实验

== C.1　为什么重做训练

首轮把训练集按文件名截取前 80 对，验证分数较高，测试集上却有 80 张图像的 PSNR 低于原模型。扩展实验用种子 42 对全部 689 对训练图作随机划分，621 对用于训练、68 对用于验证。官方检查点可能已接触过这些样本，内部验证只用于选择训练步数。测试集在首轮分析时已经打开，扩展轮属于探索性复核。

每批取四个 128×128 裁块，每两个批次用一个离线模拟矿井配对替换一个真实配对。保持 B 的结构和 16,003 个可训练参数，使用 Charbonnier、FFT 残差和 LPIPS，权重分别为 1、0.05、0.02。AdamW 初始学习率为 0.00005，余弦衰减至 0.000001。每 300 步评估一次，含初始点共五次，选用整幅验证图像平均 PSNR 最高的权重。三个随机种子共享同一数据划分，扩展组未再做无参考域适配。

== C.2　多种子结果

表 C1　Val dB 为内部验证 PSNR。中间三项为 LOL-v2-Real 的 PSNR、SSIM、LPIPS。Sim dB 为模拟矿井集 PSNR。scratch 从随机初始化训练全部 4,589,001 个参数，使用真实配对、Adam 和 L1 损失，仅作相同步数下的预算参考。

#block(width:100%)[#set align(center)
#set text(size:8.7pt)
#table(columns: 7,align: center,inset: (x:7pt,y:4pt),stroke:none,fill: (_,y)=>if y==0 {rgb("#d9eceb")} else if calc.odd(y){rgb("#f2f6f8")},[*Run*],[*Step*],[*Val dB*],[*psnr*],[*ssim*],[*lpips*],[*Sim dB*],[scratch],[1200],[19.3379],[18.1134],[0.7554],[0.3299],[16.0810],[expanded42],[600],[23.6482],[21.6533],[0.8367],[#text(fill: sea, weight: 700)[0.1686]],[13.3228],[expanded43],[300],[23.6972],[#underline[21.7632]],[#underline[0.8391]],[0.1706],[12.9941],[expanded44],[300],[23.6902],[#text(fill: sea, weight: 700)[21.7954]],[#text(fill: sea, weight: 700)[0.8393]],[#underline[0.1700]],[12.9006])]


扩展组的真实集 PSNR 为 21.7373 ± 0.0745 dB，SSIM 为 0.8384 ± 0.0014，LPIPS 为 0.1697 ± 0.0010。± 表示三个种子间的样本标准差。随机初始化组合成集 PSNR 最高，感知距离却达到 0.4051，说明高 PSNR 不一定同时带来较好的感知匹配。上游训练配置为 150,000 步，本对照只运行了其中的 0.8%。

== C.3　按图像配对的差异

表 C2　先在同一图像上平均三组分数，再减去指定参照组。SD 为三个种子均值之间的样本标准差，区间来自 10,000 次逐图配对重采样。PSNR 差值为正、LPIPS 差值为负时，扩展组更优。

#block(width:100%)[#set align(center)
#set text(size:8.7pt)
#table(columns: 8,align: center,inset: (x:7pt,y:4pt),stroke:none,fill: (_,y)=>if y==0 {rgb("#d9eceb")} else if calc.odd(y){rgb("#f2f6f8")},[*Set*],[*Metric*],[*Ref*],[*Avg*],[*SD*],[*Delta*],[*P2.5*],[*P97.5*],[real],[psnr],[Official],[21.7373],[0.0745],[-0.7147],[-1.0146],[-0.4149],[real],[psnr],[Full],[21.7373],[0.0745],[1.2459],[0.9546],[1.5249],[real],[lpips],[Official],[0.1697],[0.0010],[-0.0042],[-0.0061],[-0.0024],[real],[lpips],[Full],[0.1697],[0.0010],[-0.0127],[-0.0147],[-0.0108],[sim],[psnr],[Official],[13.0725],[0.2218],[0.8785],[0.8432],[0.9163],[sim],[psnr],[Full],[13.0725],[0.2218],[-0.9369],[-0.9891],[-0.8847],[sim],[lpips],[Official],[0.3359],[0.0044],[-0.0201],[-0.0212],[-0.0191],[sim],[lpips],[Full],[0.3359],[0.0044],[-0.0066],[-0.0077],[-0.0055])]


与首轮 Full 相比，扩展组在真实集上恢复 1.2459 dB，在模拟集上下降 0.9369 dB。与 Official 相比，真实集 PSNR 仍低 0.7147 dB，LPIPS 降低约 0.0042。训练覆盖、混合比例、损失与适配阶段同时变化，无法把差值单独归因于感知项或某一模块。

#pagebreak()

= 附录 D　真实矿井数据外部检验

== D.1　样本边界

用户提供的 CUMT-CMUID 原包属于超分辨率数据，含 600 张 2040×1368 图像与各 600 张的 X2、X4、X8 双三次下采样版本。后者与原图共享场景，不作为独立观察。HR 图像中有一个文件内容重复，按 SHA-256 去重后得到 599 张，与适配所用 MineHazeData 未见字节级交集。该集合没有用于训练、校准或选模，原包中的 Train 标记对应原有超分辨率任务。

由于缺少正常照明参考，指标仅用于描述输出的统计性质。原图转成 RGB 并统一双线性缩放到 480×320，量化为 8 位，所有方法接受同一输入。不裁除画面上的黑边、监控时间或相机字样，它们也会影响自然图像统计。表 D1 的指标定义与表 5 相同。

#block(width:100%)[#set align(center)
#set text(size:8.7pt)
#table(columns: 5,align: center,inset: (x:7pt,y:4pt),stroke:none,fill: (_,y)=>if y==0 {rgb("#d9eceb")} else if calc.odd(y){rgb("#f2f6f8")},[*Method*],[*niqe*],[*brisque*],[*loe*],[*clip*],[Raw],[5.4723],[21.4566],[#text(fill: sea, weight: 700)[0.0000]],[0.0145],[Gamma],[5.4116],[21.9173],[#underline[16.4417]],[0.0180],[Official],[#text(fill: sea, weight: 700)[4.2295]],[#underline[16.3010]],[31.8940],[0.0120],[Control],[5.7380],[33.1909],[75.6197],[0.0029],[A],[5.6026],[31.4218],[74.4548],[0.0020],[B],[5.5977],[31.3198],[74.3587],[0.0020],[Full],[4.9278],[17.7907],[77.2812],[0.0012],[Expanded42],[#underline[4.4727]],[#text(fill: sea, weight: 700)[15.4338]],[40.7191],[0.0034],[Blend],[5.0916],[17.0757],[20.4968],[0.0048])]


#align(center)[#image("cmuid_roi.png",width:92%)]

图 D1　按原归档顺序取第一个有效样本。左至右为 Raw、Official、Full、Blend，上排标出两个固定位置。第二排为左上灯源附近的边缘，第三排为输送带纹理。在本例中，提亮能使输送带轮廓更易观察，同时削弱灯源旁的局部对比。

== D.2　与原模型配对比较

表 D2　Delta 表示该行方法减 Official 的 NIQE，负值表示该指标降低。Wins 是 NIQE 低于 Official 的图像数。Intensity 为平均 RGB 强度。区间由 10,000 次逐图重采样得到，未校正相邻镜头的相关性。

#block(width:100%)[#set align(center)
#set text(size:8.7pt)
#table(columns: 7,align: center,inset: (x:7pt,y:4pt),stroke:none,fill: (_,y)=>if y==0 {rgb("#d9eceb")} else if calc.odd(y){rgb("#f2f6f8")},[*Method*],[*N*],[*Intensity*],[*Delta*],[*P2.5*],[*P97.5*],[*Wins*],[Full],[599],[0.4866],[0.6983],[0.6403],[0.7569],[68],[Blend],[599],[0.4182],[0.8622],[0.7855],[0.9406],[113],[Expanded42],[599],[0.4982],[0.2432],[0.1979],[0.2881],[228],[Raw],[599],[0.3392],[1.2428],[1.1581],[1.3289],[89])]


Official 的 NIQE 最低，Expanded42 的 BRISQUE 最低。Full 相对原图改善两个指标，但其 NIQE 只有 68 张优于 Official。两种自然图像先验给出的排序并不完全一致，不能据此认定某一模型在真实矿井中恢复的纹理一定更接近实际物体。

#pagebreak()

= 附录 E　安全帽原包核验与新增测试

== E.1　公开整理版与用户原包的对应关系

CUMT-HelmeT 的原始说明指出，为增加场景多样性，数据包含煤矿与其他复杂环境的图像。原包有 6,421 份图像及 6,421 个 XML 文件，图像对应 6,405 个不同文件摘要。检查发现，整理版 XML 和原包的行结束符不同。将 CRLF 归一为 LF 后，6,421 份 XML 逐字节一致。

表 E1　按图像 SHA-256 在原包查找首轮使用的图像。Found 表示有字节相同的文件，Absent 表示未找到。该核对确认样本来源，不能排除构图相似但编码不同的画面。

#block(width:100%)[#set align(center)
#set text(size:8.7pt)
#table(columns: 4,align: center,inset: (x:7pt,y:4pt),stroke:none,fill: (_,y)=>if y==0 {rgb("#d9eceb")} else if calc.odd(y){rgb("#f2f6f8")},[*Split*],[*Used*],[*Found*],[*Absent*],[train],[1797],[1797],[0],[val],[632],[632],[0],[test],[668],[668],[0])]


实际 XML 包含 19,173 个 no-helmet 和 14,807 个 helmet 标注，另有 people、hat、carry objects、person、car2 等标签。为与原探测器对应，只取前两个精确类别，裁剪越界坐标并剔除零面积框。没有把 hat 自动映射为安全帽。没有目标框的图像被排除，所以本实验无法估计纯背景场景的误报率。

== E.2　事先固定的编号分组

原包新增的 2,797 个图像文件名均属于 MHDD 组。沿用首轮分组，将文件编号整除 100，再除以 5 取余，余数为 3 时归入测试组，共 543 张。排除与既有图像同摘要的候选及组内重复，另有 1 张没有有效框，得到 542 张与 4,975 个标注框。这些图未用于训练或选模，结果与首轮 668 张分别报告。

表 E2　保持 YOLOv8n 权重与评测配置不变。Expanded42 在打开本次新增测试集前按种子编号指定。AP 与 Recall 越高越好。最后两列分别为两个类别的 AP50-95。

#block(width:100%)[#set align(center)
#set text(size:8.7pt)
#table(columns: 6,align: center,inset: (x:7pt,y:4pt),stroke:none,fill: (_,y)=>if y==0 {rgb("#d9eceb")} else if calc.odd(y){rgb("#f2f6f8")},[*Method*],[*AP50*],[*AP50-95*],[*Recall*],[*No helmet*],[*Helmet*],[Raw],[#text(fill: sea, weight: 700)[0.4634]],[#text(fill: sea, weight: 700)[0.3210]],[#text(fill: sea, weight: 700)[0.3695]],[0.0567],[#text(fill: sea, weight: 700)[0.5853]],[Official],[0.4559],[0.3136],[0.3603],[0.0572],[0.5700],[Full],[0.4527],[0.3051],[0.3504],[#text(fill: sea, weight: 700)[0.0590]],[0.5511],[Blend],[#underline[0.4600]],[#underline[0.3169]],[#underline[0.3691]],[0.0560],[#underline[0.5778]],[Expanded42],[0.4554],[0.3121],[0.3552],[#underline[0.0582]],[0.5660])]


首轮 668 张中的未佩戴标注占 691/2,651，新增组占 3,622/4,975。每图平均目标数从 3.97 增至 9.18。检测器面对的目标类别构成和密度都发生了变化。新增组原图 AP50 从首轮的 0.8112 降到 0.4634，两组没有配对关系，这一跨组落差不能归因于图像增强。

两个测试组内部的排列有相同趋势。原图 AP50 均最高。Expanded42 在首轮 668 张上为 0.7827，在新增组为 0.4554。尽管 Full 在新增组的未佩戴类别 AP50-95 略高于原图，其平均召回率仍由 0.3695 降至 0.3504。没有按矿工身份和连续事件去重，不能把框级召回率解释成事故漏报率。

#pagebreak()

= 附录 F　亮度充足时的失效检查

== F.1　留出图与输入条件

扩展下载 DsLMF+ 时，服务器重启后配置的代理连接被拒绝，公开下载地址仍出现连接重置和分块长度异常。未收集到满足预设灰度门槛的 1,500 张图。因此本节使用已通过 CRC 校验的留出原图进行亮度充足条件下的压力测试，不能据此评价真实低照度子集的表现。

从 DsLMF+ 前 4,800 张图的最后 800 张中每 8 张取一张，使用与模拟矿井测试完全相同的 100 个源帧编号，此处跳过物理退化。训练用恒等样本来自前 3,000 张，两组文件没有相同 SHA-256。连续帧高度相关，结果只反映本次源序列。

表 F1　先双线性缩放到 480×320，再量化为 8 位输入。NIQE、BRISQUE 和 LOE 越低越好，clip 为高亮像素占比。Expanded42 表示扩展训练预先指定的种子 42。该组没有经过第二阶段域适配。

#block(width:100%)[#set align(center)
#set text(size:8.7pt)
#table(columns: 5,align: center,inset: (x:7pt,y:4pt),stroke:none,fill: (_,y)=>if y==0 {rgb("#d9eceb")} else if calc.odd(y){rgb("#f2f6f8")},[*Method*],[*niqe*],[*brisque*],[*loe*],[*clip*],[Raw],[5.2877],[28.7260],[#text(fill: sea, weight: 700)[0.0000]],[0.0526],[Gamma],[5.2395],[26.7444],[#underline[6.4771]],[0.0607],[Official],[#text(fill: sea, weight: 700)[4.5297]],[#text(fill: sea, weight: 700)[11.5012]],[84.9660],[0.0192],[Control],[4.8732],[29.0607],[268.1579],[0.0000],[A],[4.6987],[23.7289],[224.5231],[0.0000],[B],[4.6939],[23.6724],[224.3820],[0.0000],[Full],[10.9393],[97.0291],[279.9655],[0.0000],[Expanded42],[#underline[4.5302]],[#underline[18.0041]],[74.5519],[0.0012],[Blend],[5.2877],[28.7260],[#text(fill: sea, weight: 700)[0.0000]],[0.0526])]


== F.2　过度增强与颜色偏移

#align(center)[#image("dshold.png",width:97%)]

图 F1　清单首图，从左至右依次为原图、Official、Full、Blend。原始画面能看到红色安全帽与煤壁纹理。Official 进一步抬高整体亮度，Full 使大面积区域偏灰蓝。融合结果保留了与原图相近的外观。

按 RGB 全体元素平均，原图强度为 0.5962，Official、Full 和 Expanded42 分别为 0.7697、0.6734 和 0.7573。Full 的 BRISQUE 从原图 28.73 升至 97.03。它几乎不产生接近 255 的像素，却严重改变明暗次序。仅靠饱和像素比例无法检出这类失真。

Blend 在 100 张图上的逐图均值均与原图相同，LOE 也均为零。这与恒等样本训练目标相符，说明这项测试中没有观测到可量化的增强收益。现场人员应能切回原始画面，并对不同设备的自动曝光行为分别校验。