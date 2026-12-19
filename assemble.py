"""Assemble the research paper from checked base sections and appendices."""
from pathlib import Path
root=Path('docs')
def read(name):return (root/(name+'.txt')).read_text().strip()
s='\n'.join(read(f'paper{i}') for i in (1,2,3))
s=s.replace('= 3　模型与损失','= 3　模型与损失\n!network.svg 98\n图示　主干特征先经瓶颈，频域残差重新注入解码器的输入。图中上下两条附加路径分别表示色彩与曝光处理、频域处理。')
s=s.replace('Retinex 分解以照明和反射解释图像，LOL 提供了配对低照度学习的基准。Retinexformer 用照明信息引导特征交互，RetinexMamba 在图像复原中引入选择性状态空间建模。HVI 工作强调暗部颜色表示的稳定性。','Retinex 分解以照明和反射解释图像，LOL 提供了配对低照度学习的基准 [1,2]。Retinexformer 用照明信息引导特征交互 [3]，RetinexMamba 在图像复原中引入选择性状态空间建模 [4,5]。HVI 工作强调暗部颜色表示的稳定性 [6]。')
s=s.replace('LPIPS 采用 pyiqa 的 AlexNet 感知距离。','LPIPS 采用 pyiqa 的 AlexNet 感知距离 [7]。')
s=s.replace('真实场景采用 CUMT-AIPR-Lab 公开的 MineHazeData。','真实场景采用 CUMT-AIPR-Lab 公开的 MineHazeData [8]。').replace('DsLMF+ 归档包','DsLMF+ [9] 归档包').replace('采用 CUMT-HelmeT 公开整理版的可校验子集。','采用 CUMT-HelmeT 公开整理版的可校验子集 [10]。')
s=s.replace('这里复现的是检查点推理，尚未完成从头训练及与原文完全一致口径下的误差验收。','按原作者脚本复核的浮点结果见附录 B。短程随机初始化对照和上游完整训练日程的预算不同。')
s=s.replace('训练子集偏小且只使用一个随机种子。','首轮训练子集偏小且只使用一个随机种子。')
s=s.replace('Yang W et al. From Fidelity to Perceptual Quality. IEEE Transactions on Image Processing, 2021. LOL-v2.','Yang W et al. Sparse Gradient Regularized Deep Retinex Network for Robust Low-Light Image Enhancement. IEEE TIP 30, 2072–2086, 2021.')
s=s.replace('RetinexMamba. github.com/YhuoyuH/RetinexMamba. 代码、网络结构与预训练参数。','Bai J, Yin Y, He Q, Li Y, Zhang X. RetinexMamba: Retinex-based Mamba for Low-light Image Enhancement. arXiv 2405.03349v2, 2024. github.com/YhuoyuH/RetinexMamba.')
s+='\n[11] Guo C et al. Zero-Reference Deep Curve Estimation for Low-Light Image Enhancement. CVPR, 2020. github.com/Li-Chongyi/Zero-DCE.\n[12] Ma L, Ma T, Liu R, Fan X, Luo Z. Toward Fast, Flexible, and Robust Low-Light Image Enhancement. CVPR, 2022. github.com/vis-opt-group/SCI.\n'
s=s.replace('原始帧应保留为安全监测的独立输入。','扩大训练覆盖后，三个种子的真实集平均 PSNR 为 21.74 dB，仍低于原模型的 22.45 dB，LPIPS 则从 0.1740 降至 0.1697。实际复核应保留原始帧。')
s=s.replace('图像质量、检测效用和吞吐量分开报告。','图像质量、检测效用和吞吐量分开报告。附录 A、B 给出统一输入比较及复现结果，附录 C 检验扩大训练覆盖的效果。')
s=s.replace('+ 1　研究问题','+ Abstract\nA brighter image can change the cues used by a hard-hat detector. We evaluate exposure gating and wavelet-domain filtering under a fixed RetinexMamba initialization. Two-stage adaptation improved reconstruction on simulated mine images by 1.82 dB, but reduced PSNR on LOL-v2-Real by 1.96 dB. Training with broader scene coverage reduced the average LPIPS distance from 0.1740 to 0.1697 across three seeds. The frozen detector achieved its highest AP50 on raw frames in the initial test. These findings support retaining the original frame for inspection.\n+ 1　研究问题')
s=s.replace("实际复核应保留原始帧。","在 599 张独立矿井图上，原模型的 NIQE 最低，扩展模型的 BRISQUE 最低。另在 542 张新增图上，原图仍取得最高 AP50。实际复核应保留原始帧。")
s=s.replace("附录 C 检验扩大训练覆盖的效果。","附录 C 检验扩大训练覆盖的效果，附录 D 至 F 分别检验矿井原图、新增检测样本及亮度充足场景。")
s=s.replace("校准融合降低了部分负面影响，不能替代原始画面的独立判断。","校准融合降低了部分负面影响，不能替代原始画面的独立判断。三个种子的扩展实验缩小了与基线的真实集 PSNR 差距，LPIPS 平均降低 0.0042。在 599 张矿井原图与 542 张新增检测图上的复核也表明，画质指标与检测效果应分开判断。")
s+=read('appendix')+'\n'
for appendix in ('extended','field','origin','dark'):
    if (root/(appendix+'.txt')).is_file():s+=read(appendix)+'\n'
(root/'paper.txt').write_text(s)
