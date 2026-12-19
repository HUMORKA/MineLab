"""Create a versioned research supplement and updated paper / design PDFs on the server."""
from pathlib import Path
import numpy as np, pandas as pd, json,sys,os,re
import pymupdf as pdf
import typst
D=Path(__file__).resolve().parent
R=D/'release'
ROOT=D.parents[1]
os.chdir(R)
partial='--partial' in sys.argv
def table(headers,rows,widths=None,size=9):
    n=len(headers)
    widths=widths or ['1fr']*n
    def cell(x):return '['+str(x).replace('_',r'\_').replace('#',r'\#')+']'
    matrix=[headers,*rows]
    assert all(len(r)==n for r in matrix) and len(widths)==n
    return ('#block(width:100%)[#set text(size:'+str(size)+'pt)\n#table(columns:('+','.join(widths)+'''),
align:(left,'''+','.join(['right']*(n-1))+'''),inset:(x:4pt,y:6pt),stroke:none,
fill: (_,r)=> if r==0 {rgb("#c6e7e3")} else if calc.odd(r) {rgb("#f1f5f8")} else {white},
'''+',\n'.join(','.join(cell(x) for x in r) for r in matrix)+',)]\n')
def f(x,n=4):return f'{x:.{n}f}'.replace('-','−')
def dg(x,n=3):return f'{x:+.{n}f}'.replace('-','−')
def pct(x,n=2):return f(x*100,n)+'%'
def note(x):return '#block(width:100%,fill:rgb("#e8f5f3"),inset:10pt,radius:3pt)[#text(size:10pt,weight:600)['+x+']]\n'
def sub(x):return '#v(3pt)\n#text(size:9.4pt,fill:grayblue)['+x+']\n'
def block(i,title,lead):
    return f'#text(size:9pt,weight:700,fill:sea)[{i}]\n\n= {title}\n\n'+note(lead)+'\n'
def h(x):return '\n== '+x+'\n\n'
def para(x):return '\n'+x+'\n'
def records(file):return pd.read_csv(file)
def data():
    ef=records('effects.csv')
    p=records('picks.csv')
    cond=ef.query("rule=='mean'").pivot(index='group',columns=['dataset','metric'],values='mean')
    score=ef.query("rule=='mean' and dataset=='real' and metric=='psnr'").set_index('group')
    val=p.query("rule=='mean'").groupby('group')[['val_psnr','dark','mid','bright']].mean()
    return ef,p,cond,score,val
ef,p,cond,score,val=data()
a=records('detectors.csv')
ctr=records('concentration.csv')
base=ef.query("dataset=='real'").groupby('metric').R0.first()
sim0=ef.query("dataset=='sim' and metric=='psnr'").R0.iloc[0]
def setting(t):return a[a.subset.eq(t)].set_index('pipeline')
T=setting('test'); X=setting('extra'); V=setting('val')
L=records('training.csv')
r0val=records(D/'r0.csv').psnr.mean()
methods=['R1','R2','R3','R4','R5a','R5b','R5c','R5d','R5e','R6fix','R6ema','R7']
desc=['输出映射','全局曝光','局部曝光','局部曝光及映射','去掉模拟配对','匹配 sRGB 噪声','匹配线性域噪声','增加窗口均值损失','局部修正去均值','固定教师','滑动平均教师','局部曝光及小波']
codes={'D0':'原图 → 原图','D1':'原图 → 增强','D2':'增强 → 增强','D3raw':'混合 → 原图','D3enh':'混合 → 增强'}
robust_count=int(p.query("rule=='robust' and step==0").shape[0])
style="""#let sea=rgb("#00756e")
#let grayblue=rgb("#405f72")
#set page(paper:"a4", margin:(x:19mm,top:21mm,bottom:19mm),
header:[#text(size:8pt,fill:sea)[MINE LAB    /    2026.12.19] #h(1fr) #text(size:8pt,fill:grayblue)[井下低照度成像与安全帽复核] #line(length:100%,stroke:0.6pt+sea)],
footer:[#text(fill:grayblue,size:8pt)[RETINEXMAMBA    /    YOLOv8n    ·    追加实验] #h(1fr) #context counter(page).display("01")])
#set text(font:("Noto Sans CJK SC","Libertinus Serif"),size:11.3pt,lang:"zh",fill:rgb("#193349"))
#set par(leading:0.67em,justify:true,spacing:0.75em)
#show heading.where(level:1): it=>block(above:5pt,below:11pt)[#text(size:18.3pt,weight:700)[#it.body]]
#show heading.where(level:2): it=>block(above:10pt,below:5pt)[#text(size:11.7pt,weight:700,fill:sea)[#it.body]]
"""
def divergence():
    pieces=['<svg xmlns="http://www.w3.org/2000/svg" width="750" height="176" viewBox="0 0 750 176">']
    def text(x,y,t,c="#193349",anc="start"):
        pieces.append(f'<text x="{x}" y="{y}" fill="{c}" font-family="Libertinus Serif" font-size="16" text-anchor="{anc}">{t}</text>')
    for j in range(2):
        x0=194+376*j
        text(x0,16,['Validation / dB','LOL-v2-Real / dB'][j],anc='middle')
        for step in [-.6,-.3,0,.3,.6]:
            x=x0+200*step
            pieces.append(f'<path d="M{x} 25v125" stroke="'+('#6b8499' if not step else '#d5e0e4')+'"/>')
            text(x,170,f'{step:g}',anc='middle')
        for i,k in enumerate(methods[:4]):
            y=30+i*31
            d=[val.loc[k].val_psnr-r0val,score.loc[k].delta][j]
            x=x0+200*d
            color='#00756e' if d>0 else '#ae4a2c'
            pieces.append(f'<rect x="{min(x,x0)}" y="{y}" width="{abs(d)*200}" height="17" fill="{color}"/>')
            text(x0+(-16 if d>0 else 16),y+14,k,anc='end' if d>0 else 'start')
            text(x+(5 if d>0 else -5),y+14,f'{d:+.3f}',color,'start' if d>0 else 'end')
    Path('contrast.svg').write_text(''.join(pieces)+'</svg>')
def page1():
    divergence()
    out=block('01   /   复现与选模','验证分数提高后，真实测试集为何退步','按内部平均分选择时，四种微调都提高了验证 PSNR，却在真实配对测试中落后于官方权重。原始画面仍应保留，增强只作为独立复核视图。')
    out+=h('研究问题与数据边界')
    out+=para('以官方 LOL-v2-Real 检查点 R0 为共同起点。固定 621 对训练图和 68 对内部验证图，种子 42、43、44 只改变训练随机性。原模型可能接触过内部验证图。外部复核包括 100 张真实配对图和 100 张人工退化矿井图。既有测试集已用于错误分析，所有追加结果均属探索性复核。')
    out+=h('图 1　相同权重在验证与测试上的 PSNR 变化')
    out+='#align(center)[#image("contrast.svg",width:99%)]\n'
    out+=sub('两图均以 R0 为零点，横轴单位为 dB。左图按完整浮点验证图计算，右图按 8 位 RGB 计算。')
    out+=h('按训练参考图强度划分后，平均分掩盖了什么')
    rows=[[k,dg(val.loc[k].dark),dg(val.loc[k].mid),dg(val.loc[k].bright),f(val.loc[k].val_psnr),f(score.loc[k]['mean'])] for k in methods[:4]]
    out+=table(['组别','偏暗 Δ','中等 Δ','偏亮 Δ','验证 PSNR','真实 PSNR'],rows,widths=['.8fr','1fr','1fr','1fr','1.3fr','1.3fr'])
    out+=para('参考图 RGB 均值的训练集三分位数为 0.397805 和 0.489369。验证集三组为 23、20、25 张，外部真实测试为 76、14、10 张。分组依据只用于训练分析和验证。推理时模型无法获得参考亮度。')
    out+=para(f'验证规则一取平均 PSNR 最高的检查点。规则二选择三组中最差平均增量最大的检查点，同分优先 LPIPS 较低者，再取更早步数。允许保留第 0 步。共 {len(L)} 次神经网络训练中，规则二有 {robust_count} 次保留原始输出。')
    return out
def page2():
    out=block('02   /   训练与消融','曝光控制、合成数据和小波重训','冻结原有映射可以减少曝光漂移。以真实集保真度为目标，现有数据不支持将通过微调得到的曝光模块替代官方输出。')
    out+=h('表 1　按验证平均分选模的三种子结果')
    rows=[['R0','官方基线',f(base.psnr),'—',f(base.ssim),f(base.lpips),f(sim0)]]
    for k,t in zip(methods,desc):
        if k not in score.index:continue
        row=cond.loc[k]
        rows.append([k,t,f(row['real','psnr']),f(score.loc[k].sd),f(row['real','ssim']),f(row['real','lpips']),f(row['sim','psnr'])])
    out+=table(['组别','训练变化','真实 dB','种子 SD','SSIM','LPIPS','模拟 dB'],rows,['.77fr','1.95fr','1fr','1fr','.93fr','.93fr','1fr'],8.7)
    out+=sub('PSNR 与 SSIM 越高越好，LPIPS 越低越好。SD 为真实集 PSNR 的种子间样本标准差。R0 没有重复训练。R6 是独立的短程适配，预算与其他组不同。')
    out+=h('可比条件与变化因素')
    out+=para('R1 只更新映射。R2 和 R3 各学习 2,530 个参数，通过零初始化预测有界增益和偏置，接近饱和处降低修正幅度。R4 在 R3 基础上开放输出映射。使用 AdamW、1,200 步、批量 4、128 像素方形裁块、每 300 步验证。Charbonnier、频域残差、LPIPS 的系数为 1、0.05、0.02。')
    out+=para('R3 每两批替换一个样本为旧模拟图。R5a 移除替换，R5b 与 R5c 固定源图、灯斑、散射和噪声随机场，只切换噪声域。近似线性化没有使用相机标定。R5d 对 16 与 64 像素窗口加均值误差。R5e 按高光门控扣除整图修正均值。R7 在 R3 上加入零尺度初始化的 Haar 和 SS2D 分支。')
    return out

def page3():
    out=block('03   /   误差分析','感知距离改善能否保住真实图像的亮度','单独调整输出映射降低了感知距离，同时引入了新的亮度偏差。去除均值漂移可以减轻 PSNR 损失，仍未超过官方基线。')
    out+=h('分解新增误差，排除简单的亮度补偿')
    out+=para('对每张 RGB 图像，令 e 为预测与参考之差，μ 为所有像素和通道的平均误差。均方误差等于 μ² 与去均值后均方误差之和。上一轮扩展模型相对官方增加的 MSE 中，均值项贡献 87.47%，逐图重采样的 95% 区间为 83.49% 至 90.20%。该比例针对新增误差，无法换算为可恢复的 PSNR。')
    dc=records(D/'detail/real_delta.csv').query("group=='DC' and rule=='mean'").set_index('metric')
    fr=records(D/'frame/real_delta.csv').query("rule=='mean'").set_index('metric')
    a=ef.query("group=='R1' and rule=='mean' and dataset=='real'").set_index('metric')
    hifi=records(D/'detail/real_delta.csv').query("group=='HF17' and rule=='mean'").set_index('metric')
    out+=table(['补充对照','真实 PSNR','SSIM','LPIPS','均值偏差'],[[k,*[f(v.loc[col,'mean']) for col in ['psnr','ssim','lpips','bias']]] for k,v in [('仅调输出映射',a),('映射残差逐通道去均值',dc),('映射残差去局部均值',hifi),('全图统计回归',fr)]],['2.45fr','1.27fr','1fr','1fr','1.16fr'],9.1)
    out+=sub('去局部均值对照使用 17×17 滑窗，内部平均分选回第 0 步。全图统计回归为确定性方法，其余为三个种子平均。')
    out+=para('使用 621 张完整训练图的分位数、颜色和对比度等 38 项统计，通过岭回归预测有界曝光修正。验证平均分从 23.3420 升至 23.6576 dB，外部反降 0.5474 dB。完整画面信息并未消除目标强度分布的差异。')
    out+=para('逐通道去除映射残差的均值后，相对官方的 PSNR 损失从 0.6019 缩小到 0.1238 dB。LPIPS 在 88/100 张上更低。两个指标支持不同选择，本次优先保持原始强度和场景稳定性。')
    out+=h('短程井下适配')
    mine=records(D/'r6/mine_summary.csv')
    rows=[]
    for k,txt in [('R0','官方'),('R6fix','固定教师'),('R6ema','滑动平均教师')]:
        q=mine[mine.model.str.startswith(k)].mean(numeric_only=True)
        rows.append([txt,f(q.niqe,5),f(q.brisque,5),f(q.intensity,5)])
    out+=table(['教师与对照','NIQE','BRISQUE','强度均值'],rows,['1.4fr','1fr','1fr','1fr'])
    out+=para('两组从与官方输出相同的零残差局部头开始，每步使用两张配对图和两张 S01–03 无配对矿图。遮蔽极暗、近饱和与教师预测不稳定的像素，比较冻结教师和衰减率 0.99 的 EMA 教师。表中为第 150 步学生网络在 S04–05 两个留出场景共 132 张图的结果。本轮基线和候选按同一批量复算。两个无参考指标越小越好，无法替代有真值的重建检查。')
    out+=para('按平均分选模，种子 42 的两个教师方案都取第 150 步，种子 43 和 44 都选回官方起点。三种子的平均指标接近零变化，不能据此断定教师更新在其他数据和训练预算下也没有作用。')
    return out
def page4():
    out=block('04   /   下游视觉','在增强图上重训检测器，能否弥补迁移损失','增强图重训缩小了直接切换输入造成的精度损失。两批测试中，没有一条增强路线同时提升未佩戴召回并稳定控制误报。')
    out+=para('YOLOv8n 由同一预训练权重出发，每个检测器训练 8 轮、批量 12、种子 42。训练和验证分别有 1,797、632 张图。统一生成长边 480 的 PNG。D0 与 D1 使用同一检测器，D3 的两个输入也共享权重。D3 训练集随机固定 898 张增强图，其余保留原图，每个原始样本仅出现一次。增强器固定为 R0。')
    for text,df in [('首批 668 张，691 个未佩戴框',T),('新增 542 张，3,622 个未佩戴框',X)]:
        out+=h(text)
        rows=[]
        for k,v in codes.items():
            z=df.loc[k]
            rows.append([v,f(z.map50),f(z.nohelmet_ap),int(z.tp),pct(z.nohelmet_recall),f(z.fp100,2)])
        out+=table(['训练 → 推理','mAP50','未戴 AP','检出框','未戴召回','FP/百图'],rows,['1.78fr','1fr','1fr','.9fr','1.15fr','1.01fr'],8.9)
    out+=sub('mAP50 为两类在 IoU 0.50 下的平均精度。未戴 AP 取 IoU 0.50 至 0.95 的均值。检出、召回及 FP 只针对未佩戴类别。')
    out+=h('阈值固定后的误报与漏检')
    out+=para('各方案按验证集每百张至多 5 个未佩戴误报框设定阈值，随后锁定阈值。按置信度从高到低与未匹配标注逐一匹配，IoU 下限 0.50。首批所有方案都超过误报预算。新增组虽误报较少，未佩戴召回均低于 2%。这里按框统计，无法直接推算独立人员或安全事件漏报率。')
    out+=para('原图检测器直接切换到增强输入时，首批 mAP50 下降 0.0218。改用增强图重训后，相对原图路线仍低 0.0051。混合训练在新增组原图上得到 0.4630 的 mAP50，但只检出 57 个未佩戴目标，低于原图训练的 69 个。')
    return out
def page5():
    out=block('05   /   小目标与场景集中','新增测试为何出现大量漏检','新增组中 94.59% 的未佩戴标注集中在 100 张图里。这个编号段左右了整体召回率，不能据此估算所有矿井的平均表现。')
    out+=h('原始标注与尺寸检查')
    out+=para('逐条核对 542 个图像尺寸与原始 XML，尺寸相符。4,975 个有效框按原解析逻辑与归一化标签一致。这项检查能排除已核对的转换错误，不能确认人工标注的语义与完备性。')
    sz=records(D/'det/scale/sizes.csv')
    rows=[]
    for k,t in [('train','训练'),('val','验证'),('test','首批测试'),('extra','新增测试')]:
        z=sz[sz.subset.eq(k)].side480
        rows.append([t,len(z),f(z.median(),2),int((z<8).sum()),int((z<16).sum()),pct((z<16).mean())])
    out+=table(['集合','未戴框','中位边长','不足 8','不足 16','不足 16 占比'],rows,['1.3fr','1fr','1.1fr','1fr','1fr','1.45fr'])
    out+=sub('等效边长定义为长边缩放至 480 像素后标注框面积的平方根，单位为像素。训练集中这类极小目标相对少。')
    out+=h('保留全部数据的分组复核')
    rows=[]
    for k in ['D0','D1','D2','D3raw','D3enh']:
        m=ctr[ctr.pipeline.eq(k)].set_index('block')
        c,d=m.loc['M53'],m.loc['rest']
        rows.append([codes[k],f'{int(c.tp)} / {int(c["gt"])}',pct(c.recall),f'{int(d.tp)} / {int(d["gt"])}',pct(d.recall)])
    out+=table(['训练 → 推理','集中段检出','段内召回','其余检出','其余召回'],rows,['1.8fr','1.4fr','1.15fr','1.3fr','1.15fr'])
    out+=para('集中段为 MHDD 5300–5399，共 100 张。另外 442 张共有 196 个未佩戴标注。D0 全组为 69/3,622，其中集中段 10/3,426，其余样本 59/196。其余样本的结果用于说明构成敏感性。全组结论保留全部样本。')
    out+=para('编号相邻可能意味着图像相关。受场景数量、来源和采样方式限制，不将各框当成独立重复。下一轮应按相机和时段采集独立的密集小目标序列，先冻结阈值，再做人员级去重和连续事件验收。')
    return out

def scale_table():
    tags=[k for k in ['D0x480','D0x960','D0x1440'] if k in T.index]
    r=[]
    for k in tags:
        for txt,frame in [('首批',T),('新增',X)]:
            z=frame.loc[k]
            r.append([k[3:],txt,f(z.threshold),f(z.map50),int(z.tp),pct(z.nohelmet_recall),pct(z.small_recall),f(z.fp100,2)])
    return table(['长边','集合','阈值','mAP50','检出','召回','小框召回','FP/百图'],r,['.71fr','.66fr','.95fr','1.1fr','.72fr','1fr','1.22fr','1.03fr'],8.6)
def page6():
    out=block('06   /   分辨率与部署边界','同一检测器在不同输入尺寸下的表现','提高输入分辨率让新增组中的微小目标更容易被检出，但首批召回随之变化。只看一批样本或总体 mAP50 会忽略这项取舍。')
    out+=para('固定 D0 的 480 像素训练权重，分别从原始文件生成等比例图像。每个尺寸都用批量 2，重新按同一验证预算确定阈值。检测路线对照使用批量 8，矩形填充与阈值略有差别。以下比较以匹配批量的 480 像素结果为起点。')
    out+=h('表 2　锁定各自验证阈值后的实测结果')
    out+=scale_table()
    out+=sub('小框按原有 480 尺度面积低于 32×32 像素定义，各尺寸目标集合保持一致。阈值为未佩戴置信度，表内召回率均只针对未佩戴类别。')
    out+=h('新增组中，增益出现在什么位置')
    rows=[]
    for k in ['D0x480','D0x960','D0x1440']:
        if k not in X.index:continue
        c=ctr[ctr.pipeline.eq(k)].set_index('block')
        rows.append([k[3:],int(c.loc['M53','tp']),pct(c.loc['M53','recall']),int(c.loc['rest','tp']),pct(c.loc['rest','recall']),int(X.loc[k,'fp'])])
    out+=table(['长边','集中段检出','段内召回','其余检出','其余召回','误报总数'],rows,['.74fr','1.3fr','1.15fr','1.13fr','1.19fr','1.1fr'])
    out+=para('从 480 提至 960 像素，新增组多检出 129 个未佩戴框，其中 105 个来自集中段。与此同时，首批检出从 440 减至 363。阈值按分辨率分别在验证集确定，这一结果对应完整推理设置变化。')
    if 'D0x1440' in X.index:
        z=X.loc['D0x1440']
        out+=para(f'长边 1440 像素时，新增组仍漏检 {int(z["gt"]-z.tp):,} 个未佩戴框，实际误报为每百张 {f(z.fp100,2)} 个。首批对应的召回率为 {pct(T.loc["D0x1440","nohelmet_recall"])}。没有足够证据将单一分辨率作为全场景自动告警配置。')
    out+=para('优先保留原始帧，允许人员按需查看更高分辨率。新采集的密集场景应按来源隔离训练、验证和盲测，报告每摄像头召回及误报，另测单帧端到端延迟。此次评测期间有并行计算，日志里的检测器前向耗时不作为吞吐量验收依据。')
    out+=para('在集中段内，1440 像素设置多检出目标的同时，也产生 49 个误报框。其余 442 张图中，960 像素检出 83 个、误报 11 个，1440 像素检出 75 个、误报 29 个。此处仅描述不同分布下的结果，不按测试表现为各编号段单独设置规则。')
    return out
def page7():
    out=block('07   /   复算与研究边界','哪些结论可以复算，哪些仍需新数据','把训练、选模、外部复核分开保存。新实验没有替换工作台权重。所有改进均须经过不同相机与拍摄时段的独立复核，再谈生产使用。')
    out+=h('表 3　相对 R0 的逐图配对差值和描述性区间')
    rows=[]
    for k in ['R1','R2','R3','R4','R5a','R5e','R7']:
        if k not in score.index:continue
        z=score.loc[k]
        rows.append([k,dg(z.delta,4),dg(z.lo,4),dg(z.hi,4),int(z.wins),dg(cond.loc[k,('real','lpips')]-base.lpips,5)])
    out+=table(['实验','ΔPSNR','下限','上限','胜出张数','ΔLPIPS'],rows)
    out+=sub('每张图先平均三个种子的指标，再与官方同名图配对。对 100 张真实图重采样 10,000 次，取 2.5% 和 97.5% 分位数。没有校正候选筛选、多重比较或拍摄序列相关性。')
    out+=h('证据和复现条件')
    out+=para(f'核对 {len(L)} 次神经网络训练、{int(L.steps.sum()):,} 个分支优化步、三套单种子检测器及每幅图的目标数量。原版检测器训练直接读取 JPEG，本轮统一使用等比例缩小或放大后的 PNG，因此首批原图 mAP50 与上一版不同。增强训练与测试中的模型参数文件均按 SHA-256 校验。')
    out+=para('服务器目录为 /root/duty/MineLab/research/exposure\_v1。release 下的 picks.csv 给出选模步数和权重摘要，effects.csv 给出配对区间，detectors.csv 给出检测结果，concentration.csv 和 sensitivity.csv 给出集中度复核。复现须使用原数据、上游代码、权重和 mine\_mamba 环境。')
    out+=h('方法来源')
    out+=para('Sun 等，IJCV 2025，DI-Retinex，doi.org/10.1007/s11263-025-02542-z。Wang 等，TIP 2026，ISP 成像退化建模，doi.org/10.1109/TIP.2026.3733679。Ni 等，IJCV 2026，对比均值教师，doi.org/10.1007/s11263-026-02928-7。Wang 等，TPAMI 2024，低照度视觉适配，doi.org/10.1109/TPAMI.2024.3382108。上述研究提供思路，各实验参数和使用范围由本项目确定。')
    return out
def design_page():
    out=block('工程补充   /   运行与回退','如何对照、审计和回退模型','工作台仍沿用原有增强模型与检测器。新权重仅供离线复核。高分辨率检测的阈值依赖验证分布，不能把它当作生产阈值。')
    out+=h('运行边界与模块职责')
    out+=table(['模块','工程作用','核验重点'],[
      ['runner.py','冻结主干，独立训练各分支','第 0 步输出一致'],
      ['stage5.py','改变模拟图和亮度约束','同源图和同一噪声场'],
      ['ema.py','固定教师与 EMA 教师','适配和验证场景隔离'],
      ['wave\u005ftrain.py','重训零尺度小波残差','首步损失与 R3 对齐'],
      ['detector.py','训练 YOLO，校准阈值','各自验证后再打开测试'],
      ['resolution.py','比较三个输入尺寸','原始输入及相同权重'],
      ['verify\u005fresults.py','复算指标与摘要','逐图、逐步与哈希一致']
    ],['1.29fr','2.02fr','1.93fr'],9)
    out+=h('恢复流程')
    out+=para('服务器重启后先确认项目路径、GPU 占用和各阶段完成标记。三套检测器已经完成训练。评测首次因列名 gt 与数据框同名方法冲突中断，修正为显式列索引后从验证阶段恢复，保留原训练权重。原运行日志与续跑日志分开保存。')
    out+=para('进入 MineLab 的 research/exposure\_v1 目录，使用项目环境执行以下只读权重校验与结果复算。统计核验会重新写出 release 下的汇总表，不会训练或修改权重。')
    out+='#block(fill:rgb("#edf1f5"),width:100%,inset:10pt)[#text(size:9pt)[\n'+'\n'.join(['\x60sha256sum -c protected.sha256\x60 \\', '\x60sha256sum -c det/trained.sha256\x60 \\', '\x60python verify_results.py\x60'])+'\n]]\n'
    out+=h('操作建议')
    out+=para('保留原始画面与原始检测结果。低置信度、尺寸极小或人员拥挤时由人工调阅源帧，先看原图，再比对辅助增强。遇到明显偏色或灯缘消失时回退原图。所有新增权重留在实验子目录，没有接入任何矿井生产设备。')
    return out

def build():
    sep='\n#pagebreak()\n'
    pages=[page1(),page2(),page3(),page4(),page5(),page6(),page7(),design_page()]
    path=Path('supplement.typ')
    path.write_text(style+sep.join(pages))
    raw=typst.compile(str(path),font_paths=[str(ROOT/'sources')])
    d=pdf.open(stream=raw,filetype='pdf')
    print('supplement',len(d))
    headings=[]
    for i,pg in enumerate(d):
        text=pg.get_text()
        box=[a for a in pg.get_text('blocks') if 50<a[1]<791]
        print(i+1,len(text),round(max((a[3] for a in box),default=0)),repr(text[40:80]),repr(text[-75:-42]))
        if not partial:
            assert len(text)>400 and '�' not in text and max(a[3] for a in box)<796
            assert all(a[0]>32 and a[2]<564 for a in box)
            assert not pg.get_pixmap(matrix=pdf.Matrix(.6,.6)).is_unicolor
    if partial:return
    assert len(d)==8
    headings=[page.split('\n= ',1)[1].split('\n')[0] for page in pages]
    d.set_toc([[1,title,i+1] for i,title in enumerate(headings)])
    d.set_metadata({'title':'MineLab 追加实验与工程核验','subject':'曝光校正、矿井域适配和安全帽复核'})
    d.save('supplement.pdf',garbage=4,deflate=True)
    for src,idx,title in [('paper',list(range(7)),'矿井低照度图像增强的收益与代价'),('design',[7,3,4,5,6],'井下低照度影像复核工作台')]:
        original=pdf.open(ROOT/'docs'/(src+'.pdf'))
        n=len(original)
        text=[pg.get_text() for pg in original]
        parts=[t.splitlines()[2] for t in text]
        toc=[[1,'原版 · '+title,1]]+[[2,t,i+1] for i,t in enumerate(parts)]
        toc+=[[1,'追加实验 · 2026-12-19',n+1]]
        for i in idx:
            original.insert_pdf(d,from_page=i,to_page=i)
            toc.append([2,headings[i],len(original)])
        original.set_toc(toc)
        original.set_metadata({'title':title+'（实验增补版）','subject':'原文完整保留，追加受控实验与使用边界'})
        name=src+'-v2.pdf'
        original.save(name,garbage=4,deflate=True)
        copy=pdf.open(name)
        assert len(copy)==n+len(idx)
        assert all(copy[j].get_text()==text[j] for j in range(n))
        assert len(copy.get_toc())==len(toc)
        print(name,len(copy),Path(name).stat().st_size)
if __name__=='__main__':build()

