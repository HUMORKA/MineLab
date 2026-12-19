"""Vector schematics based on the actual Python modules."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
ft=FontProperties(fname="sources/CJK.otf")
colors=[("#edf3f6","#163853"),("#e1f3ed","#006859"),("#fff0db","#995120")]
def chart(name,h,boxes,arrows,notes):
    fig,ax=plt.subplots(figsize=(11,h))
    ax.set(xlim=(0,11),ylim=(0,h))
    ax.axis("off")
    for pts in arrows:
        for a,b in zip(pts,pts[1:]):
            ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>" if b==pts[-1] else "-",mutation_scale=12,linewidth=1.2,color="#69909a",shrinkA=0,shrinkB=0))
    for x,y,w,t,s,k in boxes:
        fill,ink=colors[k]
        ax.add_patch(FancyBboxPatch((x,y),w,t,boxstyle="round,pad=0,rounding_size=.07",facecolor=fill,edgecolor=ink,linewidth=.7))
        ax.text(x+w/2,y+t/2,s,ha="center",va="center",linespacing=1.45,color=ink,fontproperties=ft,fontsize=12)
    for x,y,s in notes:ax.text(x,y,s,ha="center",va="center",color="#466579",fontproperties=ft,fontsize=10.7)
    for ext in ("pdf","svg"):fig.savefig(f"docs/{name}.{ext}",bbox_inches="tight",pad_inches=.04)
    plt.close(fig)
chart("network",3.65,[
(.05,2.57,1.1,.79,"低照度\nRGB",0),(1.58,2.57,1.75,.79,"照明估计\n编码器",0),(3.79,2.57,1.83,.79,"瓶颈特征 F\n160 通道",0),(6.04,2.57,1.65,.79,"解码器\n输出映射",0),(8.14,2.57,1.57,.79,"曝光门控\n色度残差",1),(10.1,2.57,.85,.79,"增强\n图像",0),
(1.58,.78,1.75,.76,"强度与色度\n局部变化",1),(3.79,.78,1.38,.76,"Haar\n分解",2),(5.55,1.18,2.06,.69,"低频 · SS2D",2),(5.55,.28,2.06,.69,"高频 · 双重门控",2),(8.06,.78,1.37,.76,"逆变换\n残差",2)],
[[(a,2.96),(b,2.96)] for a,b in [(1.15,1.58),(3.33,3.79),(5.62,6.04),(7.69,8.14),(9.71,10.1)]]+
[[(.6,2.57),(.6,1.16),(1.58,1.16)],[(3.33,1.16),(3.55,1.16),(3.55,.03),(9.92,.03),(9.92,2.16),(8.9,2.16),(8.9,2.57)],[(4.5,2.57),(4.5,1.54)],[(5.17,1.16),(5.55,1.52)],[(5.17,1.16),(5.55,.62)],[(7.61,1.52),(8.06,1.25)],[(7.61,.62),(8.06,1.01)],[(8.35,1.54),(8.35,2.05),(6.62,2.05),(6.62,2.57)]],[(2.45,.49,"分支 A"),(4.43,.49,"分支 B")])
chart("system",3.25,[
(.1,1.81,2.04,1.12,"Vue 3 工作台\n图片 · 文件夹 · MP4",0),(2.7,1.81,2.04,1.12,"FastAPI\n解码与尺寸校验",1),(5.3,1.81,2.04,1.12,"串行 GPU 推理\n权重缓存 · 变体路由",1),(7.9,1.81,2.88,1.12,"可选后处理\nYOLOv8n · 无参考评分",2),
(.1,.16,2.04,.98,"卷帘与放大镜\n特征图 · 检测图",0),(2.7,.16,2.04,.98,"JSON 响应\nPNG · 数值 · 直方图",0),(5.3,.16,2.04,.98,"原图和增强图\n推理计时 · 中间特征",1),(7.9,.16,2.88,.98,"离线评测与训练\n数据清单 · 权重 · 逐图表",2)],
[[(2.14,2.37),(2.7,2.37)],[(4.74,2.37),(5.3,2.37)],[(7.34,2.37),(7.9,2.37)],[(6.32,1.81),(6.32,1.14)],[(9.33,1.81),(9.33,1.45),(6.85,1.45),(6.85,1.14)],[(5.3,.65),(4.74,.65)],[(2.7,.65),(2.14,.65)],[(7.9,.65),(7.61,.65),(7.61,1.99),(7.34,1.99)]],[])
