"""Build an offline comparison page from verified, aggregated statistics only."""
from pathlib import Path
import pandas as pd, json,os
base=Path(__file__).resolve().parent
os.chdir(base/'release')
def rec(path,cols,where=None):
    a=pd.read_csv(path)
    if where:a=a.query(where)
    return json.loads(a[cols.split()].to_json(orient='records',double_precision=10))
payload=dict(effects=rec('effects.csv','group metric mean rule R0 sd delta lo hi wins dataset'),
             val=rec('picks.csv','group seed rule step val_psnr dark mid bright'),
             detection=rec('detectors.csv','pipeline subset map50 nohelmet_ap threshold fp100 tp gt fp nohelmet_recall small_recall'),
             block=rec('concentration.csv','pipeline block gt tp fp n recall fp100'))
template="""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MineLab · 追加实验对照</title>
<style>
:root{font:16px/1.65 system-ui,sans-serif;color:#17364a;background:#f5f7f8;--sea:#08786d;--rule:#dce4e7}
*{box-sizing:border-box}body{max-width:1060px;margin:auto;padding:28px 4vw 60px}header{font-size:13px;letter-spacing:.14em;border-bottom:2px solid var(--sea);padding-bottom:12px;color:var(--sea)}h1{font-size:clamp(26px,4vw,37px);line-height:1.28;margin:25px 0 12px}
h2{font-size:21px;margin:0 0 10px}p{margin:8px 0}section{background:white;border:1px solid var(--rule);padding:clamp(14px,3vw,27px);margin-top:22px;border-radius:12px}
small,.sub{color:#4c6576;font-size:14px}.choices{display:flex;flex-wrap:wrap;gap:12px;margin:17px 0}label{font-size:14px;color:#4c6576}
select{display:block;font:inherit;color:#153647;margin-top:4px;padding:7px;border:1px solid #9db3bd;border-radius:6px;background:#fafcfc;max-width:100%}
.scroll{overflow-x:auto}table{border-collapse:collapse;white-space:nowrap;width:100%;font-variant-numeric:tabular-nums;font-size:14px}td,th{text-align:right;border-bottom:1px solid var(--rule);padding:9px 11px}td:first-child,th:first-child{text-align:left}th{background:#ecf4f4;color:#34565d;font-weight:550}tr:hover{background:#f3faf8}
.metric{display:flex;flex-wrap:wrap;gap:22px;padding:14px 0}b{color:#006d62}strong{font-size:23px;font-weight:650;display:block;line-height:1.4}
.track{display:inline-block;height:9px;background:#dee9eb;width:100px;margin-inline-end:8px}.track i{display:block;background:var(--sea);height:100%}.warn{color:#973d22}.notice{background:#fcf1df;padding:14px 17px;border-radius:8px;font-size:14px}.n{font-variant-numeric:tabular-nums}footer{font-size:13px;color:#456173;margin-top:22px}
</style><body><header>MINE LAB　/　2026.12.19</header>
<h1>井下图像增强与安全帽检测</h1>
<p>核对同一输入下的图像质量，以及不同训练和推理方式的检出与误报。所有切换都读取已完成的实验数据。</p>
<p class="notice">新增 542 张中，94.59% 的未佩戴框集中在同一编号段。现有模型只适用于研究和人工复核，无法据此确认现场告警可靠性。</p>
<section><h2>01　模型在真实图上有没有提高</h2>
<div class="choices"><label>评测集<select id="data"><option value="real">真实配对 · 100 张</option><option value="sim">模拟矿井 · 100 张</option></select></label>
<label>检查点选择<select id="rule"><option value="mean">验证平均 PSNR 最高</option><option value="robust">最差亮度组增量最大</option></select></label>
<label>指标<select id="score"><option value="psnr">PSNR ↑</option><option value="lpips">LPIPS ↓</option><option value="ssim">SSIM ↑</option><option value="abs_bias">均值偏差绝对值 ↓</option></select></label></div>
<div id="ref" class="metric"></div><div class="scroll" id="enh"></div>
<p class="sub">步数按种子 42、43、44 排列。第 0 步等于官方模型。区间为按图配对重采样 10,000 次的描述性 95% 区间。箭头指示更优方向。</p></section>
<section><h2>02　未佩戴目标检出了多少</h2>
<div class="choices"><label>测试范围<select id="split"><option value="test">首批 · 668 张</option><option value="extra">新增 · 542 张</option><option value="M53">新增中的集中段 · 100 张</option><option value="rest">新增中的其余 · 442 张</option><option value="val">验证集 · 632 张</option></select></label>
<label>比较条件<select id="mode"><option value="pipeline">训练与推理视图</option><option value="scale">原图推理分辨率</option></select></label></div>
<div id="sample" class="metric"></div><div id="det" class="scroll"></div>
<p class="sub" id="explain"></p>
<p class="sub">阈值固定于验证集，目标为每百张最多 5 个误报框。橙色表示超出这个研究预算。召回按未佩戴标注框统计，未按人员或事件去重。</p></section>
<footer>MineLab · 探索性复核　|　完整方法、限制与来源见论文增补版。所有数据已内嵌，本页无需上传文件。</footer>
<script>
const d=REPLACE_DATA;
const names={R1:'映射',R2:'全局曝光',R3:'局部曝光',R4:'局部曝光与映射',R5a:'移除模拟配对',R5b:'sRGB 噪声',R5c:'线性域噪声',R5d:'窗口均值损失',R5e:'限制均值漂移',R6fix:'固定教师',R6ema:'滑动平均教师',R7:'小波与局部曝光'};
const pipes={D0:'原图 → 原图',D1:'原图 → 增强',D2:'增强 → 增强',D3raw:'混合 → 原图',D3enh:'混合 → 增强'};
const el=x=>document.getElementById(x),val=x=>el(x).value,fmt=(x,n=4)=>(Math.abs(x)<.5*10**(-n)?0:x).toFixed(n),pct=x=>fmt(x*100,2)+'%',tile=(name,x)=>'<div><small>'+name+'</small><strong>'+x+'</strong></div>';
const table=(fields,items)=>'<table><thead><tr>'+fields.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+items.map(row=>'<tr>'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
function paint(){
 let pick=d.val.filter(x=>x.rule===val('rule')),a=d.effects.filter(x=>x.dataset===val('data')&&x.rule===val('rule')&&x.metric===val('score'));
 el('ref').innerHTML=tile('官方 R0',fmt(a[0].R0,5))+tile('选回第 0 步',pick.filter(x=>!x.step).length+' / '+pick.length);
 el('enh').innerHTML=table(['实验','选中步数','均值','相对 R0','区间下限','区间上限'],a.map(x=>[x.group+'　'+names[x.group],pick.filter(r=>r.group===x.group).map(r=>r.step).join(' / '),fmt(x.mean,5),fmt(x.delta,5),fmt(x.lo,5),fmt(x.hi,5)]));
 let s=val('split'),sub=['rest','M53'].includes(s),res=val('mode')==='scale',rows=d.detection.filter(x=>x.subset===(sub?'extra':s)&&x.pipeline.includes('x')===res);
 if(sub)rows=rows.map(x=>({...x,...d.block.find(b=>b.pipeline===x.pipeline&&b.block===s)}));
 el('sample').innerHTML=tile('未佩戴标注框',rows[0].gt)+tile('比较方案',rows.length);
 el('det').innerHTML=table([res?'长边':'训练 → 推理','置信阈值','检出 / 漏检','未佩戴召回','误报 / 百图',...(sub?[]:['mAP50'])],rows.map(x=>{
 let p=sub?x.recall:x.nohelmet_recall;
 return [res?x.pipeline.slice(3)+' px':pipes[x.pipeline],fmt(x.threshold),x.tp+' / '+(x.gt-x.tp),'<span class="track"><i style="width:'+(p*100)+'%"></i></span>'+pct(p),'<span class="'+(x.fp100>5?'warn':'')+'">'+fmt(x.fp100,2)+'</span>',...(sub?[]:[fmt(x.map50)])]}));
 el('explain').textContent=res?'各尺寸使用相同原图训练权重和批量 2，从源图独立缩放。与批量 8 的结果可能略有差异。':'各组长边 480、批量 8，增强器固定为官方模型。混合训练每个原始编号只取一种视图。';
}
document.querySelectorAll('select').forEach(x=>x.addEventListener('change',paint));paint()
</script></body></html>"""
assert len(payload['detection'])==24 and len(payload['val'])==72
Path('compare.html').write_text(template.replace('REPLACE_DATA',json.dumps(payload,ensure_ascii=False).replace('</','<\\/')))

