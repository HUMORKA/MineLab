"""Regenerate paper tables and paired uncertainty estimates from the recorded runs."""
from pathlib import Path
import pandas as pd,numpy as np,json
from PIL import Image,ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
base=Path("results")
out=Path("docs")
stats=[]
models=["Raw","Gamma","Official","Control","A","B","Full","Blend"]
def table(name,head,rows):
    pd.DataFrame(rows,columns=head).to_csv(out/(name+".csv"),index=False,float_format="%.4f")
def scores(ds,k):
    d=base/ds/k
    s=pd.read_csv(d/"scores.csv")
    i=pd.read_csv(d/"iqa.csv")
    s.image=s.image.map(lambda x:Path(x).stem)
    i.image=i.image.map(lambda x:Path(x).stem)
    assert list(s.image)==list(i.image) and s.image.is_unique
    return s.merge(i,on="image").set_index("image")
for ds,n in [("real",100),("sim",100),("mine",132),("syn",100),("v1",15)]:
    cols=["psnr","ssim","lpips"] if ds!="mine" else ["niqe","brisque","loe","clip"]
    rows=[]
    for k in models:
        if not (base/ds/k/"scores.csv").exists():continue
        a=scores(ds,k)[cols]
        assert len(a)==n and not a.isna().any().any()
        rows.append([k,*a.mean().values])
    table(ds,["Method",*cols],rows)
    if ds!="mine":
        diff=(scores(ds,"Full").psnr-scores(ds,"Official").psnr).dropna().values
        assert len(diff)==n
        lo,hi=np.percentile(np.random.default_rng(42).choice(diff,(10000,n)).mean(axis=1),[2.5,97.5])
        stats.append([ds,n,diff.mean(),lo,hi,int((diff>0).sum())])
table("delta",["Data","N","Delta","P2.5","P97.5","Wins"],stats)
det=json.load(open(base/"detection.json"))
table("det",["Method","AP50","AP50-95","Recall","No helmet","Helmet"],[[k,x["mAP50"],x["mAP"],x["recall"],*x["per_class"]] for k,x in det.items()])
speed=json.load(open(base/"speed.json"))
table("speed",["Model","Height","M params","ms","FPS","GB"],[[a["model"],a["height"],a["params"]/1e6,a["median_ms"],a["fps"],a["peak_gb"]] for a in speed])
table("ref",["Data","PSNR","SSIM","GT PSNR","GT SSIM"],[[ds,*np.loadtxt(base/("ref_"+ds+".csv"),delimiter=",",skiprows=1).mean(axis=0)] for ds in ("real","v1","syn")])
api=json.load(open(base/"api.json"))
table("api",["Model","Maps","Det. views","GPU ms","Total s"],[[r[k] for k in ["model","maps","boxes","ms","elapsed"]] for r in api])
print(pd.read_csv(out/"delta.csv"))
fig,(ax,ay)=plt.subplots(1,2,figsize=(10,2.7),layout="constrained")
for k,c in zip(["Control","A","B"],["#1c344c","#d86d22","#02877b"]):
    d=pd.read_csv(base/(k+".csv"))
    ax.plot(d.step,d.loss.rolling(20).mean(),label=k,c=c,lw=1.2)
    w=d.dropna()
    ay.plot(w.step,w.val_psnr,label=k,c=c,marker="o",ms=3)
for z,title in zip([ax,ay],["Loss / 20-step mean","Validation PSNR (dB)"]):
    z.set_title(title,loc="left")
    z.set_xlabel("Updates")
    z.grid(alpha=.2)
    z.legend(frameon=False,ncol=3,fontsize=8)
    z.spines[["right","top"]].set_visible(False)
for ext in ["svg","pdf"]:fig.savefig(out/("curve."+ext))
for ds in ["real","sim","mine"]:
    canvas=Image.new("RGB",(4*306,346),"white")
    for i,k in enumerate(["Raw","Official","Full","Blend"]):
        file=sorted((base/ds/k).glob("*.png"))[0]
        im=Image.open(file).convert("RGB").resize((300,200))
        crop=im.crop((91,62,211,118)).resize((300,140))
        ImageDraw.Draw(im).rectangle((91,62,211,118),outline="#f23b37",width=2)
        canvas.paste(im,(306*i,0))
        canvas.paste(crop,(306*i,205))
    canvas.save(out/(ds+".png"))
