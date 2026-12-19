"""Blind RGB evaluation without rescaling by the target mean."""
import zipfile,io,sys
from train import *
from evaluate import metrics,rgb,Image
from adapt import mine
import numpy as np
def paired(which):
    if which=="real":
        d=Path("data/real/Test")
        xs=sorted((d/"Input").glob("*.png"))
        assert len(xs)==100
        return [(p.name,load(p),rgb(load(d/"GT"/p.name))) for p in xs]
    if which=="v1":
        z=zipfile.ZipFile("sources/verified-LOL-v1.zip")
        pairs=[(n,n.replace("/low/","/high/")) for n in z.namelist() if n.startswith("eval15/low/") and n.endswith(".png") and "._" not in n]
        assert len(pairs)==15
    else:
        z=zipfile.ZipFile("sources/verified-LOL-v2.zip")
        names=sorted(n for n in z.namelist() if "synthetic" in n.lower() and "/test/" in n.lower() and n.lower().endswith(".png") and "__MACOSX" not in n)
        low=[n for n in names if "/low/" in n.lower()]
        gt=[n for n in names if "/normal/" in n.lower()]
        assert len(low)==len(gt)==100
        pairs=list(zip(low,gt))
        assert all(Path(a).name==Path(b).name for a,b in pairs)
    return [(Path(a).name,load(io.BytesIO(z.read(a))),rgb(load(io.BytesIO(z.read(b))))) for a,b in pairs]
def technique(k):
    if k=="Raw": return lambda x:x
    if k=="Gamma": return lambda x:x.sqrt()
    if k=="Official": return baseline().cuda().eval()
    return restore(k)
def loe(x,y):
    def order(a):
        z=np.array(Image.fromarray(a.max(2)).resize((32,24),Image.Resampling.BOX)).ravel()
        return z[:,None]>=z[None,:]
    return (order(x)!=order(y)).sum(1).mean()
@torch.inference_mode()
def run(which):
    if which=="mine":
        rows=[(f.parent.name+"_"+f.name,F.interpolate(load(f),(320,480),mode="bilinear",align_corners=False),None) for f in mine("S04")+mine("S05")]
    else: rows=paired(which)
    print("samples",which,len(rows))
    for k in ["Raw","Gamma","Official","Control","A","B","Full"]:
        model=technique(k)
        vals=[]
        out=Path("results",which,k)
        out.mkdir(parents=True,exist_ok=True)
        with open(out/"scores.csv","w") as fp:
            w=csv.writer(fp)
            w.writerow(["image","psnr","ssim","loe","clip","mean"])
            for name,x,gt in rows:
                y=rgb(predict(model,x))
                Image.fromarray(y).save(out/(Path(name).stem+".png"),compress_level=1)
                scores=metrics(y,gt) if gt is not None else (0.,0.)
                rec=[*scores,loe(rgb(x),y),(y.max(2)>=254).mean(),y.mean()/255]
                w.writerow([name,*(rec if gt is not None else ["","",*rec[2:]])])
                vals.append(rec)
        print(which,k,np.round(np.mean(vals,axis=0),5))
        del model
if __name__=="__main__":
    for which in sys.argv[1:]: run(which)
