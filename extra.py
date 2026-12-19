from calibrate import *
from benchmark import loe
from PIL import Image
import sys
def cases(ds):
    if ds=="mine":
        return [(f.name,load(f),None) for f in sorted(Path("results/mine/Raw").glob("*.png"))]
    if ds=="sim":
        return [(p.name,load(p),rgb(load(p.parents[1]/"Normal"/p.name))) for p in sorted(Path("data/sim/Test/Low").glob("*.png"))]
    return paired(ds)
def folder(ds,k):
    out=Path("results",ds,k)
    out.mkdir(exist_ok=True,parents=True)
    return out
def load_mixer():
    m=Blend().cuda()
    m.load_state_dict(torch.load("results/blend.pt",map_location="cpu",weights_only=True))
    return m.eval()
@torch.inference_mode()
def compute(ds):
    rows=cases(ds)
    assert len(rows)==dict(sim=100,mine=132,real=100,v1=15,syn=100)[ds]
    print("dataset",ds,len(rows))
    for k in ((["Raw","Gamma","Official","Full"] if ds in ("sim","syn") else [])+["Blend"]):
        net=load_mixer() if k=="Blend" else technique(k)
        out=folder(ds,k)
        values=[]
        with open(out/"scores.csv","w") as stream:
            writer=csv.writer(stream)
            writer.writerow(["image","psnr","ssim","loe","clip","mean"])
            for name,x,y in rows:
                file=Path(name).stem+".png"
                if k=="Blend":
                    z=net(x,load(folder(ds,"Official")/file),load(folder(ds,"Full")/file))
                else:z=predict(net,x)
                im=rgb(z)
                Image.fromarray(im).save(out/file,compress_level=1)
                rec=[*(metrics(im,y) if y is not None else [np.nan,np.nan]),loe(rgb(x),im),(im.max(2)>=254).mean(),im.mean()/255]
                writer.writerow([name,*rec])
                values.append(rec)
        print(ds,k,np.round(np.mean(values,0),5))
        del net
if __name__=="__main__":
    for ds in sys.argv[1:]:compute(ds)
