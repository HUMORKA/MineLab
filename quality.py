from extra import *
import pyiqa
@torch.no_grad()
def quality(ds):
    rows=cases(ds)
    paired_data=ds!="mine"
    scores=["lpips"] if paired_data else ["niqe","brisque"]
    measures=[pyiqa.create_metric(key,device="cuda") for key in scores]
    for k in ["Raw","Gamma","Official","Control","A","B","Full","Blend"]:
        d=folder(ds,k)
        if not (d/"scores.csv").exists():continue
        vals=[]
        with open(d/"iqa.csv","w") as fp:
            w=csv.writer(fp)
            w.writerow(["image",*scores])
            for name,x,y in rows:
                z=load(d/(Path(name).stem+".png"))
                gt=[] if not paired_data else [torch.tensor(y,device="cuda").permute(2,0,1)[None].float()/255]
                r=[float(metric(z,*gt).item()) for metric in measures]
                vals.append(r)
                w.writerow([name,*r])
        print("quality",ds,k,np.mean(vals,0))
if __name__=="__main__":
    for ds in sys.argv[1:]:quality(ds)
