"""Use scenes S01-S03 only. S04 and S05 remain unseen."""
from train import *
import hashlib
from PIL import Image
def mine(scene):
    return sorted(Path("data/MineHazeData",scene).glob("*.jpg"))
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def smooth(a):
    return (a[:,:,1:]-a[:,:,:-1]).abs().mean()+(a[:,:,:,1:]-a[:,:,:,:-1]).abs().mean()
def adapt():
    torch.manual_seed(42)
    random.seed(42)
    src=sum([mine(s) for s in ("S01","S02","S03")],[])
    hold=mine("S04")+mine("S05")
    assert len(src)==168 and len(hold)==132
    assert not set(map(digest,src))&set(map(digest,hold))
    print("scenes",len(src),len(hold))
    samples=[]
    for f in src:
        a=load(f)
        a=F.interpolate(a,(256,384),mode="bilinear",align_corners=False)
        samples.append((a,a))
    m=restore("B").train()
    teacher=restore("B").requires_grad_(False)
    params=[p for p in m.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=2.e-5)
    with open("results/Full.csv","w") as fp:
        log=csv.writer(fp)
        log.writerow(["step","loss","exposure","color","tv","consistency","anchor"])
        for t in range(1,151):
            x,_=batch(samples)
            y=m(x)
            target=teacher((x+.008*torch.randn_like(x)).clamp(0,1).flip(3)).flip(3)
            light=y.mean(1,True)
            tv=smooth(F.avg_pool2d(light-x.mean(1,True),4))
            exp=(F.avg_pool2d(light,32)-.46).abs().mean()
            col=y.mean((2,3)).std(1).mean()
            consist=(y-target).abs().mean()
            anchor=(y-teacher(x)).abs().mean()
            loss=.1*tv+exp+.25*col+.5*consist+.5*anchor
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optimizer.step()
            row=[t]+[v.item() for v in (loss,exp,col,tv,consist,anchor)]
            log.writerow(row)
            if t%25==0: print(t,*[round(z,5) for z in row[1:]])
    torch.save(m.state_dict(),"results/Full.pt")
    print("ADAPT COMPLETE")
if __name__=="__main__": adapt()
