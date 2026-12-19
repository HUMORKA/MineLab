"""Paired crops and deterministic physical degradation on the GPU."""
from evaluate import load
from pathlib import Path
import torch, random, hashlib
import torch.nn.functional as F
def degrade(y):
    b,c,h,w=y.shape
    def field(lo,hi):
        return torch.rand(b,1,1,1,device=y.device)*(hi-lo)+lo
    grid=torch.linspace(0,1,h,device=y.device)
    v,u=torch.meshgrid(grid,torch.linspace(0,1,w,device=y.device),indexing="ij")
    depth=F.interpolate(torch.rand(b,1,3,3,device=y.device),(h,w),mode="bicubic").clamp(0,1)
    trans=(-field(.1,.65)*depth).exp()
    lamp=field(.1,.95)*(-((u-field(0,1))**2+(v-field(0,1))**2)/(2*field(.02,.12)**2)).exp()
    z=field(.15,.45)*(y**field(1.5,3)*trans+field(.2,.55)*(1-trans))+lamp
    count=field(100,500)
    return (torch.poisson(z*count)/count+torch.randn_like(y)*field(.002,.015)).clamp(0,1)
def split():
    root=Path("data/real/Train")
    files=sorted((root/"Input").glob("*.png"))[:80]
    assert len(files)==80
    random.Random(42).shuffle(files)
    test=Path("data/real/Test/Input")
    hashes=lambda fs:{hashlib.sha256(f.read_bytes()).digest() for f in fs}
    assert len(hashes(files))==80 and not hashes(files)&hashes(test.glob("*.png"))
    Path("results/split.txt").write_text("".join(("train " if i<64 else "validation ")+p.name+"\n" for i,p in enumerate(files)))
    return [(load(f),load(root/"GT"/f.name)) for f in files]
def batch(pool,b=4,s=128):
    parts=[]
    for _ in range(b):
        x,y=random.choice(pool)
        j=random.randrange(x.size(2)-s+1)
        k=random.randrange(x.size(3)-s+1)
        crop=torch.cat([x,y],1)[:,:,j:j+s,k:k+s]
        parts.append(crop if random.random()<.5 else crop.flip(3))
    return torch.cat(parts).chunk(2,1)
