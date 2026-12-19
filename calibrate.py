"""Fit an image-wise exposure mixer on training data only."""
from train import *
from benchmark import technique,rgb,metrics,paired
import numpy as np
from adapt import mine
class Blend(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head=torch.nn.Sequential(torch.nn.Linear(8,16),torch.nn.SiLU(),torch.nn.Linear(16,3))
    def features(self,x,o,b):
        q=x.mean((1,2,3))
        return torch.stack([q,q.clamp_min(.001).log(),x.std((1,2,3)),x.amax(1).mean((1,2)),o.mean((1,2,3)),b.mean((1,2,3)),o.std((1,2,3)),b.std((1,2,3))],1)
    def forward(self,x,o,b):
        w=self.head(self.features(x,o,b)).softmax(-1)
        return (w[:,:,None,None,None]*torch.stack([x,o,b],1)).sum(1)
def prepare():
    torch.manual_seed(42)
    random.seed(42)
    o=technique("Official")
    b=technique("Full")
    source=split()[:64]
    def resized(p):return F.interpolate(load(p),(160,240),mode="bilinear",align_corners=False)
    files=sorted(Path("data/DsLMF").glob("*.jpg"))
    assert len(files)==4800
    train=files[:3000:15]
    hold=files[4000::8]
    assert not {hashlib.sha256(f.read_bytes()).digest() for f in train}&{hashlib.sha256(f.read_bytes()).digest() for f in hold}
    data=Path("data/sim")
    for splitname,ps in [("Train",train),("Test",hold)]:
        for sub in ["Low","Normal"]: (data/splitname/sub).mkdir(parents=True,exist_ok=True)
        for p in ps:
            y=resized(p)
            low=degrade(y)
            for sub,img in [("Low",low),("Normal",y)]:
                from PIL import Image
                Image.fromarray(rgb(img)).save(data/splitname/sub/(p.stem+".png"))
            if splitname=="Train": source.extend([(low,y),(y,y)])
    print("records",len(source))
    net=Blend().cuda()
    feats,gram=[],[]
    with torch.no_grad():
        for i,(x,y) in enumerate(source):
            a,c=predict(o,x).clamp(0,1),predict(b,x).clamp(0,1)
            feats.append(net.features(x,a,c))
            e=torch.stack([x-y,a-y,c-y]).flatten(1)
            gram.append(e@e.T/e.size(1))
            if i%100==0: print("fit features",i)
    g=torch.stack(gram)
    q=torch.cat(feats)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.01)
    for step in range(601):
        w=net.head(q).softmax(-1)
        loss=torch.einsum("bi,bij,bj->b",w,g,w).clamp_min(1.e-9).log().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step%100==0: print("calibration",step,loss.item())
    torch.save(net.state_dict(),"results/blend.pt")
if __name__=="__main__":prepare()
