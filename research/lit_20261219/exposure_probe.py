"""Research prototype. No optimizer, no state writes, no integration into the application."""
from pathlib import Path
import csv, sys
import torch
from torch import nn
from torch.nn import functional as F

class ExposureResidual(nn.Module):
    """Bounded, achromatic gain and offset with an optional spatial predictor."""
    def __init__(self, local=False, gain_limit=.20, offset_limit=.04):
        super().__init__()
        self.local=local
        self.gain_limit,self.offset_limit=gain_limit,offset_limit
        self.head=nn.Sequential(nn.Conv2d(10,16,1),nn.SiLU(),
                                nn.Conv2d(16,16,3,padding=1,padding_mode='replicate'),
                                nn.SiLU(),nn.Conv2d(16,2,1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
    def forward(self,x,y0):
        y=y0.clamp(0,1)
        h,w=x.shape[-2:]
        def pool(z):
            return F.avg_pool2d(z,16,16,ceil_mode=True,count_include_pad=False)
        u=x.mean(1,True)
        v=y.mean(1,True)
        peak=torch.maximum(x.amax(1,True),y.amax(1,True))
        texture=(u-F.avg_pool2d(u,3,1,1,count_include_pad=False)).abs()
        tiles=pool(torch.cat([u,v,(peak>.95).to(u.dtype),texture],dim=1))
        q=torch.tensor([.1,.5,.9],device=u.device,dtype=torch.float32)
        stats=torch.quantile(tiles[:,:2].flatten(2).float(),q,dim=2)
        stats=stats.permute(1,2,0).reshape(x.size(0),6,1,1).to(u.dtype)
        if not self.local:
            tiles=tiles.mean((2,3),keepdim=True)
        z=torch.cat([tiles,stats.expand(-1,-1,*tiles.shape[-2:])],dim=1)
        raw=self.head(z).tanh()
        if self.local:
            raw=F.interpolate(raw,(h,w),mode='bilinear',align_corners=False)
        a,b=raw.chunk(2,dim=1)
        gate=1.-.95*torch.sigmoid(20*(peak-.85))
        return (y+gate*(self.gain_limit*a*y+self.offset_limit*b)).clamp(0,1)

def smoke():
    root=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(root))
    from evaluate import load,predict
    from core import baseline
    torch.manual_seed(42)
    base=baseline().cuda().eval().requires_grad_(False)
    with (root/'results/expanded/manifest.csv').open() as f:
        names=[row['image'] for row in csv.DictReader(f) if row['subset']=='fit'][:2]
    d=root/'data/paired/LOLv2/Real_captured/Train'
    x=torch.cat([load(d/'Low'/p) for p in names])
    target=torch.cat([load(d/'Normal'/p.replace('low','normal')) for p in names])
    y0=predict(base,x)
    for local in [False,True]:
        net=ExposureResidual(local=local).cuda()
        y=net(x,y0)
        delta=(y-y0.clamp(0,1)).abs().max().item()
        assert torch.equal(y,y0.clamp(0,1))
        (y-target).square().mean().backward()
        norm=net.head[-1].weight.grad.norm().item()
        assert norm>0 and all(p.grad is None for p in base.parameters())
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        with torch.no_grad():
            net.head[-1].bias.copy_(torch.tensor([3.,-2.],device=x.device))
            inp=x[:,:,:123,:177]
            ref=y0[:,:,:123,:177]
            out=net(inp,ref)
            assert out.shape==ref.shape and 0<=out.min()<=out.max()<=1
            assert (out-ref.clamp(0,1)).abs().max()<=.24001
        print('local',local,'parameters',sum(p.numel() for p in net.parameters()),'initial max error',delta,'output-layer gradient norm',norm)
    print('PASS',names,'No training or saved checkpoint.')
if __name__=='__main__':
    smoke()
