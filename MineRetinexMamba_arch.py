"""RetinexMamba extensions. Keep the authors' files intact."""
import torch
from torch import nn
import torch.nn.functional as F
from .SS2D_arch import SS2D

def haar(x):
    a,b,c,d=F.pixel_unshuffle(x,2).unflatten(1,(-1,4)).unbind(2)
    return (a+b+c+d)*.5,torch.cat([a-b+c-d,a+b-c-d,a-b-c+d],1)*.5

def inverse(l,h):
    u,v,w=h.chunk(3,1)
    z=torch.stack([l+u+v+w,l-u+v-w,l+u-v-w,l-u-v+w],2)
    return F.pixel_shuffle(z.flatten(1,2)*.5,2)

class WaveletSS2D(nn.Module):
    def __init__(self,original,c=160,r=24):
        super().__init__()
        self.original=original
        self.reduce=nn.Conv2d(c,r,1)
        self.scan=SS2D(d_model=r,d_state=8,expand=1)
        self.expand=nn.Conv2d(r,c,1)
        self.channel=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(3*c,3*c,1,groups=3*c))
        self.noise=nn.Conv2d(2,1,3,padding=1)
        self.scale=nn.Parameter(torch.tensor(.02))
    def forward(self,x,illum):
        z=self.original(x,illum)
        lo,hi=haar(z)
        v=self.scan(self.reduce(lo).permute(0,2,3,1).contiguous())
        delta=self.expand(v.permute(0,3,1,2))
        energy=hi.abs().mean(1,keepdim=True)
        light=F.avg_pool2d(illum.abs().mean(1,keepdim=True),2)
        mask=(self.channel(hi.abs())+self.noise(torch.cat([light,energy],1))).sigmoid()
        self.maps=(lo.detach().abs().mean(1,keepdim=True),energy.detach())
        return z+self.scale*inverse(delta,-mask*hi)

class Exposure(nn.Module):
    def __init__(self):
        super().__init__()
        self.power=nn.Parameter(torch.tensor(0.))
        self.gate=nn.Conv2d(2,1,1)
        self.delta=nn.Sequential(nn.Conv2d(5,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,3,1))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)
    def forward(self,x,y):
        i=x.amax(1,keepdim=True)
        grad=(i-F.avg_pool2d(i,3,1,1)).abs()
        r,g,b=x.chunk(3,1)
        uv=torch.cat([(r-g)/2**.5,(r+g-2*b)/6**.5],1)
        uv=uv/(i+.02).pow(self.power.sigmoid())
        m=(self.gate(torch.cat([i,grad],1))+10*(i-.7)).sigmoid()
        a,u,v=self.delta(torch.cat([i,uv,y.mean(1,True),grad],1)).tanh().chunk(3,1)
        color=torch.cat([u/2**.5+v/6**.5,-u/2**.5+v/6**.5,-2*v/6**.5],1)
        self.maps=(i,m)
        return y+(1-m)*(.4*a*y+.1*color)-m*(y-x).relu()

class MineRetinexMamba(nn.Module):
    def __init__(self,variant="B",base=None):
        super().__init__()
        if base is None:
            from .RetinexMamba_arch import RetinexMamba
            base=RetinexMamba(n_feat=40,stage=1,num_blocks=[1,2,2])
        self.base=base.requires_grad_(False)
        self.variant=variant
        d=base.body[0].denoiser
        d.mapping.requires_grad_(True)
        if variant in ("A","B"):
            self.exposure=Exposure()
        if variant=="B":
            d.bottleneck=WaveletSS2D(d.bottleneck)
    def forward(self,x):
        y=self.base(x)
        return self.exposure(x,y) if hasattr(self,"exposure") else y
